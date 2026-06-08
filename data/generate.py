import os, random, pickle, warnings
from pebble import ProcessPool
from concurrent.futures import TimeoutError as FuturesTimeout

import numpy as np
import sympy as sp
from sympy import Symbol, Integer
from tqdm.auto import tqdm
import psutil

warnings.filterwarnings('ignore')

# ── Constants ─────────────────────────────────────────────────
SEED             = 42
MAX_INPUT_LEN    = 100
MAX_OUTPUT_LEN   = 150
TAYLOR_ORDER     = 4
COEFF_THRESHOLD  = 10_000
NUM_EXPRESSIONS  = 1_200_000
INT_RANGE        = (-10, 10)
MAX_OPS          = 8
N_WORKERS        = 14
TASK_TIMEOUT     = 8    # hard kill any task after 8 seconds
CHECKPOINT_EVERY = 10_000  # save progress every N samples
MEMORY_LIMIT_PCT = 85      # stop if RAM usage exceeds this percentage

random.seed(SEED)
np.random.seed(SEED)

x = Symbol('x')

# ── Ops ───────────────────────────────────────────────────────
BINARY_OPS = ['add', 'sub', 'mul', 'div', 'pow']
UNARY_OPS  = ['sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'sinh', 'cosh', 'tanh']

BINARY_WEIGHTS = [5, 3, 5, 2, 3]
UNARY_WEIGHTS  = [4, 4, 2, 4, 3, 2, 1, 1, 1]
LEAF_PROB_X    = 0.6
POW_EXPONENTS  = [2, 3, 4]

SYMPY_UNARY = {
    'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
    'exp': sp.exp, 'log': sp.log, 'sqrt': sp.sqrt,
    'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
}
SYMPY_BINARY = {
    'add': lambda a, b: a + b,
    'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b,
    'div': lambda a, b: a / b,
    'pow': lambda a, b: a ** b,
}

# ── Tree ──────────────────────────────────────────────────────
class TreeNode:
    def __init__(self, op=None, children=None, value=None):
        self.op       = op
        self.children = children or []
        self.value    = value

    @property
    def is_leaf(self):
        return self.op is None

    def count_nodes(self):
        if self.is_leaf:
            return 1
        return 1 + sum(c.count_nodes() for c in self.children)


def generate_random_tree(max_ops, rng=random):
    ops_used   = 0
    node_types = []
    open_slots = 1

    while open_slots > 0:
        make_leaf = (ops_used >= max_ops) or (
            ops_used > 0 and rng.random() < 0.35)
        if make_leaf:
            node_types.append('leaf')
            open_slots -= 1
        elif rng.random() < 0.3:
            node_types.append('unary')
            ops_used += 1
        else:
            node_types.append('binary')
            ops_used += 1
            open_slots += 1

    idx = [0]

    def build(idx_holder):
        i = idx_holder[0]
        idx_holder[0] += 1
        ntype = node_types[i]

        if ntype == 'leaf':
            if rng.random() < LEAF_PROB_X:
                return TreeNode(value='x')
            v = rng.randint(INT_RANGE[0], INT_RANGE[1])
            return TreeNode(value=(v if v != 0 else 1))

        if ntype == 'unary':
            op = rng.choices(UNARY_OPS, weights=UNARY_WEIGHTS, k=1)[0]
            return TreeNode(op=op, children=[build(idx_holder)])

        op    = rng.choices(BINARY_OPS, weights=BINARY_WEIGHTS, k=1)[0]
        left  = build(idx_holder)
        right = build(idx_holder)
        if op == 'pow':
            right = TreeNode(value=rng.choice(POW_EXPONENTS))
        if op == 'div' and right.is_leaf and right.value == 0:
            right.value = 1
        return TreeNode(op=op, children=[left, right])

    return build(idx)


def tree_to_sympy(node):
    if node.is_leaf:
        return x if node.value == 'x' else Integer(node.value)
    if node.op in SYMPY_UNARY:
        return SYMPY_UNARY[node.op](tree_to_sympy(node.children[0]))
    if node.op in SYMPY_BINARY:
        return SYMPY_BINARY[node.op](
            tree_to_sympy(node.children[0]),
            tree_to_sympy(node.children[1]))
    raise ValueError(f'Unknown op: {node.op}')


def expression_complexity(tree):
    return tree.count_nodes()


# ── Prefix ────────────────────────────────────────────────────
def encode_integer(n):
    sign   = 'INT+' if n >= 0 else 'INT-'
    digits = list(str(abs(n)))
    return [sign] + digits


def decode_integer(tokens, pos):
    sign = 1 if tokens[pos] == 'INT+' else -1
    pos += 1
    digits = []
    while pos < len(tokens) and tokens[pos] in '0123456789':
        digits.append(tokens[pos])
        pos += 1
    return sign * int(''.join(digits)), pos


_NONFINITE_TYPES = (
    sp.core.numbers.ComplexInfinity,
    sp.core.numbers.Infinity,
    sp.core.numbers.NegativeInfinity,
    sp.core.numbers.NaN,
)


def sympy_to_prefix(expr):
    if isinstance(expr, _NONFINITE_TYPES):
        raise ValueError(f'Non-finite: {expr}')
    if expr.is_Integer:
        return encode_integer(int(expr))
    if expr.is_Symbol:
        return [str(expr)]
    if expr.is_Rational and not expr.is_Integer:
        return ['div'] + encode_integer(int(expr.p)) + encode_integer(int(expr.q))
    if expr.is_Function:
        name_map = {
            'sin':'sin','cos':'cos','tan':'tan',
            'exp':'exp','log':'log','sqrt':'sqrt',
            'sinh':'sinh','cosh':'cosh','tanh':'tanh',
        }
        fname = type(expr).__name__
        if fname in name_map:
            return [name_map[fname]] + sympy_to_prefix(expr.args[0])
        raise ValueError(f'Unknown function: {fname}')
    if expr.is_Pow:
        base, exp_ = expr.args
        return ['pow'] + sympy_to_prefix(base) + sympy_to_prefix(exp_)
    if expr.is_Mul:
        args = list(expr.args)
        num_parts, den_parts, neg = [], [], False
        for a in args:
            if a == Integer(-1):
                neg = not neg
            elif a.is_Pow and a.args[1] == Integer(-1):
                den_parts.append(a.args[0])
            else:
                num_parts.append(a)
        if not num_parts:
            num_parts = [Integer(1)]

        def chain(parts, op):
            if len(parts) == 1:
                return sympy_to_prefix(parts[0])
            return [op] + sympy_to_prefix(parts[0]) + chain(parts[1:], op)

        result = chain(num_parts, 'mul')
        for d in den_parts:
            result = ['div'] + result + sympy_to_prefix(d)
        if neg:
            result = ['sub'] + encode_integer(0) + result
        return result
    if expr.is_Add:
        args = list(expr.args)
        pos_terms, neg_terms = [], []
        for a in args:
            if a.is_Mul and a.args[0] == Integer(-1):
                rest = sp.Mul(*a.args[1:]) if len(a.args) > 2 else a.args[1]
                neg_terms.append(rest)
            elif a.is_Number and a < 0:
                neg_terms.append(-a)
            else:
                pos_terms.append(a)
        all_terms = [('+', t) for t in pos_terms] + [('-', t) for t in neg_terms]
        if not all_terms:
            return encode_integer(0)
        sign0, term0 = all_terms[0]
        result = (sympy_to_prefix(term0) if sign0 == '+'
                  else ['sub'] + encode_integer(0) + sympy_to_prefix(term0))
        for sign, term in all_terms[1:]:
            op = 'add' if sign == '+' else 'sub'
            result = [op] + result + sympy_to_prefix(term)
        return result
    raise ValueError(f'Cannot convert: {expr}')


# ── Taylor ────────────────────────────────────────────────────
def compute_taylor(expr, order=TAYLOR_ORDER):
    try:
        result = sp.series(expr, x, 0, order + 1).removeO()
        return sp.expand(result)
    except Exception:
        return None


def is_valid_pair(input_expr, taylor_expr):
    if taylor_expr is None:
        return False
    if not taylor_expr.has(x):
        return False
    try:
        poly = sp.Poly(taylor_expr, x, domain='QQ')
        for c in poly.all_coeffs():
            if abs(c.p) > COEFF_THRESHOLD or abs(c.q) > COEFF_THRESHOLD:
                return False
    except Exception:
        return False
    try:
        val = input_expr.subs(x, 0)
        if not val.is_finite:
            return False
    except Exception:
        return False
    try:
        in_tok  = sympy_to_prefix(input_expr)
        out_tok = sympy_to_prefix(taylor_expr)
        if len(in_tok) > MAX_INPUT_LEN - 2:
            return False
        if len(out_tok) > MAX_OUTPUT_LEN - 2:
            return False
    except Exception:
        return False
    return True


# ── Worker ────────────────────────────────────────────────────
def generate_one_pair(seed):
    rng = random.Random(seed)
    for _ in range(20):
        try:
            tree     = generate_random_tree(rng.randint(1, MAX_OPS), rng)
            expr     = tree_to_sympy(tree)
            toks_in  = sympy_to_prefix(expr)
            taylor   = compute_taylor(expr)
            if not is_valid_pair(expr, taylor):
                continue
            toks_out = sympy_to_prefix(taylor)
            return dict(
                input_tokens=toks_in,
                output_tokens=toks_out,
                input_infix=str(expr),
                output_infix=str(taylor),
                complexity=expression_complexity(tree),
            )
        except Exception:
            continue
    return None


def check_memory():
    """Check current memory usage and return percentage used."""
    memory = psutil.virtual_memory()
    return memory.percent


def save_checkpoint(dataset, attempts, checkpoint_path):
    """Save current progress to checkpoint file."""
    checkpoint = {
        'dataset': dataset,
        'attempts': attempts,
        'num_samples': len(dataset)
    }
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    print(f'\n[Checkpoint] Saved {len(dataset):,} samples to {checkpoint_path}')


def load_checkpoint(checkpoint_path):
    """Load progress from checkpoint file if it exists."""
    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, 'rb') as f:
                checkpoint = pickle.load(f)
            print(f'[Resume] Loaded {checkpoint["num_samples"]:,} samples from checkpoint')
            return checkpoint['dataset'], checkpoint['attempts']
        except Exception as e:
            print(f'[Warning] Could not load checkpoint: {e}')
    return [], 0


# ── Generation ────────────────────────────────────────────────
def generate_dataset_parallel(num_target, n_workers=N_WORKERS, batch_size=5_000,
                               checkpoint_path='taylor_checkpoint.pkl'):
    # Try to resume from checkpoint
    dataset, attempts = load_checkpoint(checkpoint_path)

    if len(dataset) >= num_target:
        print(f'[Resume] Already have {len(dataset):,} samples, target is {num_target:,}')
        return dataset[:num_target]

    seed     = attempts  # continue from where we left off
    pbar = tqdm(initial=len(dataset), total=num_target,
                desc=f'Generating (×{n_workers} workers)')

    while len(dataset) < num_target:
        # Check memory before starting a new batch
        mem_pct = check_memory()
        if mem_pct > MEMORY_LIMIT_PCT:
            print(f'\n[WARNING] Memory usage at {mem_pct:.1f}% (limit: {MEMORY_LIMIT_PCT}%)')
            print(f'Stopping early to prevent crash. Collected {len(dataset):,} samples.')
            save_checkpoint(dataset, attempts, checkpoint_path)
            break

        seeds = list(range(seed, seed + batch_size))
        seed += batch_size
        valid = []

        # pebble actually KILLS hung worker processes on timeout
        with ProcessPool(max_workers=n_workers) as pool:
            future = pool.map(generate_one_pair, seeds, timeout=TASK_TIMEOUT)
            iterator = future.result()
            while True:
                try:
                    result = next(iterator)
                    if result is not None:
                        valid.append(result)
                except FuturesTimeout:
                    # this task hung — pebble killed the worker, continuing
                    continue
                except StopIteration:
                    break
                except Exception:
                    continue

        dataset.extend(valid)
        attempts += batch_size

        pbar.update(len(valid))
        mem_pct = check_memory()
        pbar.set_postfix(
            valid_rate=f'{len(dataset)/attempts:.1%}',
            collected=f'{len(dataset):,}',
            mem=f'{mem_pct:.1f}%')

        # Save checkpoint periodically
        if len(dataset) % CHECKPOINT_EVERY < len(valid):
            save_checkpoint(dataset, attempts, checkpoint_path)

    pbar.close()

    # Final save
    save_checkpoint(dataset, attempts, checkpoint_path)

    print(f'\nDone. {len(dataset):,} valid / {attempts:,} attempts '
          f'({len(dataset)/attempts:.1%} valid rate)')
    return dataset[:num_target]


# ── Main ──────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    import sys

    parser = argparse.ArgumentParser(description='Taylor Expansion Dataset Generation and Splitting Pipeline')
    parser.add_argument('--n_samples', type=int, default=NUM_EXPRESSIONS, help='Number of samples to generate')
    parser.add_argument('--output', type=str, default=None, help='Output pickle file path')
    parser.add_argument('--split_only', action='store_true', help='Only split an existing dataset pickle file')
    parser.add_argument('--input', type=str, default='taylor_dataset.pkl', help='Input dataset pickle path for splitting')
    parser.add_argument('--n_workers', type=int, default=N_WORKERS, help='Number of worker processes for parallel generation')
    parser.add_argument('--checkpoint_every', type=int, default=CHECKPOINT_EVERY, help='Save progress every N samples')
    args = parser.parse_args()

    if args.split_only:
        input_path = args.input
        output_path = args.output if args.output else 'data/data_splits.pkl'

        print(f'[Splits] Loading dataset from {input_path} ...')
        if not os.path.exists(input_path):
            print(f'Error: Input file {input_path} not found. Generate the dataset first.')
            sys.exit(1)

        with open(input_path, 'rb') as f:
            full_dataset = pickle.load(f)

        print(f'[Splits] Loaded {len(full_dataset):,} samples. Shuffling and splitting (80/10/10)...')
        
        rng = random.Random(SEED)
        rng.shuffle(full_dataset)

        n = len(full_dataset)
        train_end = int(0.8 * n)
        val_end = int(0.9 * n)

        train_data = full_dataset[:train_end]
        val_data = full_dataset[train_end:val_end]
        test_data = full_dataset[val_end:]

        # Sort training data by complexity for curriculum learning
        train_data = sorted(train_data, key=lambda d: d['complexity'])

        try:
            sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
            from tokenizer import token2idx, idx2token
        except ImportError:
            token2idx, idx2token = {}, {}

        splits = {
            'train_data': train_data,
            'val_data': val_data,
            'test_data': test_data,
            'token2idx': token2idx,
            'idx2token': idx2token,
        }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as f:
            pickle.dump(splits, f)

        print(f'[Splits] Created train ({len(train_data):,}), val ({len(val_data):,}), and test ({len(test_data):,}) splits.')
        print(f'[Splits] Saved splits to → {output_path}')
    else:
        output_path = args.output if args.output else 'taylor_dataset.pkl'
        print(f'Using {args.n_workers} workers, timeout={TASK_TIMEOUT}s per task')
        print(f'Checkpoint every {args.checkpoint_every:,} samples, memory limit={MEMORY_LIMIT_PCT}%')
        print(f'Current memory usage: {check_memory():.1f}%\n')

        CHECKPOINT_PATH = 'taylor_checkpoint.pkl'
        dataset = generate_dataset_parallel(args.n_samples, n_workers=args.n_workers, checkpoint_path=CHECKPOINT_PATH)

        with open(output_path, 'wb') as f:
            pickle.dump(dataset, f)
        print(f'Saved → {output_path}  ({os.path.getsize(output_path)/1e6:.1f} MB)')

        if os.path.exists(CHECKPOINT_PATH) and len(dataset) >= args.n_samples:
            os.remove(CHECKPOINT_PATH)
            print(f'Removed checkpoint file (generation complete)')

        complexities = [d['complexity'] for d in dataset]
        in_lens      = [len(d['input_tokens'])  for d in dataset]
        out_lens     = [len(d['output_tokens']) for d in dataset]

        print(f'\nDataset statistics ({len(dataset):,} pairs):')
        print(f'  Complexity  mean={np.mean(complexities):.1f}  '
              f'min={min(complexities)}  max={max(complexities)}')
        print(f'  Input  len  mean={np.mean(in_lens):.1f}  '
              f'min={min(in_lens)}  max={max(in_lens)}')
        print(f'  Output len  mean={np.mean(out_lens):.1f}  '
              f'min={min(out_lens)}  max={max(out_lens)}')

        print('\nSample pairs:')
        for d in dataset[:5]:
            print(f'  [{d["complexity"]:2d} nodes]  {d["input_infix"]}')
            print(f'            →  {d["output_infix"]}')