"""
Vocabulary and tokenization utilities for prefix-notation math expressions.
"""
import sympy as sp
from sympy import Symbol, Integer

BINARY_OPS = ['add', 'sub', 'mul', 'div', 'pow']
UNARY_OPS  = ['sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'sinh', 'cosh', 'tanh']
SPECIAL_TOKENS = ['<pad>', '<sos>', '<eos>', '<unk>']
ALL_TOKENS = SPECIAL_TOKENS + BINARY_OPS + UNARY_OPS + ['x'] + ['INT+', 'INT-'] + [str(d) for d in range(10)]

PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

token2idx = {t: i for i, t in enumerate(ALL_TOKENS)}
idx2token = {i: t for t, i in token2idx.items()}
VOCAB_SIZE = len(ALL_TOKENS)

SYMPY_UNARY  = {
    'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan, 'exp': sp.exp,
    'log': sp.log, 'sqrt': sp.sqrt, 'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh
}
SYMPY_BINARY = {
    'add': lambda a, b: a + b, 'sub': lambda a, b: a - b,
    'mul': lambda a, b: a * b, 'div': lambda a, b: a / b, 'pow': lambda a, b: a ** b
}


def encode_tokens(token_list, max_len):
    """Convert a list of string tokens to a padded list of integer indices."""
    indices = [SOS_IDX] + [token2idx.get(t, UNK_IDX) for t in token_list] + [EOS_IDX]
    if len(indices) > max_len:
        return None
    return indices + [PAD_IDX] * (max_len - len(indices))


def decode_indices(index_list):
    """Convert a list of integer indices back to string tokens (strips special tokens)."""
    tokens = []
    for idx in index_list:
        if hasattr(idx, 'item'):
            idx = idx.item()
        if idx == EOS_IDX:
            break
        if idx in (SOS_IDX, PAD_IDX):
            continue
        tokens.append(idx2token.get(idx, '<unk>'))
    return tokens


def _decode_integer(tokens, pos):
    sign = 1 if tokens[pos] == 'INT+' else -1
    pos += 1
    digits = []
    while pos < len(tokens) and tokens[pos] in '0123456789':
        digits.append(tokens[pos])
        pos += 1
    return sign * int(''.join(digits)), pos


def prefix_to_sympy(tokens, pos=0):
    """Recursively parse prefix-notation token list into a SymPy expression."""
    if pos >= len(tokens):
        raise ValueError('Unexpected end of token sequence')
    tok = tokens[pos]
    if tok in ('INT+', 'INT-'):
        v, p = _decode_integer(tokens, pos)
        return Integer(v), p
    if tok == 'x':
        return Symbol('x'), pos + 1
    if tok in UNARY_OPS:
        a, p = prefix_to_sympy(tokens, pos + 1)
        return SYMPY_UNARY[tok](a), p
    if tok in BINARY_OPS:
        l, p = prefix_to_sympy(tokens, pos + 1)
        r, p = prefix_to_sympy(tokens, p)
        return SYMPY_BINARY[tok](l, r), p
    raise ValueError(f"Unknown token '{tok}'")


def tokens_to_expr(tokens):
    """Convert token list to a SymPy expression."""
    expr, _ = prefix_to_sympy(tokens, 0)
    return expr


def verify_math_equiv(pred_tokens, target_tokens):
    """
    Check if two token sequences are mathematically equivalent via SymPy.
    Returns True/False, or None if parsing fails.
    """
    try:
        return sp.simplify(tokens_to_expr(pred_tokens) - tokens_to_expr(target_tokens)) == 0
    except Exception:
        return None
