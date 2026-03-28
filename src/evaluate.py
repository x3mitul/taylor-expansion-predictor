"""
Evaluation utilities: Exact-Match, SymPy Math Equivalence, Error Taxonomy.
"""
import torch
from tqdm.auto import tqdm

from tokenizer import decode_indices, verify_math_equiv


def evaluate_model(model, dataset, device, n=1000, beam_size=None, max_len=150):
    """
    Evaluate a model on n samples from the dataset.

    Args:
        model:      TransformerSeq2Seq or LSTMSeq2Seq instance
        dataset:    MathSeq2SeqDataset
        device:     torch.device
        n:          Number of samples to evaluate
        beam_size:  If set, use beam search (Transformer only); else greedy
        max_len:    Max decode length

    Returns:
        dict with keys: exact_match, math_equiv, syntax_errors, coeff_errors
    """
    model.eval()
    exact_match = 0
    math_equiv  = 0
    syntax_errors = 0
    coeff_errors  = 0
    total = min(n, len(dataset))

    for idx in tqdm(range(total), desc='Evaluating', leave=False):
        src_t, tgt_t = dataset[idx]
        src_in  = src_t.unsqueeze(0).to(device)
        tgt_tok = decode_indices(tgt_t.tolist())

        # --- Decode ---
        if beam_size and hasattr(model, 'beam_search'):
            candidates = model.beam_search(src_in, beam_size=beam_size, max_len=max_len)
            # candidates is a list of (score, tensor) tuples
            pred_tok = decode_indices(candidates[0][1].tolist())
            # Check if any beam is correct
            any_equiv = any(
                verify_math_equiv(decode_indices(c[1].tolist()), tgt_tok) is True
                for c in candidates
            )
        else:
            pred_out = model.predict(src_in, max_len=max_len)
            pred_tok = decode_indices(pred_out[0].tolist())
            any_equiv = None

        # --- Exact Match ---
        is_exact = (pred_tok == tgt_tok)
        if is_exact:
            exact_match += 1

        # --- Math Equivalence ---
        equiv = verify_math_equiv(pred_tok, tgt_tok)
        if equiv is True or any_equiv is True:
            math_equiv += 1
        elif equiv is None:
            # Parsing failed -> structural/syntax error
            syntax_errors += 1
        elif not is_exact:
            # Parsed correctly but wrong -> coefficient error
            coeff_errors += 1

    return {
        'total':          total,
        'exact_match':    exact_match / total,
        'math_equiv':     math_equiv  / total,
        'syntax_errors':  syntax_errors,
        'coeff_errors':   coeff_errors,
    }


def error_taxonomy(model, dataset, device, n=500, max_len=150):
    """
    Classify all failures into:
      - Coefficient/Term errors (parsed but wrong value)
      - Syntax/Structure errors (unparseable output)

    Returns a dict with counts and percentages.
    """
    results = evaluate_model(model, dataset, device, n=n, max_len=max_len)
    total_failures = n - int(results['exact_match'] * n)
    return {
        'total_failures':  total_failures,
        'coeff_errors':    results['coeff_errors'],
        'syntax_errors':   results['syntax_errors'],
        'coeff_pct':  (results['coeff_errors']  / max(total_failures, 1)) * 100,
        'syntax_pct': (results['syntax_errors'] / max(total_failures, 1)) * 100,
    }


def print_report(results):
    """Pretty-print evaluation results."""
    print('=' * 50)
    print(f"  Samples Evaluated : {results['total']}")
    print(f"  Exact Match       : {results['exact_match']*100:.1f}%")
    print(f"  Math Equivalence  : {results['math_equiv']*100:.1f}%")
    print(f"  Syntax Errors     : {results['syntax_errors']}")
    print(f"  Coefficient Errors: {results['coeff_errors']}")
    print('=' * 50)
