"""
FASEROH Model Registry
"""
from .transformer import TransformerSeq2Seq
from .lstm import LSTMSeq2Seq

__all__ = ['TransformerSeq2Seq', 'LSTMSeq2Seq']

MODEL_REGISTRY = {
    'transformer': TransformerSeq2Seq,
    'lstm': LSTMSeq2Seq,
}

def get_model(name: str, **kwargs):
    """Factory function to instantiate a model by name.
    
    Args:
        name: One of 'transformer' or 'lstm'
        **kwargs: Model constructor arguments
    
    Returns:
        Instantiated model
    
    Example:
        model = get_model('transformer', vocab_size=32, d_model=512, ...)
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kwargs)
