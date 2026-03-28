"""
Abstract base class for all FASEROH Seq2Seq models.
Enforces a consistent interface across LSTM and Transformer variants.
"""
from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class BaseSeq2Seq(ABC, nn.Module):
    """
    Abstract Seq2Seq model interface.
    All FASEROH models must implement: encode, forward, predict.
    """

    @abstractmethod
    def encode(self, src: torch.Tensor):
        """
        Encode the source sequence.

        Args:
            src: (B, T_src) token indices

        Returns:
            Encoder output + any state needed for decoding
        """
        pass

    @abstractmethod
    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """
        Teacher-forced forward pass for training.

        Args:
            src: (B, T_src) source token indices
            tgt: (B, T_tgt) target token indices (including <sos>)

        Returns:
            logits: (B, T_tgt-1, vocab_size)
        """
        pass

    @abstractmethod
    def predict(self, src: torch.Tensor, max_len: int = 150) -> torch.Tensor:
        """
        Greedy autoregressive decoding (no gradients).

        Args:
            src: (B, T_src) source token indices
            max_len: Maximum output sequence length

        Returns:
            predictions: (B, T_out) predicted token indices (without <sos>)
        """
        pass

    def count_params(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"params={self.count_params():,})"
        )
