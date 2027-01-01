from __future__ import annotations

import torch
from torch import nn

__all__ = ["GPTEmbedding"]


class GPTEmbedding(nn.Module):
    """Combined token and learned absolute positional embeddings for GPT models.

    Args:
        vocab_size: Number of tokens in the vocabulary.
        emb_dim: Dimensionality of each embedding vector (``d_model``).
        context_length: Maximum supported sequence length.
        dropout: Dropout probability applied to the summed embeddings.
    """

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        context_length: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if emb_dim < 1:
            raise ValueError(f"emb_dim must be >= 1, got {emb_dim}")
        if context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {context_length}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self._context_length = context_length
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)
        self.dropout = nn.Dropout(dropout)

    @property
    def context_length(self) -> int:
        """Return the maximum sequence length accepted by this embedding layer."""
        return self._context_length

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map a batch of token IDs ``(B, T)`` to embeddings ``(B, T, emb_dim)``."""
        if token_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D token_ids tensor of shape (batch, seq_len), "
                f"got {token_ids.ndim}D tensor"
            )

        seq_len = token_ids.size(1)
        if seq_len > self._context_length:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds context_length ({self._context_length})"
            )

        positions = torch.arange(seq_len, device=token_ids.device)
        embeddings = self.token_emb(token_ids) + self.pos_emb(positions)
        return self.dropout(embeddings)
