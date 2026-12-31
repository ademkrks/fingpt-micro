from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from fingpt_micro.data.tokenizer import BPETokenizer

__all__ = ["CausalLMDataset", "build_lm_dataloader", "pack_documents"]


class CausalLMDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-efficient sliding-window dataset for autoregressive language modeling.

    Args:
    token_ids: Flat sequence of integer token IDs.
    context_length: Number of tokens per input sequence.
    stride: Step size between consecutive sliding windows.
    """

    def __init__(
        self,
        token_ids: Sequence[int],
        context_length: int,
        stride: int,
    ) -> None:
        if context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {context_length}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if len(token_ids) <= context_length:
            raise ValueError(
                f"Need at least context_length + 1({context_length + 1}) tokens,"
                f"got {len(token_ids)}"
            )

        self._tokens = torch.tensor(token_ids, dtype=torch.long)
        self._context_length = context_length
        self._stride = stride
        self._starts = range(0, len(self._tokens) - context_length, stride)

    @property
    def context_length(self) -> int:
        """Return sequence length of each sample."""
        return self._context_length

    @property
    def stride(self) -> int:
        """Return sliding-window step size."""
        return self._stride

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self._starts[index]
        end = start + self._context_length
        input_ids = self._tokens[start:end]
        target_ids = self._tokens[start + 1 : end + 1]
        return input_ids, target_ids


def build_lm_dataloader(
    token_ids: Sequence[int],
    *,
    batch_size: int,
    context_length: int,
    stride: int,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Construct a PyTorch DataLoader over sliding-window causal LM samples."""
    dataset = CausalLMDataset(
        token_ids=token_ids,
        context_length=context_length,
        stride=stride,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def pack_documents(documents: Iterable[str], tokenizer: BPETokenizer) -> list[int]:
    """Encode independent documents into one EOT-delimited token stream.

    Args:
        documents: Chronologically ordered raw text records.
        tokenizer: BPE tokenizer instance.

    Returns:
        Flat list of token IDs with an EOT delimiter appended after each non-empty document.
    """
    packed: list[int] = []

    for doc in documents:
        if not doc:
            continue
        packed.extend(tokenizer.encode(doc, allow_eot=False))
        packed.append(tokenizer.eot_token_id)

    return packed
