from __future__ import annotations

from collections.abc import Sequence

import tiktoken

__all__ = ["BPETokenizer"]


class BPETokenizer:
    """Typed wrapper around a tiktoken BPE encoding.

    Args:
        encoding_name: Name of the tiktoken encoding (default: ``"gpt2"``).
    """

    EOT_TOKEN: str = "<|endoftext|>"

    def __init__(self, encoding_name: str = "gpt2") -> None:
        self._encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    @property
    def encoding_name(self) -> str:
        """Return the underlying tiktoken encoding identifier."""
        return self._encoding_name

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size including special tokens."""
        return self._encoding.n_vocab

    @property
    def eot_token_id(self) -> int:
        """Return the integer ID of the end-of-text delimiter token."""
        return self._encoding.eot_token

    def encode(self, text: str, *, allow_eot: bool = True) -> list[int]:
        """Encode a string into BPE token IDs.

        Args:
            text: Input text to tokenize.
            allow_eot: Whether ``<|endoftext|>`` is permitted in ``text``.

        Returns:
            List of integer token IDs.
        """
        allowed_special = {self.EOT_TOKEN} if allow_eot else set()
        return self._encoding.encode(text, allowed_special=allowed_special)

    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode a sequence of token IDs back into a string."""
        return self._encoding.decode(list(token_ids))

    def tokenize(self, text: str, *, allow_eot: bool = True) -> list[tuple[int, str]]:
        """Return ``(token_id, decoded_piece)`` pairs for subword inspection."""
        token_ids = self.encode(text, allow_eot=allow_eot)
        return [(tid, self._encoding.decode([tid])) for tid in token_ids]
