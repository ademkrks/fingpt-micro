import pytest

from fingpt_micro.data import BPETokenizer


def test_gpt2_vocab_and_special_token_metadata() -> None:
    tokenizer = BPETokenizer("gpt2")

    assert tokenizer.encoding_name == "gpt2"
    assert tokenizer.vocab_size == 50257
    assert tokenizer.eot_token_id == 50256


def test_roundtrip_preserves_financial_notation() -> None:
    tokenizer = BPETokenizer()
    sample = "Policy rate hiked +250 bps to 45.0% in Q3/2026. <|endoftext|> BIST100 +2.4%."

    token_ids = tokenizer.encode(sample, allow_eot=True)

    assert tokenizer.eot_token_id in token_ids
    assert tokenizer.decode(token_ids) == sample


def test_disallowed_eot_raises_value_error() -> None:
    tokenizer = BPETokenizer()

    with pytest.raises(ValueError):
        tokenizer.encode("Headline A <|endoftext|> Headline B", allow_eot=False)


def test_tokenize_reconstructs_original_text() -> None:
    tokenizer = BPETokenizer()
    text = "ASTOR Q3 net profit rose +18.4% to $42.5M"

    pieces = tokenizer.tokenize(text)

    assert len(pieces) > 0
    assert "".join(piece for _, piece in pieces) == text


def test_empty_string_encodes_to_empty_list() -> None:
    tokenizer = BPETokenizer()

    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""
