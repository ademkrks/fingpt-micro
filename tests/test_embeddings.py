import pytest
import torch

from fingpt_micro.model import GPTEmbedding


def test_output_shape_dtype_and_metadata() -> None:
    emb = GPTEmbedding(vocab_size=100, emb_dim=32, context_length=16, dropout=0.0)
    token_ids = torch.randint(0, 100, (2, 5), dtype=torch.long)

    out = emb(token_ids)

    assert emb.context_length == 16
    assert out.shape == (2, 5, 32)
    assert out.dtype == torch.float32


def test_positional_embedding_differentiates_identical_tokens() -> None:
    torch.manual_seed(42)
    emb = GPTEmbedding(vocab_size=50, emb_dim=16, context_length=8, dropout=0.0)
    repeated = torch.tensor([[7, 7, 7]], dtype=torch.long)

    out = emb(repeated)

    assert not torch.allclose(out[0, 0], out[0, 1])
    assert not torch.allclose(out[0, 1], out[0, 2])


def test_gradients_flow_to_both_embedding_tables() -> None:
    emb = GPTEmbedding(vocab_size=50, emb_dim=16, context_length=8, dropout=0.0)
    token_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    loss = emb(token_ids).sum()
    loss.backward()

    assert emb.token_emb.weight.grad is not None
    assert emb.pos_emb.weight.grad is not None
    assert emb.token_emb.weight.grad.abs().sum() > 0
    assert emb.pos_emb.weight.grad.abs().sum() > 0


def test_eval_mode_disables_dropout_for_determinism() -> None:
    emb = GPTEmbedding(vocab_size=50, emb_dim=16, context_length=8, dropout=0.5)
    emb.eval()
    token_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    out1 = emb(token_ids)
    out2 = emb(token_ids)

    assert torch.equal(out1, out2)


def test_invalid_config_and_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        GPTEmbedding(vocab_size=0, emb_dim=16, context_length=8)
    with pytest.raises(ValueError):
        GPTEmbedding(vocab_size=50, emb_dim=0, context_length=8)
    with pytest.raises(ValueError):
        GPTEmbedding(vocab_size=50, emb_dim=16, context_length=0)
    with pytest.raises(ValueError):
        GPTEmbedding(vocab_size=50, emb_dim=16, context_length=8, dropout=-0.1)
    with pytest.raises(ValueError):
        GPTEmbedding(vocab_size=50, emb_dim=16, context_length=8, dropout=1.0)

    emb = GPTEmbedding(vocab_size=50, emb_dim=16, context_length=4)

    with pytest.raises(ValueError):
        emb(torch.tensor([1, 2, 3], dtype=torch.long))
    with pytest.raises(ValueError):
        emb(torch.zeros((1, 5), dtype=torch.long))
