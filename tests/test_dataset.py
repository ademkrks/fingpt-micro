import pytest
import torch

from fingpt_micro.data import (
    BPETokenizer,
    CausalLMDataset,
    build_lm_dataloader,
    pack_documents,
)


def test_sliding_window_shifts_target_by_one_token() -> None:
    dataset = CausalLMDataset(list(range(10)), context_length=4, stride=4)

    assert len(dataset) == 2

    x0, y0 = dataset[0]
    x1, y1 = dataset[1]

    assert x0.dtype == torch.long
    assert y0.dtype == torch.long
    assert torch.equal(x0, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(y0, torch.tensor([1, 2, 3, 4]))
    assert torch.equal(x1, torch.tensor([4, 5, 6, 7]))
    assert torch.equal(y1, torch.tensor([5, 6, 7, 8]))


def test_overlapping_stride_produces_expected_windows() -> None:
    dataset = CausalLMDataset(list(range(10)), context_length=4, stride=2)

    # Start indices: 0, 2, 4
    assert len(dataset) == 3
    x_last, y_last = dataset[2]
    assert torch.equal(x_last, torch.tensor([4, 5, 6, 7]))
    assert torch.equal(y_last, torch.tensor([5, 6, 7, 8]))


def test_invalid_arguments_raise_value_error() -> None:
    with pytest.raises(ValueError):
        CausalLMDataset([1, 2, 3, 4], context_length=4, stride=1)

    with pytest.raises(ValueError):
        CausalLMDataset([1, 2, 3, 4, 5], context_length=0, stride=1)

    with pytest.raises(ValueError):
        CausalLMDataset([1, 2, 3, 4, 5], context_length=2, stride=0)


def test_pack_documents_inserts_eot_and_skips_empty() -> None:
    tokenizer = BPETokenizer()
    packed = pack_documents(["BIST100 +1.5%", "", "Inflation 38.2%"], tokenizer)

    assert packed.count(tokenizer.eot_token_id) == 2
    assert packed[-1] == tokenizer.eot_token_id


def test_dataloader_emits_expected_batch_shapes_and_shift_invariant() -> None:
    loader = build_lm_dataloader(
        list(range(50)),
        batch_size=4,
        context_length=8,
        stride=4,
        shuffle=False,
        drop_last=True,
    )

    inputs, targets = next(iter(loader))

    assert inputs.shape == (4, 8)
    assert targets.shape == (4, 8)
    assert torch.equal(inputs[:, 1:], targets[:, :-1])
