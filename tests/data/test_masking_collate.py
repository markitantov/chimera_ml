import pytest
import torch

from chimera_ml.data.masking_collate import MaskingCollate


def test_masking_collate_pads_variable_lengths_and_builds_masks():
    collate = MaskingCollate(pad_sequences=True, include_legacy_meta_masks=True)
    batch = [
        {
            "inputs": {"audio": torch.randn(3, 4)},
            "target": torch.randn(2, 2),
            "meta": {},
        },
        {
            "inputs": {"audio": torch.randn(5, 4), "video": torch.randn(4, 8)},
            "target": torch.randn(4, 2),
            "meta": {},
        },
    ]

    out = collate(batch)

    assert out.inputs["audio"].shape == (2, 5, 4)
    assert out.inputs["video"].shape == (2, 4, 8)
    assert out.targets is not None
    assert out.targets.shape == (2, 4, 2)

    masks = out.get_masks()
    assert masks is not None
    assert torch.equal(masks["audio_mask"], torch.tensor([1.0, 1.0]))
    assert torch.equal(masks["video_mask"], torch.tensor([0.0, 1.0]))
    assert masks["sequence_mask"].shape == (2, 5)
    assert out.meta is not None
    assert "masks" in out.meta
    assert "sample_meta" in out.meta


def test_masking_collate_uses_explicit_sequence_masks_from_meta():
    collate = MaskingCollate(pad_sequences=True)
    batch = [
        {
            "inputs": {"audio": torch.randn(2, 3)},
            "target": torch.randn(2, 1),
            "meta": {"masks": {"sequence_mask": torch.tensor([True, False])}},
        },
        {
            "inputs": {"audio": torch.randn(2, 3)},
            "target": torch.randn(2, 1),
            "meta": {},
        },
    ]

    out = collate(batch)
    masks = out.get_masks()
    assert masks is not None
    assert torch.equal(masks["sequence_mask"][0], torch.tensor([True, False]))


def test_collate_empty_batch_and_entirely_absent_modality():
    collate = MaskingCollate()
    with pytest.raises(ValueError, match="empty batch"):
        collate([])

    result = collate(
        [
            {"inputs": {"audio": None}, "targets": torch.tensor([1, 2])},
            {"inputs": {"audio": None}, "targets": torch.tensor([3])},
        ]
    )
    assert result.inputs == {}
    assert result.targets.tolist() == [[1, 2], [3, 0]]
    assert result.masks["sequence_mask"].tolist() == [[True, True], [True, False]]
    assert "audio_mask" not in result.masks


@pytest.mark.parametrize(
    ("right", "pad_sequences", "message"),
    [
        (torch.zeros(3), True, "different ranks"),
        (torch.zeros(1, 4), True, "incompatible feature dimensions"),
        (torch.zeros(1, 3), False, "different shapes"),
    ],
    ids=["rank", "feature-width", "fixed-length"],
)
def test_collate_rejects_incompatible_modality_shapes(right, pad_sequences, message):
    samples = [{"inputs": {"video": torch.zeros(2, 3)}}, {"inputs": {"video": right}}]
    with pytest.raises(ValueError, match=message):
        MaskingCollate(pad_sequences=pad_sequences)(samples)


def test_collate_stack_preserves_padding_for_missing_tensors():
    result = MaskingCollate(pad_sequences=False, pad_value=-1)(
        [{"inputs": {"audio": torch.ones(2)}}, {"meta": {"masks": {}}, "inputs": {}}]
    )
    assert result.inputs["audio"].tolist() == [[1.0, 1.0], [-1.0, -1.0]]
    assert result.masks["audio_mask"].tolist() == [1, 0]
