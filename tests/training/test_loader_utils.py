import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from chimera_ml.data.loader_utils import normalize_loaders
from chimera_ml.training.mixed_loader_utils import (
    estimate_train_epoch_steps,
    iter_mixed_train_batches,
)


def test_normalize_loaders_dict_name_sanitization():
    loaders = {"val full": [1, 2]}
    out = normalize_loaders(loaders, default_name="val")
    assert "val_full" in out


def test_normalize_loaders_supports_none_single_sequence_and_duplicate_names():
    loader = DataLoader(TensorDataset(torch.tensor([1, 2])))

    assert normalize_loaders(None, default_name="val") == {}
    assert normalize_loaders(loader, default_name="val") == {"val": loader}
    assert list(normalize_loaders([loader, loader], default_name="split")) == ["split0", "split1"]
    assert list(normalize_loaders({"a": loader, " a ": loader}, default_name="split")) == ["a", "a_2"]


def test_normalize_loaders_rejects_unsupported_container():
    with pytest.raises(TypeError, match="Unsupported loaders type"):
        normalize_loaders("loader", default_name="val")


def test_iter_mixed_train_batches_weighted_runs():
    torch.manual_seed(0)
    loaders = {"a": [1, 2], "b": [10, 20, 30]}
    got = list(
        iter_mixed_train_batches(
            loaders,
            mode="weighted",
            stop_on="min",
            train_loader_weights={"a": 0.1, "b": 0.9},
        )
    )
    assert len(got) >= 2
    assert all(name in {"a", "b"} for name, _ in got)


def test_estimate_train_epoch_steps_unknown_mode_returns_none():
    loaders = {"a": [1, 2], "b": [3]}
    assert estimate_train_epoch_steps(loaders, mode="unknown", stop_on="min") is None
