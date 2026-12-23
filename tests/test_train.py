import numpy as np
import torch
from PIL import Image

from src import module2_train as train


class FakeModel(torch.nn.Module):
    """Embedding = mean pixel value per channel, so the output depends only on the input image."""

    def forward(self, x):
        return torch.zeros(len(x), 2), x.mean(dim=(2, 3))


def _make_split(root):
    for name, value in [("pad", 200), ("no_pad", 20)]:
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (60, 40), (value, value, value)).save(folder / f"{name}_{i}.jpg")


def test_embeddings_use_only_pad_images_without_augmentation(tmp_path, monkeypatch):
    _make_split(tmp_path / "train")
    monkeypatch.setattr(train, "EMBED_FILE", str(tmp_path / "emb.npy"))

    first = train.build_training_embeddings(FakeModel(), tmp_path / "train")
    second = train.build_training_embeddings(FakeModel(), tmp_path / "train")

    assert first.shape == (3, 3)
    np.testing.assert_allclose(first, second)  # no random crops or flips
    # Every row comes from a light pad image; no dark background crop is included.
    assert (first > 1.0).all()
    np.testing.assert_allclose(np.load(tmp_path / "emb.npy"), first)


def test_unreadable_images_are_skipped_not_replaced_with_grey(tmp_path):
    _make_split(tmp_path / "train")
    (tmp_path / "train" / "pad" / "broken.jpg").write_bytes(b"not a jpeg")

    ds = train.AHPDataset(tmp_path / "train", train.EVAL_TRANSFORM)

    assert len(ds) == 6
    assert all("broken" not in path for path, _ in ds.samples)


class _Items(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.randn(4), i % 2


def test_training_batches_never_hold_a_single_image():
    head = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4)).train()
    for n in (2, 16, 17, 33, 40):
        sizes = [len(x) for x, _ in train.make_train_loader(_Items(n), batch_size=16)]
        assert 1 not in sizes, n
        assert sum(sizes) >= n - 1
        for x, _ in train.make_train_loader(_Items(n), batch_size=16):
            head(x)  # BatchNorm1d raises on a batch of one in training mode


def test_training_needs_two_images():
    import pytest

    with pytest.raises(ValueError, match="at least 2"):
        train.make_train_loader(_Items(1))
