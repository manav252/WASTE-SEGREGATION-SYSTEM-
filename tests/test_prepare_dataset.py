import cv2
import numpy as np

from src import module1_prepare_dataset as prep


def make_labelled_image(root, name="sample"):
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / f"{name}.png"), rng.integers(0, 255, (200, 300, 3), dtype=np.uint8))
    (root / "labels" / f"{name}.txt").write_text("0 0.25 0.25 0.2 0.2\n", encoding="utf-8")


def test_prepare_dataset_is_reproducible(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    for i in range(4):
        make_labelled_image(raw, f"img{i}")
    monkeypatch.setattr(prep, "EXTRACT_DIR", str(raw))

    outputs = []
    for run in range(2):
        out = tmp_path / f"dataset{run}"
        monkeypatch.setattr(prep, "DATASET_DIR", str(out))
        prep.prepare_dataset()
        outputs.append({p.relative_to(out): p.read_bytes() for p in sorted(out.rglob("*.jpg"))})

    assert outputs[0]
    assert outputs[0] == outputs[1]
