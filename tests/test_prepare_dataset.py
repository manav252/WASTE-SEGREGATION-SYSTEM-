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


def test_read_yolo_labels_skips_blank_and_short_lines(tmp_path):
    labels = tmp_path / "a.txt"
    labels.write_text("0 0.5 0.5 0.2 0.4\n\n1 0.1\n0.0 0.3 0.3 0.1 0.1\n", encoding="utf-8")
    boxes = prep.read_yolo_labels(labels)
    assert [b["class_id"] for b in boxes] == [0, 0]
    assert boxes[0] == {"class_id": 0, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.4}
    assert prep.read_yolo_labels(tmp_path / "missing.txt") == []


def test_yolo_to_pixels_pads_and_clamps_to_the_image():
    # 100x100 box in the middle of a 400x200 image, plus 10% padding on each side.
    assert prep.yolo_to_pixels({"cx": 0.5, "cy": 0.5, "w": 0.25, "h": 0.5}, 400, 200) == (140, 40, 260, 160)
    # A box touching the corner is clipped instead of going negative.
    assert prep.yolo_to_pixels({"cx": 0.0, "cy": 0.0, "w": 0.5, "h": 0.5}, 400, 200) == (0, 0, 120, 60)


def test_negative_crops_never_overlap_labelled_boxes():
    prep.random.seed(1)
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    img[:, :150] = 255
    box = (0, 0, 150, 200)
    for _ in range(20):
        crop = prep.generate_negative_crop(img, [box])
        assert crop is not None
        assert crop.shape == (prep.IMG_SIZE, prep.IMG_SIZE, 3)
        assert crop.max() == 0  # only the unlabelled (black) half was used


def test_split_by_image_keeps_every_crop_of_a_photo_together():
    prep.random.seed(0)
    per_image = [{"pad": [f"p{i}a", f"p{i}b"], "no_pad": [f"n{i}"]} for i in range(20)]
    splits = prep.split_by_image(per_image)

    owner = {}
    for split, classes in splits.items():
        for crops in classes.values():
            for crop in crops:
                photo = crop[1:-1] if crop.startswith("p") else crop[1:]
                owner.setdefault(photo, set()).add(split)
    assert len(owner) == 20
    assert all(len(s) == 1 for s in owner.values())
    assert [len(splits[s]["no_pad"]) for s in ("train", "val", "test")] == [14, 3, 3]
