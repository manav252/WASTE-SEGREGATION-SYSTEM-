import importlib

import numpy as np
import pytest

FRAME = np.full((120, 160, 3), 150, dtype=np.uint8)
CANDIDATES = [(10, 10, 40, 40), (80, 20, 50, 60)]


@pytest.fixture(params=["src.ahp_system", "src.ahp_system1"])
def ahp(request, monkeypatch):
    module = importlib.import_module(request.param)
    calls = []

    def fake_cnn(model, crop):
        calls.append(crop.shape)
        return 0.1, np.ones((1, module.EMBED_DIM))

    monkeypatch.setattr(module, "find_candidates", lambda frame: CANDIDATES)
    monkeypatch.setattr(module, "run_cnn", fake_cnn)
    return module, calls


def test_no_detection_reports_first_candidate_without_rerunning_cnn(ahp):
    module, calls = ahp
    info = module.analyse(FRAME, model=None, db_emb=None)
    assert len(calls) == len(CANDIDATES)
    assert info["detected"] is False
    assert (info["bx"], info["confidence"]) == (10, 0.1)
    assert info["checks"]["cnn"] is False


@pytest.mark.parametrize("name", ["src.ahp_system", "src.ahp_system1"])
def test_prepare_dataset_splits_by_photo(name, tmp_path, monkeypatch):
    import cv2

    ahp = importlib.import_module(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ahp, "DATASET_DIR", str(tmp_path / "ds"))
    (tmp_path / ahp.ZIP_FILE).write_bytes(b"")  # already extracted below
    (tmp_path / "ahp_raw" / "images").mkdir(parents=True)
    (tmp_path / "ahp_raw" / "labels").mkdir()
    for i in range(10):  # each photo has its own grey level, so crops can be traced back
        cv2.imwrite(str(tmp_path / "ahp_raw" / "images" / f"{i}.png"), np.full((100, 100, 3), 20 * i + 10, np.uint8))
        (tmp_path / "ahp_raw" / "labels" / f"{i}.txt").write_text("0 0.25 0.25 0.3 0.3\n0 0.75 0.75 0.3 0.3\n")

    ahp.prepare_dataset()

    splits_of_photo = {}
    for path in (tmp_path / "ds").rglob("*.jpg"):
        level = round((int(cv2.imread(str(path)).mean()) - 10) / 20)
        splits_of_photo.setdefault(level, set()).add(path.parts[-3])
    assert len(splits_of_photo) == 10
    assert all(len(s) == 1 for s in splits_of_photo.values())


@pytest.mark.parametrize("name", ["src.ahp_system", "src.ahp_system1"])
def test_prepare_dataset_is_reproducible(name, tmp_path, monkeypatch):
    import cv2

    ahp = importlib.import_module(name)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ahp.ZIP_FILE).write_bytes(b"")
    (tmp_path / "ahp_raw" / "images").mkdir(parents=True)
    (tmp_path / "ahp_raw" / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        cv2.imwrite(str(tmp_path / "ahp_raw" / "images" / f"{i}.png"), rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
        (tmp_path / "ahp_raw" / "labels" / f"{i}.txt").write_text("0 0.2 0.2 0.2 0.2\n")

    outputs = []
    for run in range(2):
        out = tmp_path / f"ds{run}"
        monkeypatch.setattr(ahp, "DATASET_DIR", str(out))
        ahp.prepare_dataset()
        outputs.append({p.relative_to(out): p.read_bytes() for p in sorted(out.rglob("*.jpg"))})
    assert outputs[0] and outputs[0] == outputs[1]
