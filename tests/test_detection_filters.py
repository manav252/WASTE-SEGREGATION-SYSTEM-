import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ahp_system  # noqa: E402


def _frame_with_dark_object():
    frame = np.full((240, 320, 3), 230, dtype=np.uint8)
    frame[60:180, 100:220] = 40
    return frame


def test_find_candidates_returns_the_object_box():
    boxes = ahp_system.find_candidates(_frame_with_dark_object())
    assert len(boxes) == 1
    bx, by, bw, bh = boxes[0]
    assert abs(bx - 100) <= 6 and abs(by - 60) <= 6
    assert abs(bw - 120) <= 12 and abs(bh - 120) <= 12


def test_find_candidates_ignores_blank_frames():
    assert ahp_system.find_candidates(np.full((240, 320, 3), 200, dtype=np.uint8)) == []


def test_compute_features_on_flat_crop():
    feats = ahp_system.compute_features(np.full((50, 50, 3), 120, dtype=np.uint8))
    assert feats == {"texture": 0.0, "brightness": 120.0, "edge_den": 0.0, "color_std": 0.0}


def test_similarity_is_one_for_identical_embedding():
    db = np.random.default_rng(0).normal(size=(10, 256)).astype(np.float32)
    assert ahp_system.compute_similarity(db[:1], db, k=1) == pytest.approx(1.0, abs=1e-5)


def test_similarity_averages_top_k_and_handles_small_databases():
    db = np.array([[1.0, 0.0], [0.0, 1.0]])
    query = np.array([[1.0, 0.0]])
    assert ahp_system.compute_similarity(query, db, k=7) == pytest.approx(0.5, abs=1e-6)


def test_normalise_tex_is_clipped():
    assert ahp_system.normalise_tex(-5) == 0.0
    assert ahp_system.normalise_tex(3500) == pytest.approx(0.5)
    assert ahp_system.normalise_tex(1e9) == 1.0


def test_committed_embeddings_are_found_and_match_model_size():
    path = ahp_system.find_artifact(ahp_system.EMBED_FILE)
    assert path.exists()
    assert np.load(path).shape[1] == ahp_system.EMBED_DIM
