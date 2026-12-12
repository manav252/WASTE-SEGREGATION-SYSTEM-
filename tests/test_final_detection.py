import numpy as np
import pytest

from src import final_detection as fd

FRAME = np.full((120, 160, 3), 150, dtype=np.uint8)
OBJECTS = [(10, 10, 40, 40, 1.0), (80, 20, 50, 60, 0.83)]


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Two candidates; the CNN confidence for each call is taken from ``confs``."""
    calls = []
    state = {"confs": [0.1, 0.2]}

    def fake_cnn(model, crop):
        calls.append(crop.shape)
        return state["confs"][(len(calls) - 1) % len(state["confs"])], np.ones((1, fd.EMBED_DIM))

    monkeypatch.setattr(fd, "find_objects", lambda frame: OBJECTS)
    monkeypatch.setattr(fd, "run_cnn", fake_cnn)
    monkeypatch.setattr(fd, "compute_texture", lambda crop: 500.0)
    return calls, state


def test_no_detection_reports_first_candidate_without_rerunning_cnn(fake_pipeline):
    calls, _ = fake_pipeline
    info = fd.analyse_frame(FRAME, model=None, db_emb=None)
    assert len(calls) == len(OBJECTS)
    assert info["detected"] is False
    assert (info["bx"], info["by"], info["confidence"]) == (10, 10, 0.1)
    assert fd.get_result(FRAME, None, None) == 0


def test_most_confident_passing_candidate_wins(fake_pipeline):
    _, state = fake_pipeline
    state["confs"] = [0.6, 0.9]
    info = fd.analyse_frame(FRAME, model=None, db_emb=None)
    assert info["detected"] is True
    assert (info["bx"], info["confidence"]) == (80, 0.9)


def test_empty_frame_returns_zero_scores(monkeypatch):
    monkeypatch.setattr(fd, "find_objects", lambda frame: [])
    info = fd.analyse_frame(FRAME, model=None, db_emb=None)
    assert info["detected"] is False
    assert info["confidence"] == 0.0


def test_similarity_uses_top_k_cosine_and_skips_without_embeddings():
    db = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    assert fd.compute_similarity(np.array([[1.0, 0.0]]), db, top_k=1) == pytest.approx(1.0)
    assert fd.compute_similarity(np.array([[1.0, 0.0]]), db, top_k=2) == pytest.approx(0.5)
    assert fd.compute_similarity(np.array([[1.0, 0.0]]), None) == 1.0


def test_texture_is_normalised_to_the_dataset_range():
    assert fd.normalise_texture(fd.TEX_MIN) == 0.0
    assert fd.normalise_texture(fd.TEX_MAX * 2) == 1.0
    assert fd.normalise_texture((fd.TEX_MIN + fd.TEX_MAX) / 2) == pytest.approx(0.5)
