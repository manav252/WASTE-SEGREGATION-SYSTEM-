import numpy as np
import pytest

from src import detection_system as ds

FRAME = np.full((200, 300, 3), 120, dtype=np.uint8)
OBJECTS = [(20, 20, 80, 80, 60, 60), (150, 40, 90, 120, 195, 100)]


@pytest.fixture
def fake_cnn(monkeypatch):
    calls = []
    confs = [0.95, 0.3]

    def run(model, crop):
        calls.append(crop.shape)
        return confs[(len(calls) - 1) % len(confs)], np.ones((1, 256))

    monkeypatch.setattr(ds, "run_cnn", run)
    monkeypatch.setattr(ds, "compute_texture", lambda crop: 1.0)
    monkeypatch.setattr(ds, "find_objects", lambda frame: OBJECTS)
    return calls


def test_detection_and_drawing_share_one_cnn_pass(fake_cnn):
    scored = ds.score_objects(FRAME, OBJECTS, None, None, 0.5, 0.5, 0.1)
    result = ds.get_detection(FRAME, None, None, 0.5, 0.5, 0.1, scored=scored)
    display = ds.draw_result(FRAME, result, scored, 0.5, 0.5, 0.1)

    assert len(fake_cnn) == len(OBJECTS)
    assert [obj["is_pad"] for obj in scored] == [True, False]
    assert (result["output"], result["x"], result["y"]) == (1, 60, 60)
    assert display.shape == FRAME.shape and not np.array_equal(display, FRAME)


def test_get_detection_still_works_on_its_own(fake_cnn):
    result = ds.get_detection(FRAME, None, None, 0.5, 0.5, 0.1)
    assert result["output"] == 1 and result["confidence"] == 0.95
    assert len(fake_cnn) == len(OBJECTS)
