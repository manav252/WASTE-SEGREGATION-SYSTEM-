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
