import numpy as np
import pytest

from sepsis_watch.config import MODEL_DIR, SIGNALS, STATIC
from sepsis_watch.model import RiskModel
from sepsis_watch.service import Service
from sepsis_watch.synthetic import patient


class FixedRisk:
    """Real features and explanations with a chosen risk, so workflow tests do not depend on training."""

    def __init__(self, risk=0.9):
        self.real, self.risk = RiskModel.load(MODEL_DIR), risk
        self.meta, self.version, self.threshold = self.real.meta, "test", 0.5

    def score_latest(self, history, top=5):
        return self.real.score_latest(history, top) | {"risk": self.risk}


def rows(hours=12, seed=0, septic=True):
    d = patient(np.random.default_rng(seed), septic, hours=hours)[SIGNALS + STATIC + ["ICULOS"]]
    d[["HR", "SBP", "Resp", "Temp"]] = d[["HR", "SBP", "Resp", "Temp"]].ffill().bfill()
    return [{k: v for k, v in r.items() if v == v} for r in d.to_dict("records")]


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "t.db")


@pytest.fixture
def service(db):
    return Service(db, FixedRisk())
