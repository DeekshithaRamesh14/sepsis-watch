"""Model bundle stored as text and JSON. No pickle, so loading a model cannot run code."""
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import build, readable


class RiskModel:
    def __init__(self, booster: lgb.Booster, meta: dict):
        self.booster, self.meta = booster, meta

    @property
    def version(self) -> str:
        return self.meta["version"]

    @property
    def threshold(self) -> float:
        return self.meta["threshold"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z = self.booster.predict(X[self.meta["features"]], raw_score=True)
        return 1 / (1 + np.exp(-(self.meta["platt_a"] * z + self.meta["platt_b"])))

    def score_latest(self, history: pd.DataFrame, top: int = 5) -> dict:
        """Risk for a patient's most recent hour, with the features that raised it most (SHAP)."""
        x = build(history).iloc[[-1]][self.meta["features"]]
        contrib = self.booster.predict(x, pred_contrib=True)[0][:-1]
        reasons = [{"feature": readable(x.columns[i]), "value": round(float(x.iloc[0, i]), 2),
                    "effect": round(float(contrib[i]), 3)}
                   for i in np.argsort(-contrib)[:top] if contrib[i] > 0 and np.isfinite(x.iloc[0, i])]
        return {"risk": float(self.predict(x)[0]), "reasons": reasons}

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        text = self.booster.model_to_string()
        self.meta["version"] = hashlib.sha256((text + json.dumps(self.meta, sort_keys=True)).encode()).hexdigest()[:12]
        (folder / "model.txt").write_text(text, encoding="utf-8")
        (folder / "model.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "RiskModel":
        return cls(lgb.Booster(model_str=(folder / "model.txt").read_text(encoding="utf-8")),
                   json.loads((folder / "model.json").read_text(encoding="utf-8")))
