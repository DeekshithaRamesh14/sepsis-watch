"""Made-up patients in the PhysioNet file format, for tests and the public demo.

python -m sepsis_watch.synthetic --out data/synthetic --patients 1200
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LABS, VITALS
from .data import COLUMNS

BASE = {"HR": (84, 12), "O2Sat": (97, 1.5), "Temp": (36.9, .35), "SBP": (124, 14), "MAP": (84, 9), "DBP": (64, 8), "Resp": (18, 3)}
LAB_BASE = {"BaseExcess": (0, 3), "HCO3": (24, 3), "FiO2": (.4, .1), "pH": (7.39, .05), "PaCO2": (40, 6), "SaO2": (96, 2),
            "AST": (40, 20), "BUN": (20, 9), "Alkalinephos": (80, 25), "Calcium": (8.5, .6), "Chloride": (104, 4),
            "Creatinine": (1.1, .4), "Bilirubin_direct": (.3, .15), "Glucose": (130, 30), "Lactate": (1.5, .5), "Magnesium": (2, .2),
            "Phosphate": (3.5, .8), "Potassium": (4.1, .4), "Bilirubin_total": (.9, .4), "TroponinI": (.3, .2), "Hct": (32, 4),
            "Hgb": (10.8, 1.5), "PTT": (33, 7), "WBC": (9.5, 2.5), "Fibrinogen": (280, 70), "Platelets": (210, 60)}
DRIFT = {"HR": 26, "Temp": 1.1, "SBP": -24, "MAP": -15, "DBP": -9, "Resp": 7, "O2Sat": -2.5, "WBC": 6, "Lactate": 1.8,
         "Creatinine": .6, "Platelets": -50}


def patient(rng, septic: bool, hospital: str = "A", hours: int | None = None) -> pd.DataFrame:
    n = hours or int(rng.integers(18, 70))
    onset = int(rng.integers(n - 8, n + 2)) if septic else None
    ramp = np.clip((np.arange(n) - (onset - 14)) / 14, 0, 1.2) * rng.uniform(.3, 1.2) if septic else np.zeros(n)
    if not septic and rng.random() < .25:  # sick for another reason, so the task is not trivial
        ramp = np.clip(np.arange(n) / n, 0, 1) * rng.uniform(.2, .6)
    d = {}
    for c, (mu, sd) in {**BASE, **LAB_BASE}.items():
        noise = np.zeros(n)
        for t in range(1, n):
            noise[t] = .8 * noise[t - 1] + rng.normal(0, .35 * sd)
        x = mu + rng.normal(0, .7 * sd) + noise + ramp * DRIFT.get(c, 0)
        if c not in ("BaseExcess",):
            x = np.maximum(x, .05 * mu)
        if c in ("O2Sat", "SaO2"):
            x = np.minimum(x, 100)
        rate = .9 if c in VITALS else (.09 if hospital == "A" else .05)
        d[c] = np.where(rng.random(n) < rate, x, np.nan)
    d |= {"Age": float(rng.integers(24, 90)), "Gender": float(rng.integers(0, 2)), "HospAdmTime": -float(rng.exponential(30)),
          "ICULOS": np.arange(1, n + 1), "SepsisLabel": (np.arange(n) >= onset - 6).astype(int) if septic else 0}
    return pd.DataFrame(d)[COLUMNS].round(2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="data/synthetic")
    a.add_argument("--patients", type=int, default=1200, help="per hospital")
    args = a.parse_args()
    rng = np.random.default_rng(7)
    for h, prefix in (("A", 0), ("B", 100000)):
        folder = Path(args.out) / f"training_set{h}"
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(args.patients):
            patient(rng, rng.random() < .12, h).to_csv(folder / f"p{prefix + i + 1:06d}.psv", sep="|", index=False, na_rep="NaN")
    ward = [patient(rng, i in (1, 4, 6), "B", hours=36).assign(bed=f"ICU-{i + 1:02d}", hour=range(36)) for i in range(8)]
    demo = Path(__file__).resolve().parent.parent / "demo"
    demo.mkdir(exist_ok=True)
    pd.concat(ward).drop(columns="SepsisLabel").to_csv(demo / "ward.csv", index=False)
    assert set(LABS) == set(LAB_BASE)


if __name__ == "__main__":
    main()
