"""Hourly features. Training and live scoring both call `build`, so they cannot drift apart.

Every feature at hour t uses rows up to t only. tests/test_features.py checks this.
"""
import numpy as np
import pandas as pd

from .config import LIMITS, SIGNALS, STATIC, VITALS


def sirs_count(last: pd.DataFrame) -> pd.Series:
    """SIRS criteria met, from last known values. Missing values count as not met."""
    return ((last["Temp"] > 38) | (last["Temp"] < 36)).astype("int8") + (last["HR"] > 90).astype("int8") \
        + ((last["Resp"] > 20) | (last["PaCO2"] < 32)).astype("int8") \
        + ((last["WBC"] > 12) | (last["WBC"] < 4)).astype("int8")


def build(df: pd.DataFrame) -> pd.DataFrame:
    """df: one row per patient-hour, sorted by pid then hour, with no missing hours."""
    pid = df["pid"].to_numpy()
    raw = df[SIGNALS].astype("float32").copy()
    for c, (lo, hi) in LIMITS.items():
        raw[c] = raw[c].where(raw[c].between(lo, hi))

    last = raw.groupby(pid, sort=False).ffill()
    hour = df["hour"].to_numpy("float32")
    seen = raw.notna()
    measured_at = seen.astype("float32").where(seen).mul(hour, axis=0).groupby(pid, sort=False).ffill()

    out = {c: last[c] for c in SIGNALS}
    out |= {f"{c}_age": hour - measured_at[c] for c in SIGNALS}

    g = last[VITALS].groupby(pid, sort=False)
    lags = [last[VITALS]] + [g.shift(k) for k in range(1, 7)]
    delta = last[VITALS] - lags[6]
    hi, lo = lags[0].to_numpy(), lags[0].to_numpy()
    for lag in lags[1:6]:
        hi, lo = np.fmax(hi, lag.to_numpy()), np.fmin(lo, lag.to_numpy())
    for i, c in enumerate(VITALS):
        out[f"{c}_change6h"] = delta[c]
        out[f"{c}_max6h"], out[f"{c}_min6h"] = hi[:, i], lo[:, i]

    out["shock_index"] = last["HR"] / last["SBP"]
    out["sirs"] = sirs_count(last)
    out["tests_this_hour"] = seen.sum(axis=1)
    out |= {c: df[c].astype("float32") for c in STATIC}
    out["hours_in_icu"] = df["ICULOS"].astype("float32")
    return pd.DataFrame(out, index=df.index).astype("float32")


LABELS = {"shock_index": "Shock index (HR / systolic BP)", "sirs": "SIRS criteria met",
          "tests_this_hour": "Measurements taken this hour", "hours_in_icu": "Hours in ICU",
          "HospAdmTime": "Hours between hospital and ICU admission"}


def readable(name: str) -> str:
    for suffix, text in (("_change6h", "change over 6 h"), ("_max6h", "highest in 6 h"),
                         ("_min6h", "lowest in 6 h"), ("_age", "hours since measured")):
        if name.endswith(suffix):
            return f"{name.removesuffix(suffix)}, {text}"
    return LABELS.get(name, name)
