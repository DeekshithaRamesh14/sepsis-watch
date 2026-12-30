import numpy as np
import pandas as pd

from sepsis_watch.features import build
from sepsis_watch.synthetic import patient


def table(n=3):
    rng = np.random.default_rng(1)
    parts = [patient(rng, i == 0) for i in range(n)]
    return pd.concat([p.assign(pid=f"p{i}", hour=range(len(p))) for i, p in enumerate(parts)], ignore_index=True)


def test_features_never_use_the_future():
    df = table(1)
    full = build(df)
    for t in (0, 5, 11, len(df) - 2):
        pd.testing.assert_series_equal(build(df.iloc[:t + 1]).iloc[-1], full.iloc[t])


def test_patients_do_not_leak_into_each_other():
    df = table(3)
    alone = df[df.pid == "p1"].reset_index(drop=True)
    pd.testing.assert_frame_equal(build(df)[df.pid == "p1"].reset_index(drop=True), build(alone))


def test_impossible_readings_are_ignored():
    df = table(1)
    df.loc[3, "HR"] = 900
    assert build(df)["HR"].max() < 300
