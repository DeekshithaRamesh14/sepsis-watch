"""Train on hospital A, then test on hospital B, which the model never sees.

python -m sepsis_watch.train --data data/raw
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from . import evaluate as ev
from .config import ALERT_BUDGET, MODEL_DIR, ROOT, SEED
from .data import load
from .features import build
from .model import RiskModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"


class Split:
    """One group of patients with everything the metrics need."""

    def __init__(self, df, X, pids):
        m = df["pid"].isin(pids).to_numpy()
        self.X, self.y = X[m], df["SepsisLabel"].to_numpy()[m]
        self.start, self.length = ev.patient_index(df["pid"].to_numpy()[m])
        self.onset = ev.onset_hours(self.y, self.start, self.length)
        self.sirs = X["sirs"].to_numpy()[m]

    def alerts(self, score, thr):
        return ev.alert_metrics(score, thr, self.start, self.length, self.onset)

    def budget_threshold(self, score, budget):
        return ev.threshold_for_budget(score, self.start, self.length, self.onset, budget)


def split_ids(df, hospital, fractions, rng):
    """Random patient-level split, keeping the share of septic patients equal in each part."""
    septic = df[df.hospital == hospital].groupby("pid")["SepsisLabel"].max()
    parts = [[] for _ in fractions]
    for v in (0, 1):
        ids = rng.permutation(septic.index[septic == v].to_numpy())
        for part, chunk in zip(parts, np.split(ids, (np.cumsum(fractions)[:-1] * len(ids)).astype(int))):
            part.extend(chunk)
    return parts


def report(split, model, threshold, util_thr):
    p = model.predict(split.X)
    auc, lo, hi = ev.auroc_ci(split.y, p, split.length)
    return {"patients": len(split.length), "patient_hours": len(split.y), "auroc": auc, "auroc_ci": [lo, hi],
            "auprc": float(average_precision_score(split.y, p)), "prevalence": float(split.y.mean()),
            "brier": float(brier_score_loss(split.y, p)),
            "utility": ev.utility(split.y, p >= util_thr, split.start, split.length),
            "alerts": split.alerts(p, threshold)}, p


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data/raw")
    a.add_argument("--out", default=str(MODEL_DIR))
    a.add_argument("--reports", default=str(ROOT / "reports"))
    a.add_argument("--budget", type=float, default=ALERT_BUDGET, help="alerts per 100 patient-days")
    a.add_argument("--source", default="PhysioNet 2019", help="label saved with the model")
    args = a.parse_args()
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)

    df = load(args.data).sort_values(["pid", "hour"], kind="stable", ignore_index=True)
    print(f"{df.pid.nunique():,} patients, {len(df):,} patient-hours. Building features...")
    X = build(df)
    rng = np.random.default_rng(SEED)
    tr_ids, va_ids, te_ids = split_ids(df, "A", [0.70, 0.15, 0.15], rng)
    tune_ids, ext_ids = split_ids(df, "B", [0.10, 0.90], rng)
    tr, va, te, tune, ext = (Split(df, X, i) for i in (tr_ids, va_ids, te_ids, tune_ids, ext_ids))

    params = dict(objective="binary", metric=["average_precision"], learning_rate=0.03, num_leaves=31,
                  min_data_in_leaf=200 if len(tr.y) > 200_000 else 40, feature_fraction=0.5, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=10, seed=SEED, deterministic=True, force_col_wise=True, verbose=-1)
    booster = lgb.train(params, lgb.Dataset(tr.X, tr.y), 1500, valid_sets=[lgb.Dataset(va.X, va.y)],
                        callbacks=[lgb.early_stopping(75), lgb.log_evaluation(100)])
    booster = lgb.Booster(model_str=booster.model_to_string(num_iteration=booster.best_iteration))

    z = booster.predict(va.X, raw_score=True)
    platt = LogisticRegression(C=1e6).fit(z[:, None], va.y)
    model = RiskModel(booster, {"features": list(X.columns), "platt_a": float(platt.coef_[0, 0]),
                                "platt_b": float(platt.intercept_[0]), "source": args.source,
                                "trained_on": f"hospital A, {len(tr.length):,} patients"})
    pv = model.predict(va.X)
    thr = va.budget_threshold(pv, args.budget)
    grid = np.unique(np.quantile(pv, np.linspace(0.5, 0.999, 100)))
    util_thr = float(grid[np.argmax([ev.utility(va.y, pv >= t, va.start, va.length) for t in grid])])
    model.meta |= {"threshold": thr, "alert_budget": args.budget}

    res = {"source": args.source}
    res["hospital_A_test"], pa = report(te, model, thr, util_thr)
    res["hospital_B_external"], pb = report(ext, model, thr, util_thr)
    local_thr = tune.budget_threshold(model.predict(tune.X), args.budget)
    res["hospital_B_local_threshold"] = ext.alerts(pb, local_thr)
    res["sirs_on_B"] = ext.alerts(ext.sirs, 2)
    match = tune.budget_threshold(model.predict(tune.X), tune.alerts(tune.sirs, 2)["alerts_per_100_patient_days"])
    res["model_at_sirs_workload_on_B"] = ext.alerts(pb, match)
    model.save(Path(args.out))
    res["model_version"] = model.version
    (reports / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    figures(reports, te, ext, pa, pb, res)
    write_results(reports, res, args.budget)


def figures(folder, te, ext, pa, pb, res):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), dpi=130)
    for split, p, c, name in ((te, pa, BLUE, "Hospital A (test)"), (ext, pb, ORANGE, "Hospital B (never seen)")):
        rows = [split.alerts(p, t) for t in np.unique(np.quantile(p, np.linspace(0.70, 0.9995, 30)))]
        ax[0].plot([r["alerts_per_100_patient_days"] for r in rows], [r["sensitivity"] for r in rows], color=c, lw=2, label=name)
        cal = ev.calibration_table(split.y, p)
        ax[1].plot(cal.p, cal.y, "o-", color=c, lw=2, ms=6, label=name)
    s = res["sirs_on_B"]
    ax[0].plot(s["alerts_per_100_patient_days"], s["sensitivity"], "D", color="#191919", ms=8, label="SIRS >= 2, hospital B")
    ax[0].set(xlabel="alerts per 100 patient-days", ylabel="septic patients alerted in time",
              title="Workload vs. patients caught", ylim=(0, 1))
    top = max(ax[1].get_xlim()[1], ax[1].get_ylim()[1])
    ax[1].plot([0, top], [0, top], "--", color="#999999", lw=1, label="perfect")
    ax[1].set(xlabel="predicted risk", ylabel="observed rate", title="Calibration")
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
        x.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "performance.png")
    plt.close(fig)


def write_results(folder, r, budget):
    A, B = r["hospital_A_test"], r["hospital_B_external"]

    def main_row(name, m):
        return (f"| {name} | {m['patients']:,} | {m['auroc']:.3f} ({m['auroc_ci'][0]:.3f}-{m['auroc_ci'][1]:.3f}) | "
                f"{m['auprc']:.3f} | {m['prevalence']:.3f} | {m['utility']:.3f} |")

    def alert_row(name, m):
        lead = "n/a" if m["median_lead_hours"] is None else f"{m['median_lead_hours']:.0f} h"
        return f"| {name} | {m['alerts_per_100_patient_days']:.1f} | {m['sensitivity']:.1%} | {m['ppv']:.1%} | {lead} |"

    synthetic = "\n> **These numbers come from made-up data and mean nothing clinically.** Train on PhysioNet to replace them.\n" \
        if "synthetic" in r["source"].lower() else ""
    text = f"""# Results ({r['source']}, model {r['model_version']})
{synthetic}
| Test set | Patients | AUROC (95% CI) | AUPRC | AUPRC of guessing | PhysioNet utility |
|---|---|---|---|---|---|
{main_row('Hospital A, held out', A)}
{main_row('Hospital B, never seen', B)}

## Alerts
Target set on hospital A validation data: {budget:g} alerts per 100 patient-days.

| Policy | Alerts per 100 patient-days | Septic patients alerted in time | Alerts that were timely | Median lead time |
|---|---|---|---|---|
{alert_row('Hospital A, model', A['alerts'])}
{alert_row('Hospital B, threshold from A', B['alerts'])}
{alert_row('Hospital B, threshold tuned on 10% of B', r['hospital_B_local_threshold'])}
{alert_row('Hospital B, SIRS >= 2', r['sirs_on_B'])}
{alert_row('Hospital B, model tuned to the SIRS workload', r['model_at_sirs_workload_on_B'])}

"In time" means from 12 hours before onset up to onset.

![Performance](performance.png)
"""
    (folder / "RESULTS.md").write_text(text, encoding="utf-8")
    print(text)
    if not synthetic:
        s, m = r["sirs_on_B"], r["model_at_sirs_workload_on_B"]
        print("RESUME LINE (your real numbers):")
        print(f"- Trained a LightGBM sepsis early-warning model and validated it on {B['patients']:,} ICU patients from a second, "
              f"unseen hospital (AUROC {B['auroc']:.2f} vs {A['auroc']:.2f} at the training hospital).")
        print(f"- At a similar alert workload, it flagged {m['sensitivity']:.0%} of septic patients in time vs {s['sensitivity']:.0%} "
              f"for SIRS ({m['alerts_per_100_patient_days']:.0f} vs {s['alerts_per_100_patient_days']:.0f} alerts per 100 patient-days).")


if __name__ == "__main__":
    main()
