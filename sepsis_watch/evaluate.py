"""Metrics that match how the tool would be used: alerts, lead time and workload, not only AUROC."""
import numpy as np
import pandas as pd

from .config import LABEL_SHIFT, SNOOZE_HOURS, TIMELY_WINDOW


def patient_index(pid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start row and length of each patient in a sorted table."""
    start = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1]
    return start, np.diff(np.r_[start, len(pid)])


def onset_hours(y, start, length) -> np.ndarray:
    """Onset hour inside each stay, or -1 for patients without sepsis."""
    return np.array([(np.argmax(y[s:s + n]) + LABEL_SHIFT) if y[s:s + n].any() else -1
                     for s, n in zip(start, length)])


def alert_metrics(score, threshold, start, length, onset, snooze=SNOOZE_HOURS) -> dict:
    """Replay the alert policy: fire at or above threshold, then stay quiet for `snooze` hours."""
    hits = np.flatnonzero(np.asarray(score) >= threshold)
    patient = np.searchsorted(start, hits, side="right") - 1
    timely = false = late = 0
    first_lead: dict[int, int] = {}
    prev_patient, quiet_until = -1, -1
    for row, p in zip(hits, patient):
        h = row - start[p]
        if p == prev_patient and h < quiet_until:
            continue
        prev_patient, quiet_until = p, h + snooze
        o = onset[p]
        if o < 0 or h < o - TIMELY_WINDOW:
            false += 1
        elif h > o:
            late += 1
        else:
            timely += 1
            first_lead.setdefault(int(p), int(o - h))
    total = timely + false + late
    septic = int((onset >= 0).sum())
    return {
        "threshold": float(threshold),
        "alerts_per_100_patient_days": 100 * total / (length.sum() / 24),
        "sensitivity": len(first_lead) / max(septic, 1),
        "ppv": timely / max(total, 1),
        "median_lead_hours": float(np.median(list(first_lead.values()))) if first_lead else None,
        "alerts": total, "septic_patients": septic,
    }


def threshold_for_budget(score, start, length, onset, budget) -> float:
    """Lowest threshold whose alert burden stays within budget."""
    grid = np.unique(np.quantile(score, np.linspace(0.5, 0.9999, 120)))
    lo, hi = 0, len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if alert_metrics(score, grid[mid], start, length, onset)["alerts_per_100_patient_days"] <= budget:
            hi = mid
        else:
            lo = mid + 1
    return float(grid[lo])


def utility(y, pred, start, length) -> float:
    """PhysioNet 2019 normalised utility: 0 = never alert, 1 = perfect timing."""
    y, pred = np.asarray(y), np.asarray(pred).astype(bool)
    early, best, late = -12, -6, 3
    hour = np.arange(len(y)) - np.repeat(start, length)
    septic = np.repeat(np.array([y[s:s + n].any() for s, n in zip(start, length)]), length)
    first = np.array([np.argmax(y[s:s + n]) for s, n in zip(start, length)])
    d = hour - np.repeat(first - best, length)
    u_pos = np.where(d <= best, np.maximum((d - early) / (best - early), -0.05), (late - d) / (late - best))
    u_neg = np.where(d <= best, 0.0, -2.0 * (d - best) / (late - best))
    u_pos = np.where(septic, np.where(d <= late, u_pos, 0.0), -0.05)
    u_neg = np.where(septic & (d <= late), u_neg, 0.0)
    ideal = septic & (d >= early) & (d <= late)
    observed, inaction = np.where(pred, u_pos, u_neg).sum(), u_neg.sum()
    return float((observed - inaction) / (np.where(ideal, u_pos, u_neg).sum() - inaction))


def _weighted_auc(y_sorted, w_sorted, group_end):
    pos, neg = np.cumsum(w_sorted * y_sorted)[group_end], np.cumsum(w_sorted * (1 - y_sorted))[group_end]
    dpos, prev_neg = np.diff(np.r_[0, pos]), np.r_[0, neg[:-1]]
    if pos[-1] == 0 or neg[-1] == 0:
        return float("nan")  # a resample can miss one class in tiny data
    return float((dpos * (prev_neg + np.diff(np.r_[0, neg]) / 2)).sum() / (pos[-1] * neg[-1]))


def auroc_ci(y, score, length, n=300, seed=0) -> tuple[float, float, float]:
    """AUROC with a 95% interval from resampling whole patients (hours in a stay are not independent)."""
    order = np.argsort(score, kind="stable")
    s, ys = np.asarray(score)[order], np.asarray(y, float)[order]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    owner = np.repeat(np.arange(len(length)), length)[order]
    rng = np.random.default_rng(seed)
    k = len(length)
    boots = [_weighted_auc(ys, rng.multinomial(k, np.full(k, 1 / k))[owner].astype(float), ends) for _ in range(n)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return _weighted_auc(ys, np.ones_like(ys), ends), float(lo), float(hi)


def calibration_table(y, p, bins=10) -> pd.DataFrame:
    q = pd.qcut(p, bins, duplicates="drop")
    return pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).mean().reset_index(drop=True)
