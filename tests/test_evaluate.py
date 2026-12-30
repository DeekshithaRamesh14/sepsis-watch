import numpy as np
from sklearn.metrics import roc_auc_score

from sepsis_watch import evaluate as ev

START, LENGTH = np.array([0, 30]), np.array([30, 30])
Y = np.zeros(60, int)
Y[14:30] = 1  # patient 0: label starts at hour 14, so onset is hour 20
ONSET = ev.onset_hours(Y, START, LENGTH)


def test_onset():
    assert ONSET.tolist() == [20, -1]


def test_alert_policy_snoozes_and_measures_lead_time():
    s = np.zeros(60)
    s[[12, 13, 14, 19]] = 1  # fires at 12, quiet until 18, fires at 19
    s[40] = 1                # false alert in the healthy patient
    m = ev.alert_metrics(s, 0.5, START, LENGTH, ONSET)
    assert (m["alerts"], m["sensitivity"], m["median_lead_hours"]) == (3, 1.0, 8.0)
    assert m["ppv"] == 2 / 3
    assert m["alerts_per_100_patient_days"] == 120


def test_too_early_and_too_late_are_not_timely():
    s = np.zeros(60)
    s[[2, 25]] = 1
    assert ev.alert_metrics(s, 0.5, START, LENGTH, ONSET)["sensitivity"] == 0


def test_utility_reference_points():
    hour = np.arange(60)
    perfect = (hour >= 8) & (hour <= 23)
    assert ev.utility(Y, np.zeros(60), START, LENGTH) == 0
    assert np.isclose(ev.utility(Y, perfect, START, LENGTH), 1)
    assert ev.utility(Y, np.ones(60), START, LENGTH) < 1


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    s = np.round(rng.random(60), 1)  # rounding creates ties
    assert np.isclose(ev.auroc_ci(Y, s, LENGTH, n=5)[0], roc_auc_score(Y, s))


def test_budget_is_respected():
    s = np.random.default_rng(0).random(60)
    t = ev.threshold_for_budget(s, START, LENGTH, ONSET, 100)
    assert ev.alert_metrics(s, t, START, LENGTH, ONSET)["alerts_per_100_patient_days"] <= 100
