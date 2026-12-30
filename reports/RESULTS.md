# Results (Synthetic demo data, model 9d05caf56aae)

> **These numbers come from made-up data and mean nothing clinically.** Train on PhysioNet to replace them.

| Test set | Patients | AUROC (95% CI) | AUPRC | AUPRC of guessing | PhysioNet utility |
|---|---|---|---|---|---|
| Hospital A, held out | 181 | 0.939 (0.880-0.986) | 0.686 | 0.026 | 0.722 |
| Hospital B, never seen | 1,080 | 0.961 (0.951-0.972) | 0.618 | 0.026 | 0.706 |

## Alerts
Target set on hospital A validation data: 10 alerts per 100 patient-days.

| Policy | Alerts per 100 patient-days | Septic patients alerted in time | Alerts that were timely | Median lead time |
|---|---|---|---|---|
| Hospital A, model | 7.5 | 56.5% | 56.0% | 4 h |
| Hospital B, threshold from A | 4.2 | 33.3% | 53.7% | 3 h |
| Hospital B, threshold tuned on 10% of B | 12.6 | 61.9% | 43.0% | 5 h |
| Hospital B, SIRS >= 2 | 108.8 | 84.9% | 8.8% | 8 h |
| Hospital B, model tuned to the SIRS workload | 108.7 | 99.2% | 11.8% | 9 h |

"In time" means from 12 hours before onset up to onset.

![Performance](performance.png)
