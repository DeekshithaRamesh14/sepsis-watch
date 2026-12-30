"""Shared constants. Clinical ranges only reject impossible readings; they are not alert limits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("SEPSIS_MODEL_DIR", ROOT / "models"))
DB_PATH = os.getenv("SEPSIS_DB", str(ROOT / "sepsis_watch.db"))
LLM_MODEL = os.getenv("SEPSIS_LLM_MODEL", "")  # for example "llama3.2"; empty means template only

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium",
        "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
        "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
STATIC = ["Age", "Gender", "HospAdmTime"]
SIGNALS = VITALS + LABS
LIMITS = {"HR": (20, 300), "O2Sat": (30, 100), "Temp": (25, 45), "SBP": (30, 300), "MAP": (10, 250),
          "DBP": (10, 200), "Resp": (2, 80), "pH": (6.5, 8.0), "Lactate": (0, 40), "WBC": (0, 500),
          "Creatinine": (0, 40), "Platelets": (0, 2000)}

LABEL_SHIFT = 6            # the dataset marks sepsis from 6 hours before onset
TIMELY_WINDOW = 12         # an alert counts as timely from 12 hours before onset up to onset
SNOOZE_HOURS = 6           # no repeat alert for the same patient inside this window
ALERT_BUDGET = 10.0        # target alerts per 100 patient-days; set on validation data
STALE_VITAL_HOURS = 3      # core vitals older than this trigger a re-check request
ESCALATE_MINUTES = 15
SEED = 42
