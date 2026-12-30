"""Core service used by both the API and the dashboard."""
import sqlite3
import threading

import numpy as np
import pandas as pd
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import DB_PATH, ESCALATE_MINUTES, MODEL_DIR, SIGNALS, SNOOZE_HOURS, STATIC, VITALS
from .features import build
from .model import RiskModel
from .store import Store
from .workflow import DISMISS_REASONS, TASKS, build_graph


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


def to_frame(patient_id: str, history: list[dict]) -> pd.DataFrame:
    """Stored rows to model input. Hours with no data become empty rows, so 'six hours ago' stays true."""
    d = pd.DataFrame(history).set_index("hour")
    d = d.reindex(range(int(d.index.min()), int(d.index.max()) + 1)).reindex(columns=SIGNALS + STATIC + ["ICULOS"]).astype("float32")
    d[STATIC] = d[STATIC].ffill().bfill()
    first = d["ICULOS"].first_valid_index()
    d["ICULOS"] = d.index - first + d.loc[first, "ICULOS"] if first is not None else d.index + 1
    return d.rename_axis("hour").reset_index().assign(pid=patient_id)


class Service:
    def __init__(self, db_path: str = DB_PATH, model: RiskModel | None = None, llm=None):
        self.model = model or RiskModel.load(MODEL_DIR)
        self.store = Store(db_path)
        self.lock = threading.RLock()
        self.graph = build_graph(self.store, SqliteSaver(sqlite3.connect(db_path, check_same_thread=False)), llm)
        self.recover()

    def _cfg(self, alert_id):
        return {"configurable": {"thread_id": f"alert-{alert_id}"}}

    def recover(self) -> None:
        """Finish work that a crash interrupted: alerts still being drafted, and decisions saved but not carried out."""
        for a in self.store.alerts("WHERE status='drafting'"):
            self.graph.invoke({"alert_id": a["id"], "evidence": a["evidence"]}, self._cfg(a["id"]))
        for a in self.store.alerts("WHERE status='decided'"):
            self._resume(a["id"], a["decision"])

    def _resume(self, alert_id, decision):
        cfg = self._cfg(alert_id)
        if not self.graph.get_state(cfg).next:  # crashed before the pause was saved
            self.graph.invoke({"alert_id": alert_id, "evidence": self.store.alert(alert_id)["evidence"]}, cfg)
        self.graph.invoke(Command(resume=decision), cfg)

    def ingest(self, patient_id: str, hour: int, values: dict, actor: str = "system") -> dict:
        """Store one hour of readings, score the latest hour, and open an alert if needed."""
        with self.lock:
            self.store.upsert_observation(patient_id, hour, values)
            frame = to_frame(patient_id, self.store.history(patient_id))
            latest = int(frame["hour"].iloc[-1])
            scored = self.model.score_latest(frame)
            self.store.set_risk(patient_id, latest, scored["risk"])
            alert_id = self._maybe_alert(patient_id, latest, frame, scored) if hour == latest else None
        return {"patient_id": patient_id, "hour": latest, "risk": scored["risk"], "reasons": scored["reasons"], "alert_id": alert_id}

    def _maybe_alert(self, patient_id, hour, frame, scored) -> int | None:
        waiting = self.store.alerts("WHERE patient_id=? AND status='needs_data'", (patient_id,))
        for a in waiting:  # new readings arrived, so judge again from scratch
            self.store.set_status(a["id"], "superseded")
        if scored["risk"] < self.model.threshold:
            return None
        last = self.store.last_alert_hour(patient_id)
        if last is not None and hour - last < SNOOZE_HOURS:
            return None
        x = build(frame).iloc[-1]

        def clean(v):
            return round(float(v), 2) if np.isfinite(v) else None
        evidence = {"risk_pct": round(100 * scored["risk"], 1), "threshold_pct": round(100 * self.model.threshold, 1),
                    "reasons": scored["reasons"], "vitals": {c: clean(x[c]) for c in VITALS},
                    "vital_age_hours": {c: clean(x[f"{c}_age"]) for c in VITALS}}
        alert_id = self.store.open_alert(patient_id, hour, scored["risk"], self.model.version, evidence)
        if alert_id is not None:
            self.graph.invoke({"alert_id": alert_id, "evidence": evidence}, self._cfg(alert_id))
            if waiting and waiting[0]["escalated_at"]:  # keep escalation if the re-check still shows high risk
                self.store.mark_escalated(alert_id)
        return alert_id

    def decide(self, alert_id: int, user: str, action: str, tasks: list[str] | None = None, reason: str | None = None) -> dict:
        if action == "approve":
            if not tasks or set(tasks) - set(TASKS):
                raise ValueError("Choose at least one listed task.")
            decision = {"action": action, "tasks": tasks}
        elif action == "dismiss":
            if reason not in DISMISS_REASONS:
                raise ValueError("Choose a listed reason for dismissing.")
            decision = {"action": action, "reason": reason}
        else:
            raise ValueError("Action must be approve or dismiss.")
        if self.store.alert(alert_id) is None:
            raise NotFound(f"No alert {alert_id}")
        with self.lock:
            if not self.store.claim_decision(alert_id, user, decision):
                raise Conflict("This alert is not waiting for a decision.")
            self._resume(alert_id, decision)
        return self.store.alert(alert_id)

    def escalate(self, minutes: float = ESCALATE_MINUTES) -> list[int]:
        return self.store.escalate_overdue(minutes)
