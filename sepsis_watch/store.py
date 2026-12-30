"""SQLite storage: observations, alerts, tasks, and an audit log where edits can be detected."""
import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations(patient_id TEXT, hour INTEGER, data TEXT NOT NULL, risk REAL, PRIMARY KEY(patient_id, hour));
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id TEXT NOT NULL, hour INTEGER NOT NULL, risk REAL NOT NULL,
  model_version TEXT NOT NULL, status TEXT NOT NULL, evidence TEXT NOT NULL, brief TEXT, brief_source TEXT,
  created_at TEXT NOT NULL, escalated_at TEXT, decision TEXT, decided_by TEXT, decided_at TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_alert ON alerts(patient_id) WHERE status IN ('drafting','pending','needs_data','decided');
CREATE TABLE IF NOT EXISTS tasks(id INTEGER PRIMARY KEY, alert_id INTEGER NOT NULL, name TEXT NOT NULL, UNIQUE(alert_id, name));
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, actor TEXT, event TEXT, detail TEXT, prev TEXT, hash TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _digest(prev, at, actor, event, detail) -> str:
    return hashlib.sha256(json.dumps([prev, at, actor, event, detail]).encode()).hexdigest()


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def _run(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args)

    def _rows(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    # observations
    def upsert_observation(self, patient_id: str, hour: int, values: dict) -> None:
        """Safe to resend. Late results fill gaps in an hour that is already stored."""
        with self.lock:
            old = self._rows("SELECT data FROM observations WHERE patient_id=? AND hour=?", (patient_id, hour))
            merged = (json.loads(old[0]["data"]) if old else {}) | {k: v for k, v in values.items() if v is not None}
            self._run("INSERT INTO observations(patient_id,hour,data) VALUES(?,?,?) "
                      "ON CONFLICT(patient_id,hour) DO UPDATE SET data=excluded.data", (patient_id, hour, json.dumps(merged)))

    def history(self, patient_id: str) -> list[dict]:
        rows = self._rows("SELECT hour,data,risk FROM observations WHERE patient_id=? ORDER BY hour", (patient_id,))
        return [{"hour": r["hour"], "risk": r["risk"], **json.loads(r["data"])} for r in rows]

    def set_risk(self, patient_id: str, hour: int, risk: float) -> None:
        self._run("UPDATE observations SET risk=? WHERE patient_id=? AND hour=?", (risk, patient_id, hour))

    # alerts
    def open_alert(self, patient_id, hour, risk, version, evidence) -> int | None:
        """Returns None if this patient already has an open alert; the database enforces it."""
        try:
            cur = self._run("INSERT INTO alerts(patient_id,hour,risk,model_version,status,evidence,created_at) "
                            "VALUES(?,?,?,?,'drafting',?,?)", (patient_id, hour, risk, version, json.dumps(evidence), now()))
        except sqlite3.IntegrityError:
            return None
        self.audit("system", "alert_opened", {"alert_id": cur.lastrowid, "patient_id": patient_id, "hour": hour,
                                              "risk": round(risk, 4), "model": version})
        return cur.lastrowid

    def alert(self, alert_id: int) -> dict | None:
        found = self.alerts("WHERE id=?", (alert_id,))
        return found[0] if found else None

    def alerts(self, where: str = "", args=()) -> list[dict]:
        rows = self._rows(f"SELECT * FROM alerts {where} ORDER BY escalated_at IS NULL, risk DESC", args)
        for r in rows:
            r["evidence"] = json.loads(r["evidence"])
            r["decision"] = json.loads(r["decision"]) if r["decision"] else None
            r["tasks"] = [t["name"] for t in self._rows("SELECT name FROM tasks WHERE alert_id=?", (r["id"],))]
        return rows

    def set_status(self, alert_id: int, status: str) -> None:
        self._run("UPDATE alerts SET status=? WHERE id=?", (status, alert_id))

    def set_brief(self, alert_id: int, brief: str, source: str) -> None:
        self._run("UPDATE alerts SET brief=?, brief_source=? WHERE id=?", (brief, source, alert_id))

    def claim_decision(self, alert_id: int, user: str, decision: dict) -> bool:
        """Only the first decision on a pending alert wins, even if two people click together."""
        won = self._run("UPDATE alerts SET status='decided', decision=?, decided_by=?, decided_at=? "
                        "WHERE id=? AND status='pending'", (json.dumps(decision), user, now(), alert_id)).rowcount == 1
        if won:
            self.audit(user, "decision", {"alert_id": alert_id, **decision})
        return won

    def add_tasks(self, alert_id: int, names: list[str]) -> None:
        for n in names:
            self._run("INSERT OR IGNORE INTO tasks(alert_id,name) VALUES(?,?)", (alert_id, n))

    def last_alert_hour(self, patient_id: str) -> int | None:
        return self._rows("SELECT MAX(hour) h FROM alerts WHERE patient_id=? AND status!='superseded'", (patient_id,))[0]["h"]

    def escalate_overdue(self, minutes: float) -> list[int]:
        cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        with self.lock:
            ids = [r["id"] for r in self._rows("SELECT id FROM alerts WHERE status IN ('pending','needs_data') "
                                               "AND escalated_at IS NULL AND created_at<=?", (cutoff,))]
            for i in ids:
                self.mark_escalated(i)
        return ids

    def mark_escalated(self, alert_id: int) -> None:
        self._run("UPDATE alerts SET escalated_at=? WHERE id=?", (now(), alert_id))
        self.audit("system", "alert_escalated", {"alert_id": alert_id})

    # audit
    def audit(self, actor: str, event: str, detail: dict) -> None:
        with self.lock:
            last = self._rows("SELECT hash FROM audit ORDER BY id DESC LIMIT 1")
            prev, at, text = last[0]["hash"] if last else "", now(), json.dumps(detail, sort_keys=True)
            self._run("INSERT INTO audit(at,actor,event,detail,prev,hash) VALUES(?,?,?,?,?,?)",
                      (at, actor, event, text, prev, _digest(prev, at, actor, event, text)))

    def audit_log(self) -> list[dict]:
        return self._rows("SELECT * FROM audit ORDER BY id DESC")

    def audit_ok(self) -> bool:
        prev = ""
        for r in reversed(self.audit_log()):
            if r["prev"] != prev or r["hash"] != _digest(prev, r["at"], r["actor"], r["event"], r["detail"]):
                return False
            prev = r["hash"]
        return True

    def stats(self) -> dict:
        by = {r["status"]: r["n"] for r in self._rows("SELECT status, COUNT(*) n FROM alerts GROUP BY status")}
        decided = [json.loads(r["decision"]) for r in self._rows("SELECT decision FROM alerts WHERE decision IS NOT NULL")]
        dismissed = sum(d["action"] == "dismiss" for d in decided)
        return {"alerts_by_status": by, "decisions": len(decided), "dismissal_rate": dismissed / len(decided) if decided else None}
