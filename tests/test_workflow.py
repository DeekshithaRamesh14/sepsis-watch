import pytest
from conftest import FixedRisk, rows

from sepsis_watch import brief
from sepsis_watch.config import SNOOZE_HOURS
from sepsis_watch.service import Conflict, NotFound, Service
from sepsis_watch.workflow import DISMISS_REASONS, TASKS


def feed(service, n=6, pid="bed1", start=0):
    return [service.ingest(pid, h, r) for h, r in enumerate(rows(40)[start:start + n], start)]


def test_alert_waits_for_a_clinician_then_creates_tasks(service):
    aid = feed(service, 1)[0]["alert_id"]
    a = service.store.alert(aid)
    assert a["status"] == "pending" and a["tasks"] == []
    a = service.decide(aid, "dr.rao", "approve", TASKS[:2])
    assert (a["status"], a["decided_by"], a["tasks"]) == ("actioned", "dr.rao", TASKS[:2])


def test_one_open_alert_and_snooze(service):
    first = feed(service, 3)
    assert [r["alert_id"] is not None for r in first] == [True, False, False]
    service.decide(first[0]["alert_id"], "dr.rao", "dismiss", reason=DISMISS_REASONS[0])
    later = [r["hour"] for r in feed(service, 6, start=3) if r["alert_id"]]
    assert later == [SNOOZE_HOURS]


def test_second_decision_is_rejected(service):
    aid = feed(service, 1)[0]["alert_id"]
    service.decide(aid, "a", "dismiss", reason=DISMISS_REASONS[0])
    with pytest.raises(Conflict):
        service.decide(aid, "b", "approve", TASKS[:1])
    with pytest.raises(NotFound):
        service.decide(999, "b", "approve", TASKS[:1])


@pytest.mark.parametrize("args", [("approve", [], None), ("approve", ["Give drug X"], None),
                                  ("dismiss", None, None), ("delete", None, None)])
def test_bad_decisions_leave_the_alert_open(service, args):
    aid = feed(service, 1)[0]["alert_id"]
    with pytest.raises(ValueError):
        service.decide(aid, "a", *args)
    assert service.store.alert(aid)["status"] == "pending"


def test_restart_keeps_the_pending_alert(db):
    aid = feed(Service(db, FixedRisk()), 1)[0]["alert_id"]
    assert Service(db, FixedRisk()).decide(aid, "a", "approve", TASKS[:1])["status"] == "actioned"


def test_crash_after_decision_is_recovered(db):
    s = Service(db, FixedRisk())
    aid = feed(s, 1)[0]["alert_id"]
    s.store.claim_decision(aid, "a", {"action": "approve", "tasks": TASKS[:1]})  # crash before the workflow resumes
    a = Service(db, FixedRisk()).store.alert(aid)
    assert a["status"] == "actioned" and a["tasks"] == TASKS[:1]


def test_crash_while_drafting_is_recovered(db):
    s = Service(db, FixedRisk())
    evidence = s.store.alert(feed(s, 1)[0]["alert_id"])["evidence"]
    aid = s.store.open_alert("bed2", 0, 0.9, "test", evidence)
    assert Service(db, FixedRisk()).store.alert(aid)["status"] == "pending"


def test_old_vitals_ask_for_a_recheck_then_rescore(service):
    data = rows(8)
    service.model.risk = 0.1
    service.ingest("bed1", 0, data[0])
    service.model.risk = 0.9
    aid = service.ingest("bed1", 6, {"Lactate": 3.1})["alert_id"]
    assert service.store.alert(aid)["status"] == "needs_data"
    new = service.ingest("bed1", 7, data[7])["alert_id"]
    assert service.store.alert(aid)["status"] == "superseded"
    assert service.store.alert(new)["status"] == "pending"


def test_recheck_keeps_its_escalation_without_touching_other_patients(service):
    other = feed(service, 1, pid="bed2")[0]["alert_id"]
    data = rows(8)
    service.model.risk = 0.1
    service.ingest("bed1", 0, data[0])
    service.model.risk = 0.9
    aid = service.ingest("bed1", 6, {"Lactate": 3.1})["alert_id"]
    service.store.mark_escalated(aid)
    new = service.ingest("bed1", 7, data[7])["alert_id"]
    assert service.store.alert(new)["escalated_at"] and not service.store.alert(other)["escalated_at"]


def test_low_risk_opens_nothing(service):
    service.model.risk = 0.1
    assert all(r["alert_id"] is None for r in feed(service, 4))


def test_overdue_alerts_escalate_once(service):
    aid = feed(service, 1)[0]["alert_id"]
    assert service.escalate(15) == []
    assert service.escalate(-1) == [aid]
    assert service.escalate(-1) == []


def test_editing_the_audit_log_is_detected(service):
    feed(service, 1)
    assert service.store.audit_ok()
    service.store.db.execute("UPDATE audit SET actor='someone else' WHERE id=1")
    assert not service.store.audit_ok()


def evidence(service):
    return service.store.alert(feed(service, 1)[0]["alert_id"])["evidence"]


def test_llm_text_is_checked(service):
    e = evidence(service)
    good = f"The sepsis risk score is {e['risk_pct']:g}%. Please review this patient at the bedside."
    assert brief.write(e, lambda _: good) == (good, "llm")
    for bad in ("Lactate has climbed to 987.6, please review the patient.", "This patient has sepsis, review at once.",
                "Please administer broad cover to this patient now."):
        assert brief.write(e, lambda _, b=bad: b)[1] == "template"


def test_llm_failure_does_not_block_the_alert(db):
    def broken(_):
        raise TimeoutError
    s = Service(db, FixedRisk(), llm=broken)
    a = s.store.alert(feed(s, 1)[0]["alert_id"])
    assert a["status"] == "pending" and a["brief_source"] == "template"
