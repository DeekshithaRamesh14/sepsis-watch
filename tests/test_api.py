import pytest
from conftest import rows
from fastapi.testclient import TestClient

from sepsis_watch.api import create_app
from sepsis_watch.workflow import TASKS

MON, DOC = {"X-API-Key": "monitor-key-0123456789"}, {"X-API-Key": "clinician-key-0123456789"}
KEYS = "monitor-key-0123456789:monitor:feed,clinician-key-0123456789:clinician:dr.rao"


@pytest.fixture
def client(service):
    with TestClient(create_app(service, KEYS)) as c:
        yield c


def send(client, headers=MON, **extra):
    return client.post("/patients/bed1/observations", headers=headers, json={"hour": 0, "readings": rows(3)[0] | extra})


def test_full_path(client):
    aid = send(client).json()["alert_id"]
    assert [a["id"] for a in client.get("/alerts", headers=DOC).json()] == [aid]
    url, body = f"/alerts/{aid}/decision", {"action": "approve", "tasks": TASKS[:1]}
    r = client.post(url, headers=DOC, json=body)
    assert r.status_code == 200 and r.json()["decided_by"] == "dr.rao"
    assert client.post(url, headers=DOC, json=body).status_code == 409
    assert client.get("/stats", headers=DOC).json()["audit_log_intact"]


def test_access_rules(client):
    assert send(client, headers={}).status_code == 401
    assert send(client, headers=DOC).status_code == 403
    assert client.get("/alerts", headers=MON).status_code == 403


def test_bad_input_is_rejected(client):
    assert send(client, NotAField=1).status_code == 422
    assert send(client, Age=400).status_code == 422


def test_resending_the_same_hour_does_not_duplicate(client):
    assert send(client).json()["alert_id"] and send(client).json()["alert_id"] is None
    assert len(client.get("/patients/bed1", headers=DOC).json()) == 1


def test_weak_keys_are_refused(service):
    with pytest.raises(RuntimeError):
        create_app(service, "short:clinician:x")
