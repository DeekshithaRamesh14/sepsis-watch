"""HTTP API. Keys come from SEPSIS_API_KEYS, for example: "key1:monitor:bedside-feed,key2:clinician:dr.rao"."""
import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, create_model

from .config import SIGNALS
from .service import Conflict, NotFound, Service

log = logging.getLogger("sepsis_watch")

Readings = create_model("Readings", __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
                        **{c: (float | None, None) for c in SIGNALS},
                        Age=(float | None, Field(None, ge=0, le=120)), Gender=(Literal[0, 1] | None, None),
                        HospAdmTime=(float | None, None), ICULOS=(float | None, Field(None, ge=0)))


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    hour: int = Field(ge=0, le=2000)
    readings: Readings


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "dismiss"]
    tasks: list[str] | None = None
    reason: str | None = None


def parse_keys(text: str) -> list[tuple[str, str, str]]:
    keys = [tuple(k.strip().split(":")) for k in text.split(",") if k.strip()]
    if any(len(k) != 3 or len(k[0]) < 16 or k[1] not in ("monitor", "clinician") for k in keys):
        raise RuntimeError("SEPSIS_API_KEYS must be key:role:name, role monitor or clinician, key at least 16 characters.")
    return keys


def create_app(service: Service | None = None, keys: str | None = None) -> FastAPI:
    accounts = parse_keys(keys if keys is not None else os.getenv("SEPSIS_API_KEYS", ""))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or Service()

        async def watch():
            while True:
                try:
                    if ids := await asyncio.to_thread(app.state.service.escalate):
                        log.warning("Escalated alerts %s", ids)
                except Exception:
                    log.exception("Escalation check failed; will retry")
                await asyncio.sleep(60)
        task = asyncio.create_task(watch())
        yield
        task.cancel()

    app = FastAPI(title="Sepsis Watch", version="1.0.0", lifespan=lifespan,
                  description="Educational project. Not a medical device.")

    def need(*roles):
        def check(x_api_key: str = Header(default="")) -> str:
            for key, role, name in accounts:
                if hmac.compare_digest(key.encode(), x_api_key.encode()):
                    if role in roles:
                        return name
                    raise HTTPException(403, "Your role cannot do this.")
            raise HTTPException(401, "Missing or wrong API key.")
        return check

    def svc(request: Request) -> Service:
        return request.app.state.service

    @app.get("/health")
    def health(s: Service = Depends(svc)):
        return {"status": "ok", "model_version": s.model.version, "trained_on": s.model.meta["source"]}

    @app.post("/patients/{patient_id}/observations")
    def observe(patient_id: str, body: Observation, user: str = Depends(need("monitor")), s: Service = Depends(svc)):
        return s.ingest(patient_id, body.hour, body.readings.model_dump(), user)

    @app.get("/patients/{patient_id}")
    def patient(patient_id: str, user: str = Depends(need("clinician")), s: Service = Depends(svc)):
        if not (h := s.store.history(patient_id)):
            raise HTTPException(404, "Unknown patient.")
        s.store.audit(user, "patient_viewed", {"patient_id": patient_id})
        return h

    @app.get("/alerts")
    def alerts(open_only: bool = True, user: str = Depends(need("clinician")), s: Service = Depends(svc)):
        return s.store.alerts("WHERE status IN ('pending','needs_data')" if open_only else "")

    @app.post("/alerts/{alert_id}/decision")
    def decide(alert_id: int, body: Decision, user: str = Depends(need("clinician")), s: Service = Depends(svc)):
        try:
            return s.decide(alert_id, user, body.action, body.tasks, body.reason)
        except NotFound as e:
            raise HTTPException(404, str(e)) from e
        except Conflict as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/stats")
    def stats(user: str = Depends(need("clinician")), s: Service = Depends(svc)):
        return s.store.stats() | {"audit_log_intact": s.store.audit_ok()}

    return app
