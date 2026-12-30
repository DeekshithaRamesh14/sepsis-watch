"""LangGraph alert workflow.

check_data -> request_recheck                       (core vitals too old to trust)
           -> write_brief -> clinician_review || -> create_tasks | record_dismissal
                                 (pauses here until a clinician decides)
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import brief
from .config import STALE_VITAL_HOURS

CORE = ["HR", "SBP", "Resp", "Temp"]
TASKS = ["Bedside assessment", "Repeat full set of vitals", "Review need for lactate", "Review need for blood cultures",
         "Notify senior clinician"]
DISMISS_REASONS = ["Already being treated", "Explained by another cause", "Incorrect or artefact reading", "Reviewed, not concerned"]


class State(TypedDict, total=False):
    alert_id: int
    evidence: dict
    decision: dict


def build_graph(store, checkpointer, llm=None):
    def check_data(s: State):
        return {}

    def route_data(s: State) -> str:
        ages = s["evidence"]["vital_age_hours"]
        return "request_recheck" if any(ages[c] is None or ages[c] > STALE_VITAL_HOURS for c in CORE) else "write_brief"

    def request_recheck(s: State):
        ages = s["evidence"]["vital_age_hours"]
        old = [c for c in CORE if ages[c] is None or ages[c] > STALE_VITAL_HOURS]
        store.set_brief(s["alert_id"], f"Risk is above the alert level, but these vitals are missing or old: {', '.join(old)}. "
                                       "Please re-measure; the patient is scored again when new values arrive.", "template")
        store.add_tasks(s["alert_id"], ["Repeat full set of vitals"])
        store.set_status(s["alert_id"], "needs_data")
        return {}

    def write_brief(s: State):
        store.set_brief(s["alert_id"], *brief.write(s["evidence"], llm))
        store.set_status(s["alert_id"], "pending")
        return {}

    def clinician_review(s: State):
        # LangGraph reruns this node on resume, so nothing with side effects goes before interrupt().
        return {"decision": interrupt({"alert_id": s["alert_id"]})}

    def create_tasks(s: State):
        store.add_tasks(s["alert_id"], s["decision"]["tasks"])
        store.set_status(s["alert_id"], "actioned")
        return {}

    def record_dismissal(s: State):
        store.set_status(s["alert_id"], "dismissed")
        return {}

    g = StateGraph(State)
    for f in (check_data, request_recheck, write_brief, clinician_review, create_tasks, record_dismissal):
        g.add_node(f.__name__, f)
    g.add_edge(START, "check_data")
    g.add_conditional_edges("check_data", route_data, ["request_recheck", "write_brief"])
    g.add_edge("write_brief", "clinician_review")
    g.add_conditional_edges("clinician_review", lambda s: "create_tasks" if s["decision"]["action"] == "approve" else "record_dismissal",
                            ["create_tasks", "record_dismissal"])
    for end in ("request_recheck", "create_tasks", "record_dismissal"):
        g.add_edge(end, END)
    return g.compile(checkpointer=checkpointer)
