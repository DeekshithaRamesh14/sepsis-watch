
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from sepsis_watch.config import MODEL_DIR, ROOT
from sepsis_watch.model import RiskModel
from sepsis_watch.service import Conflict, Service
from sepsis_watch.workflow import DISMISS_REASONS, TASKS

st.set_page_config(page_title="Sepsis Watch", layout="wide")


@st.cache_resource
def model():
    return RiskModel.load(MODEL_DIR)


@st.cache_data
def ward():
    return pd.read_csv(ROOT / "demo" / "ward.csv")


def advance(hours: int):
    s = st.session_state
    for _ in range(hours):
        if s.hour + 1 > ward()["hour"].max():
            break
        s.hour += 1
        for r in ward().query("hour == @s.hour").to_dict("records"):
            bed = r.pop("bed")
            r.pop("hour")
            s.service.ingest(bed, s.hour, {k: v for k, v in r.items() if pd.notna(v)})


if "service" not in st.session_state:  # each visitor gets a private ward
    st.session_state.service = Service(str(Path(tempfile.mkdtemp()) / "demo.db"), model())
    st.session_state.hour = -1
    advance(23)  # start with an alert already waiting

svc: Service = st.session_state.service
store = svc.store

st.title("Sepsis Watch")
st.caption("Educational demo with made-up patients. Not a medical device.")
if "synthetic" in svc.model.meta["source"].lower():
    st.warning("The loaded model was trained on made-up data. Its scores only show how the app works.")

with st.sidebar:
    st.metric("Ward clock", f"Hour {st.session_state.hour}")
    one, six = st.columns(2)
    if one.button("Next hour", width="stretch", type="primary"):
        advance(1)
        st.rerun()
    if six.button("+6 hours", width="stretch"):
        advance(6)
        st.rerun()
    user = st.text_input("Signed in as", "dr.demo", max_chars=40) or "dr.demo"
    if st.button("Simulate 15 minutes with no reply", width="stretch"):
        svc.escalate(-1)
        st.rerun()
    st.caption(f"Model {svc.model.version}, alert level {svc.model.threshold:.1%}")

waiting = store.alerts("WHERE status IN ('pending','needs_data')")
queue, beds, perf, log = st.tabs([f"Alerts ({len(waiting)})", "Ward", "Model performance", "Audit log"])

with queue:
    if not waiting:
        st.info("No open alerts. Move the clock forward from the sidebar.")
    for a in waiting:
        with st.container(border=True):
            flag = " · ESCALATED" if a["escalated_at"] else ""
            st.subheader(f"{a['patient_id']} · risk {a['risk']:.1%} · hour {a['hour']}{flag}")
            st.write(a["brief"])
            if a["status"] == "needs_data":
                st.info("Waiting for new vitals.")
                continue
            why = pd.DataFrame(a["evidence"]["reasons"])
            if len(why):
                st.dataframe(why.rename(columns={"feature": "Why it fired", "value": "Value", "effect": "Push on score"}), hide_index=True)
            yes, no = st.columns(2)
            picked = yes.multiselect("Tasks", TASKS, TASKS[:1], key=f"t{a['id']}")
            reason = no.selectbox("Reason to dismiss", DISMISS_REASONS, index=None, key=f"r{a['id']}")
            act = None
            if yes.button("Approve tasks", key=f"y{a['id']}", type="primary", disabled=not picked):
                act = ("approve", picked, None)
            if no.button("Dismiss", key=f"n{a['id']}", disabled=reason is None):
                act = ("dismiss", None, reason)
            if act:
                try:
                    svc.decide(a["id"], user, *act)
                except Conflict as e:
                    st.error(str(e))
                else:
                    st.rerun()

with beds:
    hist = {b: store.history(b) for b in sorted(ward()["bed"].unique())}
    st.dataframe(pd.DataFrame([{"Bed": b, "Risk": h[-1]["risk"], "HR": h[-1].get("HR"), "SBP": h[-1].get("SBP"), "Resp": h[-1].get("Resp"),
                                "Temp": h[-1].get("Temp")} for b, h in hist.items()]).sort_values("Risk", ascending=False),
                 hide_index=True, column_config={"Risk": st.column_config.NumberColumn(format="percent")})
    bed = st.selectbox("Bed", list(hist))
    d = pd.DataFrame(hist[bed]).set_index("hour")
    st.write("Risk score by hour")
    st.line_chart(d["risk"] * 100, y_label="risk %", height=220)
    st.write("Vitals by hour")
    st.line_chart(d.reindex(columns=["HR", "SBP", "Resp"]), height=260)

with perf:
    results = ROOT / "reports" / "RESULTS.md"
    if results.exists():
        st.markdown(results.read_text(encoding="utf-8").replace("![Performance](performance.png)", ""))
        st.image(str(ROOT / "reports" / "performance.png"))

with log:
    st.write("Audit log intact" if store.audit_ok() else "Audit log has been altered")
    st.dataframe(pd.DataFrame([{"Time": r["at"], "Who": r["actor"], "Event": r["event"], "Detail": json.dumps(json.loads(r["detail"]))}
                               for r in store.audit_log()]), hide_index=True)
