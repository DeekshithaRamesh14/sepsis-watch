"""Alert summary text. A language model may word it; it never decides anything.

Its text is used only if every number appears in the evidence and it makes no diagnosis or
treatment claim. Otherwise the fixed template is used.
"""
import re

from .config import LLM_MODEL

BANNED = re.compile(r"\b(has sepsis|is septic|diagnos\w*|confirm\w*|antibiotic\w*|vasopressor\w*|administer\w*|prescrib\w*|"
                    r"start (?:the |iv |fluids)|fluid bolus|rule[sd]? out|safe to|discharge\w*)\b", re.I)
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def template(e: dict) -> str:
    reasons = "; ".join(f"{r['feature']}: {r['value']:g}" for r in e["reasons"][:4]) or "no single dominant factor"
    vit = ", ".join(f"{k} {v:g}" for k, v in e["vitals"].items() if v is not None)
    return (f"Sepsis risk score {e['risk_pct']:g}% (alert level {e['threshold_pct']:g}%). Main drivers: {reasons}. "
            f"Latest vitals: {vit}. Please review at the bedside.")


def acceptable(text: str, e: dict) -> bool:
    allowed = {round(float(x), 2) for x in NUMBER.findall(template(e))}
    allowed |= {float(x) for r in e["reasons"] for x in NUMBER.findall(r["feature"])}
    return 20 < len(text) < 900 and not BANNED.search(text) and all(round(float(x), 2) in allowed for x in NUMBER.findall(text))


def ask_llm(e: dict) -> str:
    import ollama
    prompt = ("Rewrite this alert as two or three plain sentences for an ICU nurse. Use only the facts and numbers given. "
              "Do not diagnose, and do not suggest any treatment.\n\n" + template(e))
    r = ollama.Client(timeout=20).chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
    return r["message"]["content"].strip()


def write(e: dict, llm=None) -> tuple[str, str]:
    """Returns (text, source), where source is 'llm' or 'template'."""
    llm = llm or (ask_llm if LLM_MODEL else None)
    if llm:
        try:
            text = llm(e)
            if acceptable(text, e):
                return text, "llm"
        except Exception:  # an alert must never fail because the language model did
            pass
    return template(e), "template"
