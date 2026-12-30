# Sepsis Watch

Hourly sepsis early warning for intensive care: a risk model tested on a second hospital it never saw, and an alert
workflow in which a clinician makes every decision.

> **Educational project. Not a medical device, and not tested in clinical use.**

**Results:** [reports/RESULTS.md](reports/RESULTS.md)

## Why this problem
Sepsis alerts often fail when they move to a new hospital. An outside review of one widely used commercial model found an
AUROC of 0.63, well below the developer's figure, along with a heavy load of alerts
([Wong et al., JAMA Internal Medicine, 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8218233)). So this project reports
results at an unseen hospital, and counts alerts per 100 patient-days as well as accuracy.

## How it works
```mermaid
flowchart LR
  V[Hourly vitals and labs] --> F[Features] --> M[LightGBM risk + reasons]
  M -->|below alert level| S[(Store)]
  M -->|above| C{Vitals recent?}
  C -->|no| R[Ask for re-check]
  C -->|yes| B[Write summary] --> H[[Clinician decides]]
  H -->|approve| T[Create tasks]
  H -->|dismiss + reason| D[Record reason]
  H -->|no reply| E[Escalate]
```

| Risk in real use | What the project does |
|---|---|
| Works at one hospital only | Trains on hospital A, tests on hospital B |
| Too many alerts | Threshold set from an alert budget; 6-hour quiet period; one open alert per patient |
| Training and live features differ | Both call the same function; a test proves no feature uses the future |
| Old or missing vitals | Asks for a re-check, then scores again |
| Language model invents facts | It only rewords the alert. Unknown numbers or treatment claims are rejected and a template is used |
| Two people decide at once | The database accepts only the first decision |
| Crash halfway through | Saved workflow state is picked up at restart |
| Who did what? | Named users, roles, and a hash-chained audit log that reveals edits |

## Run it
Python 3.11 or newer.
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -q
streamlit run dashboard.py
```

### Train on the real data
The [PhysioNet 2019 Challenge](https://physionet.org/content/challenge-2019/1.0.0/) training data is open under CC BY 4.0.
Put the two folders of `.psv` files under `data/raw`, then:
```bash
python -m sepsis_watch.train --data data/raw
```
This replaces the model and `reports/RESULTS.md`.

### API
Copy `.env.example` to `.env`, set real keys, then run `docker compose up --build`. API docs are at `localhost:8000/docs`,
and the demo dashboard is at `localhost:8501`. The dashboard uses its own made-up ward and is not connected to the API.

### Optional local language model
Install Ollama, pull a model, and set `SEPSIS_LLM_MODEL`, for example `llama3.2`. Without it, summaries use the template.

## Limits
- we used Past data only. It shows no effect on patient outcomes.
- Sepsis labels depend partly on when clinicians ordered tests and treatment, so the model may partly learn their suspicion.
- Hospital B is a second US hospital system. Performance elsewhere, including India, is unknown.
- The SIRS comparison uses last known values and counts missing ones as not met.
- The audit log reveals edits, but someone with full database access could rebuild the whole chain.
- SQLite and one API process suit a demo. A hospital would need PostgreSQL, single sign-on, encryption, HL7/FHIR feeds, a silent trial and regulatory review.

## Data credit
Reyna M, et al. Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.
*Critical Care Medicine* 48(2), 2020. The bundled demo ward is made up and contains no real patients.
