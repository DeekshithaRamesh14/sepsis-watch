FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && mkdir /state && chown app /state
USER app
ENV SEPSIS_DB=/state/sepsis_watch.db
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
# One worker: SQLite and the in-process lock assume a single API process.
CMD ["uvicorn", "sepsis_watch.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
