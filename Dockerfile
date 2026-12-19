# ChurnScope — one image, two entry points (API and dashboard).
#
# Both services run the same code, so they share an image and differ only in
# the command docker-compose gives them. Building twice would be two chances
# for the API and the dashboard to disagree about what is installed.
#
# The package is installed with `pip install -e .` rather than a plain install,
# and that is load-bearing rather than laziness: churnscope.config resolves
# every project path from the location of config.py
# (``Path(__file__).resolve().parents[2]``), so a copy living under
# site-packages would look for data/, models/ and reports/ next to the Python
# installation. Editable-installing the checkout at /app keeps the repository
# root where the code expects it.
FROM python:3.12-slim

# libgomp1 is xgboost's OpenMP runtime — without it `import xgboost` fails at
# load time. curl is for the healthcheck below.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so that editing source does not re-resolve the whole
# dependency tree on every rebuild.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

# Reports are copied in because the API's /model route and the dashboard's
# sidebar read holdout figures from reports/metrics.json, which is tracked.
COPY reports ./reports

# The artifact itself is NOT baked in: it is a build output, git-ignored, and
# typically 1-2 MB of pickled sklearn that would pin the image to one training
# run. Mount models/ (docker-compose does) or train into it:
#   docker compose run --rm train
RUN mkdir -p /app/models /app/data/raw /app/data/processed \
    && useradd --create-home --uid 10001 churnscope \
    && chown -R churnscope:churnscope /app
USER churnscope

ENV CHURNSCOPE_MODEL_PATH=/app/models/churn_model.joblib

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# /health answers even with no model loaded — that is the point of splitting it
# from /ready — so the healthcheck reports "the app is up", and /ready reports
# "the app can score".
CMD ["uvicorn", "churnscope.api:app", "--host", "0.0.0.0", "--port", "8000"]
