# Reproducible Linux container for offline CLI/API checks and the unittest suite.
# No real API key is copied or baked in; RQS_OFFLINE=1 prevents paid calls.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RQS_OFFLINE=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES \
    DEEPEVAL_UPDATE_WARNING_OPT_OUT=YES \
    DEEPEVAL_DISABLE_PROGRESS_BAR=YES

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# Editable install keeps the repository root at /app (config.ROOT resolves to
# /app/src/rag_quality_studio/config.py -> parents[2]); a regular wheel install
# would resolve ROOT inside site-packages where configs/datasets do not exist.
RUN pip install --no-cache-dir -e ".[dev,web]"
COPY configs ./configs
COPY datasets ./datasets
COPY reports ./reports
COPY tests ./tests
ENTRYPOINT ["python", "-m", "rag_quality_studio.cli"]
CMD ["check-config"]
