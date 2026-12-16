# Optional container recipe. The original development machine had Docker daemon disabled,
# so this file is provided for reproducibility but is not used by the verified test/report path.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES \
    DEEPEVAL_UPDATE_WARNING_OPT_OUT=YES \
    DEEPEVAL_DISABLE_PROGRESS_BAR=YES

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY configs ./configs
COPY datasets ./datasets
COPY tests ./tests
ENTRYPOINT ["python", "-m", "rag_quality_studio.cli"]
CMD ["check-config"]
