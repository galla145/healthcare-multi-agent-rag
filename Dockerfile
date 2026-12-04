FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HC_MODE=local

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    hc-train-anomaly --n 4000

EXPOSE 8000
CMD ["uvicorn", "healthcare_agents.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
