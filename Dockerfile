FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
ENV BRISK_ROOT=/app BRISK_DATA=/app/data MLFLOW_TRACKING_URI=sqlite:////app/mlflow/mlflow.db MLFLOW_DISABLE_AGENT_HINT=1
EXPOSE 8000 8501
CMD ["brisk", "api"]
