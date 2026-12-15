FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY api/ api/
COPY static/ static/
COPY artifacts/onnx/ artifacts/onnx/
COPY artifacts/inference_data/ artifacts/inference_data/
COPY artifacts/metrics/ artifacts/metrics/
RUN useradd -m appuser
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
