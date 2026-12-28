FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-app.txt .

RUN pip install --no-cache-dir -r requirements-app.txt

COPY app.py .
COPY classical/ ./classical/
COPY rag/ ./rag/
COPY static/ ./static/

COPY models/evidencegate.joblib ./models/evidencegate.joblib
COPY results/ ./results/

RUN useradd --create-home appuser

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]