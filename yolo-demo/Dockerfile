FROM python:3.11-slim

WORKDIR /app

COPY yolo-demo/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY yolo-demo /app
# Copiar/ montar modelo YOLO entrenado en /app/model

CMD ["uvicorn", "detect_yolo:app", "--host", "0.0.0.0", "--port", "9000"]
