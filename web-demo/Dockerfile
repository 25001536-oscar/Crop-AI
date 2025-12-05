FROM python:3.11-slim
WORKDIR /app

COPY web-demo/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY web-demo /app

ENV API_URL=http://model-api:8000/predict

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
