FROM python:3.11-slim

WORKDIR /app

COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api /app

# modelo y datos se montan por volumen
ENV MODEL_PATH=/app/model/coffee_model.pth
ENV CONFIG_PATH=/app/model/class_config.json
ENV CATALOG_PATH=/app/data/product_catalog.xlsx
ENV LOG_PATH=/app/logs/predictions.csv

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
