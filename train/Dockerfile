FROM python:3.11-slim

WORKDIR /app

COPY train/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY train /app
# Los datos y carpeta model se montan como volúmenes
ENV DATA_DIR=/app/data
ENV OUTPUT_DIR=/app/model

CMD ["python", "train_model.py"]
