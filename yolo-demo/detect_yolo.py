from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI(title="YOLO Coffee Demo")

# Asumimos que ya entrenaste un modelo yolo-cafe.pt y lo copiaste a /app/model
model = YOLO("/app/model/yolo-cafe.pt")

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    results = model.predict(img, imgsz=640)
    # En demo solo devolvemos cajas y labels
    detections = []
    for r in results:
        for box in r.boxes:
            cls_name = r.names[int(box.cls)]
            conf = float(box.conf)
            detections.append({
                "class": cls_name,
                "confidence": conf,
                "xyxy": box.xyxy[0].tolist(),
            })
    return {"detections": detections}
