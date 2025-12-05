import os
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from model_loader import CoffeeModelService
from product_recommender import ProductRecommender
from schemas import PredictionResponse, ProductSuggestion


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = os.getenv("MODEL_PATH", str(ROOT_DIR / "model" / "coffee_model.pth"))
CONFIG_PATH = os.getenv("CONFIG_PATH", str(ROOT_DIR / "model" / "class_config.json"))
CATALOG_PATH = os.getenv("CATALOG_PATH", str(ROOT_DIR / "data" / "product_catalog.xlsx"))
LOG_PATH = Path(os.getenv("LOG_PATH", str(ROOT_DIR / "data" / "logs" / "predictions.csv")))

app = FastAPI(title="Coffee Disease API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # en producción lo restringís
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instancias globales (se crean al levantar la app)
model_service = CoffeeModelService(MODEL_PATH, CONFIG_PATH)
recommender = ProductRecommender(CATALOG_PATH)


def append_log(row: dict):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = LOG_PATH.is_file()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    farmer_name: Optional[str] = Form(None),
    farmer_id: Optional[str] = Form(None),
    country: Optional[str] = Form(None),
    location: Optional[str] = Form(None),
    crop_size_ha: Optional[float] = Form(None),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
):
    # Leer imagen
    image = Image.open(file.file).convert("RGB")

    # Predicción con el modelo
    probs, disease = model_service.predict(image)

    # Recomendación de productos
    products_raw = recommender.recommend(disease, country=country)
    products: List[ProductSuggestion] = []

    for r in products_raw:
        products.append(
            ProductSuggestion(
                codigo=str(r.get("Código", "")),
                producto=str(r.get("Producto", "")),
                pais=str(r.get("País", "")) if "País" in r else None,
                categoria=str(r.get("Categoría", "")) if "Categoría" in r else None,
                dosis_recomendada=str(r.get("Dosis recomendada", "")) if "Dosis recomendada" in r else None,
            )
        )

    if disease is None:
        message = "No se detectó ninguna enfermedad con alta confianza."
    else:
        message = f"Se detectó {disease}."

    # Log para el dashboard
    now = datetime.utcnow().isoformat()
    row = {
        "timestamp_utc": now,
        "farmer_name": farmer_name,
        "farmer_id": farmer_id,
        "country": country,
        "location": location,
        "crop_size_ha": crop_size_ha,
        "latitude": latitude,
        "longitude": longitude,
        "predicted_disease": disease,
        **{f"prob_{k}": v for k, v in probs.items()},
        "products": ";".join([p.codigo for p in products]),
    }
    append_log(row)

    return PredictionResponse(
        predicted_disease=disease,
        probabilities=probs,
        products=products,
        message=message,
    )
