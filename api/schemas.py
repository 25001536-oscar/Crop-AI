from typing import List, Optional, Dict
from pydantic import BaseModel


class ProductSuggestion(BaseModel):
    codigo: str
    producto: str
    pais: Optional[str] = None
    categoria: Optional[str] = None
    dosis_recomendada: Optional[str] = None


class PredictionResponse(BaseModel):
    predicted_disease: Optional[str]
    probabilities: Dict[str, float]
    products: List[ProductSuggestion]
    message: str
