import os
from pathlib import Path
from typing import List, Optional, Dict, Any

import pandas as pd


# Mapea el nombre amigable de la enfermedad a la clave de "Plaga" en el Excel
DISEASE_TO_PLAGA_KEY = {
    "Antracnosis": "Antracnosis",
    "Roya": "Roya",
    "Minador": "Minador",
}


class ProductRecommender:
    """
    Lee un catálogo de productos desde un Excel y devuelve
    sugerencias en función de la enfermedad detectada.
    """

    def __init__(self, catalog_path: Optional[str] = None):
        root_dir = Path(__file__).resolve().parents[1]
        default_path = root_dir / "data" / "product_catalog.xlsx"
        self.catalog_path = Path(os.getenv("CATALOG_PATH", catalog_path or default_path))

        if not self.catalog_path.exists():
            raise FileNotFoundError(f"No se encontró product_catalog.xlsx en: {self.catalog_path}")

        self.df = pd.read_excel(self.catalog_path)

    def recommend(
        self,
        disease: Optional[str],
        country: Optional[str] = None,
        crop: Optional[str] = "CAFÉ",
        top_n: int = 3,
    ) -> List[Dict[str, Any]]:
        if not disease:
            return []

        key = DISEASE_TO_PLAGA_KEY.get(disease, disease)

        df = self.df.copy()

        if "Plaga" in df.columns:
            df = df[df["Plaga"].astype(str).str.contains(key, case=False, na=False)]

        if crop and "Cultivo" in df.columns:
            df = df[df["Cultivo"].astype(str).str.contains(crop, case=False, na=False)]

        if country and "País" in df.columns:
            df = df[df["País"].astype(str).str.upper() == country.upper()]

        return df.head(top_n).to_dict(orient="records")
