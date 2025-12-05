import os
import json
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class CoffeeModelService:
    """
    Servicio para cargar el modelo entrenado (coffee_model.pth)
    y hacer predicciones a partir de una imagen PIL.
    """

    def __init__(self, model_path: Optional[str] = None, config_path: Optional[str] = None):
        root_dir = Path(__file__).resolve().parents[1]

        self.model_path = Path(
            model_path or os.getenv("MODEL_PATH", root_dir / "model" / "coffee_model.pth")
        )
        self.config_path = Path(
            config_path or os.getenv("CONFIG_PATH", root_dir / "model" / "class_config.json")
        )

        if not self.model_path.exists():
            raise FileNotFoundError(f"No se encontró el modelo en: {self.model_path}")

        if not self.config_path.exists():
            raise FileNotFoundError(f"No se encontró el config en: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.diseases_cfg: Dict[str, str] = self.cfg["diseases"]  # ej: {"miner": "Minador", ...}
        self.threshold: float = float(self.cfg.get("threshold", 0.5))

        # --- Construir modelo ---
        num_outputs = len(self.diseases_cfg)

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, num_outputs),
            nn.Sigmoid()
        )

        state_dict = torch.load(self.model_path, map_location="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        # --- Transformaciones ---
        input_size = tuple(self.cfg.get("input_size", [224, 224]))
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def predict(self, image: Image.Image) -> Tuple[Dict[str, float], Optional[str]]:
        """
        Devuelve:
          - probabilities: dict {"Minador": 0.xx, "Roya": 0.yy, "Antracnosis": 0.zz}
          - predicted_disease: nombre amigable o None si ninguna pasa el threshold
        """
        image = image.convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probs_tensor = self.model(x).cpu()[0]

        probs_list = probs_tensor.tolist()

        # Orden de llaves según el config
        internal_keys = list(self.diseases_cfg.keys())  # ["miner", "rust", "phoma"]
        friendly_probs = {
            self.diseases_cfg[k]: float(p) for k, p in zip(internal_keys, probs_list)
        }

        # Enfermedad con mayor probabilidad
        max_disease = max(friendly_probs, key=friendly_probs.get)
        max_prob = friendly_probs[max_disease]

        if max_prob < self.threshold:
            predicted = None
        else:
            predicted = max_disease

        return friendly_probs, predicted
