from pathlib import Path
from typing import Tuple

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Columnas esperadas en el CSV
DISEASE_COLUMNS = ["miner", "rust", "phoma"]  # Minador, Roya, Antracnosis

class CoffeeLeavesDataset(Dataset):
    """
    Dataset simple que asume que:
    
    DATA_DIR/
        train/
            images/
                <id>.jpg
            train_classes.csv

        test/
            images/
                <id>.jpg
            test_classes.csv
    """

    def __init__(self, data_dir: str, split: str = "train"):
        self.data_dir = Path(data_dir)
        self.split = split

        # Rutas
        self.csv_path = self.data_dir / split / f"{split}_classes.csv"
        self.img_dir = self.data_dir / split / "images"

        if not self.csv_path.exists():
            raise FileNotFoundError(f"No existe CSV: {self.csv_path}")

        if not self.img_dir.exists():
            raise FileNotFoundError(f"No existe carpeta de imágenes: {self.img_dir}")

        # Cargar el CSV
        self.df = pd.read_csv(self.csv_path)

        # Transformaciones
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]

        img_id = str(row["id"])
        # Busca jpg o png
        img_path_jpg = self.img_dir / f"{img_id}.jpg"
        img_path_png = self.img_dir / f"{img_id}.png"

        if img_path_jpg.exists():
            img_path = img_path_jpg
        elif img_path_png.exists():
            img_path = img_path_png
        else:
            raise FileNotFoundError(f"No existe imagen para ID {img_id}")

        # Cargar imagen
        img = Image.open(img_path).convert("RGB")
        x = self.transform(img)

        # Etiquetas multilabel
        y = torch.tensor(row[DISEASE_COLUMNS].values.astype("float32"))

        return x, y
