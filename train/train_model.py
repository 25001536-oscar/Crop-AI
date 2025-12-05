import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import models
from tqdm import tqdm

from dataset import CoffeeLeavesDataset  # usa el dataset sin ZIP


# --- Rutas base (funciona dentro y fuera de Docker) ---

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = os.getenv("DATA_DIR", str(ROOT_DIR / "data"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", str(ROOT_DIR / "model"))


def train(num_epochs: int = 10, batch_size: int = 32, lr: float = 1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # Dataset: asume estructura:
    # DATA_DIR/
    #   train/
    #     images/
    #     train_classes.csv
    full_dataset = CoffeeLeavesDataset(DATA_DIR, split="train")

    n = len(full_dataset)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    # Modelo base: ResNet18 pre-entrenado
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    # 3 salidas (miner, rust, phoma) con Sigmoid para multi-label
    model.fc = nn.Sequential(
        nn.Linear(in_features, 3),
        nn.Sigmoid()
    )
    model.to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    OUTPUT_PATH = Path(OUTPUT_DIR)
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    for epoch in range(num_epochs):
        # --- Entrenamiento ---
        model.train()
        train_loss = 0.0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - train"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            y_hat = model(x)
            loss = criterion(y_hat, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)

        train_loss /= len(train_loader.dataset)

        # --- Validación ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - val"):
                x, y = x.to(device), y.to(device)
                y_hat = model(x)
                loss = criterion(y_hat, y)
                val_loss += loss.item() * x.size(0)

        val_loss /= len(val_loader.dataset)
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

        # --- Guardar mejor modelo ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_file = OUTPUT_PATH / "coffee_model.pth"
            torch.save(model.state_dict(), model_file)
            print(f"✅ Nuevo mejor modelo guardado en: {model_file}")

            # Config para la API
            cfg = {
                "model_name": "resnet18_multilabel",
                "input_size": [224, 224],
                "diseases": {
                    "miner": "Minador",
                    "rust": "Roya",
                    "phoma": "Antracnosis"
                },
                "threshold": 0.5
            }
            cfg_file = OUTPUT_PATH / "class_config.json"
            import json
            with cfg_file.open("w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            print(f"✅ Configuración guardada en: {cfg_file}")


if __name__ == "__main__":
    # Puedes ajustar epochs / batch / lr aquí si quieres
    train(num_epochs=10, batch_size=32, lr=1e-4)
