from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from utils import (
    CHECKPOINT_DIR,
    METRICS_DIR,
    classification_metrics,
    count_parameters,
    ensure_dirs,
    get_device,
    load_checkpoint,
    named_parameter_summary,
    save_checkpoint,
    save_json,
    set_seed,
)


WINE_QUALITY_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"


@dataclass
class TabularData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    input_dim: int
    num_classes: int
    dataset_name: str
    class_definition: str


class CustomMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act1 = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.act2 = nn.ReLU()
        self.out = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.dropout(x)
        x = self.act2(self.fc2(x))
        return self.out(x)


def build_sequential_mlp(input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.15) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.ReLU(),
        nn.Linear(hidden_dim // 2, num_classes),
    )


def apply_initialization(model: nn.Module, strategy: str) -> None:
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if strategy == "gaussian":
                nn.init.normal_(module.weight, mean=0.0, std=0.05)
                nn.init.zeros_(module.bias)
            elif strategy == "constant":
                nn.init.constant_(module.weight, 0.02)
                nn.init.zeros_(module.bias)
            elif strategy == "xavier":
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            else:
                raise ValueError(f"Unknown initialization strategy: {strategy}")


def load_wine_quality_or_fallback() -> tuple[np.ndarray, np.ndarray, str, str]:
    try:
        df = pd.read_csv(WINE_QUALITY_URL, sep=";")
        x = df.drop(columns=["quality"]).to_numpy(dtype=np.float32)
        y = (df["quality"].to_numpy() >= 6).astype(np.int64)
        return x, y, "Wine Quality Red", "binary: quality >= 6 versus quality < 6"
    except Exception:
        data = load_wine()
        x = data.data.astype(np.float32)
        y = data.target.astype(np.int64)
        return x, y, "sklearn Wine fallback", "multiclass cultivar classification fallback"


def prepare_data(batch_size: int = 64, seed: int = 42) -> TabularData:
    x, y, dataset_name, class_definition = load_wine_quality_or_fallback()
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, stratify=y, random_state=seed
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    def loader(features: np.ndarray, labels: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return TabularData(
        train_loader=loader(x_train, y_train, True),
        val_loader=loader(x_val, y_val, False),
        test_loader=loader(x_test, y_test, False),
        input_dim=x_train.shape[1],
        num_classes=int(len(np.unique(y))),
        dataset_name=dataset_name,
        class_definition=class_definition,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, list[int], list[int]]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    all_true: list[int] = []
    all_pred: list[int] = []

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        if features.device != next(model.parameters()).device:
            raise RuntimeError("Data and model are not on the same device.")

        if is_train:
            optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        if is_train:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        all_true.extend(labels.detach().cpu().tolist())
        all_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())

    return total_loss / len(loader.dataset), all_true, all_pred


def train_model(
    model: nn.Module,
    data: TabularData,
    device: torch.device,
    epochs: int,
    lr: float,
) -> dict[str, object]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_true, train_pred = run_epoch(model, data.train_loader, criterion, device, optimizer)
        val_loss, val_true, val_pred = run_epoch(model, data.val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": classification_metrics(train_true, train_pred)["accuracy"],
                "val_accuracy": classification_metrics(val_true, val_pred)["accuracy"],
            }
        )

    test_loss, test_true, test_pred = run_epoch(model, data.test_loader, criterion, device)
    metrics = classification_metrics(test_true, test_pred)
    metrics["test_loss"] = test_loss
    return {"history": history, "metrics": metrics}


def make_model_factory(kind: str) -> Callable[[int, int, int], nn.Module]:
    if kind == "sequential":
        return lambda input_dim, hidden_dim, num_classes: build_sequential_mlp(input_dim, hidden_dim, num_classes)
    if kind == "custom":
        return lambda input_dim, hidden_dim, num_classes: CustomMLP(input_dim, hidden_dim, num_classes)
    raise ValueError(f"Unknown architecture: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Partie I - MLP sur données tabulaires Wine Quality.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)
    device = get_device()
    data = prepare_data(args.batch_size, args.seed)

    experiments: list[dict[str, object]] = []
    best_f1 = -1.0
    best_path = CHECKPOINT_DIR / "best_mlp_tabular.pt"

    for architecture in ("sequential", "custom"):
        factory = make_model_factory(architecture)
        for initialization in ("gaussian", "constant", "xavier"):
            set_seed(args.seed)
            model = factory(data.input_dim, args.hidden_dim, data.num_classes).to(device)
            apply_initialization(model, initialization)
            result = train_model(model, data, device, args.epochs, args.lr)
            metrics = result["metrics"]
            experiment = {
                "architecture": architecture,
                "initialization": initialization,
                "dataset": data.dataset_name,
                "class_definition": data.class_definition,
                "device": str(device),
                "num_parameters": count_parameters(model),
                "parameter_summary": named_parameter_summary(model),
                "state_dict_keys": list(model.state_dict().keys()),
                "history": result["history"],
                **metrics,
            }
            experiments.append(experiment)
            if float(metrics["f1"]) > best_f1:
                best_f1 = float(metrics["f1"])
                save_checkpoint(model, best_path, {"architecture": architecture, "initialization": initialization})

    raw_checkpoint = torch.load(best_path, map_location=device)
    best_metadata = raw_checkpoint.get("metadata", {})
    best_architecture = str(best_metadata.get("architecture", "custom"))
    reloaded_model = make_model_factory(best_architecture)(data.input_dim, args.hidden_dim, data.num_classes).to(device)
    load_checkpoint(reloaded_model, best_path, device)

    save_json(
        {
            "part": "MLP tabular classification",
            "device": str(device),
            "dataset": data.dataset_name,
            "class_definition": data.class_definition,
            "best_checkpoint": str(best_path),
            "best_checkpoint_metadata": best_metadata,
            "experiments": experiments,
        },
        METRICS_DIR / "mlp_metrics.json",
    )
    print(f"Saved MLP metrics to {METRICS_DIR / 'mlp_metrics.json'}")


if __name__ == "__main__":
    main()
