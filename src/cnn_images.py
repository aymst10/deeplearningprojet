from __future__ import annotations

import argparse
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils import (
    DATA_DIR,
    FIGURES_DIR,
    METRICS_DIR,
    classification_metrics,
    count_parameters,
    ensure_dirs,
    get_device,
    save_json,
    set_seed,
)


CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def corr2d(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    h, w = kernel.shape
    y = torch.zeros((x.shape[0] - h + 1, x.shape[1] - w + 1), dtype=x.dtype)
    for i in range(y.shape[0]):
        for j in range(y.shape[1]):
            y[i, j] = (x[i : i + h, j : j + w] * kernel).sum()
    return y


def pool2d(x: torch.Tensor, kernel_size: int, mode: str = "max") -> torch.Tensor:
    out_h = x.shape[0] // kernel_size
    out_w = x.shape[1] // kernel_size
    y = torch.zeros((out_h, out_w), dtype=x.dtype)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[i * kernel_size : (i + 1) * kernel_size, j * kernel_size : (j + 1) * kernel_size]
            y[i, j] = patch.max() if mode == "max" else patch.mean()
    return y


def compare_manual_operations() -> dict[str, Any]:
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    kernel = torch.tensor([[1.0, -1.0], [0.0, 2.0]])
    manual_corr = corr2d(x, kernel)
    torch_corr = F.conv2d(x.view(1, 1, 4, 4), kernel.view(1, 1, 2, 2)).squeeze()
    manual_max = pool2d(x, 2, "max")
    torch_max = F.max_pool2d(x.view(1, 1, 4, 4), 2).squeeze()
    manual_avg = pool2d(x, 2, "avg")
    torch_avg = F.avg_pool2d(x.view(1, 1, 4, 4), 2).squeeze()
    return {
        "input": x.tolist(),
        "kernel": kernel.tolist(),
        "manual_corr2d": manual_corr.tolist(),
        "torch_corr2d": torch_corr.tolist(),
        "corr2d_equal": bool(torch.allclose(manual_corr, torch_corr)),
        "manual_max_pool": manual_max.tolist(),
        "torch_max_pool": torch_max.tolist(),
        "max_pool_equal": bool(torch.allclose(manual_max, torch_max)),
        "manual_avg_pool": manual_avg.tolist(),
        "torch_avg_pool": torch_avg.tolist(),
        "avg_pool_equal": bool(torch.allclose(manual_avg, torch_avg)),
        "conv_output_formula": "H_out=floor((H+2P-K)/S)+1, W_out=floor((W+2P-K)/S)+1",
        "pool_example": "4x4 pooled with kernel=2 and stride=2 gives 2x2",
    }


class ImageMLP(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LeNetCIFAR(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        filters: int = 32,
        padding: int = 1,
        stride: int = 1,
        pooling: str = "max",
        use_1x1: bool = False,
    ) -> None:
        super().__init__()
        pool_layer: type[nn.Module] = nn.MaxPool2d if pooling == "max" else nn.AvgPool2d
        layers: list[nn.Module] = [
            nn.Conv2d(3, filters, kernel_size=5, stride=stride, padding=padding),
            nn.ReLU(),
            pool_layer(2),
            nn.Conv2d(filters, filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        ]
        if use_1x1:
            layers += [nn.Conv2d(filters * 2, filters * 2, kernel_size=1), nn.ReLU()]
        layers += [pool_layer(2), nn.AdaptiveAvgPool2d((4, 4))]
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters * 2 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_cifar_loaders(batch_size: int, train_limit: int, test_limit: int) -> tuple[DataLoader, DataLoader]:
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    train = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=True, transform=transform_train)
    test = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=transform_test)
    train_subset = Subset(train, list(range(min(train_limit, len(train)))))
    test_subset = Subset(test, list(range(min(test_limit, len(test)))))
    return (
        DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=0),
    )


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * labels.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        y_true.extend(labels.tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    metrics = classification_metrics(y_true, y_pred)
    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=CIFAR10_CLASSES, output_dict=True, zero_division=0
    )
    return metrics


@torch.no_grad()
def save_feature_maps(model: nn.Module, loader: DataLoader, device: torch.device, filename: str) -> str:
    if not hasattr(model, "features"):
        return ""
    model.eval()
    images, _ = next(iter(loader))
    image = images[:1].to(device)
    feature_maps = model.features[:2](image).detach().cpu().squeeze(0)
    count = min(8, feature_maps.shape[0])
    fig, axes = plt.subplots(1, count, figsize=(2 * count, 2))
    if count == 1:
        axes = [axes]
    for idx in range(count):
        axes[idx].imshow(feature_maps[idx], cmap="viridis")
        axes[idx].axis("off")
        axes[idx].set_title(f"Map {idx}")
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def run_experiment(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
) -> dict[str, Any]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = [train_one_epoch(model, train_loader, optimizer, device) for _ in range(epochs)]
    metrics = evaluate(model, test_loader, device)
    metrics.update({"model": name, "train_losses": losses, "num_parameters": count_parameters(model)})
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Partie II - CNN et vision par ordinateur sur CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-limit", type=int, default=5000)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)
    device = get_device()
    train_loader, test_loader = get_cifar_loaders(args.batch_size, args.train_limit, args.test_limit)

    variants = [
        ("mlp_image", ImageMLP()),
        ("cnn_max_pool_1x1", LeNetCIFAR(pooling="max", padding=2, filters=32, use_1x1=True)),
        ("cnn_avg_pool_no_1x1", LeNetCIFAR(pooling="avg", padding=2, filters=32, use_1x1=False)),
        ("cnn_stride2_more_filters", LeNetCIFAR(pooling="max", padding=2, stride=2, filters=48, use_1x1=True)),
    ]

    experiments = []
    feature_map_path = ""
    for name, model in variants:
        result = run_experiment(name, model, train_loader, test_loader, device, args.epochs)
        experiments.append(result)
        if name == "cnn_max_pool_1x1":
            feature_map_path = save_feature_maps(model, test_loader, device, "cnn_feature_maps.png")

    save_json(
        {
            "part": "CNN image classification",
            "dataset": "CIFAR-10",
            "device": str(device),
            "manual_operations": compare_manual_operations(),
            "feature_map_figure": feature_map_path,
            "experiments": experiments,
        },
        METRICS_DIR / "cnn_metrics.json",
    )
    print(f"Saved CNN metrics to {METRICS_DIR / 'cnn_metrics.json'}")


if __name__ == "__main__":
    main()
