"""CE-MLP 闭集分类器（71 → 128 → 64 → K）。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from train_group_splice import class_weights_from_labels, iter_tensor_batches


class BaselineMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)])
            prev = width
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, num_classes)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims

    def penultimate(self, features: torch.Tensor) -> torch.Tensor:
        return self.backbone(features)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.penultimate(features))

    @torch.no_grad()
    def predict_logits_and_penultimate(
        self, features: np.ndarray, device: torch.device, batch_size: int = 4096
    ) -> tuple[np.ndarray, np.ndarray]:
        self.eval()
        tensor = torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32, device=device)
        logits_parts: list[np.ndarray] = []
        embed_parts: list[np.ndarray] = []
        for start in range(0, int(tensor.shape[0]), batch_size):
            batch = tensor[start : start + batch_size]
            pen = self.penultimate(batch)
            logits_parts.append(self.head(pen).detach().cpu().numpy())
            embed_parts.append(pen.detach().cpu().numpy())
        return np.concatenate(logits_parts), np.concatenate(embed_parts)


def train_baseline_mlp(
    features_train: np.ndarray,
    labels_train: np.ndarray,
    features_val: np.ndarray,
    labels_val: np.ndarray,
    *,
    hidden_dims: tuple[int, ...] = (128, 64),
    dropout: float = 0.1,
    epochs: int = 30,
    batch_size: int = 512,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    device: torch.device | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    device = device or torch.device("cpu")
    torch.manual_seed(seed)
    labels_train = labels_train.astype(np.int64, copy=False)
    labels_val = labels_val.astype(np.int64, copy=False)
    num_classes = int(max(labels_train.max(), labels_val.max())) + 1
    input_dim = int(features_train.shape[1])
    model = BaselineMLP(input_dim, num_classes, hidden_dims=hidden_dims, dropout=dropout).to(device)
    weights = class_weights_from_labels(labels_train, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    x_train = torch.as_tensor(np.ascontiguousarray(features_train), dtype=torch.float32, device=device)
    y_train = torch.as_tensor(labels_train, dtype=torch.long, device=device)
    x_val = torch.as_tensor(np.ascontiguousarray(features_val), dtype=torch.float32, device=device)
    y_val_np = labels_val
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0
        for batch_x, batch_y in iter_tensor_batches(x_train, y_train, batch_size, True, generator):
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            size = int(batch_y.shape[0])
            seen += size
            loss_sum += float(loss.item()) * size
        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
        val_f1 = float(
            f1_score(y_val_np, val_pred, labels=np.arange(num_classes), average="macro", zero_division=0)
        )
        row = {
            "epoch": float(epoch),
            "train_loss": loss_sum / max(seen, 1),
            "val_macro_f1": val_f1,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            bad_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.to(device)
    return {
        "model": model,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "history": history,
        "num_classes": num_classes,
        "input_dim": input_dim,
        "hidden_dims": hidden_dims,
    }


__all__ = ["BaselineMLP", "train_baseline_mlp"]
