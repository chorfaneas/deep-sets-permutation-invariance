import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data_citeseer import load_citeseer_data, get_citeseer_splits
from src.models.deepsets import DeepSets
from src.models.settransformer import SetTransformerClassifier
from src.utils import set_seed, DEFAULT_SEEDS


class CiteseerMLPBaseline(nn.Module):
    def __init__(self, input_dim: int = 3703, hidden_dim: int = 128, num_classes: int = 6, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x_i: torch.Tensor, neighbors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(x_i)


class CiteseerSetWrapper(nn.Module):
    def __init__(self, model_type: str = "deepsets", input_dim: int = 3703, num_classes: int = 6, dropout: float = 0.5):
        super().__init__()
        if model_type == "deepsets":
            self.model = DeepSets(
                input_dim=input_dim,
                phi_hidden_dims=[128, 64],
                rho_hidden_dims=[64],
                output_dim=num_classes,
                dropout=dropout,
                pooling="sum",
            )
        elif model_type == "deepsets_mean":
            self.model = DeepSets(
                input_dim=input_dim,
                phi_hidden_dims=[128, 64],
                rho_hidden_dims=[64],
                output_dim=num_classes,
                dropout=dropout,
                pooling="mean",
            )
        elif model_type == "settransformer":
            self.model = SetTransformerClassifier(
                input_dim=input_dim,
                hidden_dim=64,
                num_heads=4,
                num_classes=num_classes,
                use_isab=False,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def forward(self, x_i: torch.Tensor, neighbors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.model(x_i, neighbors, mask)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_evaluate_citeseer(model_name: str, data_dict: dict, epochs: int = 25, batch_size: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Training on CiteSeer for Model: {model_name.upper()} ---")
    os.makedirs("results", exist_ok=True)

    history = {seed: {"train_loss": [], "val_loss": [], "val_acc": []}
               for seed in DEFAULT_SEEDS}
    test_accs = []
    train_times = []
    num_params = 0

    for seed in DEFAULT_SEEDS:
        set_seed(seed)
        train_ds, val_ds, test_ds = get_citeseer_splits(data_dict, seed=seed)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        if model_name == "mlp_baseline":
            model = CiteseerMLPBaseline(dropout=0.5).to(device)
        else:
            model = CiteseerSetWrapper(
                model_type=model_name, dropout=0.5).to(device)

        num_params = count_parameters(model)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_val_acc = 0.0
        best_path = f"results/citeseer_{model_name}_best_{seed}.pth"

        t0 = time.time()
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            total_train = 0
            for batch in train_loader:
                x_i, neighbors, mask, y = [b.to(device) for b in batch]
                optimizer.zero_grad()
                logits = model(x_i, neighbors, mask)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * x_i.size(0)
                total_train += y.size(0)

            model.eval()
            val_loss_sum, correct_val, total_val = 0.0, 0, 0
            with torch.no_grad():
                for batch in val_loader:
                    x_i, neighbors, mask, y = [b.to(device) for b in batch]
                    logits = model(x_i, neighbors, mask)
                    val_loss_sum += criterion(logits, y).item() * x_i.size(0)
                    preds = torch.argmax(logits, dim=-1)
                    correct_val += (preds == y).sum().item()
                    total_val += y.size(0)

            val_acc = correct_val / total_val
            history[seed]["train_loss"].append(running_loss / total_train)
            history[seed]["val_loss"].append(val_loss_sum / total_val)
            history[seed]["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)

        train_times.append(time.time() - t0)

        model.load_state_dict(torch.load(best_path, map_location=device))
        model.eval()
        correct_test, total_test = 0, 0
        with torch.no_grad():
            for batch in test_loader:
                x_i, neighbors, mask, y = [b.to(device) for b in batch]
                preds = torch.argmax(model(x_i, neighbors, mask), dim=-1)
                correct_test += (preds == y).sum().item()
                total_test += y.size(0)

        test_acc = correct_test / total_test
        test_accs.append(test_acc)
        print(
            f"Seed {seed} | Best Val Acc: {best_val_acc:.4f} | Test Acc: {test_acc:.4f}")

    metrics = {
        "model": model_name,
        "num_params": num_params,
        "train_time_mean": float(np.mean(train_times)),
        "acc_raw": test_accs,
        "acc_mean": float(np.mean(test_accs)),
        "acc_std": float(np.std(test_accs)),
        "history": history,
    }
    with open(f"results/history_citeseer_{model_name}.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(
        f">> CITESEER {model_name.upper()} ({num_params:,} params) => "
        f"Test Acc: {metrics['acc_mean']:.4f} ± {metrics['acc_std']:.4f}"
    )


if __name__ == "__main__":
    print("Loading CiteSeer data (seeded once with seed=42)...")
    citeseer_data = load_citeseer_data(data_dir="data", max_k=15, seed=42)
    for m in ["mlp_baseline", "deepsets", "deepsets_mean", "settransformer"]:
        train_and_evaluate_citeseer(m, citeseer_data, epochs=25)
