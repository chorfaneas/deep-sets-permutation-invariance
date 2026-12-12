import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data_synth import generate_synthetic_data, get_synthetic_splits
from src.baselines import PlainMLP, OracleMLP
from src.models.deepsets import DeepSets
from src.models.settransformer import SetTransformerClassifier
from src.utils import set_seed, DEFAULT_SEEDS, MU_DIST


def train_epoch(model, dataloader, optimizer, criterion, device, is_oracle=False):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for batch in dataloader:
        x_i, neighbors, mask, y_hat, y_orig, y_bar, flipped_mask = batch
        x_i = x_i.to(device)
        neighbors = neighbors.to(device)
        mask = mask.to(device)
        y_hat = y_hat.to(device)
        y_bar = y_bar.to(device)

        optimizer.zero_grad()
        if is_oracle:
            logits = model(x_i, neighbors, mask, y_bar=y_bar)
        else:
            logits = model(x_i, neighbors, mask)

        loss = criterion(logits, y_hat)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x_i.size(0)
        preds = torch.argmax(logits, dim=-1)
        correct += (preds == y_hat).sum().item()
        total += y_hat.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, is_oracle=False):
    model.eval()
    running_loss, correct, total, correct_flipped, total_flipped = 0.0, 0, 0, 0, 0
    for batch in dataloader:
        x_i, neighbors, mask, y_hat, y_orig, y_bar, flipped_mask = batch
        x_i = x_i.to(device)
        neighbors = neighbors.to(device)
        mask = mask.to(device)
        y_hat = y_hat.to(device)
        y_bar = y_bar.to(device)
        flipped_mask = flipped_mask.to(device)

        if is_oracle:
            logits = model(x_i, neighbors, mask, y_bar=y_bar)
        else:
            logits = model(x_i, neighbors, mask)

        loss = criterion(logits, y_hat)
        running_loss += loss.item() * x_i.size(0)

        preds = torch.argmax(logits, dim=-1)
        correct += (preds == y_hat).sum().item()
        total += y_hat.size(0)

        if flipped_mask.sum().item() > 0:
            correct_flipped += (preds[flipped_mask] ==
                                y_hat[flipped_mask]).sum().item()
            total_flipped += flipped_mask.sum().item()

    loss = running_loss / total
    acc = correct / total
    acc_flipped = (correct_flipped /
                   total_flipped) if total_flipped > 0 else 0.0
    return loss, acc, acc_flipped


def run_experiment(model_name: str, epochs: int = 15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    history = {seed: {"train_loss": [], "val_loss": [], "val_acc": []}
               for seed in DEFAULT_SEEDS}
    results = {"overall_acc": [], "flipped_acc": []}

    for seed in DEFAULT_SEEDS:
        print(f"\n>> Training {model_name.upper()} with Seed: {seed}")
        set_seed(seed)

        data = generate_synthetic_data(
            n_samples=5000, d=2, k=10, epsilon=0.15, sigma=1.0, mu_dist=MU_DIST, seed=seed
        )
        train_ds, val_ds, test_ds = get_synthetic_splits(data, seed=seed)

        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

        is_oracle = (model_name == "oracle_mlp")
        if model_name == "plain_mlp":
            model = PlainMLP(input_dim=2).to(device)
        elif model_name == "oracle_mlp":
            model = OracleMLP(input_dim=2).to(device)
        elif model_name == "deepsets":
            model = DeepSets(input_dim=2, output_dim=2).to(device)
        elif model_name == "settransformer":
            model = SetTransformerClassifier(
                input_dim=2, hidden_dim=64, num_classes=2, use_isab=False
            ).to(device)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        best_val_acc = 0.0
        best_path = f"results/{model_name}_best_{seed}.pth"

        for epoch in range(epochs):
            t_loss, _ = train_epoch(
                model, train_loader, optimizer, criterion, device, is_oracle)
            v_loss, val_acc, _ = evaluate(
                model, val_loader, criterion, device, is_oracle)

            history[seed]["train_loss"].append(t_loss)
            history[seed]["val_loss"].append(v_loss)
            history[seed]["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), best_path)

        model.load_state_dict(torch.load(best_path, map_location=device))
        _, test_acc, test_flip_acc = evaluate(
            model, test_loader, criterion, device, is_oracle)
        results["overall_acc"].append(test_acc)
        results["flipped_acc"].append(test_flip_acc)
        print(
            f"   Seed {seed} Completed | Test Acc: {test_acc:.4f} | Flipped Acc: {test_flip_acc:.4f}"
        )

    metrics = {
        "model": model_name,
        "acc_raw": results["overall_acc"],
        "acc_mean": float(np.mean(results["overall_acc"])),
        "acc_std": float(np.std(results["overall_acc"])),
        "flip_acc_raw": results["flipped_acc"],
        "flip_acc_mean": float(np.mean(results["flipped_acc"])),
        "flip_acc_std": float(np.std(results["flipped_acc"])),
        "history": history,
    }

    metrics_path = f"results/history_synth_{model_name}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print(
        f"\n{model_name.upper()} FINAL RESULTS => Overall Acc: {metrics['acc_mean']:.4f} ± {metrics['acc_std']:.4f} | "
        f"Flipped Acc: {metrics['flip_acc_mean']:.4f} ± {metrics['flip_acc_std']:.4f}"
    )


if __name__ == "__main__":
    for m in ["plain_mlp", "oracle_mlp", "deepsets", "settransformer"]:
        run_experiment(m, epochs=15)
