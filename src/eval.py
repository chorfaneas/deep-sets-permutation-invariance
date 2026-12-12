import os
import json
import numpy as np
import matplotlib.pyplot as plt


def summarize_synthetic(models=("plain_mlp", "oracle_mlp", "deepsets", "settransformer")):
    print("\n================ SYNTHETIC BENCHMARK SUMMARY ================")
    print(f"{'Model':<18} | {'Overall Acc (mean ± std)':<26} | {'Flipped Acc (mean ± std)':<26}")
    print("-" * 76)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    found_any = False

    for m in models:
        path = f"../results/history_synth_{m}.json"
        if not os.path.exists(path):
            continue
        found_any = True
        with open(path, "r") as f:
            d = json.load(f)
        print(
            f"{m:<18} | {d['acc_mean']:.4f} ± {d['acc_std']:.4f}          | {d['flip_acc_mean']:.4f} ± {d['flip_acc_std']:.4f}")

        hist = d["history"]
        train_losses = np.mean([hist[str(s)]["train_loss"]
                               for s in hist], axis=0)
        val_accs = np.mean([hist[str(s)]["val_acc"] for s in hist], axis=0)
        epochs = np.arange(1, len(train_losses) + 1)
        axes[0].plot(epochs, train_losses, label=m)
        axes[1].plot(epochs, val_accs, label=m)

    if found_any:
        axes[0].set_title("Synthetic: Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].set_title("Synthetic: Val Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        plt.tight_layout()
        plt.savefig("../results/synth_training_curves.png", dpi=300)
        plt.close()
        print("[OK] Saved ../results/synth_training_curves.png")
    else:
        plt.close(fig)


def summarize_citeseer(models=("mlp_baseline", "deepsets", "deepsets_mean", "settransformer")):
    print("\n================ CITESEER BENCHMARK SUMMARY =================")
    print(f"{'Model':<18} | {'Test Acc (mean ± std)':<24} | {'Params':<10} | {'Time (s)':<8}")
    print("-" * 70)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    found_any = False

    for m in models:
        path = f"../results/history_citeseer_{m}.json"
        if not os.path.exists(path):
            path = f"../results/citeseer_{m}_metrics.json"
            if not os.path.exists(path):
                continue

        found_any = True
        with open(path, "r") as f:
            d = json.load(f)
        print(
            f"{m:<18} | {d['acc_mean']:.4f} ± {d['acc_std']:.4f}        | {d.get('num_params', 0):<10,d} | {d.get('train_time_mean', 0.0):<8.2f}")

        hist = d.get("history", {})
        if hist:
            train_losses = np.mean(
                [hist[str(s)].get("train_loss", [0]) for s in hist], axis=0)
            val_accs = np.mean([hist[str(s)].get("val_acc", [0])
                               for s in hist], axis=0)
            epochs = np.arange(1, len(train_losses) + 1)
            axes[0].plot(epochs, train_losses, label=m)
            axes[1].plot(epochs, val_accs, label=m)

    if found_any:
        axes[0].set_title("CiteSeer: Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].set_title("CiteSeer: Val Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        plt.tight_layout()
        plt.savefig("../results/citeseer_training_curves.png", dpi=300)
        plt.close()
        print("[OK] Saved ../results/citeseer_training_curves.png")
    else:
        plt.close(fig)


def plot_adversarial_results():
    path = "../results/adversarial_results.json"
    if not os.path.exists(path):
        return

    with open(path, "r") as f:
        data = json.load(f)
    p = data["p_values"]
    synth = data["synthetic"]
    cite = data["citeseer"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for m, style in [("plain_mlp", "--"), ("deepsets", "-o"), ("settransformer", "-s")]:
        if m in synth and "flips" in synth[m]:
            axes[0].errorbar(p, synth[m]["flips"]["mean"], yerr=synth[m]
                             ["flips"]["std"], fmt=style, capsize=3, label=m)
            axes[1].errorbar(p, synth[m]["entropy"]["mean"], yerr=synth[m]
                             ["entropy"]["std"], fmt=style, capsize=3, label=m)
    axes[0].set_title("Synthetic: Mirror Flip Acc")
    axes[0].set_xlabel("p")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Synthetic: High-Entropy Acc")
    axes[1].set_xlabel("p")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    for m, style in [("mlp_baseline", "--"), ("deepsets", "-o"), ("deepsets_mean", "-^"), ("settransformer", "-s")]:
        if m in cite and isinstance(cite[m], dict) and "mean" in cite[m]:
            axes[2].errorbar(p, cite[m]["mean"], yerr=cite[m]
                             ["std"], fmt=style, capsize=3, label=m)
    axes[2].set_title("CiteSeer: Rewiring Acc")
    axes[2].set_xlabel("p")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("../results/adversarial_robustness.png", dpi=300)
    plt.close()
    print("[OK] Saved ../results/adversarial_robustness.png")


if __name__ == "__main__":
    summarize_synthetic()
    summarize_citeseer()
    plot_adversarial_results()
