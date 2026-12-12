import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Any
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from src.utils import set_seed
from src.utils import MU_DIST


class SyntheticSetDataset(Dataset):
    def __init__(self, data_dict: Dict[str, Any], indices: np.ndarray = None):
        if indices is None:
            indices = np.arange(len(data_dict["X"]))
        self.X = torch.from_numpy(data_dict["X"][indices]).float()
        self.neighbors_X = torch.from_numpy(
            data_dict["neighbors_X"][indices]).float()
        self.mask = torch.from_numpy(data_dict["mask"][indices]).bool()
        self.y_hat = torch.from_numpy(data_dict["y_hat"][indices]).long()
        self.y_orig = torch.from_numpy(data_dict["y_orig"][indices]).long()
        self.y_bar = torch.from_numpy(data_dict["y_bar"][indices]).float()
        self.flipped_mask = torch.from_numpy(
            data_dict["flipped_mask"][indices]).bool()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        return (
            self.X[idx],
            self.neighbors_X[idx],
            self.mask[idx],
            self.y_hat[idx],
            self.y_orig[idx],
            self.y_bar[idx],
            self.flipped_mask[idx],
        )


def generate_synthetic_data(
        n_samples: int = 5000,
        d: int = 2,
        k: int = 10,
        epsilon: float = 0.15,
        sigma: float = 1.0,
        mu_dist: float = 2.0,
        seed: int = 42
) -> Dict[str, Any]:
    set_seed(seed)

    y_orig = np.random.randint(0, 2, size=n_samples).astype(np.int64)
    mu_0 = np.zeros(d, dtype=np.float32)
    mu_1 = np.zeros(d, dtype=np.float32)
    mu_0[0] = -mu_dist / 2.0
    mu_1[0] = mu_dist / 2.0
    X = np.zeros((n_samples, d), dtype=np.float32)
    mask_0 = (y_orig == 0)
    mask_1 = (y_orig == 1)
    X[mask_0] = np.random.normal(loc=mu_0, scale=sigma, size=(
        mask_0.sum(), d)).astype(np.float32)
    X[mask_1] = np.random.normal(loc=mu_1, scale=sigma, size=(
        mask_1.sum(), d)).astype(np.float32)
    nbrs = NearestNeighbors(
        n_neighbors=k+1, metric="euclidean", algorithm="auto").fit(X)
    distances, indices = nbrs.kneighbors(X)
    neighbor_indices = indices[:, 1:]
    neighbor_distances = distances[:, 1:]
    neighbors_X = X[neighbor_indices]
    neighbors_y_orig = y_orig[neighbor_indices]
    y_bar = neighbors_y_orig.mean(axis=1)
    flipped_mask = np.abs(y_bar - 0.5) < (epsilon - 1e-9)
    y_hat = np.where(flipped_mask, 1 - y_orig, y_orig).astype(np.int64)
    mask = np.ones((n_samples, k), dtype=np.bool_)

    return {"X": X,
            "neighbors_X": neighbors_X,
            "neighbor_indices": neighbor_indices,
            "neighbor_distances": neighbor_distances,
            "y_orig": y_orig,
            "y_bar": y_bar,
            "y_hat": y_hat,
            "flipped_mask": flipped_mask,
            "mask": mask,
            "params": {
                "n_samples": n_samples,
                "d": d,
                "k": k,
                "epsilon": epsilon,
                "sigma": sigma,
                "mu_dist": mu_dist,
                "seed": seed,
            },
            }


def get_synthetic_splits(
    data_dict: Dict[str, Any],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[SyntheticSetDataset, SyntheticSetDataset, SyntheticSetDataset]:

    n = len(data_dict["X"])
    indices = np.arange(n)
    y_hat = data_dict["y_hat"]
    train_idx, temp_idx = train_test_split(
        indices, train_size=train_ratio, stratify=y_hat, random_state=seed
    )
    relative_val_ratio = val_ratio / (1.0 - train_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx, train_size=relative_val_ratio, stratify=y_hat[temp_idx], random_state=seed
    )
    return (
        SyntheticSetDataset(data_dict, train_idx),
        SyntheticSetDataset(data_dict, val_idx),
        SyntheticSetDataset(data_dict, test_idx),
    )


def plot_synthetic_data(data_dict: Dict[str, Any], save_path: str = "results/synthetic_scatter.png") -> None:
    X = data_dict["X"]
    if X.shape[1] < 2:
        print("The scatter plot requires dimension d >= 2.")
        return

    y_orig = data_dict["y_orig"]
    y_hat = data_dict["y_hat"]
    flipped = data_dict["flipped_mask"]
    params = data_dict["params"]
    flip_rate = flipped.mean() * 100
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    axes[0].scatter(X[y_orig == 0, 0], X[y_orig == 0, 1],
                    c="#1f77b4", alpha=0.5, s=15, label="Class 0 ($y_i=0$)")
    axes[0].scatter(X[y_orig == 1, 0], X[y_orig == 1, 1],
                    c="#ff7f0e", alpha=0.5, s=15, label="Class 1 ($y_i=1$)")
    axes[0].set_title(
        "Initial Labels ($y_i$) Before Neighborhood Interaction", fontsize=12)
    axes[0].set_xlabel("$x^{(1)}$")
    axes[0].set_ylabel("$x^{(2)}$")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.3)
    non_flipped = ~flipped
    axes[1].scatter(
        X[non_flipped & (y_hat == 0), 0], X[non_flipped & (y_hat == 0), 1],
        c="#1f77b4", alpha=0.35, s=15, label="Normal $\\hat{y}_i=0$"
    )
    axes[1].scatter(
        X[non_flipped & (y_hat == 1), 0], X[non_flipped & (y_hat == 1), 1],
        c="#ff7f0e", alpha=0.35, s=15, label="Normal $\\hat{y}_i=1$"
    )
    axes[1].scatter(
        X[flipped, 0], X[flipped, 1],
        c="#d62728", edgecolors="black", linewidth=0.5, alpha=0.9, s=35, marker="^",
        label=f"Flipped (Rate: {flip_rate:.1f}%)"
    )
    axes[1].set_title(
        f"Emergent Labels ($\\hat{{y}}_i$) with $k={params['k']}, \\epsilon={params['epsilon']}$",
        fontsize=12
    )
    axes[1].set_xlabel("$x^{(1)}$")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[OK] Plot successfully saved at: {save_path}")


if __name__ == "__main__":

    print("=== Testing Epsilon Sensitivity for k=10 ===")
    for eps_test in [0.10, 0.15]:
        d_test = generate_synthetic_data(
            n_samples=5000, d=2, k=10, epsilon=eps_test, sigma=1.0, mu_dist=MU_DIST, seed=42)
        flips = d_test["flipped_mask"].sum()
        pct = d_test["flipped_mask"].mean() * 100
        unique_ybar_flipped = np.unique(
            np.round(d_test["y_bar"][d_test["flipped_mask"]], 2))
        print(
            f"k=10, epsilon={eps_test:.2f} -> Flipped: {flips}/5000 ({pct:.2f}%), Flipped y_bar values: {unique_ybar_flipped}")

    print(
        f"\n=== Creating & Saving Baseline Dataset (epsilon=0.15, mu_dist={MU_DIST}) ===")
    data = generate_synthetic_data(
        n_samples=5000, d=2, k=10, epsilon=0.15, sigma=1.0, mu_dist=MU_DIST, seed=42)
    plot_synthetic_data(data, save_path="results/synthetic_scatter.png")

    train_ds, val_ds, test_ds = get_synthetic_splits(data, seed=42)
    print(
        f"Split Sizes -> Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    x_sample, nb_sample, mask_sample, yhat_sample, _, _, _ = train_ds[0]
    print(
        f"Sample Shapes -> x_i: {x_sample.shape}, neighbors: {nb_sample.shape}, mask: {mask_sample.shape}, y_hat: {yhat_sample.item()}")
