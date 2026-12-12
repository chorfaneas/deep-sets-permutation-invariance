import os
from typing import Tuple, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


def load_citeseer_data(data_dir: str = "data", max_k: int = 15, seed: int = 42) -> Dict[str, Any]:
    content_path = os.path.join(data_dir, "citeseer.content")
    cites_path = os.path.join(data_dir, "citeseer.cites")

    if not os.path.exists(content_path):
        content_path = os.path.join("project", data_dir, "citeseer.content")
        cites_path = os.path.join("project", data_dir, "citeseer.cites")

    papers_features, labels_raw = [], []
    paper_id_to_idx = {}
    class_mapping = {"Agents": 0, "AI": 1, "DB": 2, "IR": 3, "ML": 4, "HCI": 5}

    with open(content_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            paper_id = parts[0]
            features = [float(x) for x in parts[1:-1]]
            label_str = parts[-1]
            labels_raw.append(class_mapping[label_str])
            paper_id_to_idx[paper_id] = len(papers_features)
            papers_features.append(features)

    X = np.array(papers_features, dtype=np.float32)
    y = np.array(labels_raw, dtype=np.int64)
    num_nodes = X.shape[0]

    adj_list = {i: set() for i in range(num_nodes)}
    self_loops, missing_nodes, valid_edges = 0, 0, 0

    with open(cites_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            cited, citing = parts[0], parts[1]
            if cited in paper_id_to_idx and citing in paper_id_to_idx:
                u, v = paper_id_to_idx[cited], paper_id_to_idx[citing]
                if u != v:
                    adj_list[u].add(v)
                    adj_list[v].add(u)
                    valid_edges += 1
                else:
                    self_loops += 1
            else:
                missing_nodes += 1

    print(
        f"Valid edges parsed: {valid_edges} | Self-loops: {self_loops} | Missing nodes: {missing_nodes}")

    neighbor_indices = np.zeros((num_nodes, max_k), dtype=np.int64)
    masks = np.zeros((num_nodes, max_k), dtype=bool)
    rng = np.random.RandomState(seed)

    for i in range(num_nodes):
        neighbors = list(adj_list[i])
        if len(neighbors) > max_k:
            neighbors = rng.choice(neighbors, max_k, replace=False).tolist()
        actual_k = len(neighbors)
        if actual_k > 0:
            neighbor_indices[i, :actual_k] = neighbors
            masks[i, :actual_k] = True

    return {"X": X, "y": y, "neighbor_indices": neighbor_indices, "masks": masks}


class CiteseerDataset(Dataset):
    def __init__(self, data_dict: Dict[str, Any], indices: np.ndarray):
        self.X_full = torch.from_numpy(data_dict["X"]).float()
        self.indices = indices
        self.neighbor_indices = torch.from_numpy(
            data_dict["neighbor_indices"]).long()
        self.masks = torch.from_numpy(data_dict["masks"]).bool()
        self.y = torch.from_numpy(data_dict["y"]).long()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        real_idx = self.indices[idx]
        x_i = self.X_full[real_idx]
        nb_idx = self.neighbor_indices[real_idx]
        neighbors = self.X_full[nb_idx]
        mask = self.masks[real_idx]
        label = self.y[real_idx]
        return x_i, neighbors, mask, label


def get_citeseer_splits(data_dict: Dict[str, Any], train_ratio=0.6, val_ratio=0.2, seed=42):
    n = len(data_dict["X"])
    indices = np.arange(n)
    y = data_dict["y"]
    train_idx, temp_idx = train_test_split(
        indices, train_size=train_ratio, stratify=y, random_state=seed)
    val_idx, test_idx = train_test_split(
        temp_idx, train_size=val_ratio/(1.0 - train_ratio), stratify=y[temp_idx], random_state=seed)
    return CiteseerDataset(data_dict, train_idx), CiteseerDataset(data_dict, val_idx), CiteseerDataset(data_dict, test_idx)


if __name__ == "__main__":
    print("=== Testing CiteSeer Dataset Loading ===")
    citeseer_data = load_citeseer_data(max_k=15)
    train_ds, val_ds, test_ds = get_citeseer_splits(citeseer_data, seed=42)
    print(
        f"CiteSeer Splits -> Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    x_i, nb, mask, label = train_ds[0]
    print(
        f"CiteSeer Sample Shapes -> "
        f"x_i: {x_i.shape}, neighbors: {nb.shape}, mask: {mask.shape}, label: {label.item()}"
    )
