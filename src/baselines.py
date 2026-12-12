import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data_synth import generate_synthetic_data, get_synthetic_splits
from src.utils import set_seed, DEFAULT_SEEDS, MU_DIST


class PlainMLP(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(
            hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2))

    def forward(self, x_i: torch.Tensor, neighbors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(x_i)


class OracleMLP(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim + 1, hidden_dim), nn.ReLU(
        ), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2))

    def forward(self, x_i: torch.Tensor, neighbors: torch.Tensor, mask: torch.Tensor, y_bar: torch.Tensor = None) -> torch.Tensor:
        x_augmented = torch.cat([x_i, y_bar.unsqueeze(-1)], dim=-1)
        return self.net(x_augmented)
