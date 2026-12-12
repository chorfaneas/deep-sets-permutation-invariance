import torch
import torch.nn as nn
from src.utils import set_seed


class DeepSets(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,
        phi_hidden_dims: list = None,
        rho_hidden_dims: list = None,
        output_dim: int = 2,
        dropout: float = 0.0,
        pooling: str = "sum",
    ):
        super().__init__()
        if phi_hidden_dims is None:
            phi_hidden_dims = [64, 64]
        if rho_hidden_dims is None:
            rho_hidden_dims = [64]
        if pooling not in ("sum", "mean"):
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.pooling = pooling

        phi_layers = []
        curr_dim = input_dim
        for h_dim in phi_hidden_dims:
            phi_layers.append(nn.Linear(curr_dim, h_dim))
            phi_layers.append(nn.ReLU())
            if dropout > 0.0:
                phi_layers.append(nn.Dropout(dropout))
            curr_dim = h_dim
        self.phi = nn.Sequential(*phi_layers)

        rho_layers = []
        curr_dim = input_dim + curr_dim
        for h_dim in rho_hidden_dims:
            rho_layers.append(nn.Linear(curr_dim, h_dim))
            rho_layers.append(nn.ReLU())
            if dropout > 0.0:
                rho_layers.append(nn.Dropout(dropout))
            curr_dim = h_dim
        rho_layers.append(nn.Linear(curr_dim, output_dim))
        self.rho = nn.Sequential(*rho_layers)

    def forward(
        self,
        x_i: torch.Tensor,
        neighbors: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        batch_size, k, d = neighbors.shape
        neighbors_flat = neighbors.reshape(-1, d)
        phi_out = self.phi(neighbors_flat).reshape(batch_size, k, -1)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            phi_out = phi_out * mask_expanded

        if self.pooling == "sum":
            neighborhood_agg = phi_out.sum(dim=1)
        else:
            if mask is not None:
                counts = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
                neighborhood_agg = phi_out.sum(dim=1) / counts
            else:
                neighborhood_agg = phi_out.mean(dim=1)

        combined = torch.cat([x_i, neighborhood_agg], dim=-1)
        return self.rho(combined)


if __name__ == "__main__":
    set_seed(42)
    print("=== Unit Tests for DeepSets (Permutation, Padding & Isolated Node) ===")
    batch_size, k, d = 4, 10, 2
    x_i = torch.randn(batch_size, d)
    neighbors = torch.randn(batch_size, k, d)
    mask = torch.ones(batch_size, k, dtype=torch.bool)

    for pool_type in ["sum", "mean"]:
        model = DeepSets(
            input_dim=d,
            phi_hidden_dims=[32, 32],
            rho_hidden_dims=[32],
            output_dim=2,
            pooling=pool_type,
        )
        model.eval()

        # 1. Permutation Invariance
        perm = torch.randperm(k)
        with torch.no_grad():
            out1 = model(x_i, neighbors, mask)
            out2 = model(x_i, neighbors[:, perm, :], mask[:, perm])
        assert torch.allclose(
            out1, out2, atol=1e-5), f"Failed permutation ({pool_type})"

        # 2. Padding Mask Invariance
        mask_padded = torch.ones(batch_size, k, dtype=torch.bool)
        mask_padded[:, -2:] = False
        neighbors_padded = neighbors.clone()
        neighbors_padded[:, -2:, :] = 999.0
        with torch.no_grad():
            out_clean = model(x_i, neighbors[:, :-2, :], mask[:, :-2])
            out_padded = model(x_i, neighbors_padded, mask_padded)
        assert torch.allclose(out_clean, out_padded,
                              atol=1e-5), f"Failed padding ({pool_type})"

        # 3. Isolated Node (All-False Mask) + Finite Gradients
        model.train()
        model.zero_grad()
        mask_empty = torch.zeros(batch_size, k, dtype=torch.bool)
        out_empty = model(x_i, neighbors, mask_empty)
        assert torch.isfinite(out_empty).all(
        ), "Non-finite output on empty set!"
        out_empty.sum().backward()
        for p in model.parameters():
            assert p.grad is None or torch.isfinite(
                p.grad).all(), "Non-finite gradient!"

    print("[SUCCESS] All DeepSets Unit Tests passed!")
