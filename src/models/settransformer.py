import math
import torch
import torch.nn as nn
from src.utils import set_seed


class MAB(nn.Module):
    def __init__(
        self,
        dim_Q: int,
        dim_K: int,
        dim_v: int,
        num_heads: int,
        ln: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.dim_v = dim_v
        self.fc_q = nn.Linear(dim_Q, dim_v)
        self.fc_k = nn.Linear(dim_K, dim_v)
        self.fc_v = nn.Linear(dim_K, dim_v)
        self.fc_o = nn.Linear(dim_v, dim_v)
        self.ln0 = nn.LayerNorm(dim_v) if ln else nn.Identity()
        self.ff_linear1 = nn.Linear(dim_v, dim_v * 2)
        self.ff_drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ff_linear2 = nn.Linear(dim_v * 2, dim_v)
        self.ff_ln = nn.LayerNorm(dim_v) if ln else nn.Identity()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        key_mask: torch.Tensor = None,
        return_attn: bool = False,
    ):
        B, n_q, _ = Q.shape
        _, n_k, _ = K.shape
        h = self.num_heads
        d_v = self.dim_v // h

        q = self.fc_q(Q).reshape(B, n_q, h, d_v).transpose(1, 2)
        k = self.fc_k(K).reshape(B, n_k, h, d_v).transpose(1, 2)
        v = self.fc_v(K).reshape(B, n_k, h, d_v).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_v)

        if key_mask is not None:
            has_valid = key_mask.any(dim=-1, keepdim=True)
            safe_key_mask = torch.where(
                has_valid, key_mask, torch.ones_like(key_mask))
            scores = scores.masked_fill(
                ~safe_key_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            weights = weights * key_mask.unsqueeze(1).unsqueeze(2).float()
        else:
            weights = torch.softmax(scores, dim=-1)

        attn_out = torch.matmul(weights, v)
        attn_out = attn_out.transpose(
            1, 2).contiguous().reshape(B, n_q, self.dim_v)

        H = self.fc_o(attn_out)
        Q_res = self.ln0(Q + H)
        ff_out = self.ff_linear2(self.ff_drop(
            torch.relu(self.ff_linear1(Q_res))))
        out = self.ff_ln(Q_res + ff_out)

        if return_attn:
            return out, weights
        return out


class SAB(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, num_heads: int, ln: bool = True, dropout: float = 0.0):
        super().__init__()
        self.mab = MAB(dim_in, dim_in, dim_out,
                       num_heads, ln=ln, dropout=dropout)

    def forward(self, X: torch.Tensor, mask: torch.Tensor = None, return_attn: bool = False):
        return self.mab(X, X, key_mask=mask, return_attn=return_attn)


class ISAB(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, num_heads: int, num_inds: int, ln: bool = True, dropout: float = 0.0):
        super().__init__()
        self.num_inds = num_inds
        self.I = nn.Parameter(torch.Tensor(1, num_inds, dim_out))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MAB(dim_out, dim_in, dim_out,
                        num_heads, ln=ln, dropout=dropout)
        self.mab1 = MAB(dim_in, dim_out, dim_out,
                        num_heads, ln=ln, dropout=dropout)

    def forward(self, X: torch.Tensor, mask: torch.Tensor = None, return_attn: bool = False):
        B = X.size(0)
        I_expanded = self.I.expand(B, -1, -1)
        if return_attn:
            H, attn0 = self.mab0(
                I_expanded, X, key_mask=mask, return_attn=True)
            out, attn1 = self.mab1(X, H, key_mask=None, return_attn=True)
            return out, (attn0, attn1)
        H = self.mab0(I_expanded, X, key_mask=mask)
        return self.mab1(X, H, key_mask=None)


class PMA(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_seeds: int = 1, ln: bool = True, dropout: float = 0.0):
        super().__init__()
        self.S = nn.Parameter(torch.Tensor(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.S)
        self.mab = MAB(dim, dim, dim, num_heads, ln=ln, dropout=dropout)

    def forward(self, Z: torch.Tensor, mask: torch.Tensor = None, return_attn: bool = False):
        B = Z.size(0)
        S_expanded = self.S.expand(B, -1, -1)
        return self.mab(S_expanded, Z, key_mask=mask, return_attn=return_attn)


class SetTransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_classes: int = 2,
        use_isab: bool = False,
        num_inds: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.proj_point = nn.Linear(input_dim, hidden_dim)
        self.proj_neighbors = nn.Linear(input_dim, hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if use_isab:
            self.encoder = nn.ModuleList([
                ISAB(hidden_dim, hidden_dim, num_heads,
                     num_inds=num_inds, dropout=dropout),
                ISAB(hidden_dim, hidden_dim, num_heads,
                     num_inds=num_inds, dropout=dropout),
            ])
        else:
            self.encoder = nn.ModuleList([
                SAB(hidden_dim, hidden_dim, num_heads, dropout=dropout),
                SAB(hidden_dim, hidden_dim, num_heads, dropout=dropout),
            ])

        self.pma = PMA(dim=hidden_dim, num_heads=num_heads,
                       num_seeds=1, dropout=dropout)

        cls_layers = [nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU()]
        if dropout > 0.0:
            cls_layers.append(nn.Dropout(dropout))
        cls_layers.append(nn.Linear(hidden_dim, num_classes))
        self.classifier = nn.Sequential(*cls_layers)

    def forward(
        self,
        x_i: torch.Tensor,
        neighbors: torch.Tensor,
        mask: torch.Tensor = None,
        return_attn: bool = False,
    ):
        x_feat = self.drop(self.proj_point(x_i))
        nb_feat = self.drop(self.proj_neighbors(neighbors))

        enc_attns = []
        for layer in self.encoder:
            if return_attn:
                nb_feat, attn = layer(nb_feat, mask=mask, return_attn=True)
                enc_attns.append(attn)
            else:
                nb_feat = layer(nb_feat, mask=mask)

        if return_attn:
            pooled, pma_attn = self.pma(nb_feat, mask=mask, return_attn=True)
        else:
            pooled = self.pma(nb_feat, mask=mask)

        pooled = pooled.squeeze(1)
        combined = torch.cat([x_feat, pooled], dim=-1)
        logits = self.classifier(combined)

        if return_attn:
            return logits, {"encoder": enc_attns, "pma": pma_attn}
        return logits


if __name__ == "__main__":
    set_seed(42)
    print("=== Unit Tests for SetTransformer (Permutation, Padding, Partial Mask & Gradients) ===")
    batch_size, k, d = 4, 10, 2
    x_i = torch.randn(batch_size, d)
    neighbors = torch.randn(batch_size, k, d)
    mask = torch.ones(batch_size, k, dtype=torch.bool)

    for use_isab in [False, True]:
        print(f"\nTesting SetTransformer with use_isab={use_isab}...")
        model = SetTransformerClassifier(
            input_dim=d, hidden_dim=32, num_heads=4, num_classes=2, use_isab=use_isab, num_inds=5
        )
        model.eval()

        # 1. Permutation Test (Full & Partially Masked)
        mask_partial = mask.clone()
        mask_partial[0, -3:] = False
        mask_partial[1, -5:] = False
        perm = torch.randperm(k)
        with torch.no_grad():
            out1 = model(x_i, neighbors, mask_partial)
            out2 = model(x_i, neighbors[:, perm, :], mask_partial[:, perm])
        assert torch.allclose(
            out1, out2, atol=1e-5), "Failed permutation invariance!"

        # 2. Padding Mask Test
        mask_padded = torch.ones(batch_size, k, dtype=torch.bool)
        mask_padded[:, -2:] = False
        neighbors_padded = neighbors.clone()
        neighbors_padded[:, -2:, :] = 999.0
        with torch.no_grad():
            out_clean = model(x_i, neighbors[:, :-2, :], mask[:, :-2])
            out_padded = model(x_i, neighbors_padded, mask_padded)
        assert torch.allclose(out_clean, out_padded,
                              atol=1e-5), "Padding altered output!"

        # 3. Isolated Node (All-False Mask) + Finite Gradients Check
        model.train()
        model.zero_grad()
        mask_empty = torch.zeros(batch_size, k, dtype=torch.bool)
        out_empty, attn_dict = model(
            x_i, neighbors, mask_empty, return_attn=True)
        assert torch.isfinite(out_empty).all(
        ), "NaN in output with all-False mask!"
        loss = out_empty.sum()
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is None or torch.isfinite(
                p.grad).all(), f"NaN gradient in {name}!"

        print(f"[SUCCESS] All tests passed (use_isab={use_isab}).")
