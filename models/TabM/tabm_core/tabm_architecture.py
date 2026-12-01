"""PyTorch implementation of TabM (Gorishniy, Kotelnikov & Babenko, ICLR 2025).

Paper: "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling" (ICLR 2025, CORE A*).
Key mechanisms:
  1. PeriodicNumericalEmbedding (PLR): Learnable sinusoidal frequencies + per-feature linear + SiLU.
  2. Categorical Embeddings: Dense embeddings for SKU_ID, BrandID, SubcategoryID, CategoryName, etc.
  3. LinearBatchEnsemble: k parallel MLP submodels sharing weight matrix W via rank-1 adapters r^(m), s^(m)
     and per-member bias b^(m):
         h^(m) = ((x^(m) * r^(m)) @ W^T) * s^(m) + b^(m)
  4. TabM conservative initialization: Diversity on first ensemble adapter; ones on subsequent adapters.
  5. Mean-of-member-losses training rule: Loss = (1/k) * sum_{m=1..k} L(y_hat^(m), y).
"""
import math
from typing import List, Tuple
import torch
import torch.nn as nn


class PeriodicNumericalEmbedding(nn.Module):
    """Learnable Periodic + Linear + SiLU numerical embedding (Gorishniy et al., NeurIPS 2022 / ICLR 2025)."""

    def __init__(self, n_num_features: int, n_frequencies: int = 8, d_out_per_feat: int = 8, sigma: float = 0.5):
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(n_num_features, n_frequencies) * sigma)
        self.proj_w = nn.Parameter(torch.empty(n_num_features, 2 * n_frequencies, d_out_per_feat))
        self.proj_b = nn.Parameter(torch.zeros(n_num_features, d_out_per_feat))
        nn.init.kaiming_uniform_(self.proj_w, a=math.sqrt(5))
        self.act = nn.SiLU()

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * x_num.unsqueeze(-1) * self.freqs.unsqueeze(0)
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        emb = torch.einsum("bfd,fdo->bfo", periodic, self.proj_w) + self.proj_b.unsqueeze(0)
        return self.act(emb).flatten(start_dim=1)


class LinearBatchEnsemble(nn.Module):
    """Parameter-efficient BatchEnsemble linear layer for k parallel MLP submodels: (B, k, d_in) -> (B, k, d_out)."""

    def __init__(self, d_in: int, d_out: int, k: int, r_init: str = "ones", s_init: str = "ones"):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, d_in))
        self.s = nn.Parameter(torch.ones(k, d_out))
        self.bias = nn.Parameter(torch.zeros(k, d_out))
        self._init_scaling(self.r, r_init)
        self._init_scaling(self.s, s_init)

    @staticmethod
    def _init_scaling(param: nn.Parameter, mode: str) -> None:
        with torch.no_grad():
            if mode == "ones":
                param.fill_(1.0)
            elif mode == "normal":
                param.normal_(mean=1.0, std=0.1)
            elif mode == "random-signs":
                param.copy_(torch.randint(0, 2, param.shape, dtype=param.dtype) * 2.0 - 1.0)
            else:
                raise ValueError(f"Unsupported scaling init mode: {mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(x * self.r.unsqueeze(0), self.weight.t())
        return out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class TabMRegressor(nn.Module):
    """TabM Neural Network for SKU-Weekly Tabular Regression."""

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: List[int],
        k_ensemble: int = 16,
        d_hidden: int = 128,
        n_blocks: int = 2,
        num_freq: int = 8,
        num_emb_dim: int = 8,
        cat_emb_dim: int = 8,
        dropout: float = 0.15,
        tabm_init: bool = True,
    ):
        super().__init__()
        self.k_ensemble = k_ensemble
        self.num_emb = PeriodicNumericalEmbedding(
            n_num_features=n_num_features,
            n_frequencies=num_freq,
            d_out_per_feat=num_emb_dim,
        )
        d_in = n_num_features * num_emb_dim + n_num_features

        self.cat_embs = nn.ModuleList()
        for card in cat_cardinalities:
            dim = min(cat_emb_dim, max(4, (card + 1) // 2))
            self.cat_embs.append(nn.Embedding(card + 1, dim))
            d_in += dim

        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.act = nn.SiLU()

        curr_dim = d_in
        for idx in range(n_blocks):
            r_init = "normal" if (idx == 0 or not tabm_init) else "ones"
            s_init = "ones" if tabm_init else "normal"
            self.blocks.append(LinearBatchEnsemble(curr_dim, d_hidden, k=k_ensemble, r_init=r_init, s_init=s_init))
            self.norms.append(nn.LayerNorm(d_hidden))
            self.dropouts.append(nn.Dropout(dropout))
            curr_dim = d_hidden

        self.head_w = nn.Parameter(torch.empty(k_ensemble, d_hidden))
        self.head_b = nn.Parameter(torch.zeros(k_ensemble))
        nn.init.kaiming_uniform_(self.head_w, a=math.sqrt(5))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Returns k predictions per sample: shape (B, k_ensemble)."""
        parts = [x_num, self.num_emb(x_num)]
        for i, emb in enumerate(self.cat_embs):
            parts.append(emb(x_cat[:, i]))
        h = torch.cat(parts, dim=-1).unsqueeze(1).expand(-1, self.k_ensemble, -1)

        for lin, norm, drop in zip(self.blocks, self.norms, self.dropouts):
            h_next = drop(self.act(norm(lin(h))))
            h = (h + h_next) if h.shape == h_next.shape else h_next

        return (h * self.head_w.unsqueeze(0)).sum(dim=-1) + self.head_b.unsqueeze(0)

    @torch.no_grad()
    def predict_mean_and_std(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        preds = self.forward(x_num, x_cat)
        return preds.mean(dim=1), preds.std(dim=1)
