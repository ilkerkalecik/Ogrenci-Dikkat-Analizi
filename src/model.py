"""
EngagementNet v3 — artırılmış kapasite.

Mimari:
    - Girdi:        [B, T, F]   T=30, F=9
    - Stem:         Conv1D(F→128) + BN + GELU
    - Residual ×3   Conv1D + Conv1D + skip
    - BiGRU(128→256)
    - Multi-head self-attention (4 heads, dim=256)
    - Attention pooling
    - Sınıflandırıcı baş (256→128→n_classes)

~420k parametre.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConv1d(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.score(x), dim=1)
        return (x * w).sum(dim=1)


class EngagementNet(nn.Module):
    def __init__(
        self,
        n_features: int = 9,
        n_classes: int = 4,
        hidden: int = 128,
        gru_hidden: int = 128,
        n_heads: int = 4,
        dropout: float = 0.35,
    ):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.res1 = ResidualConv1d(hidden, dropout=dropout)
        self.res2 = ResidualConv1d(hidden, dropout=dropout)
        self.res3 = ResidualConv1d(hidden, dropout=dropout)

        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        gru_out = 2 * gru_hidden  # 256
        self.attn = nn.MultiheadAttention(
            embed_dim=gru_out,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(gru_out)

        self.pool = AttentionPool(gru_out)

        self.head = nn.Sequential(
            nn.LayerNorm(gru_out),
            nn.Linear(gru_out, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)        # [B, F, T]
        h = self.stem(h)             # [B, H, T]
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)             # [B, H, T]
        h = h.transpose(1, 2)        # [B, T, H]

        seq, _ = self.gru(h)         # [B, T, 256]
        attn_out, _ = self.attn(seq, seq, seq, need_weights=False)
        seq = self.attn_norm(seq + attn_out)

        pooled = self.pool(seq)      # [B, 256]
        return self.head(pooled)


if __name__ == "__main__":
    m = EngagementNet(n_classes=4)
    x = torch.randn(2, 30, 9)
    y = m(x)
    print("EngagementNet çıktısı:", y.shape)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"Parametre sayısı: {n_params:,}")
