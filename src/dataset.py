"""
DAiSEE özellik dosyaları (.npz) için PyTorch Dataset.

Etiket eşleme (v3):
    1. confusion>=2 AND boredom<2           → ANLAMAMIS
    2. boredom>=2   AND engagement<=2       → SIKILMIS
    3. engagement==3 AND frustration==0 AND boredom<=1 → HEYECANLI
    4. engagement>=2                         → DIKKATLI
    5. default                               → SIKILMIS
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

LABEL_ORDER = ["DIKKATLI", "HEYECANLI", "SIKILMIS", "ANLAMAMIS"]
LABEL2IDX = {l: i for i, l in enumerate(LABEL_ORDER)}
N_FEATURES = 9


def daisee_to_label(b: int, e: int, c: int, f: int) -> int:
    if c >= 2 and b < 2:
        return LABEL2IDX["ANLAMAMIS"]
    if b >= 2 and e <= 2:
        return LABEL2IDX["SIKILMIS"]
    if e == 3 and f == 0 and b <= 1:
        return LABEL2IDX["HEYECANLI"]
    if e >= 2:
        return LABEL2IDX["DIKKATLI"]
    return LABEL2IDX["SIKILMIS"]


def compute_norm_stats(dataset: "DAiSEEFeatures") -> tuple[np.ndarray, np.ndarray]:
    all_rows = []
    for fp in dataset.files:
        x = np.load(fp)["x"].astype(np.float32)
        nonzero_mask = x.sum(axis=1) != 0
        if nonzero_mask.any():
            all_rows.append(x[nonzero_mask])
    X = np.concatenate(all_rows, axis=0)
    mean = X.mean(axis=0)
    std  = X.std(axis=0)
    std  = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def _time_warp(x: np.ndarray, max_scale: float = 0.12) -> np.ndarray:
    T, _ = x.shape
    scale = 1.0 + np.random.uniform(-max_scale, max_scale)
    src   = np.clip(np.linspace(0, T - 1, T) * scale, 0, T - 1)
    lo    = np.floor(src).astype(int)
    hi    = np.minimum(lo + 1, T - 1)
    frac  = (src - lo).astype(np.float32)[:, None]
    return (x[lo] * (1 - frac) + x[hi] * frac).astype(np.float32)


def _freq_mask(x: np.ndarray, max_features: int = 3) -> np.ndarray:
    """Rastgele F özelliği sıfırla (SpecAugment-feats)."""
    x = x.copy()
    n_mask = np.random.randint(1, max_features + 1)
    idxs = np.random.choice(x.shape[1], n_mask, replace=False)
    x[:, idxs] = 0.0
    return x


def _time_mask(x: np.ndarray, max_len: int = 6) -> np.ndarray:
    """Ardışık T kareyi sıfırla."""
    x = x.copy()
    T = x.shape[0]
    k = np.random.randint(1, min(max_len + 1, T // 3))
    start = np.random.randint(0, T - k)
    x[start:start + k] = 0.0
    return x


class DAiSEEFeatures(Dataset):
    def __init__(
        self,
        root: str | Path,
        augment: bool = False,
        norm_stats: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.files = sorted(Path(root).glob("*.npz"))
        self.augment = augment
        self.norm_mean: np.ndarray | None = None
        self.norm_std:  np.ndarray | None = None
        if norm_stats is not None:
            self.norm_mean, self.norm_std = norm_stats
        if not self.files:
            raise FileNotFoundError(
                f"Özellik dosyası bulunamadı: {root}\n"
                "Önce: python3 extract_features.py --daisee-root ../data/DAiSEE --out ../data/features"
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        d = np.load(self.files[i])
        x = d["x"].astype(np.float32)
        b, e, c, f = (int(d["boredom"]), int(d["engagement"]),
                      int(d["confusion"]), int(d["frustration"]))
        y = daisee_to_label(b, e, c, f)

        if self.norm_mean is not None:
            nonzero = x.sum(axis=1) != 0
            x[nonzero] = (x[nonzero] - self.norm_mean) / self.norm_std

        if self.augment:
            # Gaussian gürültü
            if np.random.rand() < 0.4:
                x = x + np.random.randn(*x.shape).astype(np.float32) * 0.08
            # Zaman maskesi
            if np.random.rand() < 0.35:
                x = _time_mask(x, max_len=6)
            # Özellik maskesi
            if np.random.rand() < 0.25:
                x = _freq_mask(x, max_features=2)
            # Zaman bükme
            if np.random.rand() < 0.20:
                x = _time_warp(x, max_scale=0.10)
            # Genlik ölçekleme
            if np.random.rand() < 0.20:
                x = x * np.float32(1.0 + np.random.uniform(-0.06, 0.06))
            # Zaman tersi
            if np.random.rand() < 0.10:
                x = x[::-1].copy()

        return (
            torch.from_numpy(x),
            torch.tensor(y, dtype=torch.long),
            torch.tensor([b, e, c, f], dtype=torch.long),
        )


def class_weights(dataset: DAiSEEFeatures, mode: str = "sqrt",
                  cap_ratio: float = 6.0) -> torch.Tensor:
    counts = np.zeros(len(LABEL_ORDER), dtype=np.int64)
    for fp in dataset.files:
        d = np.load(fp)
        y = daisee_to_label(int(d["boredom"]), int(d["engagement"]),
                            int(d["confusion"]), int(d["frustration"]))
        counts[y] += 1
    if mode == "none":
        return torch.ones(len(LABEL_ORDER), dtype=torch.float32)
    inv = counts.sum() / (len(LABEL_ORDER) * np.maximum(counts, 1))
    weights = np.sqrt(inv) if mode == "sqrt" else inv
    weights = np.minimum(weights, cap_ratio * weights.min())
    return torch.from_numpy(weights.astype(np.float32))


def sample_weights(dataset: DAiSEEFeatures, mode: str = "sqrt") -> torch.Tensor:
    counts = np.zeros(len(LABEL_ORDER), dtype=np.int64)
    labels = []
    for fp in dataset.files:
        d = np.load(fp)
        y = daisee_to_label(int(d["boredom"]), int(d["engagement"]),
                            int(d["confusion"]), int(d["frustration"]))
        counts[y] += 1
        labels.append(y)
    counts = np.maximum(counts, 1).astype(np.float64)
    if mode == "inv":
        per_class = 1.0 / counts
    elif mode == "sqrt":
        per_class = 1.0 / np.sqrt(counts)
    else:
        per_class = np.ones_like(counts)
    w = np.array([per_class[y] for y in labels], dtype=np.float64)
    return torch.from_numpy(w)


def label_counts(dataset: DAiSEEFeatures) -> np.ndarray:
    counts = np.zeros(len(LABEL_ORDER), dtype=np.int64)
    for fp in dataset.files:
        d = np.load(fp)
        y = daisee_to_label(int(d["boredom"]), int(d["engagement"]),
                            int(d["confusion"]), int(d["frustration"]))
        counts[y] += 1
    return counts
