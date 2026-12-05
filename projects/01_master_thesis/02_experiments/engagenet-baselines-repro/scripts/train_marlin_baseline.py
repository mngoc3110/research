"""Huấn luyện lại Baseline MARLIN + Transformer trên EngageNet bằng PyTorch (sạch, không rò rỉ Test).

Khắc phục các lỗ hổng của repo gốc `engagenet/engagenet_baselines`:
  1. Không gộp Validation vào Train và KHÔNG dùng tập Test để chọn checkpoint tốt nhất.
  2. Fit RobustScaler/StandardScaler CHỈ trên token hợp lệ của Train, sau đó đưa phần pad về 0
     để `src_key_padding_mask` luôn chính xác.
  3. Khắc phục lỗi cắt cụt chuỗi của `hop = int(T / 9)` bằng `--sample-mode uniform` (mặc định),
     đồng thời vẫn giữ `--sample-mode repo_hop` để đối chiếu sát repo gốc.
  4. Hỗ trợ 2 kiến trúc:
     - `repo_exact`: 1 TransformerEncoderLayer (khớp code thực tế trong `train.py`).
     - `paper_4block`: Chiếu 1024 -> 256 + 4 TransformerEncoderLayer (khớp mô tả Table 2).
  5. Báo cáo đầy đủ cả Validation và Test với 6 chỉ số:
     Accuracy (%), Macro-F1, UAR (Balanced Acc), QWK, MAE (argmax & expected), ECE (15 bins).

Chạy trên Kaggle:
    python scripts/train_marlin_baseline.py \
        --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
        --out-dir /kaggle/working/marlin_repo_exact \
        --arch repo_exact
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

DEFAULT_KAGGLE_ROOT = Path(
    "/kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet"
)

CANONICAL_LABELS: dict[str, tuple[str, int]] = {
    "not-engaged": ("Not-Engaged", 0),
    "0": ("Not-Engaged", 0),
    "barely-engaged": ("Barely-engaged", 1),
    "1": ("Barely-engaged", 1),
    "engaged": ("Engaged", 2),
    "2": ("Engaged", 2),
    "highly-engaged": ("Highly-Engaged", 3),
    "3": ("Highly-Engaged", 3),
}
LABEL_ORDER = ["Not-Engaged", "Barely-engaged", "Engaged", "Highly-Engaged"]

CLIP_RE = re.compile(
    r"^(?P<subject>subject_\d+_[A-Za-z0-9]+)_vid_(?P<a>\d+)_(?P<b>\d+)(?:\.[A-Za-z0-9]+)?$"
)

SPLITS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Train": ("MARLIN_Train", ("train_engagement_labels.xlsx", "train_engagement_labels.csv")),
    "Validation": (
        "MARLIN_Validation",
        ("validation_engagement_labels.xlsx", "validation_engagement_labels.csv"),
    ),
    "Test": ("MARLIN_Test", ("test_engagement_labels.csv", "test_engagement_labels.xlsx")),
}


def default_out_dir() -> Path:
    """Return `/kaggle/working/marlin_baseline` on Kaggle, else local `./outputs/marlin_baseline`."""
    kaggle_work = Path("/kaggle/working")
    if kaggle_work.is_dir():
        return kaggle_work / "marlin_baseline"
    return Path("outputs/marlin_baseline")


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA GPU, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Auto-detect clip identifier and engagement label columns case-insensitively."""
    cols = list(df.columns)
    norm = {str(c).strip().lower(): c for c in cols}
    clip_candidates = ("chunk", "clip", "clip_name", "video", "video_name", "filename", "file", "name", "id")
    label_candidates = ("label", "engagement", "engagement_level", "engagement_label", "class", "target", "y")

    clip_col = next((norm[k] for k in clip_candidates if k in norm), None)
    if clip_col is None:
        clip_col = next(
            (c for c in cols if any(tok in str(c).lower() for tok in ("chunk", "clip", "video", "file"))),
            None,
        )
    label_col = next((norm[k] for k in label_candidates if k in norm), None)
    if label_col is None:
        label_col = next(
            (c for c in cols if any(tok in str(c).lower() for tok in ("label", "engage", "class", "target"))),
            None,
        )
    if clip_col is None or label_col is None:
        raise ValueError(f"Không tìm thấy cột clip/label trong bảng: {cols}")
    return str(clip_col), str(label_col)


def resolve_label_file(root: Path, candidates: tuple[str, ...]) -> Path:
    """Locate the first existing label file in `root` among candidate filenames."""
    for name in candidates:
        p = root / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Không tìm thấy file nhãn {candidates} trong {root}")


def parse_subject(chunk_name: str) -> str:
    """Extract subject ID from clip filename."""
    m = CLIP_RE.match(chunk_name)
    if m:
        return m["subject"]
    if "_vid_" in chunk_name:
        return chunk_name.split("_vid_", 1)[0]
    if "-" in chunk_name:
        return chunk_name.split("-", 1)[0]
    return "unknown"


def match_marlin_file(chunk: str, marlin_map: dict[str, Path]) -> Path | None:
    """Resolve MARLIN `.pt` path across `<chunk>.pt`, `<stem>.pt`, and `<stem>.mp4.pt`."""
    stem = Path(chunk).stem
    for fname in (f"{chunk}.pt", f"{stem}.pt", f"{stem}.mp4.pt"):
        if fname in marlin_map:
            return marlin_map[fname]
    return None


def safe_torch_load_tensor(path: Path) -> torch.Tensor | None:
    """Load a MARLIN `.pt` tensor safely across PyTorch versions."""
    try:
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(path, map_location="cpu")
    except Exception:
        return None

    if isinstance(obj, dict):
        picked = None
        for key in ("features", "feature", "feat", "x", "tensor", "embedding", "embeddings"):
            if key in obj:
                picked = obj[key]
                break
        if picked is None:
            for val in obj.values():
                if isinstance(val, (torch.Tensor, np.ndarray)):
                    picked = val
                    break
        obj = picked
    elif isinstance(obj, (list, tuple)) and obj:
        obj = obj[0]

    if isinstance(obj, np.ndarray):
        obj = torch.from_numpy(obj)
    if not isinstance(obj, torch.Tensor):
        return None
    return obj.detach().cpu().float()


def resample_sequence(arr: np.ndarray, max_len: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Resample/pad a `(T, D)` tensor to `(max_len, D)` and return `(seq, valid_mask)`."""
    t_len, feat_dim = arr.shape
    out = np.zeros((max_len, feat_dim), dtype=np.float32)
    mask = np.zeros(max_len, dtype=bool)

    if t_len == 0:
        mask[0] = True
        return out, mask

    if t_len <= max_len:
        out[:t_len] = arr
        mask[:t_len] = True
        return out, mask

    if mode == "repo_hop":
        hop = max(int(t_len / max_len), 1)
        picked = arr[0:t_len:hop][:max_len]
    else:
        idx = np.linspace(0, t_len - 1, num=max_len).round().astype(int)
        picked = arr[idx]

    n_valid = len(picked)
    out[:n_valid] = picked
    mask[:n_valid] = True
    return out, mask


def load_marlin_split(
    root: Path,
    split: str,
    max_len: int,
    sample_mode: str,
    expected_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, int]]:
    """Load valid 4-class MARLIN sequences and metadata for a single dataset split."""
    mdir_name, label_cands = SPLITS[split]
    lpath = resolve_label_file(root, label_cands)
    df_raw = pd.read_excel(lpath) if lpath.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(lpath)
    clip_col, label_col = detect_columns(df_raw)

    mdir = root / mdir_name
    if not mdir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục MARLIN: {mdir}")
    marlin_map = {
        p.name: p
        for p in tqdm(
            mdir.iterdir(),
            desc=f"Quét MARLIN {split}",
            mininterval=0.5,
            dynamic_ncols=False,
            ncols=100,
        )
        if p.is_file() and p.suffix == ".pt"
    }

    stats = {
        "raw_rows": int(len(df_raw)),
        "skipped_non_4class": 0,
        "skipped_missing_file": 0,
        "skipped_corrupt_or_dim": 0,
        "sanitized_nan_inf": 0,
        "loaded": 0,
    }

    xs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    ys: list[int] = []
    meta_rows: list[dict[str, Any]] = []

    for _, row in tqdm(
        df_raw.iterrows(),
        total=len(df_raw),
        desc=f"Nạp tensor {split}",
        mininterval=0.5,
        dynamic_ncols=False,
        ncols=100,
    ):
        if pd.isna(row[clip_col]) or pd.isna(row[label_col]):
            stats["skipped_non_4class"] += 1
            continue
        chunk = str(row[clip_col]).strip()
        raw_lbl = str(row[label_col]).strip()
        key = re.sub(r"[\s_]+", "-", raw_lbl.lower())
        if key not in CANONICAL_LABELS:
            stats["skipped_non_4class"] += 1
            continue
        canon_name, y_id = CANONICAL_LABELS[key]

        mpath = match_marlin_file(chunk, marlin_map)
        if mpath is None:
            stats["skipped_missing_file"] += 1
            continue

        tensor = safe_torch_load_tensor(mpath)
        if tensor is None or tensor.numel() == 0:
            stats["skipped_corrupt_or_dim"] += 1
            continue
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)

        if expected_dim is None:
            expected_dim = int(tensor.shape[1])
        if int(tensor.shape[1]) != expected_dim or int(tensor.shape[0]) == 0:
            stats["skipped_corrupt_or_dim"] += 1
            continue

        arr = tensor.numpy().astype(np.float32, copy=False)
        if not np.isfinite(arr).all():
            stats["sanitized_nan_inf"] += 1
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        seq, mask = resample_sequence(arr, max_len=max_len, mode=sample_mode)
        xs.append(seq)
        masks.append(mask)
        ys.append(y_id)
        meta_rows.append(
            {
                "split": split,
                "chunk": chunk,
                "subject": parse_subject(chunk),
                "label": canon_name,
                "y_true": y_id,
                "orig_seq_len": int(arr.shape[0]),
            }
        )
        stats["loaded"] += 1

    if not xs:
        raise RuntimeError(f"Không nạp được mẫu MARLIN hợp lệ nào cho tập {split} tại {root}")

    return (
        np.stack(xs, axis=0),
        np.stack(masks, axis=0),
        np.array(ys, dtype=np.int64),
        pd.DataFrame(meta_rows),
        stats,
    )


def apply_feature_scaler(
    x_train: np.ndarray,
    m_train: np.ndarray,
    x_val: np.ndarray,
    m_val: np.ndarray,
    x_test: np.ndarray,
    m_test: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """Fit scaler ONLY on valid Train tokens, transform splits, and re-zero padded tokens."""
    if mode == "none":
        return x_train, x_val, x_test, None

    scaler = RobustScaler() if mode == "robust" else StandardScaler()
    valid_train_tokens = x_train[m_train]
    scaler.fit(valid_train_tokens)

    def _transform_keep_pad(x: np.ndarray, m: np.ndarray) -> np.ndarray:
        n, l, d = x.shape
        out = scaler.transform(x.reshape(-1, d)).reshape(n, l, d).astype(np.float32)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        out[~m] = 0.0
        return out

    x_tr = _transform_keep_pad(x_train, m_train)
    x_va = _transform_keep_pad(x_val, m_val)
    x_te = _transform_keep_pad(x_test, m_test)

    scaler_state = {
        "mode": mode,
        "center": getattr(scaler, "center_", getattr(scaler, "mean_", None)),
        "scale": getattr(scaler, "scale_", None),
    }
    return x_tr, x_va, x_te, scaler_state


class LearnedPositionalEncoding(nn.Module):
    """Learned positional embedding added strictly to valid (non-padded) timesteps."""

    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device)
        out = x + self.pos_emb(positions).unsqueeze(0)
        return out * valid_mask.unsqueeze(-1).float()


def masked_pool(x: torch.Tensor, valid_mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Pool sequence `(B, L, D)` over valid tokens only (`max` or `mean`)."""
    if mode == "mean":
        denom = valid_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
        return (x * valid_mask.unsqueeze(-1).float()).sum(dim=1) / denom
    neg_val = torch.finfo(x.dtype).min / 2.0
    masked = x.masked_fill(~valid_mask.unsqueeze(-1), neg_val)
    return masked.max(dim=1).values


def safe_pad_mask(valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure at least one valid token per sequence so attention softmax never returns NaN."""
    fixed_valid = valid_mask.clone()
    all_invalid = ~fixed_valid.any(dim=1)
    if all_invalid.any():
        fixed_valid[all_invalid, 0] = True
    return fixed_valid, ~fixed_valid


class MarlinRepoExactTransformer(nn.Module):
    """1-layer Transformer matching the actual `build_model()` implementation in `train.py`."""

    def __init__(
        self,
        in_dim: int = 1024,
        max_len: int = 9,
        n_classes: int = 4,
        num_heads: int = 8,
        ff_dim: int = 256,
        dropout: float = 0.3,
        mlp_dropout: float = 0.5,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.pos_enc = LearnedPositionalEncoding(max_len, in_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=in_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        valid_mask, pad_mask = safe_pad_mask(valid_mask)
        h = self.pos_enc(x, valid_mask)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        pooled = masked_pool(h, valid_mask, self.pooling)
        return self.head(pooled)


class MarlinPaper4BlockTransformer(nn.Module):
    """4-block projected Transformer (`d_model=256`, 8 heads) matching Table 2 specification."""

    def __init__(
        self,
        in_dim: int = 1024,
        d_model: int = 256,
        max_len: int = 9,
        n_classes: int = 4,
        num_layers: int = 4,
        num_heads: int = 8,
        ff_dim: int = 512,
        dropout: float = 0.3,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(0.2),
        )
        self.pos_enc = LearnedPositionalEncoding(max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        valid_mask, pad_mask = safe_pad_mask(valid_mask)
        h = self.input_proj(x) * valid_mask.unsqueeze(-1).float()
        h = self.pos_enc(h, valid_mask)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        pooled = masked_pool(h, valid_mask, self.pooling)
        return self.head(pooled)


def build_marlin_model(args: argparse.Namespace, in_dim: int) -> nn.Module:
    """Instantiate the selected MARLIN Transformer architecture."""
    if args.arch == "repo_exact":
        ff_dim = args.ff_dim if args.ff_dim > 0 else 256
        return MarlinRepoExactTransformer(
            in_dim=in_dim,
            max_len=args.max_len,
            n_classes=4,
            num_heads=8,
            ff_dim=ff_dim,
            dropout=0.3,
            mlp_dropout=0.5,
            pooling=args.pooling,
        )
    ff_dim = args.ff_dim if args.ff_dim > 0 else 512
    return MarlinPaper4BlockTransformer(
        in_dim=in_dim,
        d_model=256,
        max_len=args.max_len,
        n_classes=4,
        num_layers=4,
        num_heads=8,
        ff_dim=ff_dim,
        dropout=0.3,
        pooling=args.pooling,
    )


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[in_bin].mean()) - float(conf[in_bin].mean()))
    return float(ece)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, UAR, QWK, MAE (argmax & expected), ECE, and confusion matrix."""
    preds = probs.argmax(axis=1)
    acc = float((preds == y_true).mean() * 100.0)
    macro_f1 = float(f1_score(y_true, preds, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    uar = float(recall_score(y_true, preds, labels=[0, 1, 2, 3], average="macro", zero_division=0))

    try:
        qwk = float(cohen_kappa_score(y_true, preds, labels=[0, 1, 2, 3], weights="quadratic"))
        if np.isnan(qwk):
            qwk = 0.0
    except Exception:
        qwk = 0.0

    mae_argmax = float(np.abs(preds - y_true).mean())
    expected = (probs * np.arange(4, dtype=np.float64)[None, :]).sum(axis=1)
    mae_expected = float(np.abs(expected - y_true).mean())
    ece = compute_ece(y_true, probs, n_bins=15)

    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2, 3])
    report = classification_report(
        y_true,
        preds,
        labels=[0, 1, 2, 3],
        target_names=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "uar": uar,
        "qwk": qwk,
        "mae_argmax": mae_argmax,
        "mae_expected": mae_expected,
        "ece": ece,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


@torch.no_grad()
def predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference over a DataLoader and return `(y_true, probs, mean_ce_loss)`."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    total_loss = 0.0
    total_n = 0
    for xb, mb, yb in loader:
        xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
        logits = model(xb, mb)
        loss = F.cross_entropy(logits, yb)
        probs = F.softmax(logits, dim=-1)
        bs = int(yb.size(0))
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_probs.append(probs.cpu().numpy())
        all_y.append(yb.cpu().numpy())
    return np.concatenate(all_y), np.concatenate(all_probs), total_loss / max(total_n, 1)


def save_confusion_matrix_png(cm: np.ndarray, title: str, out_path: Path) -> None:
    """Plot and save a labeled 4x4 confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(LABEL_ORDER, rotation=25, ha="right")
    ax.set_yticklabels(LABEL_ORDER)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title)

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(4):
        for j in range(4):
            pct = (100.0 * cm[i, j] / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_training_curves(hist_df: pd.DataFrame, out_path: Path) -> None:
    """Save loss, accuracy, and Macro-F1/QWK training curves."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(hist_df["epoch"], hist_df["val_acc"], label="Val Acc (%)")
    axes[1].set_title("Validation Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(hist_df["epoch"], hist_df["val_macro_f1"], label="Val Macro-F1")
    axes[2].plot(hist_df["epoch"], hist_df["val_qwk"], label="Val QWK")
    axes[2].set_title("Validation Macro-F1 & QWK")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_predictions_csv(meta_df: pd.DataFrame, probs: np.ndarray, out_path: Path) -> None:
    """Save sample-level predicted probabilities and ordinal expectations."""
    df = meta_df.copy()
    preds = probs.argmax(axis=1)
    df["y_pred"] = preds
    df["pred_label"] = [LABEL_ORDER[int(i)] for i in preds]
    df["correct"] = (preds == df["y_true"].to_numpy()).astype(int)
    df["confidence"] = probs.max(axis=1)
    df["expected_score"] = (probs * np.arange(4, dtype=np.float64)[None, :]).sum(axis=1)
    for k in range(4):
        df[f"p_{k}"] = probs[:, k]
    df.to_csv(out_path, index=False)


def format_metric_summary(name: str, m: dict[str, Any]) -> str:
    """Format the 6 evaluation metrics into a compact summary string."""
    return (
        f"[{name}] Acc={m['accuracy']:.2f}% | Macro-F1={m['macro_f1']:.4f} | "
        f"UAR={m['uar']:.4f} | QWK={m['qwk']:.4f} | "
        f"MAE(arg/exp)={m['mae_argmax']:.4f}/{m['mae_expected']:.4f} | ECE={m['ece']:.4f}"
    )


def load_or_cache_marlin_splits(
    data_root: Path,
    max_len: int,
    sample_mode: str,
    cache_path: Path | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, int]]]:
    """Load pre-resampled MARLIN Train/Validation/Test splits with optional disk cache."""
    if cache_path is not None and cache_path.is_file():
        try:
            try:
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            except TypeError:
                cached = torch.load(cache_path, map_location="cpu")
            if (
                isinstance(cached, dict)
                and cached.get("max_len") == max_len
                and cached.get("sample_mode") == sample_mode
                and all(s in cached.get("splits", {}) for s in ("Train", "Validation", "Test"))
            ):
                print(f"Đã nạp nhanh MARLIN từ cache: {cache_path}")
                out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, int]]] = {}
                for s in ("Train", "Validation", "Test"):
                    sp = cached["splits"][s]
                    out[s] = (
                        sp["x"].numpy(),
                        sp["mask"].numpy(),
                        sp["y"].numpy(),
                        pd.DataFrame(sp["meta"]),
                        dict(sp["stats"]),
                    )
                return out
            print(f"[warn] Cache {cache_path} không khớp cấu hình (max_len={max_len}, mode={sample_mode}), đang đọc lại...")
        except Exception as exc:
            print(f"[warn] Không đọc được cache {cache_path} ({type(exc).__name__}), đang đọc lại từ đĩa...")

    x_tr, m_tr, y_tr, meta_tr, stats_tr = load_marlin_split(data_root, "Train", max_len, sample_mode)
    in_dim = int(x_tr.shape[-1])
    x_va, m_va, y_va, meta_va, stats_va = load_marlin_split(
        data_root, "Validation", max_len, sample_mode, expected_dim=in_dim
    )
    x_te, m_te, y_te, meta_te, stats_te = load_marlin_split(
        data_root, "Test", max_len, sample_mode, expected_dim=in_dim
    )

    loaded = {
        "Train": (x_tr, m_tr, y_tr, meta_tr, stats_tr),
        "Validation": (x_va, m_va, y_va, meta_va, stats_va),
        "Test": (x_te, m_te, y_te, meta_te, stats_te),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_len": max_len,
            "sample_mode": sample_mode,
            "splits": {
                s: {
                    "x": torch.from_numpy(x),
                    "mask": torch.from_numpy(m),
                    "y": torch.from_numpy(y),
                    "meta": meta_df.to_dict(orient="list"),
                    "stats": st,
                }
                for s, (x, m, y, meta_df, st) in loaded.items()
            },
        }
        torch.save(payload, cache_path)
        print(f"Đã lưu cache MARLIN tại: {cache_path}")

    return loaded


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI or programmatic arguments for MARLIN baseline training."""
    ap = argparse.ArgumentParser(description="Huấn luyện PyTorch MARLIN + Transformer trên EngageNet")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_KAGGLE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=default_out_dir())
    ap.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="File .pt lưu cache tensor Train/Val/Test đã lấy mẫu để chạy lại trong ~2 giây",
    )
    ap.add_argument("--arch", choices=("repo_exact", "paper_4block"), default="repo_exact")
    ap.add_argument("--max-len", type=int, default=9)
    ap.add_argument("--sample-mode", choices=("uniform", "repo_hop"), default="uniform")
    ap.add_argument("--pooling", choices=("max", "mean"), default="max")
    ap.add_argument(
        "--ff-dim",
        type=int,
        default=0,
        help="Chiều ẩn FFN (0 = mặc định 256 cho repo_exact / 512 cho paper_4block; truyền 8 để test giống train.py)",
    )
    ap.add_argument("--scale", choices=("robust", "standard", "none"), default="robust")
    ap.add_argument("--use-class-weight", action="store_true")
    ap.add_argument("--select-metric", choices=("val_acc", "val_macro_f1", "val_qwk"), default="val_acc")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args, _unknown = ap.parse_known_args(argv)
    return args


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute strict Train -> Validation -> Test MARLIN training and return summary metrics."""
    set_seed(args.seed)
    device = get_device()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Thiết bị: {device} | Kiến trúc: {args.arch} | Out: {out_dir.resolve()}")

    splits = load_or_cache_marlin_splits(
        data_root=args.data_root,
        max_len=args.max_len,
        sample_mode=args.sample_mode,
        cache_path=args.cache_path,
    )
    x_tr, m_tr, y_tr, meta_tr, stats_tr = splits["Train"]
    x_va, m_va, y_va, meta_va, stats_va = splits["Validation"]
    x_te, m_te, y_te, meta_te, stats_te = splits["Test"]
    in_dim = int(x_tr.shape[-1])

    print("Thống kê nạp dữ liệu:")
    for s_name, st in (("Train", stats_tr), ("Validation", stats_va), ("Test", stats_te)):
        print(f"  - {s_name}: {st}")

    x_tr, x_va, x_te, scaler_state = apply_feature_scaler(
        x_tr, m_tr, x_va, m_va, x_te, m_te, mode=args.scale
    )

    train_ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(m_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(x_va), torch.from_numpy(m_va), torch.from_numpy(y_va))
    test_ds = TensorDataset(torch.from_numpy(x_te), torch.from_numpy(m_te), torch.from_numpy(y_te))

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=max(args.batch_size, 64), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=max(args.batch_size, 64), shuffle=False)

    model = build_marlin_model(args, in_dim=in_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Tổng tham số huấn luyện: {n_params:,} | max_len={args.max_len}, D={in_dim}")

    class_weights_t = None
    if args.use_class_weight:
        counts = np.bincount(y_tr, minlength=4).astype(np.float64)
        weights = np.where(counts > 0, len(y_tr) / (4.0 * np.maximum(counts, 1.0)), 0.0)
        class_weights_t = torch.tensor(weights, dtype=torch.float32, device=device)
        print(f"Bật class_weight: {np.round(weights, 4).tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    ckpt_path = out_dir / "best_model.pt"

    epoch_bar = tqdm(
        range(1, args.epochs + 1),
        desc=f"Train {args.arch}",
        mininterval=0.5,
        dynamic_ncols=False,
        ncols=100,
    )
    for epoch in epoch_bar:
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0

        for xb, mb, yb in train_loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, mb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = int(yb.size(0))
            running_loss += float(loss.item()) * bs
            running_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            seen += bs

        train_loss = running_loss / max(seen, 1)
        train_acc = 100.0 * running_correct / max(seen, 1)
        y_va_true, probs_va, val_loss = predict_probs(model, val_loader, device)
        val_m = compute_metrics(y_va_true, probs_va)

        score_map = {
            "val_acc": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_qwk": val_m["qwk"],
        }
        cur_score = float(score_map[args.select_metric])

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "val_uar": val_m["uar"],
                "val_qwk": val_m["qwk"],
                "val_mae_expected": val_m["mae_expected"],
                "val_ece": val_m["ece"],
            }
        )

        if cur_score > best_score:
            best_score = cur_score
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "select_metric": args.select_metric,
                    "in_dim": in_dim,
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    "scaler_state": scaler_state,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        epoch_bar.set_postfix(
            loss=f"{train_loss:.3f}",
            tr_acc=f"{train_acc:.1f}%",
            val_acc=f"{val_m['accuracy']:.2f}%",
            val_f1=f"{val_m['macro_f1']:.3f}",
            best=f"{best_score:.2f}@{best_epoch}",
            refresh=False,
        )

        if epochs_no_improve >= args.patience:
            tqdm.write(f"Dừng sớm tại epoch {epoch} (không cải thiện sau {args.patience} epoch).")
            break

    # Đánh giá cuối cùng trên best checkpoint (Validation & Test tách bạch)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    y_va_true, probs_va, _ = predict_probs(model, val_loader, device)
    y_te_true, probs_te, _ = predict_probs(model, test_loader, device)
    val_metrics = compute_metrics(y_va_true, probs_va)
    test_metrics = compute_metrics(y_te_true, probs_te)

    print(f"\n=== KẾT QUẢ BEST CHECKPOINT (Epoch {best_epoch}, chọn theo {args.select_metric}) ===")
    print(format_metric_summary("Validation", val_metrics))
    print(format_metric_summary("Test", test_metrics))

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "history.csv", index=False)
    save_predictions_csv(meta_va, probs_va, out_dir / "val_predictions.csv")
    save_predictions_csv(meta_te, probs_te, out_dir / "test_predictions.csv")
    save_confusion_matrix_png(
        np.array(val_metrics["confusion_matrix"]),
        f"Validation Confusion Matrix ({args.arch}, ep={best_epoch})",
        out_dir / "confusion_matrix_val.png",
    )
    save_confusion_matrix_png(
        np.array(test_metrics["confusion_matrix"]),
        f"Test Confusion Matrix ({args.arch}, ep={best_epoch})",
        out_dir / "confusion_matrix_test.png",
    )
    save_training_curves(hist_df, out_dir / "training_curves.png")

    summary = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": str(device),
        "trainable_params": n_params,
        "split_stats": {"Train": stats_tr, "Validation": stats_va, "Test": stats_te},
        "best_epoch": best_epoch,
        "best_select_score": best_score,
        "validation": val_metrics,
        "test": test_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu checkpoint, metrics.json, CSV dự đoán và biểu đồ tại: {out_dir.resolve()}")
    return summary


def main(argv: list[str] | None = None) -> None:
    run_training(parse_args(argv))


if __name__ == "__main__":
    main()
