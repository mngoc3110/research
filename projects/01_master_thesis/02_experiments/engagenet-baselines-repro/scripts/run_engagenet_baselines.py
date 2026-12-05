"""Bộ thực nghiệm đầy đủ các Baseline trong bài báo EngageNet (Singh et al., ACM ICMI '23, Table 2–5).

Hỗ trợ 3 bộ thí nghiệm trên cùng giao thức nghiêm ngặt Subject-Independent (Train -> Val -> Test):
  - `marlin`: Chạy toàn bộ 5 kiến trúc (LSTM, CNN-LSTM, TCN, Transformer 1-block, Transformer 4-block)
              trên đặc trưng MARLIN có sẵn trên Kaggle.
  - `openface`: Chạy đủ 18 tổ hợp kiến trúc × đặc trưng (G, HP, AU, G+HP, G+AU, HP+AU, G+HP+AU)
                khớp Table 3 & Table 4 (yêu cầu thư mục CSV trích từ OpenFace 2.0).
  - `fusion`: Chạy Transformer Fusion 2 nhánh (OpenFace G+HP+AU + MARLIN) khớp Table 5.

Gọi trực tiếp trong Kaggle Notebook (khuyến nghị để thanh tiến trình chạy 1 dòng ngang mượt):
    from scripts.run_engagenet_baselines import run_baseline_suite
    df = run_baseline_suite(suite="marlin", cache_dir="/kaggle/working/cache")

Hoặc chạy qua CLI:
    python scripts/run_engagenet_baselines.py --suite marlin --cache-dir /kaggle/working/cache
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

try:
    from scripts import train_marlin_baseline as tmb
except ImportError:
    import train_marlin_baseline as tmb

GAZE_COLS = (
    "gaze_0_x",
    "gaze_0_y",
    "gaze_0_z",
    "gaze_1_x",
    "gaze_1_y",
    "gaze_1_z",
    "gaze_angle_x",
    "gaze_angle_y",
)
POSE_COLS = ("pose_Tx", "pose_Ty", "pose_Tz", "pose_Rx", "pose_Ry", "pose_Rz")
AU_COL_RE = re.compile(r"^AU(\d+)_([rc])$")

# Tổng số chiều sau khi tính [mean, std] trên từng segment: G=16, HP=12, AU=70 -> 98
OPENFACE_SLICES: dict[str, slice | list[int]] = {
    "G": slice(0, 16),
    "HP": slice(16, 28),
    "AU": slice(28, 98),
    "G+HP": slice(0, 28),
    "HP+AU": slice(16, 98),
    "G+AU": list(range(0, 16)) + list(range(28, 98)),
    "G+HP+AU": slice(0, 98),
}

# Bảng thực nghiệm khớp Table 3, 4, 5 trong bài EngageNet (ICMI '23)
TABLE3_LSTM_COMBOS = ("G", "HP", "AU", "G+HP", "G+HP+AU")
TABLE3_CNNLSTM_COMBOS = ("G", "HP", "AU", "G+AU", "HP+AU", "G+HP+AU")
TABLE3_TCN_COMBOS = ("G", "HP", "AU", "G+HP+AU")
TABLE4_TRANS_COMBOS = ("G", "G+HP", "G+HP+AU")
MARLIN_MODELS = ("lstm", "cnn_lstm", "tcn", "transformer_repo", "transformer_4block")

OPENFACE_SPLIT_DIRS: dict[str, tuple[str, ...]] = {
    "Train": ("OpenFace_Train", "Train", "train"),
    "Validation": ("OpenFace_Validation", "Validation", "validation", "val"),
    "Test": ("OpenFace_Test", "Test", "test"),
}


def default_suite_out_dir() -> Path:
    """Return `/kaggle/working/engagenet_baselines_suite` on Kaggle, else local outputs path."""
    kaggle_work = Path("/kaggle/working")
    if kaggle_work.is_dir():
        return kaggle_work / "engagenet_baselines_suite"
    return Path("outputs/engagenet_baselines_suite")


def slice_openface_features(x: np.ndarray, combo: str) -> np.ndarray:
    """Select feature subset (`G`, `HP`, `AU`, or combinations) from 98-d OpenFace tensor."""
    if combo not in OPENFACE_SLICES:
        raise ValueError(f"Tổ hợp đặc trưng OpenFace không hợp lệ: {combo}")
    sel = OPENFACE_SLICES[combo]
    return x[:, :, sel].copy()


def _resolve_openface_split_dir(openface_root: Path, split: str) -> Path:
    for cand in OPENFACE_SPLIT_DIRS[split]:
        p = openface_root / cand
        if p.is_dir():
            return p
    raise FileNotFoundError(
        f"Không tìm thấy thư mục OpenFace cho tập {split} trong {openface_root} "
        f"(thử {OPENFACE_SPLIT_DIRS[split]})."
    )


def _match_openface_csv(chunk: str, csv_map: dict[str, Path]) -> Path | None:
    stem = Path(chunk).stem
    for name in (f"{stem}.csv", f"{chunk}.csv", f"{stem}.mp4.csv"):
        if name in csv_map:
            return csv_map[name]
    return None


def _extract_segment_stats(df: pd.DataFrame, au_cols: list[str], n_segments: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute `[mean, std]` per temporal segment for `[G (16), HP (12), AU (70)]` -> `(n_segments, 98)`."""
    used_fallback = False
    if "confidence" in df.columns:
        conf = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
        high = df.loc[conf > 0.95]
        if len(high) == 0:
            used_fallback = True
            valid_df = df.loc[conf > 0.0] if (conf > 0.0).any() else df
        else:
            valid_df = high
    else:
        valid_df = df

    req_cols = list(GAZE_COLS) + list(POSE_COLS) + au_cols
    missing_cols = [c for c in req_cols if c not in valid_df.columns]
    if missing_cols:
        raise ValueError(f"CSV OpenFace thiếu cột chuẩn: {missing_cols[:5]}...")

    arr = valid_df[req_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    out = np.zeros((n_segments, len(req_cols) * 2), dtype=np.float32)
    mask = np.zeros(n_segments, dtype=bool)
    n_rows = len(arr)

    if n_rows == 0:
        mask[0] = True
        return out, mask, True

    g_end = len(GAZE_COLS)
    p_end = g_end + len(POSE_COLS)

    def _chunk_stat(seg: np.ndarray) -> np.ndarray:
        m_g = seg[:, :g_end].mean(axis=0)
        s_g = seg[:, :g_end].std(axis=0)
        m_p = seg[:, g_end:p_end].mean(axis=0)
        s_p = seg[:, g_end:p_end].std(axis=0)
        m_a = seg[:, p_end:].mean(axis=0)
        s_a = seg[:, p_end:].std(axis=0)
        return np.concatenate([m_g, s_g, m_p, s_p, m_a, s_a], axis=0)

    if n_rows >= n_segments:
        for idx, seg in enumerate(np.array_split(arr, n_segments, axis=0)):
            out[idx] = _chunk_stat(seg)
            mask[idx] = True
    else:
        for idx in range(n_rows):
            out[idx] = _chunk_stat(arr[idx : idx + 1])
            mask[idx] = True

    return out, mask, used_fallback


def _detect_au_columns(columns: list[str]) -> list[str]:
    """Find and deterministically order OpenFace AU columns (`*_r` then `*_c`)."""
    parsed: list[tuple[int, int, str]] = []
    for c in columns:
        m = AU_COL_RE.match(c)
        if m:
            au_num = int(m.group(1))
            kind_order = 0 if m.group(2) == "r" else 1
            parsed.append((kind_order, au_num, c))
    parsed.sort()
    return [c for _, _, c in parsed]


def load_openface_split(
    data_root: Path, openface_root: Path, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, int]]:
    """Load OpenFace CSVs for one split into BOTH 10-segment and 20-segment 98-d arrays."""
    _, label_cands = tmb.SPLITS[split]
    lpath = tmb.resolve_label_file(data_root, label_cands)
    df_raw = pd.read_excel(lpath) if lpath.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(lpath)
    clip_col, label_col = tmb.detect_columns(df_raw)

    of_dir = _resolve_openface_split_dir(openface_root, split)
    csv_map = {
        p.name: p
        for p in tqdm(
            of_dir.iterdir(),
            desc=f"Quét OpenFace {split}",
            mininterval=0.5,
            dynamic_ncols=False,
            ncols=100,
        )
        if p.is_file() and p.suffix.lower() == ".csv"
    }

    stats = {
        "raw_rows": int(len(df_raw)),
        "skipped_non_4class": 0,
        "skipped_missing_csv": 0,
        "skipped_corrupt_csv": 0,
        "low_conf_fallback": 0,
        "loaded": 0,
    }

    x10_list: list[np.ndarray] = []
    m10_list: list[np.ndarray] = []
    x20_list: list[np.ndarray] = []
    m20_list: list[np.ndarray] = []
    ys: list[int] = []
    meta_rows: list[dict[str, Any]] = []
    au_cols: list[str] | None = None

    for _, row in tqdm(
        df_raw.iterrows(),
        total=len(df_raw),
        desc=f"Nạp OpenFace {split}",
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
        if key not in tmb.CANONICAL_LABELS:
            stats["skipped_non_4class"] += 1
            continue
        canon_name, y_id = tmb.CANONICAL_LABELS[key]

        cpath = _match_openface_csv(chunk, csv_map)
        if cpath is None:
            stats["skipped_missing_csv"] += 1
            continue

        try:
            df_of = pd.read_csv(cpath)
        except Exception:
            stats["skipped_corrupt_csv"] += 1
            continue

        df_of.columns = [str(c).strip() for c in df_of.columns]
        if au_cols is None:
            au_cols = _detect_au_columns(list(df_of.columns))
            if not au_cols:
                raise ValueError(f"Không tìm thấy cột AUxx_r/c trong {cpath}")

        try:
            s10, mk10, fb10 = _extract_segment_stats(df_of, au_cols, n_segments=10)
            s20, mk20, fb20 = _extract_segment_stats(df_of, au_cols, n_segments=20)
        except Exception:
            stats["skipped_corrupt_csv"] += 1
            continue

        if fb10 or fb20:
            stats["low_conf_fallback"] += 1

        x10_list.append(s10)
        m10_list.append(mk10)
        x20_list.append(s20)
        m20_list.append(mk20)
        ys.append(y_id)
        meta_rows.append(
            {
                "split": split,
                "chunk": chunk,
                "subject": tmb.parse_subject(chunk),
                "label": canon_name,
                "y_true": y_id,
                "orig_seq_len": int(len(df_of)),
            }
        )
        stats["loaded"] += 1

    if not x10_list:
        raise RuntimeError(f"Không nạp được file CSV OpenFace hợp lệ nào cho tập {split} tại {of_dir}")

    return (
        np.stack(x10_list, axis=0),
        np.stack(m10_list, axis=0),
        np.stack(x20_list, axis=0),
        np.stack(m20_list, axis=0),
        np.array(ys, dtype=np.int64),
        pd.DataFrame(meta_rows),
        stats,
    )


def load_or_cache_openface_splits(
    data_root: Path, openface_root: Path, cache_path: Path | None = None
) -> dict[str, dict[str, Any]]:
    """Load and optionally cache 10-seg and 20-seg OpenFace tensors across Train/Val/Test."""
    if cache_path is not None and cache_path.is_file():
        try:
            try:
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            except TypeError:
                cached = torch.load(cache_path, map_location="cpu")
            if isinstance(cached, dict) and all(s in cached.get("splits", {}) for s in ("Train", "Validation", "Test")):
                print(f"Đã nạp nhanh OpenFace từ cache: {cache_path}")
                out: dict[str, dict[str, Any]] = {}
                for s in ("Train", "Validation", "Test"):
                    sp = cached["splits"][s]
                    out[s] = {
                        "x10": sp["x10"].numpy(),
                        "m10": sp["m10"].numpy(),
                        "x20": sp["x20"].numpy(),
                        "m20": sp["m20"].numpy(),
                        "y": sp["y"].numpy(),
                        "meta": pd.DataFrame(sp["meta"]),
                        "stats": dict(sp["stats"]),
                    }
                return out
        except Exception as exc:
            print(f"[warn] Không đọc được cache OpenFace ({type(exc).__name__}), đang nạp lại từ CSV...")

    loaded: dict[str, dict[str, Any]] = {}
    for s in ("Train", "Validation", "Test"):
        x10, m10, x20, m20, y, meta_df, st = load_openface_split(data_root, openface_root, s)
        loaded[s] = {
            "x10": x10,
            "m10": m10,
            "x20": x20,
            "m20": m20,
            "y": y,
            "meta": meta_df,
            "stats": st,
        }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "splits": {
                s: {
                    "x10": torch.from_numpy(v["x10"]),
                    "m10": torch.from_numpy(v["m10"]),
                    "x20": torch.from_numpy(v["x20"]),
                    "m20": torch.from_numpy(v["m20"]),
                    "y": torch.from_numpy(v["y"]),
                    "meta": v["meta"].to_dict(orient="list"),
                    "stats": v["stats"],
                }
                for s, v in loaded.items()
            }
        }
        torch.save(payload, cache_path)
        print(f"Đã lưu cache OpenFace tại: {cache_path}")

    return loaded


class EngageLSTM(nn.Module):
    """2-layer LSTM baseline (`[256, 128] -> Dropout(0.5) -> FC[128, 64, 4]`, Table 2)."""

    def __init__(self, in_dim: int, seq_len: int, n_classes: int = 4) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(in_dim, 256, batch_first=True)
        self.lstm2 = nn.LSTM(256, 128, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Sequential(
            nn.Linear(seq_len * 128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        w = valid_mask.unsqueeze(-1).float()
        h, _ = self.lstm1(x * w)
        h, _ = self.lstm2(h * w)
        h = self.drop(h * w)
        return self.head(h.reshape(h.size(0), -1))


class EngageCNNLSTM(nn.Module):
    """2xConv1D + MaxPool + 2xLSTM baseline (`Filters [128,64], Pool 4, LSTM [128,64]`, Table 2)."""

    def __init__(self, in_dim: int, seq_len: int, n_classes: int = 4) -> None:
        super().__init__()
        self.k = min(8, seq_len)
        self.pad_l = (self.k - 1) // 2
        self.pad_r = (self.k - 1) - self.pad_l
        self.pool_k = min(4, max(1, seq_len // 2))
        l_out = max(1, seq_len // self.pool_k)

        self.conv1 = nn.Conv1d(in_dim, 128, kernel_size=self.k)
        self.conv2 = nn.Conv1d(128, 64, kernel_size=self.k)
        self.pool = nn.MaxPool1d(kernel_size=self.pool_k, stride=self.pool_k)
        self.lstm1 = nn.LSTM(64, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(l_out * 64, n_classes)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        h = (x * valid_mask.unsqueeze(-1).float()).transpose(1, 2)  # (B, D, L)
        h = F.relu(self.conv1(F.pad(h, (self.pad_l, self.pad_r))))
        h = F.relu(self.conv2(F.pad(h, (self.pad_l, self.pad_r))))
        h = self.pool(h).transpose(1, 2)  # (B, L_out, 64)

        pm = self.pool(valid_mask.unsqueeze(1).float()).squeeze(1) > 0.5
        if (~pm.any(dim=1)).any():
            pm = pm.clone()
            pm[~pm.any(dim=1), 0] = True
        pw = pm.unsqueeze(-1).float()

        h, _ = self.lstm1(h * pw)
        h, _ = self.lstm2(h * pw)
        h = self.drop(h * pw)
        return self.fc(h.reshape(h.size(0), -1))


class _TCNBlock(nn.Module):
    """Single residual dilated causal Conv1D stack with dilations `[1, 2, 4, 8]`."""

    def __init__(self, in_ch: int, out_ch: int, dilations: tuple[int, ...] = (1, 2, 4, 8), dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.convs = nn.ModuleList(
            [nn.Conv1d(out_ch, out_ch, kernel_size=3, dilation=d) for d in dilations]
        )
        self.norms = nn.ModuleList([nn.BatchNorm1d(out_ch) for _ in dilations])
        self.dilations = dilations
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = self.proj(x)
        for conv, norm, d in zip(self.convs, self.norms, self.dilations):
            res = h
            out = F.pad(h, (2 * d, 0))
            out = self.drop(F.relu(norm(conv(out))))
            h = out + res
        return h


class EngageTCN(nn.Module):
    """2-stage TCN baseline (`Filters [24,24], Dilations [1,2,4,8], Dropout 0.5 -> FC[128,4]`, Table 2)."""

    def __init__(self, in_dim: int, seq_len: int, n_classes: int = 4) -> None:
        super().__init__()
        self.stage1 = _TCNBlock(in_dim, 24, dilations=(1, 2, 4, 8), dropout=0.2)
        self.stage2 = _TCNBlock(24, 24, dilations=(1, 2, 4, 8), dropout=0.2)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Sequential(
            nn.Linear(seq_len * 24, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        w = valid_mask.unsqueeze(-1).float()
        h = (x * w).transpose(1, 2)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.drop(h.transpose(1, 2) * w)
        return self.head(h.reshape(h.size(0), -1))


class TransformerBackbone(nn.Module):
    """Reusable Transformer encoder returning a pooled sequence vector `(B, d_model)`."""

    def __init__(
        self,
        in_dim: int,
        seq_len: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ff_dim: int = 512,
        dropout: float = 0.3,
        pooling: str = "max",
        project_input: bool = True,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.out_dim = d_model if project_input else in_dim
        self.proj = (
            nn.Sequential(nn.Linear(in_dim, self.out_dim), nn.LayerNorm(self.out_dim), nn.Dropout(0.2))
            if project_input
            else nn.Identity()
        )
        self.pos_enc = tmb.LearnedPositionalEncoding(seq_len, self.out_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.out_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(self.out_dim) if norm_first else None,
            enable_nested_tensor=False,
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        valid_mask, pad_mask = tmb.safe_pad_mask(valid_mask)
        h = self.proj(x) * valid_mask.unsqueeze(-1).float()
        h = self.pos_enc(h, valid_mask)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return tmb.masked_pool(h, valid_mask, self.pooling)


class EngageTransformerClassifier(nn.Module):
    """Single-stream Transformer classifier (`transformer_repo` or `transformer_4block`)."""

    def __init__(self, backbone: TransformerBackbone, mlp_dropout: float = 0.3, n_classes: int = 4) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(backbone.out_dim, 128),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x, valid_mask))


class EngageTransformerFusion(nn.Module):
    """Dual-branch Transformer Fusion matching Table 5 (`OpenFace G+HP+AU || MARLIN -> Concat -> MLP`)."""

    def __init__(
        self,
        in_dim_of: int,
        seq_len_of: int,
        in_dim_marlin: int,
        seq_len_marlin: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.3,
        n_classes: int = 4,
    ) -> None:
        super().__init__()
        self.of_branch = TransformerBackbone(
            in_dim=in_dim_of,
            seq_len=seq_len_of,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=nhead,
            ff_dim=512,
            dropout=dropout,
            pooling="max",
            project_input=True,
            norm_first=True,
        )
        self.marlin_branch = TransformerBackbone(
            in_dim=in_dim_marlin,
            seq_len=seq_len_marlin,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=nhead,
            ff_dim=512,
            dropout=dropout,
            pooling="max",
            project_input=True,
            norm_first=True,
        )
        fused_dim = self.of_branch.out_dim + self.marlin_branch.out_dim
        self.fusion_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(
        self,
        x_of: torch.Tensor,
        m_of: torch.Tensor,
        x_marlin: torch.Tensor,
        m_marlin: torch.Tensor,
    ) -> torch.Tensor:
        h_of = self.of_branch(x_of, m_of)
        h_m = self.marlin_branch(x_marlin, m_marlin)
        return self.fusion_head(torch.cat([h_of, h_m], dim=-1))


def build_single_model(arch: str, in_dim: int, seq_len: int) -> nn.Module:
    """Build any of the 5 single-stream baseline models."""
    if arch == "lstm":
        return EngageLSTM(in_dim=in_dim, seq_len=seq_len)
    if arch == "cnn_lstm":
        return EngageCNNLSTM(in_dim=in_dim, seq_len=seq_len)
    if arch == "tcn":
        return EngageTCN(in_dim=in_dim, seq_len=seq_len)
    if arch == "transformer_repo":
        # Repo gốc giữ in_dim nếu chia hết cho 8 (vd MARLIN=1024, G=16); nếu không chia hết thì chiếu về 256
        project = (in_dim % 8) != 0
        backbone = TransformerBackbone(
            in_dim=in_dim,
            seq_len=seq_len,
            d_model=256,
            num_layers=1,
            num_heads=8,
            ff_dim=256,
            dropout=0.3,
            pooling="max",
            project_input=project,
            norm_first=False,
        )
        return EngageTransformerClassifier(backbone, mlp_dropout=0.5)
    if arch == "transformer_4block":
        backbone = TransformerBackbone(
            in_dim=in_dim,
            seq_len=seq_len,
            d_model=256,
            num_layers=4,
            num_heads=8,
            ff_dim=512,
            dropout=0.3,
            pooling="max",
            project_input=True,
            norm_first=True,
        )
        return EngageTransformerClassifier(backbone, mlp_dropout=0.3)
    raise ValueError(f"Kiến trúc không hỗ trợ: {arch}")


def _forward_batch(model: nn.Module, batch: tuple[torch.Tensor, ...], device: torch.device, is_fusion: bool):
    if is_fusion:
        x_of, m_of, x_m, m_m, y = [t.to(device) for t in batch]
        return model(x_of, m_of, x_m, m_m), y
    x, m, y = [t.to(device) for t in batch]
    return model(x, m), y


@torch.no_grad()
def _eval_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, is_fusion: bool
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    tot_loss = 0.0
    tot_n = 0
    for batch in loader:
        logits, yb = _forward_batch(model, batch, device, is_fusion)
        loss = F.cross_entropy(logits, yb)
        probs = F.softmax(logits, dim=-1)
        bs = int(yb.size(0))
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        probs_all.append(probs.cpu().numpy())
        y_all.append(yb.cpu().numpy())
    return np.concatenate(y_all), np.concatenate(probs_all), tot_loss / max(tot_n, 1)


def train_and_eval_run(
    run_name: str,
    model: nn.Module,
    train_ds: TensorDataset,
    val_ds: TensorDataset | None,
    test_ds: TensorDataset,
    meta_val: pd.DataFrame | None,
    meta_test: pd.DataFrame,
    y_train: np.ndarray,
    out_dir: Path,
    device: torch.device,
    *,
    is_fusion: bool = False,
    use_class_weight: bool = False,
    select_metric: str = "val_acc",
    epochs: int = 100,
    patience: int = 25,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    fixed_epochs: int | None = None,
) -> dict[str, Any]:
    """Train one model cleanly (strict Val selection when `val_ds` provided, or fixed epochs for Train+Val)."""
    tmb.set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 64), shuffle=False) if val_ds is not None else None
    test_loader = DataLoader(test_ds, batch_size=max(batch_size, 64), shuffle=False)

    class_weights_t = None
    if use_class_weight:
        counts = np.bincount(y_train, minlength=4).astype(np.float64)
        weights = np.where(counts > 0, len(y_train) / (4.0 * np.maximum(counts, 1.0)), 0.0)
        class_weights_t = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_epochs = max(1, fixed_epochs) if fixed_epochs is not None else epochs
    ckpt_path = out_dir / "best_model.pt"
    best_score = -1.0
    best_epoch = 0
    no_imp = 0
    history: list[dict[str, Any]] = []

    epoch_bar = tqdm(
        range(1, n_epochs + 1),
        desc=run_name,
        mininterval=0.5,
        dynamic_ncols=False,
        ncols=100,
        leave=True,
    )
    for epoch in epoch_bar:
        model.train()
        running_loss = 0.0
        running_correct = 0
        seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, yb = _forward_batch(model, batch, device, is_fusion)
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

        if val_loader is not None and fixed_epochs is None:
            y_va_true, probs_va, val_loss = _eval_loader(model, val_loader, device, is_fusion)
            val_m = tmb.compute_metrics(y_va_true, probs_va)
            score_map = {
                "val_acc": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "val_qwk": val_m["qwk"],
            }
            cur_score = float(score_map[select_metric])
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
                no_imp = 0
                torch.save({"model_state_dict": model.state_dict(), "best_epoch": best_epoch}, ckpt_path)
            else:
                no_imp += 1

            epoch_bar.set_postfix(
                loss=f"{train_loss:.3f}",
                val_acc=f"{val_m['accuracy']:.2f}%",
                val_f1=f"{val_m['macro_f1']:.3f}",
                best=f"{best_score:.2f}@{best_epoch}",
                refresh=False,
            )
            if no_imp >= patience:
                break
        else:
            history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc})
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "best_epoch": best_epoch}, ckpt_path)
            epoch_bar.set_postfix(loss=f"{train_loss:.3f}", tr_acc=f"{train_acc:.1f}%", refresh=False)

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_metrics = None
    if val_loader is not None and meta_val is not None:
        y_va_true, probs_va, _ = _eval_loader(model, val_loader, device, is_fusion)
        val_metrics = tmb.compute_metrics(y_va_true, probs_va)
        tmb.save_predictions_csv(meta_val, probs_va, out_dir / "val_predictions.csv")
        tmb.save_confusion_matrix_png(
            np.array(val_metrics["confusion_matrix"]),
            f"Validation CM ({run_name}, ep={best_epoch})",
            out_dir / "confusion_matrix_val.png",
        )

    y_te_true, probs_te, _ = _eval_loader(model, test_loader, device, is_fusion)
    test_metrics = tmb.compute_metrics(y_te_true, probs_te)
    tmb.save_predictions_csv(meta_test, probs_te, out_dir / "test_predictions.csv")
    tmb.save_confusion_matrix_png(
        np.array(test_metrics["confusion_matrix"]),
        f"Test CM ({run_name}, ep={best_epoch})",
        out_dir / "confusion_matrix_test.png",
    )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "history.csv", index=False)
    if val_metrics is not None:
        tmb.save_training_curves(hist_df, out_dir / "training_curves.png")

    summary = {
        "run_name": run_name,
        "trainable_params": n_params,
        "best_epoch": best_epoch,
        "best_select_score": best_score if val_metrics is not None else None,
        "validation": val_metrics,
        "test": test_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _append_summary_rows(rows: list[dict[str, Any]], stream: str, arch: str, feat: str, protocol: str, summary: dict[str, Any]) -> None:
    for split_key, split_label in (("validation", "Validation"), ("test", "Test")):
        m = summary.get(split_key)
        if m is None:
            continue
        rows.append(
            {
                "stream": stream,
                "model": arch,
                "features": feat,
                "protocol": protocol,
                "split": split_label,
                "best_epoch": summary["best_epoch"],
                "params": summary["trainable_params"],
                "acc_pct": round(m["accuracy"], 2),
                "macro_f1": round(m["macro_f1"], 4),
                "uar": round(m["uar"], 4),
                "qwk": round(m["qwk"], 4),
                "mae_expected": round(m["mae_expected"], 4),
                "ece": round(m["ece"], 4),
            }
        )


def _align_fusion_split(
    marlin_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, int]],
    of_dict: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Inner-join MARLIN and OpenFace samples by exact `chunk` order within a split."""
    xm, mm, ym, meta_m, _ = marlin_tuple
    x_of20, m_of20, y_of, meta_of = of_dict["x20"], of_dict["m20"], of_dict["y"], of_dict["meta"]

    of_idx = {c: i for i, c in enumerate(meta_of["chunk"].tolist())}
    keep_m: list[int] = []
    keep_o: list[int] = []
    for i, c in enumerate(meta_m["chunk"].tolist()):
        j = of_idx.get(c)
        if j is not None:
            keep_m.append(i)
            keep_o.append(j)
    if not keep_m:
        raise RuntimeError("Không có clip nào khớp chung giữa MARLIN và OpenFace!")
    return (
        x_of20[keep_o],
        m_of20[keep_o],
        xm[keep_m],
        mm[keep_m],
        ym[keep_m],
        meta_m.iloc[keep_m].reset_index(drop=True),
    )


def run_baseline_suite(
    data_root: str | Path = tmb.DEFAULT_KAGGLE_ROOT,
    out_dir: str | Path | None = None,
    suite: str = "marlin",
    openface_root: str | Path | None = None,
    cache_dir: str | Path | None = None,
    models: list[str] | tuple[str, ...] | None = None,
    max_len_marlin: int = 9,
    sample_mode: str = "uniform",
    scale: str = "robust",
    use_class_weight: bool = False,
    select_metric: str = "val_acc",
    epochs: int = 100,
    patience: int = 25,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    include_trainval: bool = False,
) -> pd.DataFrame:
    """Run any combination of EngageNet Table 2–5 baseline suites and return master summary DataFrame."""
    data_root = Path(data_root)
    out_path = Path(out_dir) if out_dir is not None else default_suite_out_dir()
    out_path.mkdir(parents=True, exist_ok=True)
    cache_base = Path(cache_dir) if cache_dir is not None else (out_path / "cache")
    of_root = Path(openface_root) if openface_root is not None else None

    if suite in ("openface", "fusion") and (of_root is None or not of_root.exists()):
        raise FileNotFoundError(
            f"Suite '{suite}' yêu cầu thư mục CSV OpenFace 2.0 hợp lệ (--openface-root). "
            f"Nếu chưa có CSV OpenFace, hãy chạy `scripts/extract_openface_kaggle.py` trước hoặc dùng `--suite marlin`."
        )

    run_marlin = suite in ("marlin", "all")
    run_openface = suite in ("openface", "all") and of_root is not None and of_root.exists()
    run_fusion = suite in ("fusion", "all") and of_root is not None and of_root.exists()
    if suite == "all" and not run_openface:
        print(
            "[info] Không có --openface-root hợp lệ -> chỉ chạy suite `marlin` (5 mô hình). "
            "Cung cấp `--openface-root` để chạy tiếp Table 3, 4 (OpenFace) và Table 5 (Fusion)."
        )

    device = tmb.get_device()
    print(f"Thiết bị: {device} | Suite: {suite} | Thư mục lưu: {out_path.resolve()}")

    marlin_splits = None
    if run_marlin or run_fusion:
        marlin_cache = cache_base / f"marlin_L{max_len_marlin}_{sample_mode}.pt"
        marlin_splits = tmb.load_or_cache_marlin_splits(
            data_root=data_root,
            max_len=max_len_marlin,
            sample_mode=sample_mode,
            cache_path=marlin_cache,
        )

    of_splits = None
    if run_openface or run_fusion:
        assert of_root is not None
        of_cache = cache_base / "openface_10_20.pt"
        of_splits = load_or_cache_openface_splits(data_root, of_root, cache_path=of_cache)

    jobs: list[tuple[str, str, str]] = []
    allowed = set(models) if models else None
    if run_marlin:
        for m in MARLIN_MODELS:
            if allowed is None or m in allowed:
                jobs.append(("MARLIN", m, "MARLIN"))
    if run_openface:
        for feat in TABLE3_LSTM_COMBOS:
            if allowed is None or "lstm" in allowed:
                jobs.append(("OpenFace-10seg", "lstm", feat))
        for feat in TABLE3_CNNLSTM_COMBOS:
            if allowed is None or "cnn_lstm" in allowed:
                jobs.append(("OpenFace-10seg", "cnn_lstm", feat))
        for feat in TABLE3_TCN_COMBOS:
            if allowed is None or "tcn" in allowed:
                jobs.append(("OpenFace-10seg", "tcn", feat))
        for feat in TABLE4_TRANS_COMBOS:
            if allowed is None or "transformer_repo" in allowed:
                jobs.append(("OpenFace-20seg", "transformer_repo", feat))
            if allowed is None or "transformer_4block" in allowed:
                jobs.append(("OpenFace-20seg", "transformer_4block", feat))
    if run_fusion:
        if allowed is None or "transformer_fusion" in allowed:
            jobs.append(("Fusion", "transformer_fusion", "G+HP+AU+MARLIN"))

    summary_rows: list[dict[str, Any]] = []
    suite_bar = tqdm(
        jobs,
        desc="Tổng tiến trình Suite",
        mininterval=0.5,
        dynamic_ncols=False,
        ncols=100,
    )

    for stream, arch, feat in suite_bar:
        run_id = f"{stream}__{arch}__{feat}".replace("+", "_")
        suite_bar.set_postfix(run=run_id[:36], refresh=False)

        if stream == "MARLIN":
            assert marlin_splits is not None
            x_tr, m_tr, y_tr, _, _ = marlin_splits["Train"]
            x_va, m_va, y_va, meta_va, _ = marlin_splits["Validation"]
            x_te, m_te, y_te, meta_te, _ = marlin_splits["Test"]
            x_tr_s, x_va_s, x_te_s, _ = tmb.apply_feature_scaler(x_tr, m_tr, x_va, m_va, x_te, m_te, scale)

            model = build_single_model(arch, in_dim=int(x_tr_s.shape[-1]), seq_len=int(x_tr_s.shape[1]))
            summary = train_and_eval_run(
                run_name=f"{arch}(MARLIN)",
                model=model,
                train_ds=TensorDataset(torch.from_numpy(x_tr_s), torch.from_numpy(m_tr), torch.from_numpy(y_tr)),
                val_ds=TensorDataset(torch.from_numpy(x_va_s), torch.from_numpy(m_va), torch.from_numpy(y_va)),
                test_ds=TensorDataset(torch.from_numpy(x_te_s), torch.from_numpy(m_te), torch.from_numpy(y_te)),
                meta_val=meta_va,
                meta_test=meta_te,
                y_train=y_tr,
                out_dir=out_path / run_id,
                device=device,
                use_class_weight=use_class_weight,
                select_metric=select_metric,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=seed,
            )
            _append_summary_rows(summary_rows, stream, arch, feat, "Train->Val->Test", summary)

        elif stream.startswith("OpenFace"):
            assert of_splits is not None
            xk = "x10" if stream.endswith("10seg") else "x20"
            mk = "m10" if stream.endswith("10seg") else "m20"

            x_tr = slice_openface_features(of_splits["Train"][xk], feat)
            m_tr, y_tr = of_splits["Train"][mk], of_splits["Train"]["y"]
            x_va = slice_openface_features(of_splits["Validation"][xk], feat)
            m_va, y_va, meta_va = of_splits["Validation"][mk], of_splits["Validation"]["y"], of_splits["Validation"]["meta"]
            x_te = slice_openface_features(of_splits["Test"][xk], feat)
            m_te, y_te, meta_te = of_splits["Test"][mk], of_splits["Test"]["y"], of_splits["Test"]["meta"]

            x_tr_s, x_va_s, x_te_s, _ = tmb.apply_feature_scaler(x_tr, m_tr, x_va, m_va, x_te, m_te, scale)
            model = build_single_model(arch, in_dim=int(x_tr_s.shape[-1]), seq_len=int(x_tr_s.shape[1]))
            summary = train_and_eval_run(
                run_name=f"{arch}({feat})",
                model=model,
                train_ds=TensorDataset(torch.from_numpy(x_tr_s), torch.from_numpy(m_tr), torch.from_numpy(y_tr)),
                val_ds=TensorDataset(torch.from_numpy(x_va_s), torch.from_numpy(m_va), torch.from_numpy(y_va)),
                test_ds=TensorDataset(torch.from_numpy(x_te_s), torch.from_numpy(m_te), torch.from_numpy(y_te)),
                meta_val=meta_va,
                meta_test=meta_te,
                y_train=y_tr,
                out_dir=out_path / run_id,
                device=device,
                use_class_weight=use_class_weight,
                select_metric=select_metric,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=seed,
            )
            _append_summary_rows(summary_rows, stream, arch, feat, "Train->Val->Test", summary)

        elif stream == "Fusion":
            assert marlin_splits is not None and of_splits is not None
            xo_tr, mo_tr, xm_tr, mm_tr, y_tr, _ = _align_fusion_split(marlin_splits["Train"], of_splits["Train"])
            xo_va, mo_va, xm_va, mm_va, y_va, meta_va = _align_fusion_split(
                marlin_splits["Validation"], of_splits["Validation"]
            )
            xo_te, mo_te, xm_te, mm_te, y_te, meta_te = _align_fusion_split(marlin_splits["Test"], of_splits["Test"])

            xo_tr_s, xo_va_s, xo_te_s, _ = tmb.apply_feature_scaler(xo_tr, mo_tr, xo_va, mo_va, xo_te, mo_te, scale)
            xm_tr_s, xm_va_s, xm_te_s, _ = tmb.apply_feature_scaler(xm_tr, mm_tr, xm_va, mm_va, xm_te, mm_te, scale)

            model = EngageTransformerFusion(
                in_dim_of=int(xo_tr_s.shape[-1]),
                seq_len_of=int(xo_tr_s.shape[1]),
                in_dim_marlin=int(xm_tr_s.shape[-1]),
                seq_len_marlin=int(xm_tr_s.shape[1]),
            )
            summary = train_and_eval_run(
                run_name="Fusion(OF+MARLIN)",
                model=model,
                train_ds=TensorDataset(
                    torch.from_numpy(xo_tr_s),
                    torch.from_numpy(mo_tr),
                    torch.from_numpy(xm_tr_s),
                    torch.from_numpy(mm_tr),
                    torch.from_numpy(y_tr),
                ),
                val_ds=TensorDataset(
                    torch.from_numpy(xo_va_s),
                    torch.from_numpy(mo_va),
                    torch.from_numpy(xm_va_s),
                    torch.from_numpy(mm_va),
                    torch.from_numpy(y_va),
                ),
                test_ds=TensorDataset(
                    torch.from_numpy(xo_te_s),
                    torch.from_numpy(mo_te),
                    torch.from_numpy(xm_te_s),
                    torch.from_numpy(mm_te),
                    torch.from_numpy(y_te),
                ),
                meta_val=meta_va,
                meta_test=meta_te,
                y_train=y_tr,
                out_dir=out_path / run_id,
                device=device,
                is_fusion=True,
                use_class_weight=use_class_weight,
                select_metric=select_metric,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                seed=seed,
            )
            _append_summary_rows(summary_rows, stream, arch, feat, "Train->Val->Test", summary)

            if include_trainval:
                xo_tv = np.concatenate([xo_tr, xo_va], axis=0)
                mo_tv = np.concatenate([mo_tr, mo_va], axis=0)
                xm_tv = np.concatenate([xm_tr, xm_va], axis=0)
                mm_tv = np.concatenate([mm_tr, mm_va], axis=0)
                y_tv = np.concatenate([y_tr, y_va], axis=0)

                xo_tv_s, _, xo_te2_s, _ = tmb.apply_feature_scaler(xo_tv, mo_tv, xo_va, mo_va, xo_te, mo_te, scale)
                xm_tv_s, _, xm_te2_s, _ = tmb.apply_feature_scaler(xm_tv, mm_tv, xm_va, mm_va, xm_te, mm_te, scale)

                tv_model = EngageTransformerFusion(
                    in_dim_of=int(xo_tv_s.shape[-1]),
                    seq_len_of=int(xo_tv_s.shape[1]),
                    in_dim_marlin=int(xm_tv_s.shape[-1]),
                    seq_len_marlin=int(xm_tv_s.shape[1]),
                )
                fixed_ep = max(int(summary["best_epoch"]), 5)
                tv_summary = train_and_eval_run(
                    run_name="Fusion(Train+Val)",
                    model=tv_model,
                    train_ds=TensorDataset(
                        torch.from_numpy(xo_tv_s),
                        torch.from_numpy(mo_tv),
                        torch.from_numpy(xm_tv_s),
                        torch.from_numpy(mm_tv),
                        torch.from_numpy(y_tv),
                    ),
                    val_ds=None,
                    test_ds=TensorDataset(
                        torch.from_numpy(xo_te2_s),
                        torch.from_numpy(mo_te),
                        torch.from_numpy(xm_te2_s),
                        torch.from_numpy(mm_te),
                        torch.from_numpy(y_te),
                    ),
                    meta_val=None,
                    meta_test=meta_te,
                    y_train=y_tv,
                    out_dir=out_path / f"{run_id}__TrainVal",
                    device=device,
                    is_fusion=True,
                    use_class_weight=use_class_weight,
                    select_metric=select_metric,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    seed=seed,
                    fixed_epochs=fixed_ep,
                )
                _append_summary_rows(summary_rows, stream, arch, feat, f"Train+Val(ep={fixed_ep})->Test", tv_summary)

        pd.DataFrame(summary_rows).to_csv(out_path / "summary_table.csv", index=False)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_path / "summary_table.csv", index=False)
    print("\n=== BẢNG TỔNG HỢP TẤT CẢ BASELINE ===")
    print(df_summary.to_string(index=False))
    print(f"\nĐã lưu bảng tổng hợp tại: {(out_path / 'summary_table.csv').resolve()}")
    return df_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the EngageNet full baseline suite."""
    ap = argparse.ArgumentParser(description="Chạy trọn bộ Baseline EngageNet (ICMI '23)")
    ap.add_argument("--data-root", type=Path, default=tmb.DEFAULT_KAGGLE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=default_suite_out_dir())
    ap.add_argument("--suite", choices=("marlin", "openface", "fusion", "all"), default="marlin")
    ap.add_argument("--openface-root", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=None, help="Lọc danh sách mô hình cần chạy (tùy chọn)")
    ap.add_argument("--max-len-marlin", type=int, default=9)
    ap.add_argument("--sample-mode", choices=("uniform", "repo_hop"), default="uniform")
    ap.add_argument("--scale", choices=("robust", "standard", "none"), default="robust")
    ap.add_argument("--use-class-weight", action="store_true")
    ap.add_argument("--select-metric", choices=("val_acc", "val_macro_f1", "val_qwk"), default="val_acc")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-trainval", action="store_true")
    args, _unknown = ap.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_baseline_suite(
        data_root=args.data_root,
        out_dir=args.out_dir,
        suite=args.suite,
        openface_root=args.openface_root,
        cache_dir=args.cache_dir,
        models=args.models,
        max_len_marlin=args.max_len_marlin,
        sample_mode=args.sample_mode,
        scale=args.scale,
        use_class_weight=args.use_class_weight,
        select_metric=args.select_metric,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        include_trainval=args.include_trainval,
    )


if __name__ == "__main__":
    main()
