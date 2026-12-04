"""Phân tích & kiểm định toàn diện bộ dữ liệu EngageNet (EmotiW 2023) trên Kaggle hoặc local.

Tính năng chính:
  1. Tự nhận diện cột tên clip & nhãn (không phân biệt hoa/thường), tách nhãn hợp lệ 4 lớp
     và thống kê nhãn ẩn (như SNP(Subject Not Present)), NaN, trùng lặp.
  2. Kiểm toán tính độc lập người học (Subject-Independent): rò rỉ giữa Train/Val/Test,
     số clip/người, tỷ lệ nhãn chiếm ưu thế từng người.
  3. Đối khớp đồng thời File nhãn <-> Video .mp4 <-> Tensor MARLIN_*.pt (hỗ trợ cả
     quy ước đặt tên <chunk>.pt, <stem>.pt, <stem>.mp4.pt).
  4. Kiểm tra sâu tensor MARLIN: shape (T, D), phân phối độ dài T (<9, ==9, >9),
     file hỏng, rỗng, NaN/Inf, toàn 0, phân vị giá trị.
  5. Lấy mẫu thông số video (fps, frames, duration, resolution) nếu có OpenCV.
  6. Đưa ra khuyến nghị cấu hình thực nghiệm (max_len, lọc mẫu, class weight).

Chạy CLI:
    python scripts/analyze_kaggle_dataset.py \
        --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
        --out /kaggle/working/dataset_analysis

Hoặc dán trực tiếp toàn bộ file vào một cell Kaggle Notebook và chạy trực tiếp.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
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

SPLITS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "Train": ("Train", "MARLIN_Train", ("train_engagement_labels.xlsx", "train_engagement_labels.csv")),
    "Validation": (
        "Validation",
        "MARLIN_Validation",
        ("validation_engagement_labels.xlsx", "validation_engagement_labels.csv"),
    ),
    "Test": ("Test", "MARLIN_Test", ("test_engagement_labels.csv", "test_engagement_labels.xlsx")),
}


def default_out_dir() -> Path:
    """Return `/kaggle/working/dataset_analysis` on Kaggle, else local `./outputs/dataset_analysis`."""
    kaggle_work = Path("/kaggle/working")
    if kaggle_work.is_dir():
        return kaggle_work / "dataset_analysis"
    return Path("outputs/dataset_analysis")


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
        raise ValueError(f"Không tự nhận diện được cột clip/label trong bảng có các cột: {cols}")
    return str(clip_col), str(label_col)


def resolve_label_file(root: Path, candidates: tuple[str, ...]) -> Path:
    """Locate the first existing label file in `root` among candidate filenames."""
    for name in candidates:
        p = root / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Không tìm thấy file nhãn nào trong {candidates} tại {root}")


def load_label_table(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV/XLSX label file, preserve raw counts/NaNs, and normalize canonical 4-class labels."""
    df_raw = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    clip_col, label_col = detect_columns(df_raw)

    raw_rows = len(df_raw)
    missing_chunk = int(df_raw[clip_col].isna().sum())
    missing_label = int(df_raw[label_col].isna().sum())

    df = df_raw[[clip_col, label_col]].copy()
    df.columns = ["chunk", "raw_label"]
    df = df.dropna(subset=["chunk"]).copy()
    df["chunk"] = df["chunk"].astype(str).str.strip()
    df["raw_label"] = df["raw_label"].where(df["raw_label"].notna(), "__MISSING__")
    df["raw_label"] = df["raw_label"].astype(str).str.strip()

    canon_names: list[str | None] = []
    canon_ids: list[float] = []
    for lbl in df["raw_label"]:
        key = re.sub(r"[\s_]+", "-", lbl.strip().lower())
        if key in CANONICAL_LABELS:
            cname, cid = CANONICAL_LABELS[key]
            canon_names.append(cname)
            canon_ids.append(float(cid))
        else:
            canon_names.append(None)
            canon_ids.append(np.nan)

    df["label"] = canon_names
    df["label_id"] = canon_ids
    df["is_valid_4class"] = df["label"].notna()

    meta = {
        "file": path.name,
        "columns": [str(c) for c in df_raw.columns],
        "detected_clip_col": clip_col,
        "detected_label_col": label_col,
        "raw_rows": raw_rows,
        "missing_chunk": missing_chunk,
        "missing_label": missing_label,
    }
    return df, meta


def parse_subject(chunk_name: str) -> tuple[str | None, bool]:
    """Parse subject ID using EngageNet regex with prefix fallback."""
    m = CLIP_RE.match(chunk_name)
    if m:
        return m["subject"], True
    if "_vid_" in chunk_name:
        return chunk_name.split("_vid_", 1)[0], False
    if "-" in chunk_name:
        return chunk_name.split("-", 1)[0], False
    return None, False


def match_video_file(chunk: str, video_map: dict[str, str]) -> str | None:
    """Match label chunk name against video files on disk."""
    stem = Path(chunk).stem
    for cand in (chunk, f"{stem}.mp4", f"{chunk}.mp4"):
        if cand in video_map:
            return video_map[cand]
    return None


def match_marlin_file(chunk: str, marlin_map: dict[str, str]) -> tuple[str | None, str]:
    """Match label chunk name against MARLIN .pt files across naming conventions."""
    stem = Path(chunk).stem
    candidates = (
        (f"{chunk}.pt", "<chunk>.pt"),
        (f"{stem}.pt", "<stem>.pt"),
        (f"{stem}.mp4.pt", "<stem>.mp4.pt"),
    )
    for fname, conv in candidates:
        if fname in marlin_map:
            return marlin_map[fname], conv
    return None, "missing"


def safe_torch_load(path: str | Path) -> tuple[torch.Tensor | None, str, str | None]:
    """Safely load a MARLIN .pt file across PyTorch versions and unwrap dicts if needed."""
    try:
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            obj = torch.load(path, map_location="cpu")
    except Exception as exc:
        return None, "load_error", f"{type(exc).__name__}: {exc}"

    container = type(obj).__name__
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
        return None, container, f"Không tìm thấy Tensor trong đối tượng kiểu {container}"
    return obj.detach().cpu(), container, None


def inspect_marlin_tensors(
    df_split: pd.DataFrame, split: str, max_probe: int, seed: int
) -> list[dict[str, Any]]:
    """Inspect MARLIN tensor shapes, NaNs, zeros, and value statistics for one split."""
    available = df_split[df_split["marlin_exists"]].copy()
    if max_probe > 0 and len(available) > max_probe:
        available = available.sample(max_probe, random_state=seed)

    rows: list[dict[str, Any]] = []
    for _, r in tqdm(
        available.iterrows(),
        total=len(available),
        desc=f"Kiểm tra tensor MARLIN {split}",
    ):
        mpath = r["marlin_path"]
        tensor, container, err = safe_torch_load(mpath)
        if tensor is None:
            rows.append(
                {
                    "split": split,
                    "chunk": r["chunk"],
                    "label": r["label"] or r["raw_label"],
                    "container": container,
                    "ok": False,
                    "error": err,
                    "ndim": -1,
                    "seq_len": -1,
                    "feat_dim": -1,
                    "is_empty": True,
                    "has_nan": False,
                    "has_inf": False,
                    "all_zero": False,
                    "mean": np.nan,
                    "std": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "dtype": "error",
                }
            )
            continue

        arr = tensor.float()
        if arr.ndim == 1:
            seq_len, feat_dim = 1, int(arr.shape[0])
        elif arr.ndim >= 2:
            seq_len, feat_dim = int(arr.shape[0]), int(arr.shape[-1])
        else:
            seq_len, feat_dim = 0, 0

        is_empty = arr.numel() == 0 or seq_len == 0
        has_nan = bool(torch.isnan(arr).any().item()) if not is_empty else False
        has_inf = bool(torch.isinf(arr).any().item()) if not is_empty else False

        finite_vals = arr[torch.isfinite(arr)] if not is_empty else arr
        if finite_vals.numel() > 0:
            all_zero = bool((finite_vals.abs().max() == 0).item())
            t_mean = float(finite_vals.mean().item())
            t_std = float(finite_vals.std(unbiased=False).item())
            t_min = float(finite_vals.min().item())
            t_max = float(finite_vals.max().item())
        else:
            all_zero = True
            t_mean = t_std = t_min = t_max = np.nan

        rows.append(
            {
                "split": split,
                "chunk": r["chunk"],
                "label": r["label"] or r["raw_label"],
                "container": container,
                "ok": True,
                "error": "",
                "ndim": int(arr.ndim),
                "seq_len": seq_len,
                "feat_dim": feat_dim,
                "is_empty": is_empty,
                "has_nan": has_nan,
                "has_inf": has_inf,
                "all_zero": all_zero,
                "mean": t_mean,
                "std": t_std,
                "min": t_min,
                "max": t_max,
                "dtype": str(tensor.dtype),
            }
        )
    return rows


def probe_video_metadata(
    data: pd.DataFrame, probe_per_split: int, seed: int
) -> tuple[pd.DataFrame | None, str | None]:
    """Sample videos with OpenCV to measure FPS, frame counts, duration, and resolution."""
    if probe_per_split <= 0:
        return None, "Đã bỏ qua (--probe-videos 0)."
    try:
        import cv2
    except ImportError:
        return None, "Bỏ qua kiểm tra video vì chưa cài đặt OpenCV (cv2)."

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        sub = data[(data["split"] == split) & data["video_exists"]]
        if sub.empty:
            continue
        pick = sub.sample(
            min(probe_per_split, len(sub)),
            random_state=int(rng.integers(10**9)),
        )
        for _, r in tqdm(pick.iterrows(), total=len(pick), desc=f"Đọc metadata video {split}"):
            cap = cv2.VideoCapture(str(r["video_path"]))
            if not cap.isOpened():
                continue
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            rows.append(
                {
                    "split": split,
                    "chunk": r["chunk"],
                    "label": r["label"] or r["raw_label"],
                    "fps": fps,
                    "frames": n_frames,
                    "duration": (n_frames / fps) if fps > 0 else np.nan,
                    "width": width,
                    "height": height,
                }
            )
    if not rows:
        return None, "Không đọc được metadata video nào."
    return pd.DataFrame(rows), None


def save_plots(
    out: Path,
    cnt: pd.DataFrame,
    pct: pd.DataFrame,
    per_subj: pd.DataFrame,
    marlin_df: pd.DataFrame,
) -> None:
    """Save dataset EDA charts for class distribution, subject sizes, and MARLIN sequence lengths."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    cnt.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].set_title("Số clip hợp lệ 4 lớp theo tập")
    axes[0].set_ylabel("Số clip")
    pct.plot(kind="bar", ax=axes[1], rot=0)
    axes[1].set_title("Tỷ lệ % các lớp theo tập")
    axes[1].set_ylabel("Phần trăm (%)")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for s in SPLITS:
        if s in per_subj.index.get_level_values(0):
            ax.hist(per_subj.loc[s]["n_clips"], bins=20, alpha=0.55, label=s)
    ax.set_title("Phân bố số clip trên mỗi người học")
    ax.set_xlabel("Số clip / người học")
    ax.set_ylabel("Số người học")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "clips_per_subject.png", dpi=150)
    plt.close()

    valid_m = marlin_df[marlin_df["ok"] & (marlin_df["seq_len"] > 0)]
    if not valid_m.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        bins = range(
            int(valid_m["seq_len"].min()),
            int(valid_m["seq_len"].max()) + 2,
        )
        for s in SPLITS:
            sub = valid_m.loc[valid_m["split"] == s, "seq_len"]
            if not sub.empty:
                ax.hist(sub, bins=bins if len(bins) > 1 else 10, alpha=0.55, label=s)
        ax.axvline(9, color="red", linestyle="--", linewidth=1.2, label="max_len=9 (repo gốc)")
        ax.set_title("Phân bố độ dài chuỗi T của MARLIN (.pt)")
        ax.set_xlabel("Số vector thời gian T")
        ax.set_ylabel("Số clip")
        ax.legend()
        plt.tight_layout()
        plt.savefig(out / "marlin_seq_len.png", dpi=150)
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Phân tích dữ liệu EngageNet trên Kaggle/Local")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_KAGGLE_ROOT)
    ap.add_argument("--out", type=Path, default=default_out_dir())
    ap.add_argument(
        "--probe-videos",
        type=int,
        default=60,
        help="Số video lấy mẫu mỗi split để đọc fps/độ dài (0 = bỏ qua)",
    )
    ap.add_argument(
        "--max-marlin-probe",
        type=int,
        default=0,
        help="Số file MARLIN .pt kiểm tra mỗi split (0 = quét TOÀN BỘ)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args, _unknown = ap.parse_known_args()

    root: Path = args.data_root
    out: Path = args.out
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root}")
    out.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def P(*msg: Any) -> None:
        text = " ".join(str(x) for x in msg)
        print(text)
        lines.append(text)

    frames: list[pd.DataFrame] = []
    schema_metas: list[dict[str, Any]] = []
    disk_video_sets: dict[str, set[str]] = {}
    disk_marlin_sets: dict[str, set[str]] = {}

    for split, (vdir_name, mdir_name, label_cands) in SPLITS.items():
        lpath = resolve_label_file(root, label_cands)
        df, meta = load_label_table(lpath)
        meta["split"] = split
        schema_metas.append(meta)
        df["split"] = split

        parsed = df["chunk"].map(parse_subject)
        df["subject"] = parsed.map(lambda t: t[0])
        df["regex_matched"] = parsed.map(lambda t: t[1])

        vdir = root / vdir_name
        mdir = root / mdir_name
        v_files = (
            {q.name: str(q) for q in tqdm(vdir.iterdir(), desc=f"Quét thư mục video {split}") if q.is_file()}
            if vdir.is_dir()
            else {}
        )
        m_files = (
            {q.name: str(q) for q in tqdm(mdir.iterdir(), desc=f"Quét thư mục MARLIN {split}") if q.is_file()}
            if mdir.is_dir()
            else {}
        )
        disk_video_sets[split] = set(v_files.keys())
        disk_marlin_sets[split] = set(m_files.keys())

        v_matched = df["chunk"].map(lambda c: match_video_file(c, v_files))
        m_matched = df["chunk"].map(lambda c: match_marlin_file(c, m_files))

        df["video_path"] = v_matched
        df["video_exists"] = v_matched.notna()
        df["marlin_path"] = m_matched.map(lambda t: t[0])
        df["marlin_conv"] = m_matched.map(lambda t: t[1])
        df["marlin_exists"] = df["marlin_path"].notna()
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # ---- 1. Schema & Phân bố nhãn ----
    P("=== 1. SCHEMA FILE NHÃN & PHÂN BỐ 4 LỚP ===")
    P(f"Data root: {root}")
    for m in schema_metas:
        P(
            f"- {m['split']} ({m['file']}): {m['raw_rows']} dòng | cột={m['columns']} | "
            f"clip_col='{m['detected_clip_col']}', label_col='{m['detected_label_col']}' | "
            f"NaN(clip={m['missing_chunk']}, label={m['missing_label']})"
        )

    dup_counts = {s: int(data.loc[data["split"] == s, "chunk"].duplicated().sum()) for s in SPLITS}
    P(f"Trùng tên clip trong từng split: {dup_counts}")

    extra_labels = data.loc[~data["is_valid_4class"], "raw_label"].value_counts()
    P(f"Tổng số dòng hợp lệ 4 lớp: {int(data['is_valid_4class'].sum())} / {len(data)} dòng")
    if len(extra_labels) > 0:
        P("Các nhãn ngoài 4 lớp chuẩn (như SNP / thiếu nhãn):")
        for lbl, c in extra_labels.items():
            per_s = data[(~data["is_valid_4class"]) & (data["raw_label"] == lbl)]["split"].value_counts().to_dict()
            P(f"  * '{lbl}': {c} clip {per_s}")
    else:
        P("Không phát hiện nhãn ngoài 4 lớp chuẩn.")

    valid_4 = data[data["is_valid_4class"]].copy()
    cnt = valid_4.pivot_table(
        index="split", columns="label", values="chunk", aggfunc="count", fill_value=0
    ).reindex(index=list(SPLITS), columns=LABEL_ORDER, fill_value=0)
    pct = cnt.div(cnt.sum(axis=1).replace(0, np.nan), axis=0).mul(100).round(2)
    P("\nSố clip hợp lệ theo 4 lớp:\n" + cnt.assign(Tổng=cnt.sum(axis=1)).to_string())
    P("\nTỷ lệ % theo từng tập:\n" + pct.to_string())
    tot = cnt.sum()
    imb_ratio = (tot.max() / tot.min()) if tot.min() > 0 else np.inf
    P(f"\nTổng cộng 4 lớp: {tot.to_dict()} | Tổng={int(tot.sum())} | Tỷ lệ mất cân bằng max/min = {imb_ratio:.2f}x")
    cnt.to_csv(out / "class_counts.csv")

    # ---- 2. Kiểm tra rò rỉ người học ----
    P("\n=== 2. KIỂM TRA RÒ RỈ NGƯỜI HỌC (SUBJECT-INDEPENDENT) ===")
    bad_subj = int(valid_4["subject"].isna().sum())
    fallback_subj = int((~valid_4["regex_matched"] & valid_4["subject"].notna()).sum())
    P(f"Không tách được subject_id: {bad_subj} | Dùng fallback prefix: {fallback_subj}")
    subj_sets = {s: set(valid_4.loc[valid_4["split"] == s, "subject"].dropna()) for s in SPLITS}
    for s, ss in subj_sets.items():
        P(f"- {s}: {len(ss)} người học")
    for a, b in [("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")]:
        inter = subj_sets[a] & subj_sets[b]
        P(f"- Trùng người học {a} ∩ {b}: {len(inter)}" + (f" ({sorted(inter)[:5]})" if inter else ""))

    per_subj = valid_4.groupby(["split", "subject"]).agg(
        n_clips=("chunk", "count"),
        mean_label=("label_id", "mean"),
    )
    P("\nThống kê số clip / người học:\n" + per_subj.groupby("split")["n_clips"].describe().round(2).to_string())
    dom = valid_4.groupby("subject")["label"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    P(
        f"Tỷ lệ nhãn chiếm ưu thế của mỗi người: trung vị = {dom.median():.2f} | "
        f"{int((dom > 0.8).sum())}/{len(dom)} người có >80% clip cùng 1 nhãn."
    )
    per_subj.to_csv(out / "per_subject.csv")

    # ---- 3. Đối khớp file trên đĩa ----
    P("\n=== 3. ĐỐI KHỚP FILE NHÃN <-> VIDEO <-> MARLIN .PT ===")
    chk = data.groupby("split")[["video_exists", "marlin_exists"]].agg(["sum", "count"])
    P("Trên toàn bộ dòng file nhãn:\n" + chk.to_string())
    chk_valid = valid_4.groupby("split")[["video_exists", "marlin_exists"]].agg(["sum", "count"])
    P("\nTrên tập hợp lệ 4 lớp:\n" + chk_valid.to_string())
    P("\nQuy ước tên file MARLIN khớp được:\n" + data["marlin_conv"].value_counts().to_string())
    for s in SPLITS:
        matched_v = {Path(p).name for p in data.loc[(data["split"] == s) & data["video_exists"], "video_path"]}
        matched_m = {Path(p).name for p in data.loc[(data["split"] == s) & data["marlin_exists"], "marlin_path"]}
        P(
            f"- {s}: video trên đĩa không nằm trong file nhãn = {len(disk_video_sets[s] - matched_v)} | "
            f"MARLIN .pt trên đĩa không nằm trong file nhãn = {len(disk_marlin_sets[s] - matched_m)}"
        )

    # ---- 4. Kiểm tra sâu Tensor MARLIN ----
    P("\n=== 4. KIỂM TRA SÂU TENSOR MARLIN (.pt) ===")
    marlin_rows: list[dict[str, Any]] = []
    for s in SPLITS:
        marlin_rows.extend(
            inspect_marlin_tensors(
                valid_4[valid_4["split"] == s],
                split=s,
                max_probe=args.max_marlin_probe,
                seed=args.seed,
            )
        )
    marlin_df = pd.DataFrame(marlin_rows)
    marlin_df.to_csv(out / "marlin_stats.csv", index=False)

    if marlin_df.empty:
        P("CẢNH BÁO: Không tìm thấy file MARLIN .pt nào để kiểm tra!")
    else:
        n_total = len(marlin_df)
        n_ok = int(marlin_df["ok"].sum())
        n_err = n_total - n_ok
        n_empty = int(marlin_df["is_empty"].sum())
        n_nan = int(marlin_df["has_nan"].sum())
        n_inf = int(marlin_df["has_inf"].sum())
        n_zero = int((marlin_df["ok"] & marlin_df["all_zero"]).sum())
        P(
            f"Đã kiểm tra {n_total} file MARLIN (hợp lệ 4 lớp): OK={n_ok}, Lỗi đọc={n_err}, "
            f"Rỗng={n_empty}, Có NaN={n_nan}, Có Inf={n_inf}, Toàn số 0={n_zero}"
        )
        ok_df = marlin_df[marlin_df["ok"] & (marlin_df["seq_len"] > 0)]
        if not ok_df.empty:
            P("Kiểu lưu trữ trong .pt: " + str(ok_df["container"].value_counts().to_dict()))
            P("Số chiều feat_dim (D): " + str(ok_df["feat_dim"].value_counts().to_dict()))
            P("Số chiều tensor (ndim): " + str(ok_df["ndim"].value_counts().to_dict()))
            q = ok_df["seq_len"].quantile([0.0, 0.1, 0.5, 0.9, 1.0]).round(2).to_dict()
            c_lt9 = int((ok_df["seq_len"] < 9).sum())
            c_eq9 = int((ok_df["seq_len"] == 9).sum())
            c_gt9 = int((ok_df["seq_len"] > 9).sum())
            c_10_17 = int(((ok_df["seq_len"] >= 10) & (ok_df["seq_len"] <= 17)).sum())
            P(
                f"Phân phối độ dài T: min={q[0.0]}, p10={q[0.1]}, median={q[0.5]}, "
                f"p90={q[0.9]}, max={q[1.0]}"
            )
            P(
                f"Phân nhóm T: T < 9 = {c_lt9} | T == 9 = {c_eq9} | T > 9 = {c_gt9} "
                f"(trong đó 10 <= T <= 17 bị cắt cụt nếu dùng hop repo gốc = {c_10_17})"
            )
            P(
                "Phân bố T theo từng split:\n"
                + ok_df.groupby("split")["seq_len"].describe().round(2).to_string()
            )
            P(
                "Thống kê giá trị phần tử MARLIN:\n"
                + ok_df[["mean", "std", "min", "max"]].describe().round(4).to_string()
            )

    # ---- 5. Kiểm tra metadata video ----
    P(f"\n=== 5. METADATA VIDEO (mẫu {args.probe_videos}/split) ===")
    vp_df, vp_msg = probe_video_metadata(valid_4, args.probe_videos, args.seed)
    if vp_df is not None:
        vp_df.to_csv(out / "video_probe.csv", index=False)
        P(vp_df[["fps", "frames", "duration", "width", "height"]].describe().round(2).to_string())
        P(
            "Độ phân giải phổ biến:\n"
            + vp_df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).to_string()
        )
    else:
        P(vp_msg)

    # ---- 6. Khuyến nghị thực nghiệm ----
    P("\n=== 6. KHUYẾN NGHỊ CẤU HÌNH HUẤN LUYỆN ===")
    usable_marlin = int((valid_4["marlin_exists"]).sum())
    P(f"- Số mẫu hợp lệ 4 lớp có sẵn file MARLIN: {usable_marlin} / {len(valid_4)}")
    if not marlin_df.empty and not marlin_df[marlin_df["ok"]].empty:
        med_t = int(marlin_df.loc[marlin_df["ok"], "seq_len"].median())
        p90_t = int(marlin_df.loc[marlin_df["ok"], "seq_len"].quantile(0.9))
        P(
            f"- Repo gốc cố định max_len=9 (trung vị thực tế T={med_t}, p90={p90_t}): "
            f"giữ --max-len 9 khi tái tạo baseline chuẩn, dùng --sample-mode uniform để không mất nửa sau clip."
        )
        if int((marlin_df["seq_len"] >= 10).sum()) > 0 and p90_t > 9:
            P(f"- Có thể thử nghiệm thêm --max-len {p90_t} sau khi khóa xong mốc max_len=9.")
    if imb_ratio > 2.5:
        P(
            f"- Mất cân bằng lớp nặng ({imb_ratio:.2f}x): giữ 1 lần chạy gốc không class_weight để đối chiếu Accuracy, "
            f"và 1 lần chạy bật --use-class-weight --select-metric val_macro_f1."
        )

    data.to_csv(out / "all_clips.csv", index=False)
    save_plots(out, cnt, pct, per_subj, marlin_df)
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    P(f"\nĐã lưu toàn bộ báo cáo, CSV và biểu đồ tại: {out.resolve()}")


if __name__ == "__main__":
    main()
