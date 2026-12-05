"""Tiền xử lý khuôn mặt MTCNN (224x224, T=20 frame/clip) và sinh 2 giao thức chia tập cho EngageCLIP.

Thực hiện đúng mục 4.1–4.2 bài báo EngageCLIP (Jiang et al., EAAI 2026):
  - Lấy mẫu T = 20 khung hình/clip (có thể lưu thêm 1 bản lệch pha cho tập huấn luyện
    để tái hiện cơ chế "sampled twice at equal intervals with different starting frames").
  - Phát hiện & căn chỉnh khuôn mặt bằng MTCNN (`facenet-pytorch`, chạy GPU), resize 224x224.
  - Xử lý an toàn các clip lỗi header WebRTC 1000 fps từng phát hiện trong EDA.
  - Fallback thông minh khi MTCNN mất mặt ở 1 khung (dùng bbox khung gần nhất hoặc center crop).
  - Hỗ trợ resume (bỏ qua clip đã xuất đủ file `.npz` hợp lệ) và luôn hiển thị thanh tiến trình `tqdm`.

Sinh đồng thời 2 file chia tập tách rạch ròi theo người học (`subject_id`):
  1. `splits/official_94_11_28.csv`: Giao thức chuẩn EmotiW 2023 / EngageNet (94 / 11 / 28 người).
  2. `splits/cv5_3_1_1.csv`: Giao thức giống bài báo EngageCLIP (5-fold Subject-Independent CV,
     mỗi fold Train : Val : Test = 3 : 1 : 1, phân tầng theo nhãn chiếm ưu thế của từng người).

Ví dụ chạy trên Kaggle:
    python scripts/prepare_faces_mtcnn.py \
        --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
        --out-root /kaggle/working/engageclip_faces \
        --num-frames 20 \
        --num-views 2 \
        --device cuda
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold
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
    "Train": ("Train", ("train_engagement_labels.xlsx", "train_engagement_labels.csv")),
    "Validation": ("Validation", ("validation_engagement_labels.xlsx", "validation_engagement_labels.csv")),
    "Test": ("Test", ("test_engagement_labels.csv", "test_engagement_labels.xlsx")),
}


def detect_columns(df: pd.DataFrame) -> tuple[str, str]:
    cols = list(df.columns)
    norm = {str(c).strip().lower(): c for c in cols}
    clip_candidates = ("chunk", "clip", "clip_name", "video", "video_name", "filename", "file", "name", "id")
    label_candidates = ("label", "engagement", "engagement_level", "engagement_label", "class", "target", "y")

    clip_col = next((norm[k] for k in clip_candidates if k in norm), None)
    if clip_col is None:
        clip_col = next((c for c in cols if any(t in str(c).lower() for t in ("chunk", "clip", "video", "file"))), None)
    label_col = next((norm[k] for k in label_candidates if k in norm), None)
    if label_col is None:
        label_col = next((c for c in cols if any(t in str(c).lower() for t in ("label", "engage", "class", "target"))), None)

    if clip_col is None or label_col is None:
        raise ValueError(f"Không nhận diện được cột clip/label trong bảng: {cols}")
    return str(clip_col), str(label_col)


def parse_subject(chunk_name: str) -> str:
    m = CLIP_RE.match(chunk_name)
    if m:
        return m.group("subject")
    stem = Path(chunk_name).stem
    if "_vid_" in stem:
        return stem.split("_vid_")[0]
    parts = stem.split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else stem


def resolve_video_path(video_dir: Path, chunk: str, index_by_stem: dict[str, Path]) -> Path | None:
    direct = video_dir / chunk
    if direct.is_file():
        return direct
    stem = Path(chunk).stem
    for ext in (".mp4", ".avi", ".mov", ".mkv"):
        cand = video_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return index_by_stem.get(stem)


def build_master_manifest(data_root: Path) -> pd.DataFrame:
    """Scan Train/Validation/Test labels and match valid 4-class clips to video files."""
    rows: list[dict[str, Any]] = []
    for split_name, (video_subdir, label_candidates) in SPLITS.items():
        label_path = next((data_root / name for name in label_candidates if (data_root / name).is_file()), None)
        if label_path is None:
            raise FileNotFoundError(f"Không tìm thấy file nhãn {label_candidates} trong {data_root}")

        df_raw = pd.read_excel(label_path) if label_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(label_path)
        clip_col, label_col = detect_columns(df_raw)
        video_dir = data_root / video_subdir
        index_by_stem = {p.stem: p for p in video_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}}

        for chunk_val, raw_lbl in zip(df_raw[clip_col], df_raw[label_col]):
            if pd.isna(chunk_val) or pd.isna(raw_lbl):
                continue
            chunk = str(chunk_val).strip()
            key = re.sub(r"[\s_]+", "-", str(raw_lbl).strip().lower())
            if key not in CANONICAL_LABELS:
                continue
            cname, cid = CANONICAL_LABELS[key]
            vpath = resolve_video_path(video_dir, chunk, index_by_stem)
            if vpath is None:
                continue
            rows.append(
                {
                    "clip_id": f"{split_name}__{vpath.stem}",
                    "chunk": chunk,
                    "stem": vpath.stem,
                    "subject_id": parse_subject(chunk),
                    "official_split": split_name,
                    "label": cname,
                    "label_id": int(cid),
                    "video_path": str(vpath),
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(subset=["clip_id"]).reset_index(drop=True)
    return df


def generate_splits(df_master: pd.DataFrame, splits_dir: Path, seed: int = 42) -> tuple[Path, Path]:
    """Generate both Protocol 1 (official 94/11/28) and Protocol 2 (5-fold 3:1:1 subject-independent CV)."""
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Protocol 1: Official EmotiW 2023 / EngageNet split
    official_path = splits_dir / "official_94_11_28.csv"
    df_master.to_csv(official_path, index=False)

    # Protocol 2: 5-fold Subject-Independent CV with 3:1:1 Train:Val:Test per fold
    subj_df = (
        df_master.groupby("subject_id")["label_id"]
        .agg(lambda s: int(s.value_counts().index[0]))
        .reset_index()
        .rename(columns={"label_id": "dominant_label"})
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(subj_df), dtype=int)
    for f_idx, (_, test_idx) in enumerate(skf.split(subj_df["subject_id"], subj_df["dominant_label"])):
        fold_ids[test_idx] = f_idx
    subj_df["test_fold"] = fold_ids
    subj_to_fold = dict(zip(subj_df["subject_id"], subj_df["test_fold"]))

    df_cv = df_master.copy()
    df_cv["subject_fold"] = df_cv["subject_id"].map(subj_to_fold)
    for f in range(5):
        val_f = (f + 1) % 5
        col = f"fold_{f}_split"
        df_cv[col] = np.where(
            df_cv["subject_fold"] == f,
            "Test",
            np.where(df_cv["subject_fold"] == val_f, "Validation", "Train"),
        )
    cv5_path = splits_dir / "cv5_3_1_1.csv"
    df_cv.to_csv(cv5_path, index=False)
    return official_path, cv5_path


def _sample_indices(total_frames: int, num_frames: int, view_idx: int, num_views: int) -> np.ndarray:
    """Uniformly sample `num_frames` indices; view_idx > 0 shifts start offset per EngageCLIP Sec 4.2."""
    if total_frames <= 0:
        return np.zeros(num_frames, dtype=int)
    if total_frames < num_frames:
        return np.linspace(0, max(total_frames - 1, 0), num=num_frames).round().astype(int)
    step = total_frames / float(num_frames)
    offset = (step / float(max(num_views, 1))) * view_idx
    idx = np.floor(offset + np.arange(num_frames) * step).astype(int)
    return np.clip(idx, 0, total_frames - 1)


def read_sampled_rgb_frames(video_path: Path, num_frames: int, num_views: int) -> list[list[np.ndarray]]:
    """Read `num_views` sequences of `num_frames` RGB frames safely (handles corrupted 1000fps headers)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # Nếu header báo quá lớn (lỗi 1000fps WebRTC) hoặc <=0, đọc tuần tự với bước nhảy để tránh treo seek
    if reported <= 0 or fps > 60.0 or reported > 1500:
        all_frames: list[np.ndarray] = []
        max_scan = 2500
        stride = max(1, reported // 200) if reported > 200 else 1
        i = 0
        while i < max_scan:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
        if not all_frames:
            raise RuntimeError(f"Video không có frame đọc được: {video_path}")
        views: list[list[np.ndarray]] = []
        for v in range(num_views):
            idxs = _sample_indices(len(all_frames), num_frames, v, num_views)
            views.append([all_frames[j] for j in idxs])
        return views

    all_needed: set[int] = set()
    view_indices: list[np.ndarray] = []
    for v in range(num_views):
        idxs = _sample_indices(reported, num_frames, v, num_views)
        view_indices.append(idxs)
        all_needed.update(int(x) for x in idxs)

    frame_cache: dict[int, np.ndarray] = {}
    last_good: np.ndarray | None = None
    for f_idx in sorted(all_needed):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_cache[f_idx] = rgb
            last_good = rgb
        elif last_good is not None:
            frame_cache[f_idx] = last_good
    cap.release()

    if not frame_cache:
        raise RuntimeError(f"Không đọc được frame nào từ: {video_path}")
    first_valid = next(iter(frame_cache.values()))
    views = []
    for idxs in view_indices:
        views.append([frame_cache.get(int(j), first_valid) for j in idxs])
    return views


def _center_crop_square(rgb: np.ndarray, image_size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = rgb[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)


def _crop_with_bbox(rgb: np.ndarray, box: np.ndarray, image_size: int, margin: float = 0.20) -> np.ndarray:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    mx, my = bw * margin, bh * margin
    cx1 = max(0, int(round(x1 - mx)))
    cy1 = max(0, int(round(y1 - my)))
    cx2 = min(w, int(round(x2 + mx)))
    cy2 = min(h, int(round(y2 + my)))
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        return _center_crop_square(rgb, image_size)
    crop = rgb[cy1:cy2, cx1:cx2]
    return cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)


def extract_mtcnn_faces_for_sequence(
    frames_rgb: list[np.ndarray],
    mtcnn: Any,
    image_size: int = 224,
    detect_max_side: int = 360,
) -> tuple[np.ndarray, int]:
    """Detect largest face per frame with MTCNN (fast downscaled detect -> full-res crop)."""
    pil_small: list[Image.Image] = []
    scales: list[float] = []
    for fr in frames_rgb:
        h, w = fr.shape[:2]
        m = max(h, w)
        if detect_max_side > 0 and m > detect_max_side:
            sc = detect_max_side / float(m)
            sm = cv2.resize(fr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
            pil_small.append(Image.fromarray(sm))
            scales.append(1.0 / sc)
        else:
            pil_small.append(Image.fromarray(fr))
            scales.append(1.0)

    boxes_batch, probs_batch = mtcnn.detect(pil_small)

    chosen_boxes: list[np.ndarray | None] = []
    detected_count = 0
    for boxes, probs, inv_sc in zip(boxes_batch, probs_batch, scales):
        if boxes is None or len(boxes) == 0:
            chosen_boxes.append(None)
            continue
        best_i = 0
        best_score = -1.0
        for i, (b, p) in enumerate(zip(boxes, probs)):
            prob = float(p) if p is not None else 0.0
            area = max(0.0, float((b[2] - b[0]) * (b[3] - b[1])))
            score = area * (1.0 if prob >= 0.75 else 0.1)
            if score > best_score:
                best_score = score
                best_i = i
        chosen_boxes.append(np.asarray(boxes[best_i], dtype=np.float32) * inv_sc)
        detected_count += 1

    # Điền các khung mất mặt bằng bbox khung gần nhất (forward/backward fill)
    last_box: np.ndarray | None = None
    for i in range(len(chosen_boxes)):
        if chosen_boxes[i] is not None:
            last_box = chosen_boxes[i]
        elif last_box is not None:
            chosen_boxes[i] = last_box
    next_box: np.ndarray | None = None
    for i in range(len(chosen_boxes) - 1, -1, -1):
        if chosen_boxes[i] is not None:
            next_box = chosen_boxes[i]
        elif next_box is not None:
            chosen_boxes[i] = next_box

    out = np.empty((len(frames_rgb), image_size, image_size, 3), dtype=np.uint8)
    for i, (rgb, box) in enumerate(zip(frames_rgb, chosen_boxes)):
        out[i] = _crop_with_bbox(rgb, box, image_size) if box is not None else _center_crop_square(rgb, image_size)
    return out, detected_count


def _encode_seq_jpeg(face_arr: np.ndarray, quality: int = 95) -> np.ndarray:
    """Nén từng frame 224x224 sang JPEG byte để ghi nhanh gấp 10x và nhẹ chỉ ~2.5GB cho 11.206 clip."""
    blobs = []
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    for fr in face_arr:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), params)
        if not ok:
            raise RuntimeError("Lỗi nén JPEG frame khuôn mặt")
        blobs.append(buf.tobytes())
    return np.array(blobs, dtype=object)


def run_prepare_faces(
    data_root: Path,
    out_root: Path,
    num_frames: int = 20,
    num_views: int = 2,
    image_size: int = 224,
    device: str = "cuda",
    seed: int = 42,
    max_clips: int = 0,
    decode_workers: int = 4,
    jpeg_quality: int = 95,
) -> dict[str, Any]:
    """Main entry point callable from CLI or Kaggle Notebook (fast parallel decode + GPU MTCNN + JPEG pack)."""
    from facenet_pytorch import MTCNN

    out_root.mkdir(parents=True, exist_ok=True)
    faces_dir = out_root / "faces_npz"
    faces_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = out_root / "splits"

    df_master = build_master_manifest(data_root)
    if max_clips > 0:
        # Lấy mẫu cân bằng theo cả 3 split (Train/Val/Test) & >= 5 người để smoke test chạy thông cả 2 giao thức
        parts = []
        per_split = max(4, max_clips // 3)
        for sp in ("Train", "Validation", "Test"):
            sub = df_master[df_master["official_split"] == sp]
            if len(sub) > 0:
                # Ưu tiên lấy đa dạng người học trước
                chosen = sub.groupby("subject_id", group_keys=False).head(max(1, per_split // max(sub["subject_id"].nunique(), 1)))
                if len(chosen) < per_split:
                    chosen = sub.head(per_split)
                else:
                    chosen = chosen.head(per_split)
                parts.append(chosen)
        df_master = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["clip_id"]).reset_index(drop=True)

    official_csv, cv5_csv = generate_splits(df_master, splits_dir, seed=seed)
    print(f"[Manifest] Tổng số clip hợp lệ: {len(df_master)} | Số người học: {df_master['subject_id'].nunique()}")
    print(f"  - Protocol 1 (Official 94/11/28): {official_csv}")
    print(f"  - Protocol 2 (EngageCLIP 5-fold 3:1:1): {cv5_csv}")

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    mtcnn = MTCNN(keep_all=True, device=dev, post_process=False)

    stats = {"total": len(df_master), "ok": 0, "skipped": 0, "failed": 0, "total_frames": 0, "detected_frames": 0}
    failed_list: list[dict[str, str]] = []

    pending_rows = []
    for row in df_master.itertuples(index=False):
        out_file = faces_dir / f"{row.clip_id}.npz"
        if out_file.is_file() and out_file.stat().st_size > 0:
            stats["skipped"] += 1
        else:
            pending_rows.append(row)

    def _decode_job(row: Any) -> tuple[Any, list[list[np.ndarray]] | None, str | None]:
        try:
            views = read_sampled_rgb_frames(Path(row.video_path), num_frames=num_frames, num_views=num_views)
            return row, views, None
        except Exception as exc:
            return row, None, str(exc)

    pbar = tqdm(total=len(df_master), initial=stats["skipped"], desc="Trích mặt MTCNN 224x224 (nhanh)")
    chunk_size = max(decode_workers * 4, 16)
    with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool:
        for i0 in range(0, len(pending_rows), chunk_size):
            batch_rows = pending_rows[i0 : i0 + chunk_size]
            for row, views_rgb, err in pool.map(_decode_job, batch_rows):
                out_file = faces_dir / f"{row.clip_id}.npz"
                if err is not None or views_rgb is None:
                    stats["failed"] += 1
                    failed_list.append({"clip_id": row.clip_id, "video_path": row.video_path, "error": str(err)})
                    pbar.update(1)
                    pbar.set_postfix(ok=stats["ok"], skip=stats["skipped"], fail=stats["failed"])
                    continue
                try:
                    # Gộp toàn bộ (num_views * num_frames) khung vào 1 lần gọi GPU MTCNN duy nhất
                    flat_frames = [fr for seq in views_rgb for fr in seq]
                    all_faces, det_total = extract_mtcnn_faces_for_sequence(flat_frames, mtcnn=mtcnn, image_size=image_size)
                    arrays: dict[str, np.ndarray] = {"format": np.array("jpeg")}
                    for v_idx in range(num_views):
                        v_faces = all_faces[v_idx * num_frames : (v_idx + 1) * num_frames]
                        arrays[f"view_{v_idx}_jpg"] = _encode_seq_jpeg(v_faces, quality=jpeg_quality)
                    np.savez(out_file, **arrays)
                    stats["ok"] += 1
                    stats["total_frames"] += num_frames * num_views
                    stats["detected_frames"] += det_total
                except Exception as exc:
                    stats["failed"] += 1
                    failed_list.append({"clip_id": row.clip_id, "video_path": row.video_path, "error": str(exc)})
                pbar.update(1)
                pbar.set_postfix(ok=stats["ok"], skip=stats["skipped"], fail=stats["failed"])
    pbar.close()

    summary = {
        **stats,
        "face_detect_rate": round(stats["detected_frames"] / max(stats["total_frames"], 1), 4),
        "official_csv": str(official_csv),
        "cv5_csv": str(cv5_csv),
        "faces_dir": str(faces_dir),
        "failed_examples": failed_list[:20],
    }
    (out_root / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích mặt MTCNN 224x224 (T=20) và tạo 2 giao thức chia tập EngageNet.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_KAGGLE_ROOT)
    parser.add_argument("--out-root", type=Path, default=Path("/kaggle/working/engageclip_faces"))
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--num-views", type=int, default=2, help="2 = lấy mẫu 2 lần lệch pha như EngageCLIP Sec 4.2")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-clips", type=int, default=0, help=">0 để test nhanh một ít clip")
    args = parser.parse_args()

    res = run_prepare_faces(
        data_root=args.data_root,
        out_root=args.out_root,
        num_frames=args.num_frames,
        num_views=args.num_views,
        image_size=args.image_size,
        device=args.device,
        seed=args.seed,
        max_clips=args.max_clips,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
