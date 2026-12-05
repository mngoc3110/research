"""Trích xuất đặc trưng hành vi OpenFace 2.0 (Eye Gaze + Head Pose + Facial AU) cho EngageNet.

Bọc quanh binary `FeatureExtraction` của OpenFace 2.0 với:
  - Thanh tiến trình ngang 1 dòng (`tqdm.auto`).
  - Hỗ trợ resume (tự bỏ qua clip đã có file `.csv` khác rỗng).
  - Chạy song song đa luồng (`--workers`).
  - Cảnh báo các clip lỗi header `fps > 60` (từng phát hiện trong EDA có clip 1000 fps) mà không làm sập tiến trình.
  - Báo hướng dẫn cài đặt OpenFace 2.0 rõ ràng nếu máy/Kaggle chưa cài `FeatureExtraction`.

Ví dụ chạy trên Kaggle / Linux:
    python scripts/extract_openface_kaggle.py \
        --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
        --out-root /kaggle/working/openface_features \
        --split All \
        --workers 4
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm.auto import tqdm

try:
    from scripts import train_marlin_baseline as tmb
except ImportError:
    import train_marlin_baseline as tmb

SPLIT_VIDEO_DIRS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "Train": ("Train", "OpenFace_Train", ("train_engagement_labels.xlsx", "train_engagement_labels.csv")),
    "Validation": (
        "Validation",
        "OpenFace_Validation",
        ("validation_engagement_labels.xlsx", "validation_engagement_labels.csv"),
    ),
    "Test": ("Test", "OpenFace_Test", ("test_engagement_labels.csv", "test_engagement_labels.xlsx")),
}


def resolve_openface_binary(explicit_bin: Path | None) -> Path:
    """Locate OpenFace 2.0 `FeatureExtraction` executable or raise a helpful install guide."""
    candidates: list[Path] = []
    if explicit_bin is not None:
        candidates.append(explicit_bin)
    found = shutil.which("FeatureExtraction")
    if found:
        candidates.append(Path(found))
    candidates.extend(
        [
            Path("/usr/local/bin/FeatureExtraction"),
            Path("/opt/OpenFace/build/bin/FeatureExtraction"),
            Path.home() / "OpenFace/build/bin/FeatureExtraction",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c

    raise FileNotFoundError(
        "Không tìm thấy binary `FeatureExtraction` của OpenFace 2.0.\n"
        "Trên Kaggle / Ubuntu Linux, bạn cần biên dịch hoặc cài đặt OpenFace 2.0 trước rồi truyền đường dẫn qua `--openface-bin`:\n"
        "  git clone --depth 1 https://github.com/TadasBaltrusaitis/OpenFace.git /opt/OpenFace\n"
        "  cd /opt/OpenFace && bash download_models.sh && mkdir build && cd build\n"
        "  cmake -D CMAKE_BUILD_TYPE=RELEASE .. && make -j$(nproc)\n"
        "Sau khi có `/opt/OpenFace/build/bin/FeatureExtraction`, chạy lại script này để trích CSV OpenFace 2.0."
    )


def _probe_high_fps(video_path: Path) -> float | None:
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return fps if fps > 60.0 else None


def _run_one_video(
    bin_path: Path,
    video_path: Path,
    out_dir: Path,
    timeout_sec: int,
    cap_fps: float,
    ffmpeg_bin: str | None,
) -> tuple[str, str, float | None]:
    high_fps = _probe_high_fps(video_path)
    out_csv = out_dir / f"{video_path.stem}.csv"
    if out_csv.is_file() and out_csv.stat().st_size > 0:
        return "skipped", video_path.name, high_fps

    def _invoke(src_video: Path) -> tuple[str, str, float | None]:
        cmd = [
            str(bin_path),
            "-f",
            str(src_video),
            "-out_dir",
            str(out_dir),
            "-gaze",
            "-pose",
            "-aus",
            "-quiet",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            if res.returncode == 0 and out_csv.is_file() and out_csv.stat().st_size > 0:
                details_txt = out_dir / f"{video_path.stem}_of_details.txt"
                if details_txt.is_file():
                    details_txt.unlink()
                return "ok", video_path.name, high_fps
            return "failed", f"{video_path.name}: rc={res.returncode} {res.stderr.strip()[:120]}", high_fps
        except Exception as exc:
            return "failed", f"{video_path.name}: {type(exc).__name__}: {exc}", high_fps

    # Tránh kẹt timeout trên các clip hỏng header WebRTC 1000 fps (~10,000 frame) bằng chuẩn hóa về cap_fps
    if high_fps is not None and cap_fps > 0 and ffmpeg_bin is not None:
        with tempfile.TemporaryDirectory(prefix="of_capfps_") as tmp_dir:
            tmp_mp4 = Path(tmp_dir) / video_path.name
            ff_cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"fps={cap_fps}",
                "-an",
                str(tmp_mp4),
            ]
            try:
                ff_res = subprocess.run(ff_cmd, capture_output=True, text=True, timeout=min(timeout_sec, 120))
                if ff_res.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                    return _invoke(tmp_mp4)
            except Exception:
                pass

    return _invoke(video_path)


def extract_openface_features(
    data_root: Path,
    out_root: Path,
    split: str = "All",
    openface_bin: Path | None = None,
    workers: int = 2,
    timeout_sec: int = 180,
    cap_fps: float = 30.0,
    start_idx: int = 0,
    max_videos: int = 0,
) -> dict[str, Any]:
    """Run OpenFace 2.0 `FeatureExtraction` on valid 4-class EngageNet clips with resume support."""
    bin_path = resolve_openface_binary(openface_bin)
    ffmpeg_bin = shutil.which("ffmpeg")
    target_splits = list(SPLIT_VIDEO_DIRS.keys()) if split == "All" else [split]
    summary: dict[str, Any] = {}

    for sp in target_splits:
        vdir_name, out_sub, label_cands = SPLIT_VIDEO_DIRS[sp]
        lpath = tmb.resolve_label_file(data_root, label_cands)
        df_raw = pd.read_excel(lpath) if lpath.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(lpath)
        clip_col, label_col = tmb.detect_columns(df_raw)

        vdir = data_root / vdir_name
        out_dir = out_root / out_sub
        out_dir.mkdir(parents=True, exist_ok=True)

        videos: list[Path] = []
        for _, row in df_raw.iterrows():
            if pd.isna(row[clip_col]) or pd.isna(row[label_col]):
                continue
            key = re.sub(r"[\s_]+", "-", str(row[label_col]).strip().lower())
            if key not in tmb.CANONICAL_LABELS:
                continue
            chunk = str(row[clip_col]).strip()
            vp = vdir / chunk
            if not vp.is_file():
                vp = vdir / f"{Path(chunk).stem}.mp4"
            if vp.is_file():
                videos.append(vp)

        videos.sort(key=lambda p: p.name)
        if start_idx > 0 or max_videos > 0:
            end_idx = (start_idx + max_videos) if max_videos > 0 else len(videos)
            videos = videos[start_idx:end_idx]

        counts = {"ok": 0, "skipped": 0, "failed": 0, "high_fps_clips": 0}
        errors: list[str] = []
        high_fps_notes: list[str] = []

        bar = tqdm(
            total=len(videos),
            desc=f"OpenFace {sp}",
            mininterval=0.5,
        )
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [
                ex.submit(_run_one_video, bin_path, vp, out_dir, timeout_sec, cap_fps, ffmpeg_bin)
                for vp in videos
            ]
            for fut in as_completed(futs):
                status, msg, high_fps = fut.result()
                counts[status] += 1
                if high_fps is not None:
                    counts["high_fps_clips"] += 1
                    high_fps_notes.append(f"{msg} (fps={high_fps:.1f})")
                if status == "failed":
                    errors.append(msg)
                bar.update(1)
                bar.set_postfix(ok=counts["ok"], skip=counts["skipped"], err=counts["failed"], refresh=False)
        bar.close()

        if high_fps_notes:
            (out_dir / "high_fps_warnings.txt").write_text("\n".join(high_fps_notes), encoding="utf-8")
        if errors:
            (out_dir / "extraction_errors.txt").write_text("\n".join(errors), encoding="utf-8")
        summary[sp] = counts
        print(f"OpenFace {sp}: {counts}")

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OpenFace 2.0 extraction."""
    ap = argparse.ArgumentParser(description="Trích đặc trưng OpenFace 2.0 cho bộ EngageNet")
    ap.add_argument("--data-root", type=Path, default=tmb.DEFAULT_KAGGLE_ROOT)
    ap.add_argument("--out-root", type=Path, default=Path("/kaggle/working/openface_features"))
    ap.add_argument("--split", choices=("Train", "Validation", "Test", "All"), default="All")
    ap.add_argument("--openface-bin", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout-sec", type=int, default=180)
    ap.add_argument(
        "--cap-fps",
        type=float,
        default=30.0,
        help="Chuẩn hóa clip bị lỗi header >60 fps (vd 1000 fps) về tốc độ này qua ffmpeg trước khi chạy OpenFace (0 = tắt)",
    )
    ap.add_argument("--start-idx", type=int, default=0, help="Vị trí clip bắt đầu (chia shard qua nhiều phiên)")
    ap.add_argument("--max-videos", type=int, default=0, help="Số clip tối đa mỗi split (0 = tất cả)")
    args, _unknown = ap.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    extract_openface_features(
        data_root=args.data_root,
        out_root=args.out_root,
        split=args.split,
        openface_bin=args.openface_bin,
        workers=args.workers,
        timeout_sec=args.timeout_sec,
        cap_fps=args.cap_fps,
        start_idx=args.start_idx,
        max_videos=args.max_videos,
    )


if __name__ == "__main__":
    main()
