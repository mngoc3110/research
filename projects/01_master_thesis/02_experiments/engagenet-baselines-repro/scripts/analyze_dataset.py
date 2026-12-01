"""Phân tích bộ dữ liệu EngageNet (EmotiW 2023).

Chạy:
    python scripts/analyze_dataset.py --data-root "<.../04_Du_Lieu_Thuc_Nghiem/EmotiW_2023_EngageNet>" \
        --out outputs/dataset_analysis [--probe-videos 200]

Trả lời các câu hỏi:
  1. Mỗi split có bao nhiêu clip, phân bố 4 lớp thế nào? (mất cân bằng)
  2. Có bao nhiêu người học mỗi split và có bị trùng người giữa các split không? (rò rỉ dữ liệu)
  3. Mỗi người có bao nhiêu clip, nhãn của từng người lệch ra sao? (độc lập người học)
  4. File video / đặc trưng MARLIN có đủ và khớp với file nhãn không?
  5. Video dài/độ phân giải/fps thế nào (lấy mẫu)?
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

LABEL_MAP = {"Not-Engaged": 0, "Barely-engaged": 1, "Engaged": 2, "Highly-Engaged": 3}
LABEL_ORDER = list(LABEL_MAP.keys())
CLIP_RE = re.compile(r"^(?P<subject>subject_\d+_[A-Za-z0-9]+)_vid_(?P<a>\d+)_(?P<b>\d+)\.mp4$")

SPLITS = {
    # split: (thư mục video, thư mục MARLIN, file nhãn)
    "Train": ("Train", "MARLIN_Train", "train_engagement_labels.xlsx"),
    "Validation": ("Validation", "MARLIN_Validation", "validation_engagement_labels.xlsx"),
    "Test": ("Test", "MARLIN_Test", "test_engagement_labels.csv"),
}


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    df = df[["chunk", "label"]].dropna().copy()
    df["chunk"] = df["chunk"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    return df


def parse_clip(name: str):
    m = CLIP_RE.match(name)
    return (m["subject"], int(m["a"]), int(m["b"])) if m else (None, None, None)


def probe_video(path: Path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return dict(fps=fps, frames=n, duration=(n / fps if fps else np.nan), width=w, height=h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", default=Path("outputs/dataset_analysis"), type=Path)
    ap.add_argument("--probe-videos", type=int, default=200, help="số video lấy mẫu để đo fps/độ dài (0 = bỏ qua)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root, out = args.data_root, args.out
    out.mkdir(parents=True, exist_ok=True)

    frames = []
    for split, (vdir, mdir, lfile) in SPLITS.items():
        df = load_labels(root / lfile)
        df["split"] = split
        parsed = df["chunk"].map(parse_clip)
        df["subject"] = parsed.map(lambda t: t[0])
        df["label_id"] = df["label"].map(LABEL_MAP)
        v_on = {q.name for q in tqdm((root / vdir).iterdir(), desc=f"Quét video {split}")}
        m_on = {q.name for q in tqdm((root / mdir).iterdir(), desc=f"Quét MARLIN {split}")}
        df["video_exists"] = df["chunk"].isin(v_on)
        df["marlin_exists"] = df["chunk"].map(lambda c: f"{c}.pt" in m_on)
        df["video_path"] = df["chunk"].map(lambda c: str(root / vdir / c))
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(out / "all_clips.csv", index=False)

    lines = []
    P = lambda *a: (print(*a), lines.append(" ".join(str(x) for x in a)))

    # ---- 1. Quy mô & phân bố lớp ----
    P("=== 1. QUY MÔ & PHÂN BỐ LỚP ===")
    P(f"Tổng số clip trong file nhãn: {len(data)}")
    bad_name = data["subject"].isna().sum()
    bad_label = data["label_id"].isna().sum()
    P(f"Tên clip không parse được: {bad_name} | Nhãn lạ ngoài 4 lớp: {bad_label}")
    cnt = data.pivot_table(index="split", columns="label", values="chunk", aggfunc="count", fill_value=0)
    cnt = cnt.reindex(index=list(SPLITS), columns=LABEL_ORDER, fill_value=0)
    pct = cnt.div(cnt.sum(axis=1), axis=0).mul(100).round(2)
    P("\nSố clip theo lớp:\n" + cnt.assign(Tổng=cnt.sum(axis=1)).to_string())
    P("\nTỷ lệ % theo lớp:\n" + pct.to_string())
    cnt.to_csv(out / "class_counts.csv")
    tot = cnt.sum()
    P(f"\nTỷ lệ lớp lớn nhất / nhỏ nhất (toàn bộ): {tot.max() / tot.min():.2f}x")

    # ---- 2. Người học & rò rỉ ----
    P("\n=== 2. NGƯỜI HỌC & RÒ RỈ GIỮA SPLIT ===")
    subj = {s: set(data.loc[data.split == s, "subject"].dropna()) for s in SPLITS}
    for s, v in subj.items():
        P(f"{s}: {len(v)} người học")
    for a, b in [("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")]:
        P(f"Người học trùng {a} ∩ {b}: {len(subj[a] & subj[b])}")

    # ---- 3. Theo từng người ----
    P("\n=== 3. THEO TỪNG NGƯỜI HỌC ===")
    per = data.groupby(["split", "subject"]).agg(n_clips=("chunk", "count"), mean_label=("label_id", "mean"))
    P(per.groupby("split")["n_clips"].describe().round(2).to_string())
    dom = (
        data.groupby(["subject"])["label"]
        .agg(lambda s: s.value_counts(normalize=True).iloc[0])
        .rename("dominant_share")
    )
    P(f"\nTỷ lệ nhãn chiếm ưu thế của mỗi người: trung vị {dom.median():.2f}, "
      f"{(dom > 0.8).sum()} người có >80% clip cùng một nhãn (nguy cơ mô hình học 'nhận diện người').")
    per.to_csv(out / "per_subject.csv")

    # ---- 4. Tính đầy đủ file ----
    P("\n=== 4. KIỂM TRA FILE ===")
    chk = data.groupby("split")[["video_exists", "marlin_exists"]].agg(["sum", "count"])
    P(chk.to_string())
    for s, (vdir, mdir, _) in SPLITS.items():
        on_disk = {p.name for p in (root / vdir).glob("*.mp4")}
        labeled = set(data.loc[data.split == s, "chunk"])
        P(f"{s}: video trên đĩa không có nhãn = {len(on_disk - labeled)}, nhãn không có video = {len(labeled - on_disk)}, "
          f"nhãn trùng lặp = {data.loc[data.split == s, 'chunk'].duplicated().sum()}")

    # ---- 5. Thuộc tính video (lấy mẫu) ----
    if args.probe_videos > 0:
        P(f"\n=== 5. THUỘC TÍNH VIDEO (mẫu {args.probe_videos}/split) ===")
        rng = np.random.default_rng(args.seed)
        rows = []
        for s in SPLITS:
            sub = data[(data.split == s) & data.video_exists]
            pick = sub.sample(min(args.probe_videos, len(sub)), random_state=int(rng.integers(10**9)))
            for _, r in tqdm(pick.iterrows(), total=len(pick), desc=f"Đọc video {s}"):
                info = probe_video(Path(r["video_path"]))
                if info:
                    rows.append(dict(split=s, chunk=r["chunk"], label=r["label"], **info))
        vp = pd.DataFrame(rows)
        vp.to_csv(out / "video_probe.csv", index=False)
        P(vp[["fps", "frames", "duration", "width", "height"]].describe().round(2).to_string())
        P("Độ phân giải phổ biến:\n" + vp.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).to_string())

    # ---- biểu đồ ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    cnt.plot(kind="bar", ax=ax[0], rot=0)
    ax[0].set_title("Số clip theo lớp")
    pct.plot(kind="bar", ax=ax[1], rot=0)
    ax[1].set_title("Tỷ lệ % theo lớp")
    plt.tight_layout()
    plt.savefig(out / "class_distribution.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    for s in SPLITS:
        ax.hist(per.loc[s]["n_clips"], bins=20, alpha=0.5, label=s)
    ax.set_title("Số clip trên mỗi người học")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out / "clips_per_subject.png", dpi=150)
    plt.close()

    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nĐã lưu kết quả vào: {out.resolve()}")


if __name__ == "__main__":
    main()
