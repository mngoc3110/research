"""Tuyển chọn tập khái niệm hành vi học tập từ ứng viên LLM theo quy trình 3 tầng (LaBo / LF-CBM).

Tuân thủ nghiêm ngặt nguyên tắc chống rò rỉ dữ liệu: Mọi tính toán điểm ảnh & thống kê
chỉ chạy trên tập TRAIN (`94` người ở Official split hoặc `Train` của từng fold CV5).

3 tầng lọc tự động:
  - Tầng 1 (Observability Filter): Loại câu nhắc vật ngoài khung mặt 224x224 hoặc hành vi
    vi mô/âm thanh không quan sát ổn định qua CLIP (`subvocalizing`, `swallows`, `chewing food`...).
  - Tầng 2 (Train-Only Grounding & Discriminability): Tính điểm tương đồng CLIP trên tập Train,
    loại khái niệm "mù thị giác" (`std < min_std`), xếp hạng theo ANOVA F-score (p-value) &
    Mutual Information giữa 4 mức nhãn (0..3).
  - Tầng 3 (Semantic Deduplication & Stratified Coverage): Khử trùng lặp theo ngưỡng cosine CLIP Text
    (`cos > dedup_threshold`, mặc định 0.85, giữ câu F-score cao hơn) và chọn cân bằng
    Top-m câu mỗi vùng (`eyes_gaze`, `eyebrows`, `mouth_jaw`, `head_pose`), bảo đảm đủ 2 cực
    tích cực & tiêu cực.

Ví dụ chạy CLI:
    python scripts/select_concepts_labo.py \
        --candidates concepts_candidates_200.json \
        --splits-csv /content/drive/MyDrive/EngageCLIP_CPL/faces/splits/official_94_11_28.csv \
        --frozen-vis /content/drive/MyDrive/EngageCLIP_CPL/cache/frozen_clip_features.pt \
        --out-dir /content/drive/MyDrive/EngageCLIP_CPL/concept_selection \
        --per-region 15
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
import torch.nn.functional as F
from scipy.stats import f_oneway
from sklearn.feature_selection import mutual_info_classif
from tqdm.auto import tqdm

try:
    from scripts.engageclip_cpl_model import _load_clip_backbone_and_tokenizer
except ImportError:
    from engageclip_cpl_model import _load_clip_backbone_and_tokenizer

# Từ khóa ngoài khung ảnh cắt mặt 224x224 hoặc động học vi mô / âm thanh không nhìn rõ qua frame
UNOBSERVABLE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(phone|laptop|keyboard|notebook|desk|chair|shoulder|shoulders)\b", "outside_face_crop"),
    (r"\b(subvocaliz\w*|swallows?|singing|humming|audio|sound)\b", "audio_or_unseen_micro"),
    (r"\b(blink\w*\s+at\s+a\s+normal|suppressing\s+blink\s+frequency)\b", "temporal_blink_rate_only"),
    (r"\b(despite\s+changing\s+screen|off-beat)\b", "external_screen_context"),
    (r"\b(chewing\s+food|chewing\s+inner\s+cheek)\b", "ambiguous_chewing"),
)


def load_candidate_bank(path: Path) -> list[dict[str, Any]]:
    """Đọc file JSON ứng viên `{region: [{"phrase": ...}, ...]}` hoặc list phẳng."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    if isinstance(raw, dict):
        for region, entries in raw.items():
            for entry in entries:
                if isinstance(entry, str):
                    items.append({"region": region, "phrase": entry, "primary_cues": "", "likely_levels": []})
                else:
                    items.append(
                        {
                            "region": region,
                            "phrase": str(entry["phrase"]).strip(),
                            "primary_cues": str(entry.get("primary_cues", "")),
                            "likely_levels": list(entry.get("likely_levels", [])),
                        }
                    )
    elif isinstance(raw, list):
        for entry in raw:
            items.append(
                {
                    "region": str(entry.get("region", "general")),
                    "phrase": str(entry["phrase"]).strip(),
                    "primary_cues": str(entry.get("primary_cues", "")),
                    "likely_levels": list(entry.get("likely_levels", [])),
                }
            )
    else:
        raise ValueError(f"Định dạng JSON concept không hợp lệ: {path}")
    return items


def filter_stage1_observability(candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Tầng 1: Loại các khái niệm không quan sát trực tiếp được trên ảnh cắt mặt 224x224."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for item in candidates:
        phrase_lc = item["phrase"].lower()
        reason = None
        for pattern, tag in UNOBSERVABLE_PATTERNS:
            if re.search(pattern, phrase_lc):
                reason = tag
                break
        if reason is not None:
            dropped.append({**item, "stage": "stage1_drop", "drop_reason": reason})
        else:
            kept.append({**item, "stage": "stage1_pass", "drop_reason": ""})
    return kept, dropped


@torch.no_grad()
def score_concepts_on_train(
    concepts: list[dict[str, Any]],
    train_vis: torch.Tensor,
    train_labels: np.ndarray,
    clip_model: Any,
    tokenizer: Any,
    device: torch.device,
    prompt_prefix: str = "A close-up video frame of a student",
    seed: int = 42,
) -> tuple[pd.DataFrame, torch.Tensor]:
    """Tầng 2: Chấm std_sim, ANOVA F-score, p-value và Mutual Information chỉ trên tập Train."""
    texts = [f"{prompt_prefix} {c['phrase']}." for c in concepts]
    clip_model = clip_model.to(device).eval()
    tokens = tokenizer(texts).to(device)
    t_embs = F.normalize(clip_model.encode_text(tokens).float(), dim=-1).cpu()  # (M, D')

    v_norm = F.normalize(train_vis.float().cpu(), dim=-1)  # (N_tr, D')
    sim_mat = (v_norm @ t_embs.T).numpy()  # (N_tr, M)

    mi_scores = mutual_info_classif(sim_mat, train_labels, discrete_features=False, random_state=seed)
    classes = sorted(np.unique(train_labels).tolist())
    class_masks = [train_labels == cls for cls in classes]

    rows: list[dict[str, Any]] = []
    for j, c in enumerate(tqdm(concepts, desc="Chấm điểm F-score & MI trên Train", leave=False)):
        col = sim_mat[:, j]
        groups = [col[m] for m in class_masks if np.any(m)]
        if len(groups) >= 2:
            f_val, p_val = f_oneway(*groups)
        else:
            f_val, p_val = 0.0, 1.0
        f_val = 0.0 if np.isnan(f_val) else float(f_val)
        p_val = 1.0 if np.isnan(p_val) else float(p_val)

        lvls = c.get("likely_levels", [])
        polarity = (
            "negative"
            if any(x in ("Not Engaged", "Barely Engaged") for x in lvls)
            and not any(x in ("Engaged", "Highly Engaged") for x in lvls)
            else "positive"
        )
        rows.append(
            {
                "idx": j,
                "region": c["region"],
                "phrase": c["phrase"],
                "primary_cues": c.get("primary_cues", ""),
                "likely_levels": "|".join(lvls),
                "polarity": polarity,
                "mean_sim": round(float(col.mean()), 5),
                "std_sim": round(float(col.std()), 5),
                "f_score": round(f_val, 4),
                "p_value": float(p_val),
                "mutual_info": round(float(mi_scores[j]), 5),
            }
        )

    df_scores = pd.DataFrame(rows)
    return df_scores, t_embs


def deduplicate_and_select_regions(
    df_scores: pd.DataFrame,
    text_embs: torch.Tensor,
    dedup_threshold: float = 0.85,
    min_std: float = 0.008,
    per_region_sizes: tuple[int, ...] = (10, 15, 20, 25),
) -> tuple[pd.DataFrame, dict[int, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    """Tầng 3: Lọc độ bám thị giác (`std >= min_std`), khử trùng lặp cosine, và chọn Top-m cân bằng từng vùng."""
    df = df_scores.copy()
    df["groundable"] = df["std_sim"] >= min_std
    df["dedup_kept"] = False
    df["dedup_conflict_with"] = ""

    sim_text = (text_embs @ text_embs.T).numpy()
    # Sắp xếp ưu tiên F-score + 100 * MI
    df["combined_score"] = df["f_score"] + 100.0 * df["mutual_info"]
    df_sorted = df.sort_values("combined_score", ascending=False).reset_index(drop=True)

    kept_by_region: dict[str, list[int]] = {}
    for _, row in df_sorted.iterrows():
        orig_idx = int(row["idx"])
        reg = str(row["region"])
        if not bool(row["groundable"]):
            continue
        prev_idxs = kept_by_region.get(reg, [])
        conflict = next((p for p in prev_idxs if float(sim_text[orig_idx, p]) > dedup_threshold), None)
        if conflict is not None:
            df.loc[df["idx"] == orig_idx, "dedup_conflict_with"] = str(df.loc[df["idx"] == conflict, "phrase"].iloc[0])
        else:
            df.loc[df["idx"] == orig_idx, "dedup_kept"] = True
            kept_by_region.setdefault(reg, []).append(orig_idx)

    # Chọn Top-m ở mỗi vùng với ràng buộc cân bằng tối thiểu 40% cực âm & 40% cực dương
    selected_banks: dict[int, dict[str, list[dict[str, Any]]]] = {}
    regions = list(dict.fromkeys(df["region"].tolist()))
    df_clean = df[df["dedup_kept"]].sort_values("combined_score", ascending=False)

    for m in per_region_sizes:
        total_k = m * len(regions)
        bank: dict[str, list[dict[str, Any]]] = {}
        min_pol = max(1, int(m * 0.4))
        for reg in regions:
            sub = df_clean[df_clean["region"] == reg]
            pos = sub[sub["polarity"] == "positive"].head(min_pol)
            neg = sub[sub["polarity"] == "negative"].head(min_pol)
            picked_idx = list(pos["idx"]) + list(neg["idx"])
            rem = sub[~sub["idx"].isin(picked_idx)].head(max(0, m - len(picked_idx)))
            picked = pd.concat([pos, neg, rem], ignore_index=True).sort_values("combined_score", ascending=False).head(m)
            bank[reg] = [
                {
                    "phrase": str(r["phrase"]),
                    "primary_cues": str(r["primary_cues"]),
                    "likely_levels": str(r["likely_levels"]).split("|") if r["likely_levels"] else [],
                    "f_score": float(r["f_score"]),
                    "p_value": float(r["p_value"]),
                    "mutual_info": float(r["mutual_info"]),
                    "std_sim": float(r["std_sim"]),
                }
                for _, r in picked.iterrows()
            ]
        selected_banks[total_k] = bank

    stats = {
        "stage0_raw_candidates": int(len(df)),
        "stage2_groundable_pass": int(df["groundable"].sum()),
        "stage3_after_dedup": int(df["dedup_kept"].sum()),
        "dedup_threshold": dedup_threshold,
        "min_std": min_std,
        "available_bank_sizes": sorted(selected_banks.keys()),
    }
    return df.sort_values(["region", "combined_score"], ascending=[True, False]), selected_banks, stats


def run_select_concepts(
    candidates_path: Path,
    splits_csv: Path,
    frozen_vis_path: Path,
    out_dir: Path,
    split_col: str = "official_split",
    train_split_name: str = "Train",
    dedup_threshold: float = 0.85,
    min_std: float = 0.008,
    per_region_sizes: tuple[int, ...] = (10, 15, 20, 25),
    backbone: str = "ViT-B-32",
    pretrained: str = "openai",
    clip_model: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Chạy trọn quy trình lọc 3 tầng LaBo trên chỉ tập Train và lưu báo cáo + JSON các kích thước I*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_candidates = load_candidate_bank(candidates_path)
    stage1_kept, stage1_dropped = filter_stage1_observability(raw_candidates)

    df_sp = pd.read_csv(splits_csv)
    df_tr = df_sp[df_sp[split_col] == train_split_name].reset_index(drop=True)

    feat_bundle = torch.load(frozen_vis_path, map_location="cpu", weights_only=False)
    vis_map = feat_bundle["clip_mean"] if "clip_mean" in feat_bundle else feat_bundle

    train_vecs = []
    train_lbls = []
    for row in df_tr.itertuples(index=False):
        if row.clip_id in vis_map:
            train_vecs.append(vis_map[row.clip_id])
            train_lbls.append(int(row.label_id))
    train_vis = torch.stack(train_vecs, dim=0)
    train_labels = np.asarray(train_lbls, dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if clip_model is None or tokenizer is None:
        clip_model, tokenizer = _load_clip_backbone_and_tokenizer(backbone, pretrained)

    df_scores, t_embs = score_concepts_on_train(
        concepts=stage1_kept,
        train_vis=train_vis,
        train_labels=train_labels,
        clip_model=clip_model,
        tokenizer=tokenizer,
        device=device,
    )
    df_report, banks, sel_stats = deduplicate_and_select_regions(
        df_scores=df_scores,
        text_embs=t_embs,
        dedup_threshold=dedup_threshold,
        min_std=min_std,
        per_region_sizes=per_region_sizes,
    )

    df_drop = pd.DataFrame(
        [
            {
                "region": d["region"],
                "phrase": d["phrase"],
                "primary_cues": d.get("primary_cues", ""),
                "likely_levels": "|".join(d.get("likely_levels", [])),
                "groundable": False,
                "dedup_kept": False,
                "dedup_conflict_with": d["drop_reason"],
            }
            for d in stage1_dropped
        ]
    )
    pd.concat([df_report, df_drop], ignore_index=True).to_csv(out_dir / "concept_selection_report.csv", index=False)

    saved_files: dict[int, str] = {}
    for total_k, bank in banks.items():
        p = out_dir / f"concepts_selected_{total_k}.json"
        p.write_text(json.dumps(bank, indent=2, ensure_ascii=False), encoding="utf-8")
        saved_files[total_k] = str(p)

    full_stats = {
        "n_raw_candidates": len(raw_candidates),
        "n_stage1_dropped": len(stage1_dropped),
        "n_stage1_kept": len(stage1_kept),
        "n_train_clips_used": len(train_vecs),
        "n_train_subjects_used": int(df_tr["subject_id"].nunique()) if "subject_id" in df_tr.columns else None,
        **sel_stats,
        "saved_banks": saved_files,
    }
    (out_dir / "concept_selection_stats.json").write_text(
        json.dumps(full_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return full_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Lọc 3 tầng LaBo/LF-CBM cho 200 khái niệm ứng viên chỉ trên tập Train.")
    parser.add_argument("--candidates", type=Path, default=Path("concepts_candidates_200.json"))
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--frozen-vis", type=Path, required=True, help="File frozen_clip_features.pt hoặc frozen_clip_visual.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split-col", type=str, default="official_split")
    parser.add_argument("--train-split-name", type=str, default="Train")
    parser.add_argument("--dedup-threshold", type=float, default=0.85)
    parser.add_argument("--min-std", type=float, default=0.008)
    parser.add_argument("--per-region", type=int, nargs="+", default=[10, 15, 20, 25])
    args = parser.parse_args()

    stats = run_select_concepts(
        candidates_path=args.candidates,
        splits_csv=args.splits_csv,
        frozen_vis_path=args.frozen_vis,
        out_dir=args.out_dir,
        split_col=args.split_col,
        train_split_name=args.train_split_name,
        dedup_threshold=args.dedup_threshold,
        min_std=args.min_std,
        per_region_sizes=tuple(args.per_region),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
