"""Huấn luyện & đánh giá EngageCLIP + CPL (tích hợp nguyên khối Concept-Guided Prompt Learning) trên 2 giao thức:

  1. `--protocol official`: Giao thức chuẩn EmotiW 2023 / EngageNet (94 / 11 / 28 người, 3 seeds).
  2. `--protocol cv5`: Giao thức giống EngageCLIP (5-fold Subject-Independent CV, tỷ lệ 3:1:1).

Tích hợp đầy đủ cả 2 phần thử nghiệm đối chứng:
  - So sánh trực tiếp với EngageCLIP gốc (thay Text Prompt Learner `[u_1..u_8]` + VTPLM bằng CPL).
  - Ablation chuẩn CPL Table 4 (`Video-Branch Base` -> `+ CGP` -> `+ CGP + P` -> `+ CGP + P + TA`).
  - Hỗ trợ `AMP fp16`, gradient accumulation, checkpoint trainable-only tự dọn dẹp và xuất giải thích Top-K concept.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T
from tqdm.auto import tqdm

try:
    from scripts.cpl_concept_cache import (
        CLIP_MEAN,
        CLIP_STD,
        ENGAGENET_CLASS_NAMES,
        ConceptCacheArtifacts,
        build_visual_concept_cache,
        extract_frozen_clip_visual_features,
    )
    from scripts.engageclip_cpl_model import EngageCLIPCPL, EngageCLIPCPLConfig
except ImportError:
    from cpl_concept_cache import (
        CLIP_MEAN,
        CLIP_STD,
        ENGAGENET_CLASS_NAMES,
        ConceptCacheArtifacts,
        build_visual_concept_cache,
        extract_frozen_clip_visual_features,
    )
    from engageclip_cpl_model import EngageCLIPCPL, EngageCLIPCPLConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(targets), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def compute_all_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    preds = probs.argmax(axis=1)
    acc_pct = float(accuracy_score(targets, preds) * 100.0)
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    uar = float(recall_score(targets, preds, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(targets, preds, weights="quadratic"))
    class_vals = np.arange(probs.shape[1], dtype=np.float64)
    expected_score = (probs * class_vals[None, :]).sum(axis=1)
    mae_expected = float(np.abs(expected_score - targets).mean())
    ece = compute_ece(probs, targets)
    cm = confusion_matrix(targets, preds, labels=list(range(probs.shape[1])))
    extreme_jumps_0_3 = int(cm[0, 3] + cm[3, 0]) if cm.shape == (4, 4) else 0
    return {
        "acc_pct": round(acc_pct, 4),
        "macro_f1": round(macro_f1, 6),
        "uar": round(uar, 6),
        "qwk": round(qwk, 6),
        "mae_expected": round(mae_expected, 6),
        "ece": round(ece, 6),
        "extreme_jumps_0_3": extreme_jumps_0_3,
        "confusion_matrix": cm.tolist(),
    }


def _trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_keys}


@torch.no_grad()
def precompute_prompt_text_features(
    clip_model: Any,
    tokenizer: Any,
    cache: ConceptCacheArtifacts,
    clip_ids: list[str],
    class_names: tuple[str, ...],
    use_cgp: bool,
    device: torch.device,
    use_amp: bool = True,
    batch_size: int = 128,
) -> dict[str, torch.Tensor]:
    """Mã hóa trước `f_t` `(K_cls, D')` từ Frozen CLIP Text Encoder để tăng tốc train gấp 3x."""
    clip_model = clip_model.to(device).eval()

    def _encode_batch(texts: list[str]) -> torch.Tensor:
        toks = tokenizer(texts).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            emb = clip_model.encode_text(toks)
        return emb.float().cpu()

    if not use_cgp:
        base_texts = [f"A facial sequence of a {c} student." for c in class_names]
        base_emb = _encode_batch(base_texts)  # (K_cls, D')
        return {cid: base_emb.clone() for cid in clip_ids}

    # Lọc các tổ hợp Top-K duy nhất để tránh mã hóa lặp lại
    unique_prompts: dict[tuple[int, ...], torch.Tensor] = {}
    unique_keys = list({tuple(cache.clip_topk_indices[cid]) for cid in clip_ids if cid in cache.clip_topk_indices})
    for i0 in tqdm(range(0, len(unique_keys), batch_size), desc="Mã hóa Concept-Guided Prompts", leave=False):
        chunk = unique_keys[i0 : i0 + batch_size]
        flat_texts = [cache.build_prompt_for_indices(list(k), c) for k in chunk for c in class_names]
        embs = _encode_batch(flat_texts).reshape(len(chunk), len(class_names), -1)
        for k, e in zip(chunk, embs):
            unique_prompts[k] = e

    return {cid: unique_prompts[tuple(cache.clip_topk_indices[cid])] for cid in clip_ids if cid in cache.clip_topk_indices}


class EngageCLIPCPLDataset(Dataset):
    """Đọc chuỗi khuôn mặt `.npz` + `f_t` (B, K_cls, D') đã gắn sẵn concept prompt."""

    def __init__(
        self,
        df: pd.DataFrame,
        faces_dir: Path,
        text_feat_map: dict[str, torch.Tensor],
        is_train: bool = True,
        dual_train_views: bool = True,
        image_size: int = 224,
    ) -> None:
        self.faces_dir = faces_dir
        self.text_feat_map = text_feat_map
        self.samples: list[tuple[str, int, str]] = []

        for row in df.itertuples(index=False):
            npz_path = faces_dir / f"{row.clip_id}.npz"
            if not npz_path.is_file() or row.clip_id not in text_feat_map:
                continue
            self.samples.append((row.clip_id, int(row.label_id), "view_0"))
            if is_train and dual_train_views:
                self.samples.append((row.clip_id, int(row.label_id), "view_1"))

        if is_train:
            self.transform = T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.8, 1.0), antialias=True),
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomRotation(degrees=10),
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )
        else:
            self.transform = T.Compose(
                [
                    T.Resize((image_size, image_size), antialias=True),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, str]:
        clip_id, label_id, view_key = self.samples[idx]
        with np.load(self.faces_dir / f"{clip_id}.npz", allow_pickle=True) as data:
            jpg_key = f"{view_key}_jpg"
            if jpg_key in data or "view_0_jpg" in data:
                blobs = data[jpg_key] if jpg_key in data else data["view_0_jpg"]
                frames = [
                    cv2.cvtColor(cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    for b in blobs
                ]
                arr = np.stack(frames, axis=0)
            else:
                arr = data[view_key] if view_key in data else data["view_0"]
        vid = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)
        return self.transform(vid), self.text_feat_map[clip_id], label_id, clip_id


@torch.no_grad()
def evaluate_cpl(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_cids: list[str] = []
    for frames, text_feats, targets, cids in tqdm(loader, desc=desc, leave=False):
        frames = frames.to(device, non_blocking=True)
        text_feats = text_feats.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, text_features=text_feats)
        all_logits.append(out["logits"].float().cpu().numpy())
        all_targets.append(targets.numpy())
        all_cids.extend(list(cids))

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    preds_np = logits_np.argmax(axis=1)
    metrics = compute_all_metrics(logits_np, targets_np)
    per_clip = [
        {"clip_id": cid, "y_true": int(yt), "y_pred": int(yp)}
        for cid, yt, yp in zip(all_cids, targets_np.tolist(), preds_np.tolist())
    ]
    return metrics, per_clip


def train_one_cpl_run(
    run_name: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    faces_dir: Path,
    run_dir: Path,
    cfg: EngageCLIPCPLConfig,
    cache: ConceptCacheArtifacts,
    text_feat_map: dict[str, torch.Tensor],
    seed: int,
    epochs: int = 50,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr_vision: float = 1e-5,
    lr_temporal: float = 1e-2,
    lr_cpl: float = 1e-3,
    weight_decay: float = 1e-4,
    use_amp: bool = True,
    use_class_weight: bool = False,
    dual_train_views: bool = True,
    num_workers: int = 0,
    resume: bool = True,
    keep_best_ckpt: bool = False,
) -> dict[str, Any]:
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_train = EngageCLIPCPLDataset(df_train, faces_dir, text_feat_map, is_train=True, dual_train_views=dual_train_views)
    ds_val = EngageCLIPCPLDataset(df_val, faces_dir, text_feat_map, is_train=False, dual_train_views=False)
    ds_test = EngageCLIPCPLDataset(df_test, faces_dir, text_feat_map, is_train=False, dual_train_views=False)

    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=len(ds_train) >= batch_size)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = EngageCLIPCPL(cfg).to(device)
    trainable_params = model.count_trainable_parameters()

    if use_class_weight:
        counts = np.bincount(df_train["label_id"].to_numpy(), minlength=4).astype(np.float64)
        weights = counts.sum() / (4.0 * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    param_groups = model.get_optimizer_param_groups(
        lr_vision=lr_vision, lr_temporal=lr_temporal, lr_cpl=lr_cpl, weight_decay=weight_decay
    )
    optimizer = torch.optim.SGD(param_groups, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 40], gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    last_ckpt = run_dir / "checkpoint_last.pt"
    best_ckpt = run_dir / "checkpoint_best.pt"
    start_epoch = 1
    best_val_acc = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    if resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        print(f"[Resume] {run_name}: tiếp tục từ epoch {start_epoch}/{epochs}")

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_steps = 0
        opt_applied = False

        pbar = tqdm(dl_train, desc=f"{run_name} | Ep {epoch:02d}/{epochs}", leave=False)
        for step, (frames, text_feats, targets, _) in enumerate(pbar, start=1):
            frames = frames.to(device, non_blocking=True)
            text_feats = text_feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model(frames, text_features=text_feats)
                loss = criterion(out["logits"], targets) / float(grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(grad_accum)
            n_steps += 1

            if step % grad_accum == 0 or step == len(dl_train):
                prev_scale = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    opt_applied = True
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}")

        if opt_applied:
            scheduler.step()

        val_metrics, _ = evaluate_cpl(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Val Ep {epoch:02d}")
        ep_row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n_steps, 1), 5),
            "val_acc_pct": val_metrics["acc_pct"],
            "val_uar": val_metrics["uar"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_qwk": val_metrics["qwk"],
        }
        history.append(ep_row)

        if val_metrics["acc_pct"] > best_val_acc:
            best_val_acc = val_metrics["acc_pct"]
            best_epoch = epoch
            torch.save({"epoch": epoch, "model": _trainable_state_dict(model), "val_metrics": val_metrics}, best_ckpt)

        if epoch < epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model": _trainable_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                last_ckpt,
            )
        print(
            f"[{run_name}] Ep {epoch:02d}/{epochs} | loss={ep_row['train_loss']:.4f} | "
            f"val_acc={val_metrics['acc_pct']:.2f}% | val_uar={val_metrics['uar']:.4f} | "
            f"val_f1={val_metrics['macro_f1']:.4f} | best={best_val_acc:.2f}%@ep{best_epoch}"
        )

    if best_ckpt.is_file():
        best_state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(best_state["model"], strict=False)
    val_best_metrics, _ = evaluate_cpl(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Best Val")
    test_metrics, test_preds = evaluate_cpl(model, dl_test, device, use_amp=use_amp, desc=f"{run_name} | Best Test")

    # Lưu kèm top-K khái niệm giải thích cho từng mẫu Test
    explanations = [
        {
            **rec,
            "top_concepts": [cache.concepts[i] for i in cache.clip_topk_indices.get(rec["clip_id"], [])],
            "top_scores": cache.clip_topk_scores.get(rec["clip_id"], []),
        }
        for rec in test_preds
    ]
    (run_dir / "test_concept_explanations.json").write_text(
        json.dumps(explanations, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if last_ckpt.is_file():
        last_ckpt.unlink()
    if not keep_best_ckpt and best_ckpt.is_file():
        best_ckpt.unlink()

    result = {
        "run_name": run_name,
        "seed": seed,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "val": val_best_metrics,
        "test": test_metrics,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def summarize_cpl_runs(runs: list[dict[str, Any]], protocol: str, exp_name: str, out_dir: Path) -> pd.DataFrame:
    rows = []
    for r in runs:
        for split_key in ("val", "test"):
            m = r[split_key]
            rows.append(
                {
                    "experiment": exp_name,
                    "protocol": protocol,
                    "run_name": r["run_name"],
                    "seed": r["seed"],
                    "split": split_key,
                    "best_epoch": r["best_epoch"],
                    "trainable_params": r["trainable_params"],
                    "acc_pct": m["acc_pct"],
                    "macro_f1": m["macro_f1"],
                    "uar": m["uar"],
                    "qwk": m["qwk"],
                    "mae_expected": m["mae_expected"],
                    "ece": m["ece"],
                    "extreme_jumps_0_3": m["extreme_jumps_0_3"],
                }
            )
    df_runs = pd.DataFrame(rows)
    df_runs.to_csv(out_dir / "summary_per_run.csv", index=False)

    metric_cols = ["acc_pct", "macro_f1", "uar", "qwk", "mae_expected", "ece", "extreme_jumps_0_3"]
    agg_rows = []
    for split_key, grp in df_runs.groupby("split", sort=False):
        row: dict[str, Any] = {
            "experiment": exp_name,
            "protocol": protocol,
            "split": split_key,
            "n_runs": len(grp),
            "trainable_params": int(grp["trainable_params"].iloc[0]),
            "mean_best_ep": round(float(grp["best_epoch"].mean()), 1),
        }
        for col in metric_cols:
            mu = float(grp[col].mean())
            sd = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            row[col] = f"{mu:.2f} ± {sd:.2f}" if col == "acc_pct" else (f"{mu:.1f} ± {sd:.1f}" if col == "extreme_jumps_0_3" else f"{mu:.4f} ± {sd:.4f}")
        agg_rows.append(row)

    df_stats = pd.DataFrame(agg_rows)
    df_stats.to_csv(out_dir / "summary_mean_std.csv", index=False)
    return df_stats


def run_engageclip_cpl_suite(
    faces_root: Path,
    out_root: Path,
    seeds: tuple[int, ...] = (42, 123, 2024),
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    epochs: int = 50,
    batch_size: int = 8,
    grad_accum: int = 4,
    top_k_concepts: int = 10,
    top_m_proto: int = 1,
    use_amp: bool = True,
    dual_train_views: bool = True,
    num_workers: int = 0,
    resume: bool = True,
    run_official_full: bool = True,
    run_cv5_full: bool = True,
    run_cpl_ablation: bool = True,
) -> pd.DataFrame:
    """Chạy đầy đủ EngageCLIP + CPL (Official + CV5 + Ablation Table 4 CPL)."""
    import open_clip

    faces_dir = faces_root / "faces_npz"
    splits_dir = faces_root / "splits"
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", force_quick_gelu=True
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    df_off = pd.read_csv(splits_dir / "official_94_11_28.csv")
    all_cids = [cid for cid in df_off["clip_id"].tolist() if (faces_dir / f"{cid}.npz").is_file()]
    vis_cache_path = out_root / "frozen_clip_visual.pt"
    if resume and vis_cache_path.is_file():
        precomputed_vis = torch.load(vis_cache_path, map_location="cpu", weights_only=False)
    else:
        precomputed_vis = extract_frozen_clip_visual_features(
            clip_model=clip_model, clip_ids=all_cids, faces_dir=faces_dir, device=device, use_amp=use_amp, num_workers=num_workers
        )
        torch.save(precomputed_vis, vis_cache_path)

    all_tables: list[pd.DataFrame] = []

    def _get_cache_and_tf(tag: str, df_split: pd.DataFrame, train_cids: list[str], use_cgp: bool):
        cpath = out_root / "caches" / f"{tag}_cache.pt"
        if resume and cpath.is_file():
            cache = ConceptCacheArtifacts.load(cpath)
        else:
            cache = build_visual_concept_cache(
                clip_model=clip_model,
                tokenizer=tokenizer,
                df_all=df_split,
                train_clip_ids=train_cids,
                faces_dir=faces_dir,
                device=device,
                top_k=top_k_concepts,
                top_m_proto=top_m_proto,
                use_amp=use_amp,
                num_workers=num_workers,
                precomputed_visual=precomputed_vis,
            )
            cache.save(cpath)
        tf_map = precompute_prompt_text_features(
            clip_model=clip_model,
            tokenizer=tokenizer,
            cache=cache,
            clip_ids=df_split["clip_id"].tolist(),
            class_names=ENGAGENET_CLASS_NAMES,
            use_cgp=use_cgp,
            device=device,
            use_amp=use_amp,
        )
        return cache, tf_map

    # 1. Official 94/11/28 — Full CPL & Ablation Table 4 CPL
    official_configs: list[tuple[str, EngageCLIPCPLConfig]] = []
    if run_official_full:
        official_configs.append(("01_cpl_full_official", EngageCLIPCPLConfig(top_k_concepts=top_k_concepts)))
    if run_cpl_ablation:
        official_configs.extend(
            [
                ("02_cpl_base_no_cgp_no_p_no_ta", EngageCLIPCPLConfig(use_cgp=False, use_projector=False, use_task_adapter=False)),
                ("03_cpl_cgp_only", EngageCLIPCPLConfig(use_cgp=True, use_projector=False, use_task_adapter=False, top_k_concepts=top_k_concepts)),
                ("04_cpl_cgp_projector", EngageCLIPCPLConfig(use_cgp=True, use_projector=True, use_task_adapter=False, top_k_concepts=top_k_concepts)),
            ]
        )

    if official_configs:
        df_tr = df_off[df_off["official_split"] == "Train"].reset_index(drop=True)
        df_va = df_off[df_off["official_split"] == "Validation"].reset_index(drop=True)
        df_te = df_off[df_off["official_split"] == "Test"].reset_index(drop=True)
        cache_off, tf_cgp = _get_cache_and_tf("official", df_off, df_tr["clip_id"].tolist(), use_cgp=True)
        _, tf_nocgp = _get_cache_and_tf("official", df_off, df_tr["clip_id"].tolist(), use_cgp=False)

        for exp_name, cfg in tqdm(official_configs, desc="EngageCLIP+CPL Official"):
            exp_dir = out_root / exp_name
            exp_dir.mkdir(parents=True, exist_ok=True)
            tf_use = tf_cgp if cfg.use_cgp else tf_nocgp
            runs = []
            for s in tqdm(seeds, desc=f"[{exp_name}] seeds", leave=False):
                rdir = exp_dir / f"seed_{s}"
                mpath = rdir / "metrics.json"
                if resume and mpath.is_file():
                    runs.append(json.loads(mpath.read_text(encoding="utf-8")))
                    continue
                runs.append(
                    train_one_cpl_run(
                        run_name=f"{exp_name}_s{s}",
                        df_train=df_tr,
                        df_val=df_va,
                        df_test=df_te,
                        faces_dir=faces_dir,
                        run_dir=rdir,
                        cfg=cfg,
                        cache=cache_off,
                        text_feat_map=tf_use,
                        seed=s,
                        epochs=epochs,
                        batch_size=batch_size,
                        grad_accum=grad_accum,
                        use_amp=use_amp,
                        dual_train_views=dual_train_views,
                        num_workers=num_workers,
                        resume=resume,
                        keep_best_ckpt=(exp_name == "01_cpl_full_official"),
                    )
                )
            all_tables.append(summarize_cpl_runs(runs, "official", exp_name, exp_dir))

    # 2. Protocol 2: 5-Fold CV 3:1:1 (Cache tách riêng theo Train của từng Fold để chống rò rỉ)
    if run_cv5_full:
        df_cv = pd.read_csv(splits_dir / "cv5_3_1_1.csv")
        exp_name = "05_cpl_full_cv5_3_1_1"
        exp_dir = out_root / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg = EngageCLIPCPLConfig(top_k_concepts=top_k_concepts)
        runs = []
        for f in tqdm(folds, desc=f"[{exp_name}] folds"):
            rdir = exp_dir / f"fold_{f}"
            mpath = rdir / "metrics.json"
            if resume and mpath.is_file():
                runs.append(json.loads(mpath.read_text(encoding="utf-8")))
                continue
            col = f"fold_{f}_split"
            df_tr = df_cv[df_cv[col] == "Train"].reset_index(drop=True)
            df_va = df_cv[df_cv[col] == "Validation"].reset_index(drop=True)
            df_te = df_cv[df_cv[col] == "Test"].reset_index(drop=True)
            cache_f, tf_f = _get_cache_and_tf(f"cv5_fold{f}", df_cv, df_tr["clip_id"].tolist(), use_cgp=True)
            runs.append(
                train_one_cpl_run(
                    run_name=f"{exp_name}_f{f}",
                    df_train=df_tr,
                    df_val=df_va,
                    df_test=df_te,
                    faces_dir=faces_dir,
                    run_dir=rdir,
                    cfg=cfg,
                    cache=cache_f,
                    text_feat_map=tf_f,
                    seed=42 + f,
                    epochs=epochs,
                    batch_size=batch_size,
                    grad_accum=grad_accum,
                    use_amp=use_amp,
                    dual_train_views=dual_train_views,
                    num_workers=num_workers,
                    resume=resume,
                    keep_best_ckpt=True,
                )
            )
        all_tables.append(summarize_cpl_runs(runs, "cv5", exp_name, exp_dir))

    df_all = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()
    df_all.to_csv(out_root / "summary_cpl_all.csv", index=False)
    return df_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy EngageCLIP + CPL (AAAI 2024) trên EngageNet.")
    parser.add_argument("--faces-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-m-proto", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    df = run_engageclip_cpl_suite(
        faces_root=args.faces_root,
        out_root=args.out_dir,
        seeds=tuple(args.seeds),
        folds=tuple(args.folds),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        top_k_concepts=args.top_k,
        top_m_proto=args.top_m_proto,
        use_amp=args.amp,
        resume=args.resume,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
