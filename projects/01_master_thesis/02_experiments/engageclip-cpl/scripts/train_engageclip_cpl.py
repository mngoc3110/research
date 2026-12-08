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
from contextlib import contextmanager
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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
        extract_frozen_clip_multi_features,
    )
    from scripts.engageclip_cpl_model import (
        EngageCLIPCPL,
        EngageCLIPCPLConfig,
        FrozenFastCLIPCPL,
        _load_clip_backbone_and_tokenizer,
    )
except ImportError:
    from cpl_concept_cache import (
        CLIP_MEAN,
        CLIP_STD,
        ENGAGENET_CLASS_NAMES,
        ConceptCacheArtifacts,
        build_visual_concept_cache,
        extract_frozen_clip_multi_features,
    )
    from engageclip_cpl_model import (
        EngageCLIPCPL,
        EngageCLIPCPLConfig,
        FrozenFastCLIPCPL,
        _load_clip_backbone_and_tokenizer,
    )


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


class _TrainableEMA:
    """EMA nhẹ chỉ giữ bản sao tham số khả huấn (~44M), không nhân đôi backbone CLIP đóng băng."""

    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().float().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int | None = None) -> None:
        eff_decay = self.decay
        if step is not None and step > 0:
            eff_decay = min(self.decay, float(1 + step) / float(10 + step))
        one_minus = 1.0 - eff_decay
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            buf = self.shadow.get(name)
            p_fp32 = param.detach().float()
            if buf is None or buf.device != p_fp32.device:
                self.shadow[name] = p_fp32.clone()
            else:
                buf.mul_(eff_decay).add_(p_fp32, alpha=one_minus)

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        backup: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in self.shadow:
                        backup[name] = param.data.detach().clone()
                        param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.data.copy_(backup[name])

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor] | None) -> None:
        if not state:
            return
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=self.shadow[k].device, dtype=torch.float32).clone()


def _build_smoothed_targets(
    targets: torch.Tensor,
    num_classes: int,
    label_smoothing: float,
) -> torch.Tensor:
    one_hot = F.one_hot(targets, num_classes=num_classes).float()
    if label_smoothing <= 0.0:
        return one_hot
    return one_hot * (1.0 - label_smoothing) + (label_smoothing / float(num_classes))


def _soft_cross_entropy(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    if class_weights is not None:
        per_class = -(soft_targets * log_probs) * class_weights.view(1, -1)
        weight_norm = (soft_targets * class_weights.view(1, -1)).sum(dim=-1).clamp_min(1e-6)
        return (per_class.sum(dim=-1) / weight_norm).mean()
    return -(soft_targets * log_probs).sum(dim=-1).mean()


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
    """Mã hóa trước `f_t` `(K_cls, D')` kèm khử suy biến đồng nhất giữa 4 lớp (`cos < 0.80`)."""
    clip_model = clip_model.to(device).eval()

    def _encode_batch(texts: list[str]) -> torch.Tensor:
        toks = tokenizer(texts).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            emb = clip_model.encode_text(toks)
        return F.normalize(emb.float(), dim=-1, eps=1e-6).cpu()

    base_texts = [f"A facial sequence of a {c} student." for c in class_names]
    base_raw = _encode_batch(base_texts)  # (K_cls, D')
    base_debias = F.normalize(base_raw - 0.85 * base_raw.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    if not use_cgp:
        return {cid: base_debias.clone() for cid in clip_ids}

    # Lọc các tổ hợp Top-K duy nhất để tránh mã hóa lặp lại
    unique_prompts: dict[tuple[int, ...], torch.Tensor] = {}
    unique_keys = list({tuple(cache.clip_topk_indices[cid]) for cid in clip_ids if cid in cache.clip_topk_indices})
    for i0 in tqdm(range(0, len(unique_keys), batch_size), desc="Mã hóa Concept-Guided Prompts", leave=False):
        chunk = unique_keys[i0 : i0 + batch_size]
        flat_texts = [cache.build_prompt_for_indices(list(k), c) for k in chunk for c in class_names]
        embs = _encode_batch(flat_texts).reshape(len(chunk), len(class_names), -1)
        for k, e in zip(chunk, embs):
            e_debias = F.normalize(e - 0.92 * e.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            unique_prompts[k] = F.normalize(0.5 * base_debias + 0.5 * e_debias, dim=-1, eps=1e-6)

    return {cid: unique_prompts[tuple(cache.clip_topk_indices[cid])] for cid in clip_ids if cid in cache.clip_topk_indices}


class FrozenFeatureCPLDataset(Dataset):
    """Dataset siêu nhanh đọc feature đã trích sẵn `(T, D')` + `(Q, D_vis)` + `f_t` `(K_cls, D')`."""

    def __init__(
        self,
        df: pd.DataFrame,
        frame_embs_map: dict[str, torch.Tensor],
        multi_level_map: dict[str, torch.Tensor],
        text_feat_map: dict[str, torch.Tensor],
    ) -> None:
        self.samples: list[tuple[str, int]] = []
        self.frame_embs_map = frame_embs_map
        self.multi_level_map = multi_level_map
        self.text_feat_map = text_feat_map
        for row in tqdm(df.itertuples(index=False), total=len(df), desc="Index Frozen Features", leave=False):
            cid = row.clip_id
            if cid in frame_embs_map and cid in multi_level_map and cid in text_feat_map:
                self.samples.append((cid, int(row.label_id)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, str]:
        cid, label_id = self.samples[idx]
        return self.frame_embs_map[cid], self.multi_level_map[cid], self.text_feat_map[cid], label_id, cid


@torch.no_grad()
def evaluate_fast_frozen(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_cids: list[str] = []
    for f_embs, m_vis, t_feats, targets, cids in loader:
        out = model(
            f_embs.to(device, non_blocking=True),
            m_vis.to(device, non_blocking=True),
            t_feats.to(device, non_blocking=True),
        )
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


def train_one_fast_frozen_run(
    run_name: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feat_bundle: dict[str, dict[str, torch.Tensor]],
    run_dir: Path,
    cfg: EngageCLIPCPLConfig,
    cache: ConceptCacheArtifacts,
    text_feat_map: dict[str, torch.Tensor],
    seed: int,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-4,
    weight_decay: float = 5e-2,
    use_class_weight: bool = False,
    keep_best_ckpt: bool = False,
    label_smoothing: float = 0.1,
    prior_weight: float = 0.0,
    mixup_alpha: float = 0.0,
    ema_decay: float = 0.96,
) -> dict[str, Any]:
    """Huấn luyện siêu nhanh (~1–2 phút/run trên Colab T4) theo Fig. 3c CPL (khóa cả Visual & Text Encoder)."""
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fr_map = feat_bundle["frame_embs"]
    mv_map = feat_bundle["multi_level_vis"]
    ds_tr = FrozenFeatureCPLDataset(df_train, fr_map, mv_map, text_feat_map)
    ds_va = FrozenFeatureCPLDataset(df_val, fr_map, mv_map, text_feat_map)
    ds_te = FrozenFeatureCPLDataset(df_test, fr_map, mv_map, text_feat_map)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    sample_mv = next(iter(mv_map.values()))
    sample_fr = next(iter(fr_map.values()))
    model = FrozenFastCLIPCPL(
        cfg,
        vision_width=int(sample_mv.shape[-1]),
        embed_dim=int(sample_fr.shape[-1]),
    ).to(device)
    trainable_params = model.count_trainable_parameters()

    if use_class_weight:
        counts = np.bincount(df_train["label_id"].to_numpy(), minlength=4).astype(np.float64)
        weights = counts.sum() / (4.0 * np.maximum(counts, 1.0))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    else:
        class_weights = None

    # Đúng optimizer AdamW + CosineAnnealingLR (tách no_decay cho alpha, beta, pos, task_adapter, bias, LayerNorm)
    no_decay_kw = ("bias", "ln", "norm", "pos", "task_adapter", "alpha", "beta", "coop")
    decay_p = [
        p for n, p in model.named_parameters()
        if p.requires_grad and p.ndim >= 2 and not any(kw in n.lower() for kw in no_decay_kw)
    ]
    nodecay_p = [
        p for n, p in model.named_parameters()
        if p.requires_grad and (p.ndim < 2 or any(kw in n.lower() for kw in no_decay_kw))
    ]
    opt_groups = []
    if decay_p:
        opt_groups.append({"params": decay_p, "weight_decay": weight_decay})
    if nodecay_p:
        opt_groups.append({"params": nodecay_p, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(opt_groups, lr=lr, betas=(0.9, 0.98), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.02)
    ema = _TrainableEMA(model, decay=ema_decay)
    mix_rng = np.random.default_rng(seed + 1000)

    best_ckpt = run_dir / "checkpoint_best.pt"
    best_sel_score = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    t0 = time.time()

    pbar = tqdm(range(1, epochs + 1), desc=f"{run_name} (Fast CPL)", leave=False)
    for epoch in pbar:
        model.train()
        running_loss = 0.0
        n_steps = 0
        for f_embs, m_vis, t_feats, targets, _ in dl_tr:
            optimizer.zero_grad(set_to_none=True)
            f_in = f_embs.to(device, non_blocking=True).float()
            m_in = m_vis.to(device, non_blocking=True).float()
            t_in = t_feats.to(device, non_blocking=True).float()
            y_soft = _build_smoothed_targets(targets.to(device, non_blocking=True), 4, label_smoothing)

            # Feature augmentation nhẹ (frame dropout + jitter) chống overfit trên đặc trưng đóng băng
            keep_mask = (torch.rand(f_in.shape[0], f_in.shape[1], 1, device=device) > 0.15).float()
            f_in = f_in * keep_mask + 0.01 * torch.randn_like(f_in)
            m_in = F.dropout(m_in, p=0.20, training=True) + 0.01 * torch.randn_like(m_in)

            # Cross-Subject Feature Mixup (50% batch) ép mô hình học ranh giới hành vi thay vì nhớ mặt từng học viên
            if mixup_alpha > 0.0 and f_in.shape[0] > 1 and mix_rng.random() < 0.5:
                lam = float(mix_rng.beta(mixup_alpha, mixup_alpha))
                lam = max(lam, 1.0 - lam)
                perm = torch.randperm(f_in.shape[0], device=device)
                f_in = lam * f_in + (1.0 - lam) * f_in[perm]
                m_in = lam * m_in + (1.0 - lam) * m_in[perm]
                t_in = F.normalize(lam * t_in + (1.0 - lam) * t_in[perm], dim=-1, eps=1e-6)
                y_soft = lam * y_soft + (1.0 - lam) * y_soft[perm]

            out = model(f_in, m_in, t_in)
            loss = _soft_cross_entropy(out["logits"], y_soft, class_weights=class_weights)
            if prior_weight > 0.0:
                prior_loss = (1.0 - (out["text_emb"] * out["prior_text_emb"]).sum(dim=-1)).mean()
                loss = loss + prior_weight * prior_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(model)
            running_loss += float(loss.item())
            n_steps += 1
        scheduler.step()

        with ema.apply_to(model):
            val_m, _ = evaluate_fast_frozen(model, dl_va, device)
            sel_score = val_m["uar"] if use_class_weight else (val_m["acc_pct"] + 10.0 * val_m["macro_f1"])
            if sel_score > best_sel_score:
                best_sel_score = sel_score
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": _trainable_state_dict(model), "val_metrics": val_m}, best_ckpt)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / max(n_steps, 1), 5),
                "val_acc_pct": val_m["acc_pct"],
                "val_uar": val_m["uar"],
                "val_macro_f1": val_m["macro_f1"],
                "val_qwk": val_m["qwk"],
            }
        )
        pbar.set_postfix(
            loss=f"{running_loss / max(n_steps, 1):.3f}",
            v_acc=f"{val_m['acc_pct']:.1f}",
            v_f1=f"{val_m['macro_f1']:.3f}",
        )

    if best_ckpt.is_file():
        model.load_state_dict(torch.load(best_ckpt, map_location=device)["model"], strict=False)
    val_best_metrics, _ = evaluate_fast_frozen(model, dl_va, device)
    test_metrics, test_preds = evaluate_fast_frozen(model, dl_te, device)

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
    if not keep_best_ckpt and best_ckpt.is_file():
        best_ckpt.unlink()

    result = {
        "run_name": run_name,
        "seed": seed,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "elapsed_min": round((time.time() - t0) / 60.0, 3),
        "val": val_best_metrics,
        "test": test_metrics,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[{run_name}] DONE ({result['elapsed_min']}m) | best@ep{best_epoch} | "
        f"Test Acc={test_metrics['acc_pct']:.2f}% | UAR={test_metrics['uar']:.4f} | "
        f"F1={test_metrics['macro_f1']:.4f} | QWK={test_metrics['qwk']:.4f} | jumps0<->3={test_metrics['extreme_jumps_0_3']}"
    )
    return result


def _dataloader_worker_init(_worker_id: int) -> None:
    """Tránh OpenCV đẻ thêm thread con bên trong mỗi DataLoader worker."""
    cv2.setNumThreads(0)


def _loader_kwargs(num_workers: int) -> dict[str, Any]:
    if num_workers > 0:
        return {
            "persistent_workers": True,
            "prefetch_factor": 4,
            "worker_init_fn": _dataloader_worker_init,
        }
    return {}


class GpuVideoAugmentor(nn.Module):
    """Chuyển augment & chuẩn hóa CLIP sang GPU để giải phóng bottleneck CPU worker."""

    def __init__(self, image_size: int = 224, is_train: bool = True) -> None:
        super().__init__()
        self.image_size = image_size
        self.is_train = is_train
        self.register_buffer(
            "mean",
            torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        if is_train:
            # Bỏ hue trong ColorJitter để tránh chuyển RGB<->HSV tốn 60%+ thời gian transform
            self.train_aug = T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.8, 1.0), antialias=True),
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomRotation(degrees=10),
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                ]
            )
        else:
            self.eval_resize = T.Resize((image_size, image_size), antialias=True)

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dtype == torch.uint8:
            x = frames.float().div_(255.0)
        else:
            x = frames.float()

        if self.is_train:
            x = torch.stack([self.train_aug(x[b]) for b in range(x.shape[0])], dim=0)
        elif x.shape[-2:] != (self.image_size, self.image_size):
            b, t, c, h, w = x.shape
            x = self.eval_resize(x.reshape(b * t, c, h, w)).reshape(b, t, c, self.image_size, self.image_size)

        return (x - self.mean) / self.std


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
        return_uint8: bool = False,
    ) -> None:
        self.faces_dir = faces_dir
        self.text_feat_map = text_feat_map
        self.image_size = image_size
        self.return_uint8 = return_uint8
        self.samples: list[tuple[str, int, str]] = []

        for row in tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc=f"Kiểm tra .npz ({'train' if is_train else 'eval'})",
            leave=False,
        ):
            npz_path = faces_dir / f"{row.clip_id}.npz"
            if not npz_path.is_file() or row.clip_id not in text_feat_map:
                continue
            self.samples.append((row.clip_id, int(row.label_id), "view_0"))
            if is_train and dual_train_views:
                self.samples.append((row.clip_id, int(row.label_id), "view_1"))

        if self.return_uint8:
            self.eval_resize = T.Resize((image_size, image_size), antialias=True)
            self.transform = None
        elif is_train:
            self.transform = T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.8, 1.0), antialias=True),
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomRotation(degrees=10),
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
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
        if self.return_uint8:
            if vid.shape[-2:] != (self.image_size, self.image_size):
                vid = self.eval_resize(vid)
        else:
            vid = self.transform(vid)
        return vid, self.text_feat_map[clip_id], label_id, clip_id


@torch.no_grad()
def evaluate_cpl(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
    eval_aug: nn.Module | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_cids: list[str] = []
    for frames, text_feats, targets, cids in tqdm(loader, desc=desc, leave=False):
        frames = frames.to(device, non_blocking=True)
        if eval_aug is not None:
            frames = eval_aug(frames)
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


def _set_warmup_cosine_lr(
    optimizer: torch.optim.Optimizer,
    cur_step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> None:
    if warmup_steps > 0 and cur_step <= warmup_steps:
        factor = 0.1 + 0.9 * (float(cur_step) / float(warmup_steps))
    else:
        denom = max(total_steps - warmup_steps, 1)
        progress = min(max(float(cur_step - warmup_steps) / float(denom), 0.0), 1.0)
        factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        base_lr = float(pg.get("base_lr", pg["lr"]))
        pg["lr"] = base_lr * factor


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
    lr_vision: float = 1.5e-5,
    lr_temporal: float = 1e-4,
    lr_cpl: float = 1.5e-4,
    weight_decay: float = 5e-2,
    use_amp: bool = True,
    use_class_weight: bool = False,
    dual_train_views: bool = True,
    num_workers: int = 0,
    resume: bool = True,
    keep_best_ckpt: bool = False,
    warmup_epochs: int = 3,
    label_smoothing: float = 0.1,
    prior_weight: float = 0.0,
    mixup_alpha: float = 0.0,
    ema_decay: float = 0.992,
) -> dict[str, Any]:
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prep_bar = tqdm(total=3, desc=f"[{run_name}] Chuẩn bị Dataset / CLIP / Checkpoint", leave=False)
    prep_bar.set_postfix_str("1/3 Quét dataset")
    ds_train = EngageCLIPCPLDataset(df_train, faces_dir, text_feat_map, is_train=True, dual_train_views=dual_train_views, return_uint8=True)
    ds_val = EngageCLIPCPLDataset(df_val, faces_dir, text_feat_map, is_train=False, dual_train_views=False, return_uint8=True)
    ds_test = EngageCLIPCPLDataset(df_test, faces_dir, text_feat_map, is_train=False, dual_train_views=False, return_uint8=True)

    eval_bs = max(batch_size * 2, 16)
    loader_extra = _loader_kwargs(num_workers)
    dl_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=len(ds_train) >= batch_size,
        **loader_extra,
    )
    dl_val = DataLoader(ds_val, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True, **loader_extra)
    dl_test = DataLoader(ds_test, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=True, **loader_extra)
    train_aug = GpuVideoAugmentor(is_train=True).to(device)
    eval_aug = GpuVideoAugmentor(is_train=False).to(device)
    prep_bar.update(1)

    prep_bar.set_postfix_str("2/3 Tải & nạp CLIP ViT-B/32")
    model = EngageCLIPCPL(cfg).to(device)
    trainable_params = model.count_trainable_parameters()
    prep_bar.update(1)

    if use_class_weight:
        counts = np.bincount(df_train["label_id"].to_numpy(), minlength=4).astype(np.float64)
        weights = counts.sum() / (4.0 * np.maximum(counts, 1.0))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    else:
        class_weights = None

    param_groups = model.get_optimizer_param_groups(
        lr_vision=lr_vision, lr_temporal=lr_temporal, lr_cpl=lr_cpl, weight_decay=weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)
    updates_per_epoch = max(math.ceil(len(dl_train) / max(grad_accum, 1)), 1)
    total_opt_steps = max(epochs * updates_per_epoch, 1)
    warmup_steps = min(max(warmup_epochs, 0) * updates_per_epoch, total_opt_steps // 2)
    global_opt_step = 0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    ema = _TrainableEMA(model, decay=ema_decay)
    mix_rng = np.random.default_rng(seed + 2026)

    last_ckpt = run_dir / "checkpoint_last.pt"
    best_ckpt = run_dir / "checkpoint_best.pt"
    start_epoch = 1
    best_val_acc = -1.0
    best_acc_epoch = 0
    best_sel_score = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    prep_bar.set_postfix_str("3/3 Kiểm tra checkpoint resume")
    if resume and last_ckpt.is_file():
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        best_acc_epoch = int(ckpt.get("best_acc_epoch", ckpt.get("best_epoch", 0)))
        best_sel_score = float(ckpt.get("best_sel_score", best_val_acc))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        global_opt_step = int(ckpt.get("global_opt_step", (start_epoch - 1) * updates_per_epoch))
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
        try:
            if ckpt.get("optimizer") is not None:
                optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as exc:
            print(f"[Resume] Khởi tạo lại AdamW optimizer từ checkpoint cũ ({exc})")
        _set_warmup_cosine_lr(optimizer, global_opt_step, total_opt_steps, warmup_steps)
        prep_bar.update(1)
        prep_bar.close()
        print(f"[Resume] {run_name}: tiếp tục từ epoch {start_epoch}/{epochs}")
    else:
        prep_bar.update(1)
        prep_bar.close()

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_steps = 0

        pbar = tqdm(dl_train, desc=f"{run_name} | Ep {epoch:02d}/{epochs}", leave=False)
        for step, (frames, text_feats, targets, _) in enumerate(pbar, start=1):
            frames = frames.to(device, non_blocking=True)
            frames = train_aug(frames)
            text_feats = text_feats.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            y_soft = _build_smoothed_targets(targets, 4, label_smoothing)

            if mixup_alpha > 0.0 and frames.shape[0] > 1 and mix_rng.random() < 0.5:
                lam = float(mix_rng.beta(mixup_alpha, mixup_alpha))
                lam = max(lam, 1.0 - lam)
                perm = torch.randperm(frames.shape[0], device=device)
                frames = lam * frames + (1.0 - lam) * frames[perm]
                text_feats = F.normalize(
                    lam * text_feats.float() + (1.0 - lam) * text_feats[perm].float(),
                    dim=-1,
                    eps=1e-6,
                ).to(text_feats.dtype)
                y_soft = lam * y_soft + (1.0 - lam) * y_soft[perm]

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model(frames, text_features=text_feats)
                total_loss = _soft_cross_entropy(out["logits"], y_soft, class_weights=class_weights)
                if prior_weight > 0.0:
                    prior_loss = (1.0 - (out["text_emb"].float() * out["prior_text_emb"].float()).sum(dim=-1)).mean()
                    total_loss = total_loss + prior_weight * prior_loss
                loss = total_loss / float(grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(grad_accum)
            n_steps += 1

            if step % grad_accum == 0 or step == len(dl_train):
                global_opt_step += 1
                _set_warmup_cosine_lr(optimizer, global_opt_step, total_opt_steps, warmup_steps)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model, step=global_opt_step)

            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}")

        with ema.apply_to(model):
            val_metrics, _ = evaluate_cpl(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Val Ep {epoch:02d}", eval_aug=eval_aug)
            if val_metrics["acc_pct"] > best_val_acc:
                best_val_acc = val_metrics["acc_pct"]
                best_acc_epoch = epoch

            sel_score = val_metrics["uar"] if use_class_weight else (val_metrics["acc_pct"] + 10.0 * val_metrics["macro_f1"])
            if sel_score > best_sel_score:
                best_sel_score = sel_score
                best_epoch = epoch
                torch.save({"epoch": epoch, "model": _trainable_state_dict(model), "val_metrics": val_metrics}, best_ckpt)

        ep_row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n_steps, 1), 5),
            "val_acc_pct": val_metrics["acc_pct"],
            "val_uar": val_metrics["uar"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_qwk": val_metrics["qwk"],
        }
        history.append(ep_row)

        if epoch < epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model": _trainable_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "ema": ema.state_dict(),
                    "global_opt_step": global_opt_step,
                    "scaler": scaler.state_dict(),
                    "best_val_acc": best_val_acc,
                    "best_acc_epoch": best_acc_epoch,
                    "best_sel_score": best_sel_score,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                last_ckpt,
            )
        print(
            f"[{run_name}] Ep {epoch:02d}/{epochs} | loss={ep_row['train_loss']:.4f} | "
            f"val_acc={val_metrics['acc_pct']:.2f}% | val_uar={val_metrics['uar']:.4f} | "
            f"val_f1={val_metrics['macro_f1']:.4f} | best={best_val_acc:.2f}%@ep{best_acc_epoch} | sel@ep{best_epoch}"
        )

    if best_ckpt.is_file():
        best_state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(best_state["model"], strict=False)
    val_best_metrics, _ = evaluate_cpl(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Best Val", eval_aug=eval_aug)
    test_metrics, test_preds = evaluate_cpl(model, dl_test, device, use_amp=use_amp, desc=f"{run_name} | Best Test", eval_aug=eval_aug)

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
    mode: str = "fast_frozen",
    concepts_json: Path | None = None,
    feat_cache_path: Path | None = None,
    seeds: tuple[int, ...] = (42, 123, 2024),
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    epochs: int = 50,
    batch_size: int = 8,
    grad_accum: int = 4,
    fast_batch_size: int = 128,
    top_k_concepts: int = 6,
    top_m_proto: int = 16,
    use_amp: bool = True,
    use_class_weight: bool = False,
    dual_train_views: bool = True,
    num_workers: int = 0,
    resume: bool = True,
    run_official_full: bool = True,
    run_cv5_full: bool = True,
    run_cpl_ablation: bool = True,
    run_official_cw: bool = True,
    cv5_concepts_dir: Path | None = None,
    concept_bank_size: int = 80,
) -> pd.DataFrame:
    """Chạy đầy đủ EngageCLIP + CPL (Official + CV5 + Ablation Table 4 CPL).

    - `mode="fast_frozen"` (Khuyên dùng cho Colab): đúng Fig. 3c CPL khóa cả Visual & Text Encoder;
      trích feature 1 lần (~6–8 phút trên T4), sau đó train mỗi run 50 epoch chỉ ~1–2 phút.
    - `mode="e2e_vplm"`: chạy toàn bộ Video Branch End-to-End (ViT + CTA + VPLM) từ ảnh mặt 224x224.
    """
    faces_dir = faces_root / "faces_npz"
    splits_dir = faces_root / "splits"
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_bar = tqdm(total=2, desc="Nạp CLIP ViT-B/32 & Feature Cache", leave=False)
    init_bar.set_postfix_str("1/2 Nạp CLIP ViT-B/32")
    clip_model, tokenizer = _load_clip_backbone_and_tokenizer("ViT-B-32", "openai")
    init_bar.update(1)

    init_bar.set_postfix_str("2/2 Đọc/trích frozen_clip_features.pt")
    df_off = pd.read_csv(splits_dir / "official_94_11_28.csv")
    feat_cache_path = Path(feat_cache_path) if feat_cache_path is not None else (out_root / "frozen_clip_features.pt")
    if resume and feat_cache_path.is_file():
        feat_bundle = torch.load(feat_cache_path, map_location="cpu", weights_only=False)
    else:
        all_cids = [cid for cid in tqdm(df_off["clip_id"].tolist(), desc="Kiểm tra .npz", leave=False) if (faces_dir / f"{cid}.npz").is_file()]
        feat_cache_path.parent.mkdir(parents=True, exist_ok=True)
        feat_bundle = extract_frozen_clip_multi_features(
            clip_model=clip_model, clip_ids=all_cids, faces_dir=faces_dir, device=device, use_amp=use_amp, num_workers=num_workers
        )
        torch.save(feat_bundle, feat_cache_path)
    init_bar.update(1)
    init_bar.close()
    precomputed_vis = feat_bundle["clip_mean"]

    all_tables: list[pd.DataFrame] = []

    def _get_cache_and_tf(
        tag: str,
        df_split: pd.DataFrame,
        train_cids: list[str],
        use_cgp: bool,
        concepts_override: Path | None = None,
    ):
        active_concepts = concepts_override if concepts_override is not None else concepts_json
        c_suffix = Path(active_concepts).stem if active_concepts is not None else "default80"
        cpath = out_root / "caches" / f"{tag}_{c_suffix}_sd_k{top_k_concepts}_m{top_m_proto}_cache.pt"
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
                concepts_json=active_concepts,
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

    def _dispatch_run(
        run_name: str,
        df_tr: pd.DataFrame,
        df_va: pd.DataFrame,
        df_te: pd.DataFrame,
        rdir: Path,
        cfg: EngageCLIPCPLConfig,
        cache: ConceptCacheArtifacts,
        tf_map: dict[str, torch.Tensor],
        seed: int,
        cw_flag: bool,
        keep_ckpt: bool,
    ) -> dict[str, Any]:
        if mode == "fast_frozen":
            return train_one_fast_frozen_run(
                run_name=run_name,
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                feat_bundle=feat_bundle,
                run_dir=rdir,
                cfg=cfg,
                cache=cache,
                text_feat_map=tf_map,
                seed=seed,
                epochs=epochs,
                batch_size=fast_batch_size,
                use_class_weight=cw_flag,
                keep_best_ckpt=keep_ckpt,
            )
        return train_one_cpl_run(
            run_name=run_name,
            df_train=df_tr,
            df_val=df_va,
            df_test=df_te,
            faces_dir=faces_dir,
            run_dir=rdir,
            cfg=cfg,
            cache=cache,
            text_feat_map=tf_map,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            use_amp=use_amp,
            use_class_weight=cw_flag,
            dual_train_views=dual_train_views,
            num_workers=num_workers,
            resume=resume,
            keep_best_ckpt=keep_ckpt,
        )

    # 1. Official 94/11/28 — Full CPL, ClassWeight & Ablation Table 4 CPL
    official_jobs: list[tuple[str, EngageCLIPCPLConfig, bool]] = []
    if run_official_full:
        official_jobs.append(("01_cpl_full_official", EngageCLIPCPLConfig(top_k_concepts=top_k_concepts), use_class_weight))
    if run_official_cw and not use_class_weight:
        official_jobs.append(("01b_cpl_official_classweight", EngageCLIPCPLConfig(top_k_concepts=top_k_concepts), True))
    if run_cpl_ablation:
        official_jobs.extend(
            [
                ("02_cpl_base_no_cgp_no_p_no_ta", EngageCLIPCPLConfig(use_cgp=False, use_projector=False, use_task_adapter=False), False),
                ("03_cpl_cgp_only", EngageCLIPCPLConfig(use_cgp=True, use_projector=False, use_task_adapter=False, top_k_concepts=top_k_concepts), False),
                ("04_cpl_cgp_projector", EngageCLIPCPLConfig(use_cgp=True, use_projector=True, use_task_adapter=False, top_k_concepts=top_k_concepts), False),
            ]
        )

    if official_jobs:
        df_tr = df_off[df_off["official_split"] == "Train"].reset_index(drop=True)
        df_va = df_off[df_off["official_split"] == "Validation"].reset_index(drop=True)
        df_te = df_off[df_off["official_split"] == "Test"].reset_index(drop=True)
        cache_off, tf_cgp = _get_cache_and_tf("official", df_off, df_tr["clip_id"].tolist(), use_cgp=True)
        _, tf_nocgp = _get_cache_and_tf("official", df_off, df_tr["clip_id"].tolist(), use_cgp=False)

        for exp_name, cfg, cw_flag in tqdm(official_jobs, desc=f"EngageCLIP+CPL Official ({mode})"):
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
                    _dispatch_run(
                        run_name=f"{exp_name}_s{s}",
                        df_tr=df_tr,
                        df_va=df_va,
                        df_te=df_te,
                        rdir=rdir,
                        cfg=cfg,
                        cache=cache_off,
                        tf_map=tf_use,
                        seed=s,
                        cw_flag=cw_flag,
                        keep_ckpt=exp_name.startswith("01"),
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
        for f in tqdm(folds, desc=f"[{exp_name}] folds ({mode})"):
            rdir = exp_dir / f"fold_{f}"
            mpath = rdir / "metrics.json"
            if resume and mpath.is_file():
                runs.append(json.loads(mpath.read_text(encoding="utf-8")))
                continue
            col = f"fold_{f}_split"
            df_tr = df_cv[df_cv[col] == "Train"].reset_index(drop=True)
            df_va = df_cv[df_cv[col] == "Validation"].reset_index(drop=True)
            df_te = df_cv[df_cv[col] == "Test"].reset_index(drop=True)
            fold_concepts = None
            if cv5_concepts_dir is not None:
                cand = Path(cv5_concepts_dir) / f"fold_{f}" / f"concepts_selected_{concept_bank_size}.json"
                if cand.is_file():
                    fold_concepts = cand
            cache_f, tf_f = _get_cache_and_tf(
                f"cv5_fold{f}",
                df_cv,
                df_tr["clip_id"].tolist(),
                use_cgp=True,
                concepts_override=fold_concepts,
            )
            runs.append(
                _dispatch_run(
                    run_name=f"{exp_name}_f{f}",
                    df_tr=df_tr,
                    df_va=df_va,
                    df_te=df_te,
                    rdir=rdir,
                    cfg=cfg,
                    cache=cache_f,
                    tf_map=tf_f,
                    seed=42 + f,
                    cw_flag=use_class_weight,
                    keep_ckpt=True,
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
    parser.add_argument("--mode", choices=["fast_frozen", "e2e_vplm"], default="fast_frozen")
    parser.add_argument("--concepts-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--fast-batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--top-m-proto", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--use-class-weight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    df = run_engageclip_cpl_suite(
        faces_root=args.faces_root,
        out_root=args.out_dir,
        mode=args.mode,
        concepts_json=args.concepts_json,
        seeds=tuple(args.seeds),
        folds=tuple(args.folds),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        fast_batch_size=args.fast_batch_size,
        top_k_concepts=args.top_k,
        top_m_proto=args.top_m_proto,
        use_amp=args.amp,
        use_class_weight=args.use_class_weight,
        resume=args.resume,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
