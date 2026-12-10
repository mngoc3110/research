"""Huấn luyện & đánh giá tái hiện nguyên bản EngageCLIP (Jiang et al., EAAI 2026) trên 2 giao thức:

  1. `--protocol official`: Giao thức chuẩn EmotiW 2023 / EngageNet (94 / 11 / 28 người, chạy đa seed).
  2. `--protocol cv5`: Giao thức giống bài báo EngageCLIP (5-fold Subject-Independent CV, tỷ lệ 3:1:1).

Đầy đủ 6 thang đo giống `engagenet-baselines-repro` (`acc_pct`, `macro_f1`, `uar`, `qwk`,
`mae_expected`, `ece`) + số lỗi nhảy cóc cực đoan `0 <-> 3` (`extreme_jumps_0_3`), hỗ trợ
AMP fp16, gradient accumulation cho Kaggle T4 16GB, lưu checkpoint resume từng epoch và thanh tiến trình `tqdm`.

Ví dụ chạy trên Kaggle:
  # Phiên bản 1: Chuẩn EngageNet (94/11/28), 3 seeds
  python scripts/train_engageclip.py \
      --faces-root /kaggle/working/engageclip_faces \
      --out-dir /kaggle/working/repro_engageclip_official \
      --protocol official --seeds 42 123 2024 \
      --batch-size 8 --grad-accum 4 --epochs 50 --amp --resume

  # Phiên bản 2: Giống bài báo EngageCLIP (5-fold CV 3:1:1)
  python scripts/train_engageclip.py \
      --faces-root /kaggle/working/engageclip_faces \
      --out-dir /kaggle/working/repro_engageclip_cv5 \
      --protocol cv5 --folds 0 1 2 3 4 \
      --batch-size 8 --grad-accum 4 --epochs 50 --amp --resume
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T
from tqdm.auto import tqdm as _tqdm_auto


def tqdm(*args: Any, **kwargs: Any):  # noqa: N802 - giữ tên để các lệnh gọi cũ không đổi
    """Thanh tiến trình không gây spam khi chạy `!python` trên Kaggle/pipe (không phải TTY).

    - Terminal TTY hoặc notebook in-process (widget): cập nhật mượt như bình thường.
    - Output bị pipe (không có TTY): chỉ vẽ lại tối đa 1 lần / 30 giây thay vì mỗi iteration.
    """
    import os
    import sys as _sys

    in_notebook = "ipykernel" in _sys.modules
    if not in_notebook and not _sys.stderr.isatty():
        kwargs.setdefault("mininterval", float(os.environ.get("TQDM_PIPE_INTERVAL", "30")))
    return _tqdm_auto(*args, **kwargs)


try:
    from scripts.engageclip_model import EngageCLIP, EngageCLIPConfig
except ImportError:
    from engageclip_model import EngageCLIP, EngageCLIPConfig

ARCH_VERSION = "paper_v2_xclip_vita"  # đổi khi kiến trúc/optimizer đổi để không resume nhầm checkpoint cũ

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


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


class EngageFaceDataset(Dataset):
    """Đọc các chuỗi khuôn mặt `.npz` (T, 224, 224, 3) với augment chuẩn EngageCLIP Sec 4.2."""

    def __init__(
        self,
        df: pd.DataFrame,
        faces_dir: Path,
        is_train: bool = True,
        dual_train_views: bool = True,
        image_size: int = 224,
        return_uint8: bool = False,
    ) -> None:
        self.faces_dir = faces_dir
        self.is_train = is_train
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
            if not npz_path.is_file():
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

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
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
                arr = data[view_key] if view_key in data else data["view_0"]  # (T, H, W, 3) uint8
        # Chuyển sang (T, 3, H, W) uint8 để GPU hoặc torchvision.transforms.v2 xử lý đồng bộ cả chuỗi
        vid = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)
        if self.return_uint8:
            if vid.shape[-2:] != (self.image_size, self.image_size):
                vid = self.eval_resize(vid)
        else:
            vid = self.transform(vid)
        return vid, label_id


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
    eval_aug: nn.Module | None = None,
) -> dict[str, Any]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for frames, targets in tqdm(loader, desc=desc, leave=False):
        frames = frames.to(device, non_blocking=True)
        if eval_aug is not None:
            frames = eval_aug(frames)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames)
        all_logits.append(out["logits"].float().cpu().numpy())
        all_targets.append(targets.numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return compute_all_metrics(logits_np, targets_np)


def _trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Chỉ lưu các tham số khả huấn (bỏ text encoder đóng băng) để giảm dung lượng checkpoint."""
    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_keys}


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


def _set_multistep_lr(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    milestones: tuple[int, ...],
    gamma: float,
) -> None:
    """MultiStepLR theo epoch (1-indexed): lr = base_lr * gamma^(số milestone <= epoch-1)."""
    passed = sum(1 for m in milestones if (epoch - 1) >= m)
    for pg in optimizer.param_groups:
        pg["lr"] = float(pg.get("base_lr", pg["lr"])) * (gamma ** passed)


def train_one_run(
    run_name: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    faces_dir: Path,
    run_dir: Path,
    cfg: EngageCLIPConfig,
    seed: int,
    epochs: int = 50,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr_vision: float = 1e-5,
    lr_temporal: float = 1e-2,
    lr_prompts: float = 1e-3,
    weight_decay: float = 0.0,
    warmup_epochs: int = 0,
    use_amp: bool = True,
    use_class_weight: bool = False,
    dual_train_views: bool = True,
    num_workers: int = 2,
    resume: bool = True,
    keep_best_ckpt: bool = False,
    optimizer_name: str = "sgd",
    momentum: float = 0.9,
    milestones: tuple[int, ...] = (30, 40),
    lr_gamma: float = 0.1,
    max_grad_norm: float = 0.0,
    deadline: float | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prep_bar = tqdm(total=3, desc=f"[{run_name}] Chuẩn bị Dataset / CLIP / Checkpoint", leave=False)
    prep_bar.set_postfix_str("1/3 Quét dataset")
    ds_train = EngageFaceDataset(df_train, faces_dir, is_train=True, dual_train_views=dual_train_views, return_uint8=True)
    ds_val = EngageFaceDataset(df_val, faces_dir, is_train=False, dual_train_views=False, return_uint8=True)
    ds_test = EngageFaceDataset(df_test, faces_dir, is_train=False, dual_train_views=False, return_uint8=True)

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
    model = EngageCLIP(cfg).to(device)
    trainable_params = model.count_trainable_parameters()
    prep_bar.update(1)

    # Tùy chọn class_weight (mặc định False đúng bài gốc EngageCLIP)
    if use_class_weight:
        counts = np.bincount(df_train["label_id"].to_numpy(), minlength=4).astype(np.float64)
        weights = counts.sum() / (4.0 * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    param_groups = model.get_optimizer_param_groups(
        lr_vision=lr_vision, lr_temporal=lr_temporal, lr_prompts=lr_prompts, weight_decay=weight_decay
    )
    use_sgd = optimizer_name.lower() == "sgd"
    if use_sgd:
        # Bài báo (Sec 4.3): SGD, lr 1e-5 / 1e-2 / 1e-3 (vision / temporal / prompts), MultiStepLR [30, 40] gamma 0.1.
        # momentum & weight decay không được nêu -> mặc định momentum 0.9, weight_decay 0.
        optimizer = torch.optim.SGD(param_groups, momentum=momentum)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)
    updates_per_epoch = max(math.ceil(len(dl_train) / max(grad_accum, 1)), 1)
    total_opt_steps = max(epochs * updates_per_epoch, 1)
    warmup_steps = min(max(warmup_epochs, 0) * updates_per_epoch, total_opt_steps // 2)
    global_opt_step = 0
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    last_ckpt = run_dir / "checkpoint_last.pt"
    best_ckpt = run_dir / "checkpoint_best.pt"
    start_epoch = 1
    best_val_acc = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    prep_bar.set_postfix_str("3/3 Kiểm tra checkpoint resume")
    ckpt = torch.load(last_ckpt, map_location=device) if (resume and last_ckpt.is_file()) else None
    if ckpt is not None and ckpt.get("arch_version") != ARCH_VERSION:
        print(f"[Resume] Bỏ qua checkpoint cũ ở {last_ckpt} (kiến trúc/optimizer khác '{ARCH_VERSION}'); huấn luyện lại từ đầu.")
        ckpt = None
    if ckpt is not None:
        model.load_state_dict(ckpt["model"], strict=False)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))
        global_opt_step = int(ckpt.get("global_opt_step", (start_epoch - 1) * updates_per_epoch))
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        try:
            if ckpt.get("optimizer") is not None:
                optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as exc:
            print(f"[Resume] Khởi tạo lại optimizer từ checkpoint cũ ({exc})")
        if not use_sgd:
            _set_warmup_cosine_lr(optimizer, global_opt_step, total_opt_steps, warmup_steps)
        prep_bar.update(1)
        prep_bar.close()
        print(f"[Resume] {run_name}: tiếp tục từ epoch {start_epoch}/{epochs} (best val acc={best_val_acc:.2f}% @ ep {best_epoch})")
    else:
        prep_bar.update(1)
        prep_bar.close()

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        if use_sgd:
            _set_multistep_lr(optimizer, epoch, milestones, lr_gamma)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_steps = 0

        pbar = tqdm(dl_train, desc=f"{run_name} | Ep {epoch:02d}/{epochs}", leave=False)
        for step, (frames, targets) in enumerate(pbar, start=1):
            frames = frames.to(device, non_blocking=True)
            frames = train_aug(frames)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model(frames)
                loss = criterion(out["logits"], targets) / float(grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(grad_accum)
            n_steps += 1

            if step % grad_accum == 0 or step == len(dl_train):
                global_opt_step += 1
                if not use_sgd:
                    _set_warmup_cosine_lr(optimizer, global_opt_step, total_opt_steps, warmup_steps)
                scaler.unscale_(optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}", refresh=False)

        val_metrics = evaluate(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Val Ep {epoch:02d}", eval_aug=eval_aug)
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
                    "arch_version": ARCH_VERSION,
                    "epoch": epoch,
                    "model": _trainable_state_dict(model),
                    "optimizer": optimizer.state_dict(),
                    "global_opt_step": global_opt_step,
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

        if deadline is not None and time.time() > deadline and epoch < epochs:
            print(f"[{run_name}] Hết ngân sách thời gian phiên -> tạm dừng sau epoch {epoch}/{epochs}; chạy lại đúng lệnh này (--resume) để tiếp tục.")
            return {"status": "paused", "run_name": run_name, "epoch": epoch, "best_val_acc": best_val_acc}

    # Bài báo (Sec 4.2): "we selected the model result at convergence" -> đo thêm kết quả epoch CUỐI (final)
    # trước khi nạp checkpoint best-val; cả hai đều được lưu để đối chiếu.
    val_final_metrics: dict[str, Any] | None = None
    test_final_metrics: dict[str, Any] | None = None
    if start_epoch <= epochs:
        val_final_metrics = evaluate(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Final Val", eval_aug=eval_aug)
        test_final_metrics = evaluate(model, dl_test, device, use_amp=use_amp, desc=f"{run_name} | Final Test", eval_aug=eval_aug)

    # Đánh giá trên tập Test bằng checkpoint tốt nhất
    if best_ckpt.is_file():
        best_state = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(best_state["model"], strict=False)
    val_best_metrics = evaluate(model, dl_val, device, use_amp=use_amp, desc=f"{run_name} | Best Val", eval_aug=eval_aug)
    test_metrics = evaluate(model, dl_test, device, use_amp=use_amp, desc=f"{run_name} | Best Test", eval_aug=eval_aug)

    # Dọn dẹp checkpoint tạm để không đầy ổ 20GB của Kaggle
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
        "n_train_samples": len(ds_train),
        "n_val_clips": len(ds_val),
        "n_test_clips": len(ds_test),
        "val": val_best_metrics,
        "test": test_metrics,
        "val_final": val_final_metrics,
        "test_final": test_final_metrics,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def summarize_runs(runs: list[dict[str, Any]], protocol: str, out_dir: Path) -> pd.DataFrame:
    rows = []
    for r in runs:
        for split_key in ("val", "test", "val_final", "test_final"):
            m = r.get(split_key)
            if m is None:
                continue
            rows.append(
                {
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
            "protocol": protocol,
            "split": split_key,
            "n_runs": len(grp),
            "trainable_params": int(grp["trainable_params"].iloc[0]),
            "mean_best_ep": round(float(grp["best_epoch"].mean()), 1),
        }
        for col in metric_cols:
            mu = float(grp[col].mean())
            sd = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
            if col == "acc_pct":
                row[col] = f"{mu:.2f} ± {sd:.2f}"
            elif col == "extreme_jumps_0_3":
                row[col] = f"{mu:.1f} ± {sd:.1f}"
            else:
                row[col] = f"{mu:.4f} ± {sd:.4f}"
        agg_rows.append(row)

    df_stats = pd.DataFrame(agg_rows)
    df_stats.to_csv(out_dir / "summary_mean_std.csv", index=False)
    return df_stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tái hiện nguyên bản EngageCLIP trên 2 giao thức EngageNet.")
    parser.add_argument("--faces-root", type=Path, required=True, help="Thư mục output của prepare_faces_mtcnn.py")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=["official", "cv5"], default="official")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024], help="Dùng cho --protocol official")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Dùng cho --protocol cv5")
    parser.add_argument("--backbone", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--num-global-prompts", type=int, default=10)
    parser.add_argument("--num-text-prompts", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4, help="batch_size * grad_accum = 32 đúng bài gốc")
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd", help="Bài báo Sec 4.3: SGD")
    parser.add_argument("--lr-vision", type=float, default=1e-5)
    parser.add_argument("--lr-temporal", type=float, default=1e-2)
    parser.add_argument("--lr-prompts", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9, help="Bài báo không nêu; mặc định 0.9")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Bài báo không nêu; mặc định 0")
    parser.add_argument("--milestones", type=int, nargs="+", default=[30, 40], help="MultiStepLR (Sec 4.3), gamma=0.1")
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Chỉ dùng cho --optimizer adamw (cosine)")
    parser.add_argument("--max-grad-norm", type=float, default=0.0, help="0 = tắt (bài báo không nêu clip)")
    parser.add_argument("--time-budget-hours", type=float, default=0.0,
                        help=">0: sau epoch vượt ngân sách thì lưu checkpoint & dừng (Kaggle 12h -> dùng ~11.0)")
    parser.add_argument("--no-skip-done", action="store_true", help="Chạy lại cả run đã có metrics.json")
    parser.add_argument("--vit-mode", choices=["full", "frozen"], default="full",
                        help="full: ViT khả huấn lr 1e-5 (Fig.1 + Sec 4.3); frozen: đóng băng ViT (Eq.9 + Table 4/7 ~47M)")
    parser.add_argument("--local-cond", choices=["proj", "raw"], default="proj",
                        help="proj: l_t + cls_proj(cls) (Vita-CLIP); raw: l_t + cls (Eq. 8 nguyên văn)")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--use-class-weight", action="store_true")
    parser.add_argument("--no-dual-views", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    faces_dir = args.faces_root / "faces_npz"
    splits_dir = args.faces_root / "splits"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = EngageCLIPConfig(
        backbone=args.backbone,
        pretrained=args.pretrained,
        num_frames=args.num_frames,
        num_global_prompts=args.num_global_prompts,
        num_text_prompts=args.num_text_prompts,
        temperature=args.temperature,
        vit_mode=args.vit_mode,
        local_cond=args.local_cond,
    )

    completed_runs: list[dict[str, Any]] = []
    deadline = time.time() + args.time_budget_hours * 3600.0 if args.time_budget_hours > 0 else None
    paused = False

    def _run_or_skip(run_dir: Path, **kw: Any) -> dict[str, Any]:
        mpath = run_dir / "metrics.json"
        if mpath.is_file() and not args.no_skip_done:
            print(f"[Skip] {kw['run_name']} đã hoàn tất ({mpath}).")
            return json.loads(mpath.read_text(encoding="utf-8"))
        return train_one_run(run_dir=run_dir, deadline=deadline, **kw)

    if args.protocol == "official":
        df = pd.read_csv(splits_dir / "official_94_11_28.csv")
        df_tr = df[df["official_split"] == "Train"].reset_index(drop=True)
        df_va = df[df["official_split"] == "Validation"].reset_index(drop=True)
        df_te = df[df["official_split"] == "Test"].reset_index(drop=True)

        for s in tqdm(args.seeds, desc="Protocol 1 (Official 94/11/28)"):
            res = _run_or_skip(
                run_name=f"official_seed{s}",
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                faces_dir=faces_dir,
                run_dir=args.out_dir / f"seed_{s}",
                cfg=cfg,
                seed=s,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr_vision=args.lr_vision,
                lr_temporal=args.lr_temporal,
                lr_prompts=args.lr_prompts,
                optimizer_name=args.optimizer,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                milestones=tuple(args.milestones),
                warmup_epochs=args.warmup_epochs,
                max_grad_norm=args.max_grad_norm,
                use_amp=args.amp,
                use_class_weight=args.use_class_weight,
                dual_train_views=not args.no_dual_views,
                num_workers=args.num_workers,
                resume=args.resume,
            )
            if res.get("status") == "paused":
                paused = True
                break
            completed_runs.append(res)
    else:
        df = pd.read_csv(splits_dir / "cv5_3_1_1.csv")
        for f in tqdm(args.folds, desc="Protocol 2 (EngageCLIP 5-Fold 3:1:1)"):
            col = f"fold_{f}_split"
            df_tr = df[df[col] == "Train"].reset_index(drop=True)
            df_va = df[df[col] == "Validation"].reset_index(drop=True)
            df_te = df[df[col] == "Test"].reset_index(drop=True)
            res = _run_or_skip(
                run_name=f"cv5_fold{f}",
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                faces_dir=faces_dir,
                run_dir=args.out_dir / f"fold_{f}",
                cfg=cfg,
                seed=42 + f,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr_vision=args.lr_vision,
                lr_temporal=args.lr_temporal,
                lr_prompts=args.lr_prompts,
                optimizer_name=args.optimizer,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                milestones=tuple(args.milestones),
                warmup_epochs=args.warmup_epochs,
                max_grad_norm=args.max_grad_norm,
                use_amp=args.amp,
                use_class_weight=args.use_class_weight,
                dual_train_views=not args.no_dual_views,
                num_workers=args.num_workers,
                resume=args.resume,
            )
            if res.get("status") == "paused":
                paused = True
                break
            completed_runs.append(res)

    if not completed_runs:
        print("\n[Tạm dừng] Chưa có run nào hoàn tất; chạy lại cùng lệnh ở phiên sau để tiếp tục.")
        return
    df_stats = summarize_runs(completed_runs, protocol=args.protocol, out_dir=args.out_dir)
    print("\n================ TỔNG HỢP KẾT QUẢ ENGAGECLIP ================")
    print(df_stats.to_string(index=False))
    if paused:
        print(f"\n[Tạm dừng] Mới hoàn tất {len(completed_runs)} run; chạy lại cùng lệnh ở phiên sau để làm tiếp phần còn lại.")


if __name__ == "__main__":
    main()
