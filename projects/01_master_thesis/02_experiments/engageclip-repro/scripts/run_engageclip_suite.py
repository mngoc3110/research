"""Chạy trọn bộ toàn bộ các thực nghiệm trong bài báo EngageCLIP (Jiang et al., EAAI 2026) trên EngageNet:

  1. Main Full EngageCLIP — Protocol 1 (Official 94/11/28, 3 seeds) & Protocol 2 (5-fold CV 3:1:1).
  2. Table 5 (Component Ablation): CLIP B/32 -> +T.M. -> +T.M.+VPLM -> +T.M.+VPLM+VTPLM.
  3. Table 6 (Global-Local Video Prompting): w/o VPLM -> +GVP -> +GVP+LFP.
  4. Fig. 2 (Sweep M_v): số global video prompts M_v in {1, 5, 10, 15, 25} (cố định M_t=8).
  5. Fig. 3 (Sweep M_t): số video-aware text prompts M_t in {1, 8, 16, 32} (cố định M_v=10).
  6. Table 7 (Computational Efficiency): tự đo Trainable Params (M), Training Time (H), Inference FPS.
  7. Đối chứng tùy chọn Class Weight (3.95x imbalance) trên giao thức Official.

Mọi thí nghiệm đều có thanh tiến trình `tqdm`, tự resume từng epoch và tự bỏ qua run đã có `metrics.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm.auto import tqdm

try:
    from scripts.engageclip_model import EngageCLIP, EngageCLIPConfig
    from scripts.train_engageclip import summarize_runs, train_one_run
except ImportError:
    from engageclip_model import EngageCLIP, EngageCLIPConfig
    from train_engageclip import summarize_runs, train_one_run


@torch.no_grad()
def benchmark_inference_fps(cfg: EngageCLIPConfig, device: torch.device, use_amp: bool = True, n_iters: int = 20) -> float:
    """Đo tốc độ suy luận thực tế (FPS = clips/s * num_frames) theo Table 7 bài báo."""
    model = EngageCLIP(cfg).to(device).eval()
    dummy = torch.randn(1, cfg.num_frames, 3, 224, 224, device=device)
    for _ in range(3):
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-6)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return round((n_iters * cfg.num_frames) / dt, 2)


def _run_named_config(
    exp_name: str,
    cfg: EngageCLIPConfig,
    faces_root: Path,
    out_dir: Path,
    protocol: str,
    seeds: tuple[int, ...],
    folds: tuple[int, ...],
    epochs: int,
    batch_size: int,
    grad_accum: int,
    use_amp: bool,
    use_class_weight: bool,
    dual_train_views: bool,
    num_workers: int,
    resume: bool,
    measure_fps: bool,
    keep_best_ckpt: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    faces_dir = faces_root / "faces_npz"
    splits_dir = faces_root / "splits"
    exp_dir = out_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    if protocol == "official":
        df = pd.read_csv(splits_dir / "official_94_11_28.csv")
        df_tr = df[df["official_split"] == "Train"].reset_index(drop=True)
        df_va = df[df["official_split"] == "Validation"].reset_index(drop=True)
        df_te = df[df["official_split"] == "Test"].reset_index(drop=True)
        for s in tqdm(seeds, desc=f"[{exp_name}] Official seeds"):
            rdir = exp_dir / f"seed_{s}"
            mpath = rdir / "metrics.json"
            if resume and mpath.is_file():
                runs.append(json.loads(mpath.read_text(encoding="utf-8")))
                continue
            res = train_one_run(
                run_name=f"{exp_name}_s{s}",
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                faces_dir=faces_dir,
                run_dir=rdir,
                cfg=cfg,
                seed=s,
                epochs=epochs,
                batch_size=batch_size,
                grad_accum=grad_accum,
                use_amp=use_amp,
                use_class_weight=use_class_weight,
                dual_train_views=dual_train_views,
                num_workers=num_workers,
                resume=resume,
                keep_best_ckpt=keep_best_ckpt,
            )
            runs.append(res)
    else:
        df = pd.read_csv(splits_dir / "cv5_3_1_1.csv")
        for f in tqdm(folds, desc=f"[{exp_name}] CV5 folds"):
            rdir = exp_dir / f"fold_{f}"
            mpath = rdir / "metrics.json"
            if resume and mpath.is_file():
                runs.append(json.loads(mpath.read_text(encoding="utf-8")))
                continue
            col = f"fold_{f}_split"
            df_tr = df[df[col] == "Train"].reset_index(drop=True)
            df_va = df[df[col] == "Validation"].reset_index(drop=True)
            df_te = df[df[col] == "Test"].reset_index(drop=True)
            res = train_one_run(
                run_name=f"{exp_name}_f{f}",
                df_train=df_tr,
                df_val=df_va,
                df_test=df_te,
                faces_dir=faces_dir,
                run_dir=rdir,
                cfg=cfg,
                seed=42 + f,
                epochs=epochs,
                batch_size=batch_size,
                grad_accum=grad_accum,
                use_amp=use_amp,
                use_class_weight=use_class_weight,
                dual_train_views=dual_train_views,
                num_workers=num_workers,
                resume=resume,
                keep_best_ckpt=keep_best_ckpt,
            )
            runs.append(res)

    df_stats = summarize_runs(runs, protocol=protocol, out_dir=exp_dir)
    df_stats.insert(0, "experiment", exp_name)
    if measure_fps:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fps = benchmark_inference_fps(cfg, device=dev, use_amp=use_amp)
        df_stats["inf_fps"] = fps
        df_stats["train_hours_mean"] = round(sum(r.get("elapsed_min", 0.0) for r in runs) / max(len(runs), 1) / 60.0, 3)
        df_stats.to_csv(exp_dir / "summary_mean_std.csv", index=False)
    return df_stats, runs


def run_full_engageclip_suite(
    faces_root: Path,
    out_root: Path,
    seeds: tuple[int, ...] = (42, 123, 2024),
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    ablation_protocol: str = "official",
    epochs: int = 50,
    batch_size: int = 8,
    grad_accum: int = 4,
    use_amp: bool = True,
    dual_train_views: bool = True,
    num_workers: int = 2,
    resume: bool = True,
    measure_fps: bool = True,
    run_official_full: bool = True,
    run_cv5_full: bool = True,
    run_official_cw: bool = True,
    run_table5_components: bool = True,
    run_table6_gvp_lfp: bool = True,
    run_fig2_mv_sweep: bool = True,
    run_fig3_mt_sweep: bool = True,
) -> pd.DataFrame:
    """Chạy toàn bộ các bảng thực nghiệm của EngageCLIP và gộp thành 1 bảng tổng hợp."""
    out_root.mkdir(parents=True, exist_ok=True)
    all_tables: list[pd.DataFrame] = []

    jobs: list[tuple[str, EngageCLIPConfig, str, bool]] = []

    # 1. Main Full EngageCLIP — Protocol 1 (Official 94/11/28) & Protocol 2 (CV5 3:1:1)
    if run_official_full:
        jobs.append(("01_full_official_94_11_28", EngageCLIPConfig(), "official", False))
    if run_cv5_full:
        jobs.append(("02_full_cv5_3_1_1", EngageCLIPConfig(), "cv5", False))
    if run_official_cw:
        jobs.append(("03_full_official_classweight", EngageCLIPConfig(), "official", True))

    # 2. Table 5: Component Ablation (CLIP B/32 -> +T.M. -> +T.M.+VPLM)
    if run_table5_components:
        jobs.extend(
            [
                ("t5_01_clip_b32_only", EngageCLIPConfig(use_temporal=False, use_vplm=False, use_vtplm=False), ablation_protocol, False),
                ("t5_02_clip_tm", EngageCLIPConfig(use_temporal=True, use_vplm=False, use_vtplm=False), ablation_protocol, False),
                ("t5_03_clip_tm_vplm", EngageCLIPConfig(use_temporal=True, use_vplm=True, use_vtplm=False), ablation_protocol, False),
            ]
        )

    # 3. Table 6: Global-Local Video Prompting (w/o VPLM -> +GVP)
    if run_table6_gvp_lfp:
        jobs.extend(
            [
                ("t6_01_wo_vplm", EngageCLIPConfig(use_temporal=True, use_vplm=False, use_vtplm=True), ablation_protocol, False),
                ("t6_02_gvp_only", EngageCLIPConfig(use_temporal=True, use_vplm=True, use_global_prompts=True, use_local_prompts=False, use_vtplm=True), ablation_protocol, False),
            ]
        )

    # 4. Fig. 2: Sweep M_v in {1, 5, 15, 25} (M_v=10 là bản Full đã chạy)
    if run_fig2_mv_sweep:
        for mv in (1, 5, 15, 25):
            jobs.append((f"fig2_mv_{mv}", EngageCLIPConfig(num_global_prompts=mv, num_text_prompts=8), ablation_protocol, False))

    # 5. Fig. 3: Sweep M_t in {1, 16, 32} (M_t=8 là bản Full đã chạy)
    if run_fig3_mt_sweep:
        for mt in (1, 16, 32):
            jobs.append((f"fig3_mt_{mt}", EngageCLIPConfig(num_global_prompts=10, num_text_prompts=mt), ablation_protocol, False))

    for exp_name, cfg, proto, use_cw in tqdm(jobs, desc="Toàn bộ chuỗi thực nghiệm EngageCLIP"):
        print(f"\n==================== {exp_name} ({proto}, cw={use_cw}) ====================")
        df_stat, _ = _run_named_config(
            exp_name=exp_name,
            cfg=cfg,
            faces_root=faces_root,
            out_dir=out_root,
            protocol=proto,
            seeds=seeds,
            folds=folds,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            use_amp=use_amp,
            use_class_weight=use_cw,
            dual_train_views=dual_train_views,
            num_workers=num_workers,
            resume=resume,
            measure_fps=measure_fps,
            keep_best_ckpt=exp_name.startswith(("01_full_", "02_full_")),
        )
        all_tables.append(df_stat)
        pd.concat(all_tables, ignore_index=True).to_csv(out_root / "summary_all_experiments.csv", index=False)

    return pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()
