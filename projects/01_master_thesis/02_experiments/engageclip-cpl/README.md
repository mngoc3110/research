# EngageCLIP + Concept-Guided Prompt Learning (CPL) trên EngageNet

Thư mục này tích hợp **nguyên khối CPL** (*Concept-Guided Prompt Learning*, Zhang et al., AAAI 2024) thay cho nhánh `Text Prompt Learner ([u_1..u_8]) + VTPLM` của **EngageCLIP** (Jiang et al., EAAI 2026), sử dụng chung dữ liệu khuôn mặt `engageclip_faces` đã cắt sẵn từ `engageclip-repro`.

## Các thành phần chính
- `scripts/cpl_concept_cache.py`: Từ điển **80 khái niệm hành vi học tập** (4 nhóm: `gaze_eyes`, `head_pose`, `facial_expression`, `learning_behavior`) + Giai đoạn (a) lập **Visual Concept Cache (Key–Value)** từ tập Train + Giai đoạn (b) truy vấn **Top-$K$ ($K=10$)** sinh câu *Concept-Guided Prompt* đọc hiểu được.
- `scripts/engageclip_cpl_model.py`: Giữ nguyên 100% **Video Branch** của EngageCLIP (`CLIP ViT-B/32 + CTA/IIA + VPLM + Temporal Head`), thay nhánh Text bằng **Frozen CLIP Text Encoder + Multi-level Visual Projector $P$ (Transformer Decoder trên cả 12 tầng ViT) + Task Adapter $A$** ($\alpha_0 = \beta_0 = 10^{-4}$).
- `scripts/train_engageclip_cpl.py`: Chạy đủ 2 giao thức (`Official 94/11/28` & `5-Fold CV 3:1:1`) + bảng Ablation CPL (`Base` → `+CGP` → `+CGP+P` → `+CGP+P+TA`), xuất đủ 6 thang đo và lưu `test_concept_explanations.json` cho từng mẫu Test.

## Cell chạy nhanh trên Kaggle (dùng chung Dataset `engageclip_faces`)
```python
!pip install open_clip_torch openpyxl
from pathlib import Path
import sys, torch

REPO_DIR = Path("/kaggle/working/research")
if not REPO_DIR.exists():
    !git clone --depth 1 --filter=blob:none --sparse https://github.com/mngoc3110/research.git {REPO_DIR}
    !git -C {REPO_DIR} sparse-checkout set projects/01_master_thesis/02_experiments/engageclip-cpl
else:
    !git -C {REPO_DIR} sparse-checkout add projects/01_master_thesis/02_experiments/engageclip-cpl
    !git -C {REPO_DIR} pull

EXP_DIR = REPO_DIR / "projects/01_master_thesis/02_experiments/engageclip-cpl"
sys.path.insert(0, str(EXP_DIR))

from scripts.train_engageclip_cpl import run_engageclip_cpl_suite

df_cpl = run_engageclip_cpl_suite(
    faces_root=Path("/kaggle/working/engageclip_faces"),  # Hoặc đường dẫn Kaggle Dataset đã lưu
    out_root=Path("/kaggle/working/repro_engageclip_cpl"),
    seeds=(42, 123, 2024),
    folds=(0, 1, 2, 3, 4),
    epochs=50,
    batch_size=8,
    grad_accum=4,
    top_k_concepts=10,
    use_amp=True,
    resume=True,
)
display(df_cpl)
```
