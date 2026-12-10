# Tái Hiện Nguyên Bản EngageCLIP (Jiang et al., EAAI 2026) Trên EngageNet

Thư mục này chỉ tái hiện **nguyên bản mô hình EngageCLIP** (chưa tích hợp Khối khái niệm / OpenFace AU) trên **2 giao thức đánh giá tách sạch theo người (`subject_id`)**:

1. **Phiên bản 1 — Giao thức chuẩn EmotiW 2023 / EngageNet (`official_94_11_28.csv`):**
   `Train / Validation / Test = 94 / 11 / 28` người (11.206 clip hợp lệ), chạy đa seed (`42, 123, 2024`) để đối chiếu trực tiếp với 36 lượt baseline MARLIN trong `engagenet-baselines-repro`.
2. **Phiên bản 2 — Giao thức giống bài báo EngageCLIP (`cv5_3_1_1.csv`):**
   `5-fold Subject-Independent CV`, mỗi fold chia `Train : Val : Test = 3 : 1 : 1` để đối chiếu trực tiếp với Table 1 (`70.71 ± 1.52%`) của bài báo gốc, đồng thời đo đầy đủ **6 thang đo** (`acc_pct`, `macro_f1`, `uar`, `qwk`, `mae_expected`, `ece`) + số lỗi nhảy cóc $0 \leftrightarrow 3$.

---

## Cấu trúc thư mục

- `scripts/prepare_faces_mtcnn.py`: Lấy mẫu `T=20` khung/clip (2 view lệch pha cho train như Mục 4.2), cắt mặt MTCNN `224×224`, lưu `.npz` (hỗ trợ resume) và sinh cả 2 file chia tập.
- `scripts/engageclip_model.py`: Kiến trúc EngageCLIP bám sát paper **và mã nguồn gốc Vita-CLIP / X-CLIP** (đã đối chiếu trực tiếp): `CLIP ViT-B/32` + frozen 12-layer CLIP text encoder (ctx dùng chung, giống `TextPromptLearner`) + `cls_proj`→`CTA` (message token) / `IIA` + `MIT` (X-CLIP `mit.py`) + `LFP` (`l_t + cls_proj(cls_t)`) / `GVP` $M_v=10$ + `VTPLM` $M_t=8$ (X-CLIP `VideoSpecificPrompt`: $\hat{c}=c+\alpha\cdot\mathrm{Decoder}(c,\bar z)$, **không** chuẩn hóa unit, $\alpha_0=0.1$), $\tau=0.01$. `--vit-mode full` (mặc định: ViT khả huấn lr 1e-5 theo Fig. 1 + Mục 4.3, ~133M tham số) hoặc `--vit-mode frozen` (khớp Table 4/7, ~45.6M).
- `scripts/train_engageclip.py`: Huấn luyện **đúng Mục 4.3**: `SGD` (momentum 0.9 — paper không nêu) với 3 mức LR `1e-5 / 1e-2 / 1e-3`, `MultiStepLR([30, 40], 0.1)`, 50 epoch, `batch_size=8 × grad_accum=4 = 32`, `AMP fp16`, không clip gradient. Ghi cả kết quả **epoch cuối** (`val_final`/`test_final`, tương ứng "model at convergence" của paper) lẫn checkpoint **best-val**. Có thể quay lại công thức cũ bằng `--optimizer adamw --lr-vision 5e-5 --lr-temporal 2e-4 --lr-prompts 5e-4 --weight-decay 1e-2 --warmup-epochs 3 --max-grad-norm 5`. Checkpoint resume của kiến trúc cũ sẽ tự bị bỏ qua (`ARCH_VERSION`).

---

## Chạy trọn gói trên Kaggle Notebook (GPU T4 / P100)

### Cell 1 — Cài thư viện & kéo code
```python
!pip install open_clip_torch openpyxl
!pip install --no-deps facenet-pytorch

from pathlib import Path
REPO_DIR = Path("/kaggle/working/research")
if not REPO_DIR.exists():
    !git clone --depth 1 --filter=blob:none --sparse https://github.com/mngoc3110/research.git {REPO_DIR}
    !git -C {REPO_DIR} sparse-checkout set projects/01_master_thesis/02_experiments/engageclip-repro
else:
    !git -C {REPO_DIR} pull
```

### Cell 2 — Bước 1: Cắt mặt MTCNN `224×224` (chạy 1 lần, dùng chung cho cả 2 giao thức)
*(Khuyến nghị lưu output `/kaggle/working/engageclip_faces` thành Kaggle Dataset riêng sau khi chạy xong để tái sử dụng cho mọi lần train & cho mô hình Concept Block sau này.)*
```python
!python /kaggle/working/research/projects/01_master_thesis/02_experiments/engageclip-repro/scripts/prepare_faces_mtcnn.py \
    --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
    --out-root /kaggle/working/engageclip_faces \
    --num-frames 20 \
    --num-views 2 \
    --device cuda
```

### Cell 3 — Phiên bản 1: Giao thức chuẩn EngageNet (`94 / 11 / 28`, 3 seeds)
```python
!python /kaggle/working/research/projects/01_master_thesis/02_experiments/engageclip-repro/scripts/train_engageclip.py \
    --faces-root /kaggle/working/engageclip_faces \
    --out-dir /kaggle/working/repro_engageclip_official \
    --protocol official \
    --seeds 42 123 2024 \
    --batch-size 8 --grad-accum 4 --epochs 50 --amp --resume
```

### Cell 4 — Phiên bản 2: Giao thức giống EngageCLIP (`5-fold Subject-Independent CV`, tỷ lệ `3:1:1`)
*(Nếu vượt 12h/phiên Kaggle, có thể tách `--folds 0 1 2` ở phiên 1 và `--folds 3 4` ở phiên 2.)*
```python
!python /kaggle/working/research/projects/01_master_thesis/02_experiments/engageclip-repro/scripts/train_engageclip.py \
    --faces-root /kaggle/working/engageclip_faces \
    --out-dir /kaggle/working/repro_engageclip_cv5 \
    --protocol cv5 \
    --folds 0 1 2 3 4 \
    --batch-size 8 --grad-accum 4 --epochs 50 --amp --resume
```
