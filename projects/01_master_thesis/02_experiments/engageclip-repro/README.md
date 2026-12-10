# EngageCLIP trên EngageNet

Mã nguồn tái lập mô hình EngageCLIP (Jiang et al., EAAI 2026) trên tập dữ liệu EngageNet (11.206 clip hợp lệ sau khi loại SNP).

## Giao thức đánh giá

Cả hai cách chia đều tách độc lập theo người học (`subject_id`):

- **Official (`official_94_11_28.csv`)**: chia 94 / 11 / 28 người học (Train / Val / Test) giống EmotiW 2023, chạy 3 seed (`42, 123, 2024`) để so sánh với nhóm baseline MARLIN ở `engagenet-baselines-repro`.
- **5-fold CV (`cv5_3_1_1.csv`)**: chia 5 fold theo tỷ lệ `3:1:1` giống bài báo EngageCLIP (mốc tham chiếu Table 1: `70.71 ± 1.52%`). Vì dữ liệu không có thông tin giới tính, các fold được chia phân tầng theo nhãn chủ đạo của từng người học.

Các chỉ số được ghi lại cho cả tập Val và Test (gồm checkpoint tốt nhất trên Val và kết quả epoch cuối): `acc_pct`, `macro_f1`, `uar`, `qwk`, `mae_expected`, `ece` và số lỗi nhảy giữa lớp 0 và 3.

## Các file chính

- `scripts/prepare_faces_mtcnn.py`: lấy mẫu `T = 20` khung hình/clip (2 view lệch pha cho tập train), cắt mặt bằng MTCNN kích thước `224x224`, nén `.npz` và tạo hai file chia tập.
- `scripts/engageclip_model.py`: kiến trúc EngageCLIP đối chiếu với bài báo và mã nguồn gốc của Vita-CLIP, X-CLIP (`ViT-B/32`, text encoder đóng băng, `cls_proj` + `CTA`/`IIA`, `MIT`, `LFP`/`GVP` với `M_v = 10`, `VTPLM` với `M_t = 8`, `alpha_0 = 0.1`, `tau = 0.01`). Hỗ trợ hai chế độ `--vit-mode frozen` (~45.6M tham số khả huấn) và `--vit-mode full` (~133.5M).
- `scripts/train_engageclip.py`: huấn luyện bằng `SGD` (momentum `0.9`, lr `1e-5 / 1e-2 / 1e-3`, `MultiStepLR` tại epoch 30 và 40 với gamma `0.1`), 50 epoch, batch hiệu dụng 32 (`8 x 4`), AMP fp16. Có tự động bỏ qua fold đã xong và tạm dừng theo `--time-budget-hours` để chạy qua nhiều phiên Kaggle.
- `scripts/run_engageclip_suite.py`: chạy các cấu hình ablation tương ứng Table 5, Table 6, Fig. 2 và Fig. 3 trong bài báo.

## Cách chạy trên Kaggle

### 1. Cài thư viện và kéo code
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

### 2. Cắt mặt MTCNN (bỏ qua nếu đã gắn sẵn dataset `engageclip_faces`)
```python
!python /kaggle/working/research/projects/01_master_thesis/02_experiments/engageclip-repro/scripts/prepare_faces_mtcnn.py \
    --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
    --out-root /kaggle/working/engageclip_faces \
    --num-frames 20 \
    --num-views 2 \
    --device cuda
```

### 3. Huấn luyện (chạy trong kernel để hiển thị thanh tiến trình gọn)
```python
import sys
from pathlib import Path

sys.path.insert(0, "/kaggle/working/research/projects/01_master_thesis/02_experiments/engageclip-repro/scripts")
import train_engageclip

FACES_ROOT = "/kaggle/input/datasets/mngochocsupham/engageclip-baseline/engageclip_faces"

# Giao thức 5-fold CV (tự dừng sau 11h, chạy lại ở phiên sau để tiếp tục)
train_engageclip.main([
    "--faces-root", FACES_ROOT,
    "--out-dir", "/kaggle/working/repro_cv5_v2",
    "--protocol", "cv5",
    "--folds", "0", "1", "2", "3", "4",
    "--vit-mode", "frozen",
    "--epochs", "50",
    "--batch-size", "8",
    "--grad-accum", "4",
    "--amp",
    "--resume",
    "--time-budget-hours", "11",
])
```

Để chạy giao thức Official (`94/11/28`), đổi `"--protocol", "official"` và truyền `"--seeds", "42", "123", "2024"`. Nếu muốn dùng công thức `AdamW` thay cho `SGD`, thêm `"--optimizer", "adamw", "--lr-vision", "5e-5", "--lr-temporal", "2e-4", "--lr-prompts", "5e-4", "--weight-decay", "1e-2", "--warmup-epochs", "3", "--max-grad-norm", "5"`.
