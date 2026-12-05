# Kiểm toán mã nguồn gốc `engagenet/engagenet_baselines` & Hướng dẫn tái tạo trên Kaggle

Tài liệu này tổng hợp kết quả kiểm toán trực tiếp toàn bộ mã nguồn từ repository chính thức [`engagenet/engagenet_baselines`](https://github.com/engagenet/engagenet_baselines) (ICMI '23) và hướng dẫn chạy lại trên bộ dữ liệu Kaggle tại:
`/kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet`

---

## 1. Hiện trạng Weight & Bản đồ file trong Repo gốc

> **Kết luận về trọng số (weights):** Repo gốc và mục GitHub Releases **không cung cấp sẵn bất kỳ file weight (`.hdf5`, `.pt`, `.ckpt`) nào** (`README.md` chỉ ghi *"Code, Models: Will be made available soon"*). Trong gói Kaggle cũng chỉ có video gốc, tensor đặc trưng `MARLIN` trích sẵn và file nhãn — do đó **bắt buộc phải huấn luyện lại mô hình baseline**.

| File trong repo gốc | Kích thước | Vai trò thực tế | Ghi chú kiểm toán |
| :--- | :---: | :--- | :--- |
| `config.py` | 457 B | Định nghĩa tên đặc trưng, `N_SEGMENTS = 50`, `LABEL_MAP`, `SNP` | Có nhãn ẩn thứ 5 `SNP = 'SNP(Subject Not Present)'` |
| `utils.py` | 918 B | Đọc file list, đổi đuôi `.mp4`/`.csv`, `cleanXy()` | Lọc các phần tử lỗi có `type(x[1]) == tuple` |
| `data_prep.py` | 6.1 KB | Nạp `.npy` tổng hợp, chia `train/valid/test`, `RobustScaler` | Dùng TensorFlow/Keras convention, kỳ vọng file `final_labels.csv`, `train.txt`, `valid.txt`, `test.txt` |
| `train.py` | 7.7 KB | Huấn luyện Transformer 1 nhánh (OpenFace hoặc MARLIN) | Keras/TF2, mặc định `__main__` chạy `train(config.MARLIN, val=False)` |
| `train_fusion.py` | 9.5 KB | Huấn luyện Transformer Fusion 2 nhánh (`OpenFace` + `MARLIN`) | Concat tầng pooling -> LayerNorm -> MLP `128` -> Softmax `4` |
| `extract_features_marlin.py` | 2.5 KB | Trích đặc trưng `marlin_vit_large_ytf` từ video (`crop_face=True`) | Hardcode đường dẫn `/home/surbhi/ximi/` |
| `exp.ipynb` | 122 KB | Notebook tiền xử lý thực tế tạo `Xy_marlin_features_large.npy` & OpenFace | Chứa logic `sample(arr, max_len=9)` (Cell 16 & 19) |
| `model.py` | **0 B** | **Trống hoàn toàn** | Toàn bộ kiến trúc nằm trực tiếp trong `train.py` & `train_fusion.py` |

---

## 2. Đối chiếu Kiến trúc: Bài báo Table 2 vs. Code thực tế `train.py` vs. Bản PyTorch tái tạo

| Thành phần | Công bố trong Paper (Table 2, ICMI '23) | Code thực tế trong `train.py` | Bản PyTorch tái tạo (`train_marlin_baseline.py`) |
| :--- | :--- | :--- | :--- |
| **Đặc trưng đầu vào MARLIN** | ViT-Large (`D = 1024`) | `(9, 1024)` sau `RobustScaler` | `(max_len, 1024)` (`--arch repo_exact` & `paper_4block`) |
| **Lấy mẫu thời gian** | Segment đều 10 giây | `max_len = 9`, `hop = int(len(arr)/9)` (`exp.ipynb` Cell 16) | Mặc định `uniform` (`np.linspace`); hỗ trợ `--sample-mode repo_hop` |
| **Chuẩn hóa & Mask** | Chuẩn hóa trước khi vào model | `RobustScaler` làm lệch giá trị pad `0` -> **hỏng `compute_mask`** | Fit scaler **chỉ trên token thật của Train**, giữ nguyên `0` cho pad & mask chuẩn |
| **Positional Encoding** | Positional Encoding | `Embedding(sequence_length, embed_dim)` học được | `LearnedPositionalEncoding` chỉ cộng vào token hợp lệ |
| **Chiếu chiều đầu vào** | `head_size=256` | Không chiếu, giữ nguyên `embed_dim = 1024` | `repo_exact`: giữ `1024`; `paper_4block`: chiếu `1024 -> 256` |
| **Số tầng Transformer** | **4 blocks**, 8 heads | Truyền `num_transformer_blocks=4` nhưng **bỏ qua**, chỉ chạy **1 block** | `repo_exact`: **1 block**; `paper_4block`: **4 blocks** |
| **Mạng FFN (`dense_dim`)** | Không ghi rõ (`ff_dim=4` truyền vào bị bỏ qua) | Cố định `dense_dim = 8` (rất hẹp so với `1024`) | Mặc định `256` / `512` hợp lý; hỗ trợ `--ff-dim 8` để test sát gốc |
| **Gộp chuỗi (Pooling)** | Không ghi chi tiết | `GlobalMaxPooling1D` | `max` có mask `-1e9` (mặc định) hoặc `--pooling mean` có mask |
| **Đầu phân loại (MLP)** | `Units: 128` | `Dense(128, relu) -> Dropout(0.5) -> Dense(4, softmax)` | Giống chuẩn tương ứng cho `repo_exact` & `paper_4block` |
| **Class Weight (lệch 3.95x)** | Không bật | Tính `class_weight` rồi **comment bỏ** (`train.py` dòng 218) | Mặc định tắt (so chuẩn gốc); bật qua `--use-class-weight` |
| **Lựa chọn Checkpoint** | Val -> Test (EmotiW); gộp Train+Val (bảng Fusion) | Khi `val=False`: gộp Val vào Train và **monitor trực tiếp `Test`** | **Nghiêm ngặt Subject-Independent**: chỉ chọn trên `Validation`, đánh giá 1 lần trên `Test` |
| **Thang đo báo cáo** | Chỉ Overall Accuracy (%) | Chỉ Accuracy + `classification_report` | Đủ **6 chỉ số** cả Val & Test: `Acc`, `Macro-F1`, `UAR`, `QWK`, `MAE`, `ECE` |

---

## 3. 7 Lỗi / Điểm bất thường phát hiện trong mã nguồn gốc

1. **Không có pretrained weights & `model.py` rỗng (`0 B`):** Phải tự huấn luyện lại từ đầu trên dữ liệu MARLIN/video.
2. **Nhãn ẩn thứ 5 `SNP(Subject Not Present)` (`config.py` dòng 18; `data_prep.py` dòng 54, 141):** Mã nguồn lọc bỏ các clip có nhãn `SNP` trước khi huấn luyện — giải thích trực tiếp vì sao bảng chia tập ghi `11.311` clip (`7.983 + 1.071 + 2.257`) nhưng biểu đồ Fig. 3 trong bài báo chỉ còn tổng **`11.206` clip**.
3. **Bất nhất giữa bài báo và `build_model()` (`train.py` dòng 106–134):** `train()` truyền `head_size=256, ff_dim=4, num_transformer_blocks=4, dropout=0.3`, nhưng hàm `build_model()` **không dùng 4 tham số này**: chỉ khởi tạo **1 `TransformerEncoder`** với `embed_dim = input_shape[1]` (`1024`) và `dense_dim = 8`. Ngoài ra, `layers.MultiHeadAttention(key_dim=embed_dim)` của Keras dùng `1024` cho *mỗi* head (`8 × 1024`).
4. **Rò rỉ tập Test khi chạy `val=False` (`train.py` dòng 211–220, 251):** Mục `if __name__ == '__main__':` mặc định gọi `train(config.MARLIN, val=False)`. Khi đó `data_loader_v1` gộp toàn bộ tập `Validation` vào `Train`, đồng thời `train.py` gán `val_x = test_x; val_y = test_y` rồi dùng `ModelCheckpoint(monitor='val_accuracy')` chọn checkpoint tốt nhất trực tiếp trên `Test`! Điều này lý giải vì sao bài EngageNet báo cáo `65.20%` cho MARLIN trên Test trong khi bảng EmotiW 2023 (chọn trên Val) chỉ đạt `65.54%` Val / `62.00%` Test.
5. **Lỗi cắt cụt chuỗi trong `sample(arr, max_len=9)` (`exp.ipynb` Cell 16):** Hàm tính `hop = int(len(arr) / 9)`. Nếu một file MARLIN có `10 <= T <= 17` vector, `hop` bị làm tròn xuống `1`, khiến vòng lặp chỉ lấy **9 vector đầu tiên** và bỏ toàn bộ nửa sau clip 10 giây thay vì lấy mẫu đều.
6. **Lỗi `RobustScaler` phá vỡ mặt nạ padding (`data_prep.py` dòng 147–179 & `train.py` dòng 48–50):** Các chuỗi ngắn hơn `max_len` được pad `0` trước khi fit `RobustScaler`. Khi biến đổi `(x - median) / IQR`, phần pad `0` biến thành giá trị khác `0`, làm `compute_mask` (`tf.reduce_any(tf.cast(inputs, "bool"))`) nhận nhầm token pad là token thật.
7. **Tính `class_weight` nhưng bỏ không dùng (`train.py` dòng 173–175, 218):** Tham số `class_weight` được tính sẵn theo nghịch đảo tần suất lớp nhưng bị `#` (comment) trong `model.fit()`, khiến mô hình học lệch về lớp đa số `Highly-Engaged` (`48.57%`) so với `Barely-engaged` (`12.30%`).

---

## 4. Lệnh chạy trực tiếp trên Kaggle

Các script trong `scripts/` hỗ trợ `parse_known_args()` nên có thể chạy trực tiếp bằng `!python` từ Kaggle Notebook (sau khi clone/upload repo) hoặc copy nguyên nội dung script vào cell Notebook.

### Bước A — Phân tích & kiểm định dữ liệu trên Kaggle
```bash
python scripts/analyze_kaggle_dataset.py \
  --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
  --out /kaggle/working/dataset_analysis \
  --probe-videos 60 \
  --max-marlin-probe 0
```

### Bước B — Huấn luyện lại Baseline `MARLIN + Transformer` (3 cấu hình khuyến nghị)

1. **Chạy 1 — Tái tạo kiến trúc sát mã nguồn gốc (`repo_exact`, không rò rỉ Test):**
```bash
python scripts/train_marlin_baseline.py \
  --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
  --out-dir /kaggle/working/marlin_repo_exact \
  --arch repo_exact \
  --sample-mode uniform \
  --scale robust \
  --epochs 100 --patience 25 --batch-size 32 --lr 1e-4
```
*(Muốn test sát thêm chi tiết `hop` và `dense_dim=8` của repo gốc: thêm `--sample-mode repo_hop --ff-dim 8`.)*

2. **Chạy 2 — Tái tạo đúng thiết kế 4-block công bố ở Table 2 (`paper_4block`):**
```bash
python scripts/train_marlin_baseline.py \
  --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
  --out-dir /kaggle/working/marlin_paper_4block \
  --arch paper_4block \
  --sample-mode uniform \
  --scale robust \
  --epochs 100 --patience 25 --batch-size 32 --lr 1e-4
```

3. **Chạy 3 — Xử lý mất cân bằng lớp 3.95× với `--use-class-weight` (chọn theo `val_macro_f1`):**
```bash
python scripts/train_marlin_baseline.py \
  --data-root /kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet \
  --out-dir /kaggle/working/marlin_paper_4block_cw \
  --arch paper_4block \
  --use-class-weight \
  --select-metric val_macro_f1 \
  --cache-path /kaggle/working/cache/marlin_L9_uniform.pt \
  --epochs 100 --patience 25 --batch-size 32 --lr 1e-4
```

### Bước C — Chạy Trọn Bộ Thực nghiệm EngageNet (Table 2–5) với thanh tiến trình ngang 1 dòng

Để tránh bị Kaggle in dọc hàng trăm dòng khi chạy `!python`, nên gọi trực tiếp qua **Python `import` ngay trong 1 cell Notebook** (hiển thị widget thanh tiến trình ngang gọn 1 dòng và tự dùng cache):

```python
import sys
EXP_DIR = "/kaggle/working/research/projects/01_master_thesis/02_experiments/engagenet-baselines-repro"
if EXP_DIR not in sys.path:
    sys.path.insert(0, EXP_DIR)

from scripts.run_engagenet_baselines import run_baseline_suite

# 1) Chạy ngay cả 5 kiến trúc trên MARLIN (LSTM, CNN-LSTM, TCN, Transformer 1-block, Transformer 4-block)
df_marlin = run_baseline_suite(
    data_root="/kaggle/input/datasets/mngochocsupham/emotiw-2023-engagenet/EmotiW_2023_EngageNet",
    out_dir="/kaggle/working/engagenet_baselines_suite",
    cache_dir="/kaggle/working/cache",
    suite="marlin",  # Đổi thành "all" và truyền openface_root=... nếu đã có CSV OpenFace 2.0
    epochs=100,
    patience=25,
)
```

*(Nếu muốn chạy tiếp **Table 3, Table 4 (18 tổ hợp OpenFace `G/HP/AU`)** và **Table 5 (`Transformer Fusion`)**: trích trước CSV bằng `scripts/extract_openface_kaggle.py` — hoặc mount bộ CSV OpenFace từ Kaggle Input — rồi truyền `openface_root="/duong/dan/openface_features"`, `suite="all"`, `include_trainval=True`.)*

