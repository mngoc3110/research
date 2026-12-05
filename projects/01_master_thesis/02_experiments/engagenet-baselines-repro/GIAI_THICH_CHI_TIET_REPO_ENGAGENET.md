# Giải thích Toàn bộ Mã nguồn Gốc `engagenet/engagenet_baselines` — Từng File, Từng Tham số & Cách Xử lý Bài toán

Tài liệu này phân tích chi tiết toàn bộ mã nguồn chính thức từ repository [`engagenet/engagenet_baselines`](https://github.com/engagenet/engagenet_baselines) (đi kèm bài báo *Singh et al., "Do I Have Your Attention: A Large Scale Engagement Prediction Dataset and Baselines", ACM ICMI '23* và *EmotiW 2023 User Engagement Prediction in the Wild*), đồng thời đối chiếu trực tiếp với bài báo để làm rõ **cách họ xử lý bài toán, ý nghĩa từng tham số, 8 điểm bất nhất / lỗi ẩn trong code, và bản đồ chạy lại toàn bộ thực nghiệm (kèm đủ `UAR`, `Macro-F1`, `QWK`, `MAE`, `ECE`)**.

---

## Phần 1 — Bức tranh Tổng thể Cách Tác giả Xử lý Bài toán

Bài báo giải bài toán **nhận dạng mức độ tập trung của người học trên đoạn video 10 giây** (4 lớp: `Not-Engaged`, `Barely-engaged`, `Engaged`, `Highly-Engaged`) qua **3 giai đoạn tách rời**, hoàn toàn dựa trên **đặc trưng khuôn mặt & hành vi trích sẵn** (chỉ dùng kênh hình, không dùng âm thanh vì nhiễu môi trường — Mục 3.2.1 trang 4):

```mermaid
flowchart LR
    V["Video gốc 10s (.mp4)<br/>11,311 clip / 127-133 người"] --> OF["Nhánh 1: OpenFace 2.0<br/>Lọc confidence > 0.95<br/>Chia n_segments=10 hoặc 20"]
    V --> MR["Nhánh 2: MARLIN ViT-Large<br/>(YTF pretrained, crop_face=True)<br/>Tensor (T, 1024) mỗi clip"]

    OF --> OFSTAT["Tính [mean, std] từng đoạn<br/>G=16, HP=12, AU=70 (Tổng 98)"]
    MR --> MRSAMP["exp.ipynb Cell 16:<br/>hop = int(T/9), pad 0 -> (9, 1024)"]

    OFSTAT --> NPY["Đóng gói thành file .npy tổng<br/>(Xy_*.npy) qua exp.ipynb"]
    MRSAMP --> NPY

    NPY --> PREP["data_prep.py:<br/>Bỏ nhãn ẩn 'SNP'<br/>Scale bằng RobustScaler"]
    PREP --> TR1["train.py (Đơn nhánh)<br/>TransformerEncoder (1 block)<br/>hoặc LSTM / CNN-LSTM / TCN"]
    PREP --> TR2["train_fusion.py (2 nhánh)<br/>2×TransformerEncoder -> Concat<br/>-> LayerNorm -> MLP 128 -> Softmax 4"]
```

### Bốn nguyên tắc thiết kế cốt lõi trong repo gốc
1. **Chia tập theo người học (*Subject-Independent*):** Tập `train.txt`, `valid.txt`, `test.txt` tách riêng biệt theo ID người quay (`90 / 11 / 26` trong báo cáo paper; kiểm toán thực tế trên Kaggle là `94 / 11 / 28` ID `subject_id` với `0` người trùng) nhằm kiểm tra khả năng tổng quát hóa sang người học chưa từng thấy.
2. **Trích sẵn đặc trưng chuỗi nhẹ rồi mới train (*Offline Feature Extraction + Lightweight Sequence Head*):** Không huấn luyện end-to-end trên video pixel; toàn bộ học sâu chỉ chạy trên chuỗi độ dài `9` (MARLIN) hoặc `10/20` (OpenFace).
3. **Nén biến động thời gian bằng thống kê bậc 1–2 (OpenFace) hoặc Masked Autoencoder (MARLIN):** OpenFace lấy `mean` + `std` trong từng cửa sổ thời gian (`0.5s` hoặc `1.0s`); MARLIN lấy trực tiếp nhúng không-thời gian `1024` chiều từng đoạn tubelet.
4. **Dùng bài toán phân loại 4 lớp thuần với Cross-Entropy (`sparse_categorical_crossentropy`):** Mặc dù 4 nhãn có thứ tự tăng dần (`0 < 1 < 2 < 3`) và mất cân bằng `3.95×`, code gốc **không** dùng loss thứ bậc và **không** bật trọng số lớp khi train (dòng `class_weight` bị comment bỏ).

---

## Phần 2 — Giải thích Chi tiết Từng File & Từng Hàm Trong Repo Gốc

Bản kiểm toán dưới đây bám đúng mã nguồn nhánh `main` của `engagenet/engagenet_baselines`:

### 1. [`config.py`](https://github.com/engagenet/engagenet_baselines/blob/main/config.py) (18 dòng — Khai báo hằng số)
- **Dòng 1:** `N_SEGMENTS = 50` — khai báo toàn cục nhưng gần như **không được dùng thực tế** (trong `exp.ipynb` Cell 57 tác giả ghi đè cứng `n_segments = 10`).
- **Dòng 2–11:** Định danh chuỗi tên file `.npy` (ví dụ `MARLIN = 'marlin_features_large'`, `GAZE_HP_AU = 'engage_gaze+hp+au_10'`, `FUSION = 'engage_gaze+hp+au_marlin'`, thậm chí có `XCLIP = 'engage_xclip'` và `BODYPOSE` thử nghiệm phụ).
- **Dòng 12–18:**
  ```python
  LABEL_MAP = {'Not-Engaged': 0, 'Barely-engaged': 1, 'Engaged': 2, 'Highly-Engaged': 3}
  SNP = 'SNP(Subject Not Present)'
  ```
  Chứa nhãn ẩn thứ 5 `SNP` — lý do khiến tổng số dòng thô là `11,311` nhưng dữ liệu train hợp lệ chỉ còn `11,206` clip (`105` clip `SNP` bị lọc bỏ).

### 2. [`utils.py`](https://github.com/engagenet/engagenet_baselines/blob/main/utils.py) (39 dòng — Tiện ích đọc đường dẫn)
- `path_to_mp4(fname)` & `path_to_csv(fname)` (dòng 18–21): Đổi đuôi file giữa `.mp4` và `.csv`.
- `extract_subject(fname)` (dòng 23–24): Tách mã người học ở định dạng file thô ban đầu (`fname.split('-')[0].split('/')[-1]`), lưu ý bộ chia công khai Kaggle đã đổi tên clip sang dạng `subject_<id>_<hash>_vid_<a_b>.mp4`.
- `majority_voting(labels)` (dòng 28–29): Tính nhãn số đông qua `scipy.stats.mode`.
- `read_file(path)` (dòng 30–36): Đọc danh sách clip trong `train.txt`, `valid.txt`, `test.txt`.
- `cleanXy(Xy)` (dòng 38–39): `[x for x in Xy if type(x[1]) != tuple]` — lọc bỏ các clip lỗi từ `parse_features()` (khi OpenFace không đủ frame đạt `confidence > 0.95`, hàm trả về tuple `(filepath, [])` thay vì numpy array).

### 3. [`extract_features_marlin.py`](https://github.com/engagenet/engagenet_baselines/blob/main/extract_features_marlin.py) (83 dòng — Trích MARLIN)
- `load_model(feature_type)` (dòng 25–28): Nạp encoder ViT-Large pretrained trên **YouTube Faces (YTF)** qua `Marlin.from_file("marlin_vit_large_ytf", ...)`.
- `main(marlin_feature_type, rank)` (dòng 37–67):
  - Đọc danh sách chia sẵn `todo{rank}.txt` (tác giả chia 11K video thành 8 file shard `1,426` clip/file trong `exp.ipynb` Cell 5) để chạy thủ công từng phần.
  - Gọi `model.extract_video(path, crop_face=True)` trên GPU CUDA, xuất ra tensor PyTorch shape `(T, 1024)` và lưu thành `<clip>.pt`.
  - Đường dẫn `base_path = '/home/surbhi/ximi/'` (dòng 10) và `/home/surbhi/ximi/final_labels.csv` (dòng 32) bị ghi cứng theo máy chủ nội bộ của tác giả.

### 4. [`exp.ipynb`](https://github.com/engagenet/engagenet_baselines/blob/main/exp.ipynb) (Notebook tiền xử lý — trái tim tạo dữ liệu `.npy`)
Vì thiếu các file `.py` cho tiền xử lý nên toàn bộ bước biến `.pt` / `.csv` thành tập train nằm trong `exp.ipynb`:
- **Cell 16 & 19 — Lấy mẫu MARLIN về độ dài cố định `max_len=9`:**
  ```python
  def sample(arr, max_len=9):
      hop = int(len(arr)/max_len)
      if len(arr) < max_len:
          return np.pad(arr, [(0, max_len - len(arr)), (0,0)], mode='constant', constant_values=0)
      if len(arr) == max_len:
          return arr
      samples = []
      for i in range(0, len(arr), hop):
          samples.append(list(arr[i]))
          if len(samples) == max_len:
              return np.array(samples)
  ```
  Nếu `T < 9`, pad toàn số `0` vào cuối đến `9`. Nếu `T > 9`, nhảy bước `hop = int(T/9)` rồi lấy 9 phần tử đầu.
- **Cell 57–65 — Trích đặc trưng OpenFace 2.0 theo cửa sổ thời gian:**
  - `df = df[df['confidence'] > 0.95].values` (Cell 58): Loại bỏ mọi frame có độ tin cậy nhận diện mặt `<= 0.95`.
  - Chia số frame còn lại thành `n_segments = 10` đoạn đều (`window_size = int(df.shape[0] / n_segments)`, đoạn cuối vét phần dư; với Transformer trong Table 4, bài báo nêu chia `20` đoạn).
  - Trong `get_features()`, tính `[mean, std]` theo trục thời gian cho từng nhóm cột OpenFace CSV:
    - Cột `5:11` (`gaze_0_xyz`, `gaze_1_xyz`: 6 cột) + `11:13` (`gaze_angle_xy`: 2 cột) → `(6+2)×2 = 16` chiều **Eye Gaze (`G`)**.
    - Cột `293:296` (`pose_Txyz`: 3 cột) + `296:299` (`pose_Rxyz`: 3 cột) → `(3+3)×2 = 12` chiều **Head Pose (`HP`)**.
    - Cột `679:` (35 cột `AU*_r` cường độ và `AU*_c` nhị phân) → `35×2 = 70` chiều **Action Units (`AU`)**.
    - Ghép lại `G + HP + AU` = `16 + 12 + 70 = 98` chiều mỗi đoạn thời gian. *(Lưu ý: `exp.ipynb` còn đọc thử `lmk` `299:435` và `pdm` `639:679`, nhưng bài báo không đưa vào kết quả chính).*
- **Cell 39–55 — Thử nghiệm phụ `XCLIP + LinearSVC`:** Trích vector X-CLIP rồi chạy `LinearSVC(C=1e-5, class_weight=...)`, không đưa vào bài báo ICMI '23.
- **Cell 69–75 — Ghép dữ liệu Fusion:** Khớp theo tên clip giữa `Xy_marlin_features_large.npy` (tên `xy[1]` thực chất là MARLIN `(9, 1024)`) và `Xy_engage_gaze+hp+au.npy` (`x1`, OpenFace `(T_of, 98)`), lưu thành `(name, marlin_arr, openface_arr, label)`.

### 5. [`data_prep.py`](https://github.com/engagenet/engagenet_baselines/blob/main/data_prep.py) (209 dòng — Nạp tập Train/Val/Test & Scale)
Gồm 2 hàm tải dữ liệu:
- **`data_loader_v1(feature_type, val=False, scale=True, base_dir='data')` (dòng 112–189, dùng cho `train.py`):**
  1. Đọc `Xy_{feature_type}.npy`, chạy `utils.cleanXy(Xy)`.
  2. Duyệt `train.txt`: lọc bỏ dòng có nhãn `SNP`, thêm vào `train_x, train_y`.
  3. Nếu `scale=True`: gộp `train_x` thành `(N_tr, L, D)`, ép phẳng về `(-1, D)` để **fit `RobustScaler()`** (theo trung vị `median` và khoảng tứ phân vị `IQR` = `Q3 - Q1`), rồi `transform` lại từng mẫu `train_x`.
  4. Duyệt `valid.txt`: lọc `SNP`, `scaler.transform` từng mẫu.
     - Nếu `val=True`: đưa vào `val_x, val_y`.
     - Nếu `val=False`: **nhét thẳng toàn bộ Validation vào `train_x, train_y`** (dòng 164–166)!
  5. Duyệt `test.txt`: lọc `SNP`, `scaler.transform`, đưa vào `test_x, test_y`.
- **`data_loader_fusion(feature_type, val=False, base_dir='data')` (dòng 24–111, dùng cho `train_fusion.py`):**
  - Đọc cặp `(xy[0], xy[1])` tương ứng với `(MARLIN, OpenFace)`.
  - Đáng chú ý ở dòng 61–81: tác giả **CHỈ fit & transform `RobustScaler` cho `train_x_2` (`xy[1]`, nhánh OpenFace)**, còn **`train_x_1` (`xy[0]`, nhánh MARLIN) hoàn toàn KHÔNG được chuẩn hóa** khi chạy Fusion!

### 6. [`train.py`](https://github.com/engagenet/engagenet_baselines/blob/main/train.py) (252 dòng — Huấn luyện đơn nhánh) & [`model.py`](https://github.com/engagenet/engagenet_baselines/blob/main/model.py) (`0 bytes`, trống rỗng)
Toàn bộ kiến trúc nằm trực tiếp trong `train.py`:
- **`PositionalEmbedding` (dòng 32–58):** Lớp Keras `Embedding(sequence_length, embed_dim)` học vị trí `0..L-1`, cộng thẳng vào đầu vào. Định nghĩa `compute_mask()` bằng `tf.reduce_any(tf.cast(inputs, "bool"), axis=-1)` để đánh dấu timestep toàn `0` là token padding (`False`).
- **`TransformerEncoder` (dòng 59–89):** Khối Transformer Encoder dạng **Post-LN**:
  1. `MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, dropout=0.3)` (tính self-attention có `attention_mask`).
  2. `LayerNormalization()(inputs + attention_output)`.
  3. Mạng FFN `Dense(dense_dim, activation=tf.nn.gelu) -> Dense(embed_dim)`.
  4. `LayerNormalization()(proj_input + proj_output)`.
- **`transformer_encoder(...)` (dòng 90–104):** Một hàm Transformer Pre-LN Conv1D khác viết sẵn nhưng **không hề được gọi ở bất kỳ đâu**.
- **`build_model(...)` (dòng 106–134):** Nhận 9 tham số, nhưng bên trong cố định `dense_dim = 8`, `embed_dim = input_shape[1]`, chỉ gọi đúng **1 lớp `PositionalEmbedding`** + **1 khối `TransformerEncoder`** → `GlobalMaxPooling1D` → vòng lặp `mlp_units` (`Dense(128, relu)` + `Dropout(0.5)`) → `Dense(4, softmax)`.
- **`train(model_name, val=True)` (dòng 149–245):**
  - Tính `class_weight` theo công thức nghịch đảo tần suất `(total / 4) / N_k` (dòng 173–175), nhưng comment bỏ ở dòng 218.
  - Biên dịch model với `Adam(learning_rate=1e-4)` và `sparse_categorical_crossentropy`.
  - Định nghĩa `EarlyStopping(patience=50, restore_best_weights=True)` (mặc định monitor `val_loss`) + `ModelCheckpoint(monitor='val_accuracy', save_best_only=True)`.
  - Nếu `val=False` (dòng 211–213): gán `val_x = test_x; val_y = test_y`.
  - Chạy `epochs=200`, cuối cùng nạp lại trọng số có epoch cao nhất từ `checkpoints/` qua `get_best_weights()` (dòng 143–147, 220) rồi gọi `model.evaluate` và in `classification_report`.
- **Điểm vào `__main__` (dòng 248–251):** Chạy `train(config.MARLIN, val=False)`.

### 7. [`train_fusion.py`](https://github.com/engagenet/engagenet_baselines/blob/main/train_fusion.py) (316 dòng — Huấn luyện Fusion 2 nhánh)
- `build_user_model(...)` (dòng 93–112) cho nhánh 1 (`MARLIN`, `embed_dim=1024`) và `build_stm_model(...)` (dòng 114–132) cho nhánh 2 (`OpenFace`, `embed_dim=98`): mỗi nhánh đều là **1 khối `TransformerEncoder(embed_dim, dense_dim=8, num_heads=8)` + `GlobalMaxPooling1D`**.
- `build_model(...)` (dòng 151–184): Ghép nối 2 vector pooling bằng `concatenate([user_x, stm_x])` → `LayerNormalization(1e-6)` → `Dense(128, relu) -> Dropout(0.5) -> Dense(4, softmax)`.
- Vòng train & điểm vào `__main__` (dòng 199–315) giống hệt `train.py` với mặc định `train(config.FUSION, val=False)`.

> **Lưu ý về 3 kiến trúc `LSTM`, `CNN-LSTM`, `TCN` trong Table 2 & 3:** Repository `engagenet/engagenet_baselines` chỉ đăng code Transformer (`train.py` & `train_fusion.py`) và không đưa code Keras của `LSTM`, `CNN-LSTM`, `TCN` lên GitHub; chúng ta tái tạo 3 kiến trúc này bám đúng thông số Table 2 trong [run_engagenet_baselines.py](file:///Users/macbook/Desktop/research/projects/01_master_thesis/02_experiments/engagenet-baselines-repro/scripts/run_engagenet_baselines.py).

---

## Phần 3 — Bảng Giải nghĩa Đầy đủ Từng Tham số & Vai trò Thực tế

| File / Vị trí | Tên tham số / Biến | Giá trị gốc | Ý nghĩa kỹ thuật | Có dùng thực tế không? |
| :--- | :--- | :---: | :--- | :--- |
| `config.py:1` | `N_SEGMENTS` | `50` | Dự định chia clip thành 50 đoạn | **Không** (bị ghi đè thành `10` trong `exp.ipynb:Cell 57` và `20` ở paper Mục 4.2.4) |
| `exp.ipynb:Cell 16` | `max_len` | `9` | Chiều dài chuỗi MARLIN cố định đầu vào Transformer | **Có** (trung vị thực tế của `.pt` là `9`) |
| `exp.ipynb:Cell 58` | `confidence > 0.95` | `0.95` | Ngưỡng lọc frame khuôn mặt tin cậy từ OpenFace 2.0 | **Có** (lọc trước khi chia segment tính mean/std) |
| `data_prep.py:17` | `scaler` | `RobustScaler()` | Chuẩn hóa `(x - median) / IQR` chống giá trị ngoại lai | **Có** (nhưng không dùng cho `x_1` MARLIN trong `data_loader_fusion`) |
| `train.py:118` | `dense_dim` | `8` (cứng) | Số nút tầng ẩn thứ nhất trong FFN của `TransformerEncoder` | **Có** (bóp chiều `1024 → 8 → 1024` rất hẹp) |
| `train.py:119` | `embed_dim` | `input_shape[1]` | Chiều vector đầu vào (`1024` với MARLIN, `98` với OpenFace) | **Có** |
| `train.py:184` | `head_size` | `256` | Thiết kế giấy cho chiều mỗi attention head | **BỊ BỎ QUA** (`MultiHeadAttention` nhận `key_dim=embed_dim`, tức `1024` mỗi head → `8×1024 = 8,192`!) |
| `train.py:185` | `num_heads` | `8` | Số đầu chú ý song song trong Multi-Head Self-Attention | **Có** |
| `train.py:186` | `ff_dim` | `4` | Tham số dự kiến cho FFN | **BỊ BỎ QUA** (bên trong `build_model` dùng `dense_dim = 8`) |
| `train.py:187` | `num_transformer_blocks` | `4` | Số tầng Transformer xếp chồng công bố ở Table 2 | **BỊ BỎ QUA** (chỉ khởi tạo **1** `TransformerEncoder`) |
| `train.py:188` | `mlp_units` | `[128]` | Kích thước tầng ẩn Dense trước đầu ra 4 lớp | **Có** |
| `train.py:189` | `mlp_dropout` | `0.5` | Tỷ lệ Dropout sau `Dense(128, relu)` | **Có** |
| `train.py:190,66` | `dropout` | `0.3` | Dropout trong `MultiHeadAttention`; tham số `build_model(..., dropout)` không truyền vào encoder | Tầng Attention **có cứng `0.3`**; tham số hàm **không dùng** |
| `train.py:178,214` | `BATCH_SIZE` | `32` | Số mẫu 1 mini-batch train | Khai báo nhưng **không truyền** vào `model.fit()`, nhưng Keras mặc định `batch_size=32` nên vẫn chạy `32` |
| `train.py:196` | `learning_rate` | `1e-4` | Tốc độ học của bộ tối ưu `Adam` | **Có** |
| `train.py:202` | `monitor` (`Checkpoint`) | `'val_accuracy'` | Tiêu chí lưu trọng số tốt nhất trong lúc train | **Có** (khi `val=False`, biến `val_*` chính là tập **Test**!) |
| `train.py:208` | `EarlyStopping` | `patience=50` | Dừng nếu không cải thiện sau 50 epoch (`monitor` mặc định là `'val_loss'`, khác `ModelCheckpoint`) | **Có** |
| `train.py:216` | `epochs` | `200` | Số vòng lặp tối đa qua toàn bộ tập train | **Có** |
| `train.py:218` | `class_weight` | (bị `#` comment) | Trọng số nghịch đảo tần suất lớp chống lệch `3.95×` | **KHÔNG DÙNG** |
| `train.py:251` | `val` | `False` (mặc định) | `True`: giữ riêng Val (`EmotiW`); `False`: gộp Val vào Train & chọn model trên Test | **Có** |

---

## Phần 4 — 8 Điểm Bất nhất & Lỗi Ẩn Phát hiện Giữa Bài báo vs. Code Gốc

1. **1 khối Transformer trong code vs. 4 blocks công bố trong Table 2 (`train.py:125,187`):** Bài báo ghi *Number of blocks: 4, Head size: 256*, nhưng `build_model()` bỏ qua cả hai biến này, chạy **1 khối** với `key_dim = 1024` (8×1024) và `dense_dim = 8`.
2. **Rò rỉ tập Test khi `val=False` (`data_prep.py:164-166` & `train.py:211-213`):** Khi chạy thẳng `python train.py` hoặc `python train_fusion.py`, code gộp toàn bộ `Validation` vào `Train`, rồi gán `val_x = test_x; val_y = test_y`, tức `ModelCheckpoint(monitor='val_accuracy')` chọn checkpoint có Accuracy cao nhất **trực tiếp trên tập Test**! Đây là nguyên nhân chính khiến EngageNet ICMI '23 công bố `65.2%` cho MARLIN trên Test trong khi EmotiW 2023 (chọn trên Val) chỉ đạt `65.54% Val / 62.00% Test`.
3. **`RobustScaler` phá vỡ mask padding 0 (`data_prep.py:148-151` & `train.py:48-50`):** Chuỗi ngắn (`T < 9`, gồm `1,371` clip) được pad số `0` **trước** khi fit/transform `RobustScaler`. Sau biến đổi `(0 - median) / IQR`, phần pad `0` thành số thực khác `0`, khiến `tf.cast(inputs, "bool")` ở `compute_mask()` coi tất cả 9 vị trí đều là token thật!
4. **Lỗi cắt cụt chuỗi ở `sample(arr, max_len=9)` (`exp.ipynb:Cell 16`):** Dùng `hop = int(len(arr)/9)` nên mọi tensor có `10 <= T <= 17` (`61` clip thực tế trên Kaggle) bị `hop = 1`, chỉ lấy đúng 9 vector đầu và vứt toàn bộ nửa sau clip.
5. **Comment bỏ `class_weight` (`train.py:218`):** Dù tự viết công thức cân bằng lớp cho dữ liệu lệch `3.95×`, tác giả lại `#` bỏ dòng truyền `class_weight`, dẫn đến dự đoán lệch nặng về `Highly-Engaged` (như đã thấy ở kết quả `LSTM F1=0.000` cho `Barely-engaged`).
6. **`EarlyStopping` và `ModelCheckpoint` theo dõi 2 đại lượng khác nhau (`train.py:202,208`):** `EarlyStopping` dùng mặc định `monitor='val_loss'`, trong khi `ModelCheckpoint` lưu theo `val_accuracy`, nên đến cuối cùng `load_weights(get_best_weights())` luôn nạp mốc `val_accuracy` chứ không phải mốc `val_loss` của `restore_best_weights=True`.
7. **`data_loader_fusion` bỏ quên không scale nhánh MARLIN (`data_prep.py:61-81`):** Trong hàm nạp Fusion, `scaler.fit` và `scaler.transform` chỉ chạy trên `xy[1]` (OpenFace), còn `xy[0]` (MARLIN) được giữ nguyên giá trị thô chưa scale.
8. **Fusion ghép vector pooling chứ không phải tầng FC (`train_fusion.py:170` vs. Paper Mục 4.3.3):** Bài báo mô tả *"concatenating the fully connected layers' features"*, nhưng code thực tế comment bỏ tầng FC ở cả 2 nhánh (dòng 107–111 và 127–131) và ghép trực tiếp ngay sau `GlobalMaxPooling1D`. *(Còn trong `exp.ipynb:Cell 57`, nhánh `gaze+hp` cũng bỏ sót `gaze_angle` `11:13` nên chỉ còn 24 chiều thay vì 28 chiều như paper nêu `G=16, HP=12`.)*

---

## Phần 5 — Bản đồ Đầy đủ Toàn bộ Thực nghiệm Trong Paper (Kèm `UAR` & 6 Chỉ số)

| Bảng trong Paper | Nội dung thí nghiệm | Dữ liệu có sẵn trên Kaggle? | Script chạy lại (đo đủ `Acc, Macro-F1, UAR, QWK, MAE, ECE`) | Trạng thái & Lưu ý |
| :--- | :--- | :---: | :--- | :--- |
| **EmotiW '23 Table 1** & **EngageNet 4.3.2** | **MARLIN + Transformer gốc (Keras)** (`Val 65.54% / Test 62.00%` hoặc `65.2%`) | **Có sẵn 100%** (`MARLIN_*.pt`) | [reproduce_original_keras_marlin.py](file:///Users/macbook/Desktop/research/projects/01_master_thesis/02_experiments/engagenet-baselines-repro/scripts/reproduce_original_keras_marlin.py) | **Sẵn sàng chạy ngay (~3 phút cho 3 seeds trên GPU)** — giữ nguyên Keras `TransformerEncoder(dense_dim=8)` + `repo_hop` + `RobustScaler` gốc |
| **EngageNet Table 2** (nhánh MARLIN) | 5 kiến trúc (`LSTM`, `CNN-LSTM`, `TCN`, `Transformer-Repo`, `Transformer-4Blk`) | **Có sẵn 100%** | [run_engagenet_baselines.py](file:///Users/macbook/Desktop/research/projects/01_master_thesis/02_experiments/engagenet-baselines-repro/scripts/run_engagenet_baselines.py) (`suite="marlin"`) | **Đã chạy xong** (seed `42`); nên chạy thêm 3 seeds + bật `class_weight` |
| **EngageNet Table 3** (`15` tổ hợp) | `LSTM`, `CNN-LSTM`, `TCN` trên `OpenFace 10-seg` (`G`, `HP`, `AU`, `G+HP`, `G+AU`, `HP+AU`, `G+HP+AU`) | **Chưa có CSV** (chỉ có `.mp4` thô) | B1: [extract_openface_kaggle.py](file:///Users/macbook/Desktop/research/projects/01_master_thesis/02_experiments/engagenet-baselines-repro/scripts/extract_openface_kaggle.py) → B2: `run_baseline_suite(suite="openface")` | Cần build & chạy OpenFace 2.0 trên 11,206 clip `.mp4` trước (có sẵn cờ `--cap-fps 30` xử lý clip 1000 fps & `--start-idx` chia phiên) |
| **EngageNet Table 4** (`3` tổ hợp) | `Transformer` trên `OpenFace 20-seg` (`G`, `G+HP`, `G+HP+AU`) | **Chưa có CSV** | Cùng bước trên (`suite="openface"`) | Chạy gộp tự động chung 1 lượt với Table 3 |
| **EngageNet Table 5** (`Val / Test / Train+Val`) | `Transformer Fusion` (`OpenFace G+HP+AU` + `MARLIN`) | **Chưa có CSV OpenFace** | `run_baseline_suite(suite="fusion", include_trainval=True)` | Có sẵn nhánh sạch (`Train->Val->Test`) và nhánh tái lập `Train+Val->Test` không rò rỉ |
| **EngageNet Table 6** (`Cross-Dataset MSE`) | Huấn luyện trên EngageNet (`Train`) → đánh giá MSE trên bộ **EngageWild** | **Không có bộ EngageWild trong Kaggle** | (Ngoài phạm vi Kaggle dataset hiện tại) | Cần tải thêm dataset EngageWild (Kaur et al., DICTA '18) nếu muốn tái lập bảng cross-dataset |
