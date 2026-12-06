# EngageCLIP + CPL (AAAI 2024) — Google Colab Ready Project

Project độc lập hoàn chỉnh tích hợp **nguyên khối CPL** (*Concept-Guided Prompt Learning*, Zhang et al., AAAI 2024) vào **EngageCLIP** trên EngageNet, kết hợp quy trình **tuyển chọn khái niệm 3 tầng theo LaBo/LF-CBM** (`select_concepts_labo.py`), sẵn sàng chạy trọn gói trên **Google Colab + Google Drive**.

---

## Cấu trúc project (`engageclip-cpl/`)

- `notebooks/Colab_EngageCLIP_CPL.ipynb`: Notebook Colab 7 cell code trọn gói (gắn Drive → nạp/cắt mặt MTCNN → trích feature 1 lần → lọc 3 tầng LaBo → train `fast_frozen` → ablation $I^* \in \{40, 60, 80, 100\}$ → Cell 7 train End-to-End `e2e_vplm`).
- `concepts_candidates_200.json`: 200 khái niệm ứng viên (50 câu × 4 trục giải phẫu khuôn mặt: `eyes_gaze`, `eyebrows`, `mouth_jaw`, `head_pose`, kèm ánh xạ FACS AU).
- `scripts/prepare_faces_mtcnn.py`: Lấy mẫu `T=20` khung hình/clip (2 view lệch pha), cắt mặt MTCNN `224×224` gói JPEG nhanh và sinh cả 2 split `official_94_11_28.csv` & `cv5_3_1_1.csv`.
- `scripts/select_concepts_labo.py`: Lọc 3 tầng chỉ trên tập **Train**:
  1. Tầng 1 (*Observability*): loại mô tả ngoài khung mặt hoặc âm thanh/vi mô không nhìn thấy.
  2. Tầng 2 (*Train-Only Grounding & Discriminability*): chấm `std`, `ANOVA F-score (p-value)`, `Mutual Information`.
  3. Tầng 3 (*Deduplication & Stratified Coverage*): khử trùng lặp cosine CLIP ($\delta = 0{,}85$) và chọn đều Top-$m$ từng vùng mặt (`40 / 60 / 80 / 100`).
- `scripts/cpl_concept_cache.py`: Trích `frozen_clip_features.pt` 1 lần (`clip_mean`, `frame_embs`, `multi_level_vis`) + dựng *Visual Concept Cache (Key–Value)* & truy vấn Top-10 khái niệm.
- `scripts/engageclip_cpl_model.py`:
  - `FrozenFastCLIPCPL` (`mode="fast_frozen"`): đúng Fig. 3(c) CPL khóa cả Visual & Text Encoder, train `Temporal Head + Multi-Level Projector P + Task Adapter A` (~1–2 phút/run trên Colab T4).
  - `EngageCLIPCPL` (`mode="e2e_vplm"`): chạy End-to-End Video Branch (`ViT-B/32 + CTA/IIA + VPLM`) + CPL.
- `scripts/train_engageclip_cpl.py`: Chạy đủ `Official 94/11/28 (3 seeds)`, `ClassWeight`, `CPL Ablation (Base → +CGP → +CGP+P → +CGP+P+TA)` và `5-Fold CV 3:1:1`, xuất 6 thang đo + `test_concept_explanations.json`.

---

## Mở nhanh trên Google Colab
Tải file [Colab_EngageCLIP_CPL.ipynb](notebooks/Colab_EngageCLIP_CPL.ipynb) lên Google Colab (hoặc mở từ GitHub trong `File -> Open notebook -> GitHub -> mngoc3110/research`), bật GPU (`T4` / `L4`) rồi chạy tuần tự 6 cell. Toàn bộ feature, bảng lọc khái niệm và kết quả được lưu thẳng vào Google Drive (`/content/drive/MyDrive/EngageCLIP_CPL/`).
