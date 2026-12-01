# Research Knowledge Base & Master's Thesis (`mngoc3110/research`)

- **Tác giả:** Nguyễn Lê Minh Ngọc (`KHMT_K37_NC` — HCMUE, Khoa Công nghệ Thông tin)
- **Mục đích repo:** Kho lưu trữ tri thức nghiên cứu, khảo sát tài liệu (`literature/`), tổng hợp nhận định/bằng chứng viết paper, và quản lý các dự án nghiên cứu (`projects/`).
- **Backup PDF trên Google Drive (`02_Tai_Lieu_Chon_Loc` — 80 files):** https://drive.google.com/drive/folders/1hpa-AnzvzcLrlHAz8iqlviNtWAE-XwEq

---

## Cấu trúc thư mục

```text
research/
├── README.md
├── AGENTS.md
├── .gitignore
├── .licenses/
│
├── literature/                                  # Kho tri thức & tài liệu tham khảo dùng chung
│   ├── DANH_MUC_TAI_LIEU.md                     # Danh mục chuẩn 62 bài báo đã xác minh
│   ├── Paper List.xlsx
│   ├── surveys/
│   │   ├── SURVEY_TOAN_DIEN_CONCEPT_AU_VLM_ENGAGENET_2023_2026.md
│   │   ├── SURVEY_NHAN_DINH_MINH_CHUNG_HINH_ANH.md
│   │   └── survey_evidence_imgs/                # 15 ảnh cắt bôi màu đối chứng từ PDF gốc
│   ├── papers/                                  # 62 bài báo PDF đã chuẩn hóa
│   │   ├── 01_Da_Doc/                           # 27 bài nền tảng
│   │   ├── 02_Chua_Doc/                         # 14 bài Q1/CORE A* bổ sung
│   │   └── 03_Moi_Bo_Sung_Survey/               # 21 bài mới tải từ arXiv & OpenAlex (2024–2026)
│   ├── paper_figures/                           # Hình kiến trúc trích xuất từ các paper
│   └── archive_uncurated/                       # (Ignored trên Git) Kho PDF thô cũ
│
├── projects/
│   └── 01_master_thesis/                        # Dự án 1: Luận văn Thạc sĩ KHMT
│       ├── 01_writing/                          # Đề cương, bản thảo luận văn & paper
│       ├── 02_experiments/                      # Mã nguồn thực nghiệm (baselines, MARLIN, radar)
│       ├── 03_slides/                           # Slide báo cáo & seminar
│       └── 04_data/                             # (Ignored trên Git) Dataset EngageNet 33 GB
│
└── references_hcmue/                            # Quy chuẩn NCKH & đạo đức nghiên cứu HCMUE
```

---

## Dự án 01: Luận văn Thạc sĩ (`projects/01_master_thesis`)

- **Đề tài (định hướng Concept-Guided + AU + VLM):** *Nghiên cứu mô hình Thị giác – Ngôn ngữ (VLM) có nhận thức khái niệm và cảm xúc vi mô trong đánh giá sự tham gia học tập của học sinh* (*Concept-Guided & Affective-Aware Vision-Language Modeling for Multimodal Student Engagement Prediction*).
- **Tài liệu đọc nhanh:**
  - [Danh mục 62 bài báo chuẩn hóa](./literature/DANH_MUC_TAI_LIEU.md)
  - [Survey toàn diện 2023–2026](./literature/surveys/SURVEY_TOAN_DIEN_CONCEPT_AU_VLM_ENGAGENET_2023_2026.md)
  - [Survey → Nhận định có minh chứng hình ảnh PDF](./literature/surveys/SURVEY_NHAN_DINH_MINH_CHUNG_HINH_ANH.md)

---

## Hướng dẫn đồng bộ khi làm việc trên máy mới

```bash
git clone https://github.com/mngoc3110/research.git
cd research
```

- Toàn bộ `literature/papers/`, `literature/surveys/`, `projects/01_master_thesis/02_experiments/`, và `03_slides/` đã nằm sẵn trong Git.
- Riêng dữ liệu video nặng (`projects/01_master_thesis/04_data/`, `33 GB`) được đưa vào `.gitignore` — khi cần train trên máy mới/Kaggle thì tải trực tiếp bộ `EmotiW_2023_EngageNet` vào `projects/01_master_thesis/04_data/`.
