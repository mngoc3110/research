# BÁO CÁO SURVEY HỆ THỐNG (2021–2026): CONCEPT-GUIDED PROMPT LEARNING, ACTION UNITS KHUÔN MẶT, VLM CONCEPT BOTTLENECK, ENGAGENET & HỢP NHẤT BẰNG CHỨNG ĐA LUỒNG

- **Ngày lập báo cáo:** 27/11/2026
- **Người thực hiện:** Nguyễn Lê Minh Ngọc (`KHMT_K37_NC`, HCMUE)
- **Phạm vi khảo sát:** Tổng cộng **62 bài báo PDF đã xác minh toàn văn** (**41 bài gốc** tại [01_Da_Doc](../papers/01_Da_Doc) + [02_Chua_Doc](../papers/02_Chua_Doc) và **21 bài mới tải** từ arXiv / OpenAlex Springer OA tại [03_Moi_Bo_Sung_Survey](../papers/03_Moi_Bo_Sung_Survey)), kết hợp đối chiếu trên **arXiv API**, **OpenAlex API** và tài liệu hội nghị 2023–2026 (`CVPR`, `ICCV`, `ECCV`, `NeurIPS`, `ICML`, `ICLR`, `AAAI`, `IEEE TPAMI`, `IEEE TAFFC`, `ACM ICMI`).
- **Mục tiêu cốt lõi của Survey:** Trả lời dứt khoát 3 câu hỏi trước khi chốt thiết kế lý thuyết:
  1. Các nhánh *Concept-Guided Prompt Learning*, *Dictionary-Free / Residual VLM CBM* và *AU + CLIP khuôn mặt* đã đi xa đến đâu? **Giả thuyết "chưa có ai tích hợp AU/Concept cho khuôn mặt" đúng hay sai ở điểm nào?**
  2. Hiện trạng SOTA thực sự trên **EngageNet** (tách bạch chuẩn `Val` vs `Test` vs `5-fold CV`) và các bài mới 2025–2026 đã giải quyết được những gì?
  3. Điểm trống (*Research Niche*) nào thật sự **an toàn tuyệt đối trước phản biện** cho kiến trúc kết hợp **Khối Concept lai không phụ thuộc từ điển tĩnh + Nhánh MARLIN độc lập + Hợp nhất Bằng chứng Dempster–Shafer**?

---

## 1. Sơ đồ Tiến hóa 5 Trụ cột Nghiên cứu (2021–2026)

```mermaid
flowchart TD
  N0["CLIP Goc (ICML 2021) - Khong gian thi giac ngon ngu"] --> T1["Nhanh 1: Prompt Learning (CoOp -> CoCoOp -> MaPLe / PromptSRC -> DePT / CPL -> InPK / CCPL / PromptSpLiCE)"]
  N0 --> T2["Nhanh 2: VLM Concept Bottleneck (LaBo -> DN-CBM / Res-CBM / VLG-CBM -> ProbCBM / EC-CEM / C2BMs / CIBM / MoTIF / CHOQOLATE)"]
  N0 --> T3["Nhanh 3: AU va Khuon mat + CLIP (DFER-CLIP / HESP / EmoCLIP -> PE-CLIP / MPA-FER / MER-CLIP -> CLIP-AUTT / Micro-AU CLIP / BiAU / TAG / CPG-PAD)"]
  N0 --> T4["Nhanh 4: Student Engagement tren EngageNet (EngageNet ICMI 23 -> TCCT-Net -> EngageNet++ TAFFC 26 / EngageCLIP / UAPE-CLIP / PriorNet / Mind the Student)"]
  N5["TMC (ICLR 2021) - Hop nhat Dempster-Shafer"] --> T5["Nhanh 5: Bat dinh & Thu tu da luong (OLDL / NumCLIP -> COLD Fusion TPAMI 24 -> UA-FER / evi-CEM -> HyperEF / Correlation-Aware TMVC)"]
  T1 --> GAP["KHOANG TRONG DUY NHAT: Hybrid Concept Khong Tu Dien Tinh (FACS-Gaze + Residual Latent) + Temporal w_t + Evidential Ordinal + MARLIN DS Doc Lap tren EngageNet"]
  T2 --> GAP
  T3 --> GAP
  T4 --> GAP
  T5 --> GAP
```

---

## 2. Phân tích Chuyên sâu Từng Nhánh

### Nhánh 1: Concept-Guided Prompt Learning & Thế hệ sau CoOp / CoCoOp (2022–2026)

1. **Chuỗi tiến hóa chuẩn:**
   - **CoOp (CVPR 2022) & CoCoOp (CVPR 2022):** Biến ngữ cảnh prompt thành vector liên tục (`soft prompt`). Nhược điểm kinh điển đã được chứng minh rộng rãi: `CoOp` quá khớp vào lớp huấn luyện (*base classes*), còn `CoCoOp` chỉ dùng *1 vector `[CLS]` toàn cục* qua Meta-Net nên vẫn bỏ sót các thuộc tính cục bộ mịn và tốn bộ nhớ khi từng ảnh phải chạy lại Text Encoder.
   - **MaPLe (CVPR 2023) & PromptSRC (ICCV 2023):** Nâng cấp sang ghép cặp prompt sâu cả hai nhánh Vision–Text (`MaPLe`) hoặc tự điều chuẩn không lệch khỏi không gian zero-shot của CLIP (`PromptSRC`).
   - **DePT (CVPR 2024, `#45`):** Chứng minh gốc rễ đánh đổi Base-vs-New là **Channel Bias** — phần lớn kênh đặc trưng bị chiếm bởi tri thức riêng của tập train $\rightarrow$ đề xuất tách kênh riêng (*Channel Decoupling*) để giữ tri thức dùng chung (*task-shared*) ở không gian gốc.
   - **CPL — Concept-Guided Prompt Learning (AAAI 2024, `#10`):** Thay vì chiếu thẳng đặc trưng toàn cục như CoOp/CoCoOp, CPL dùng **Visual Concept Cache** kích thước **2.000 khái niệm mức thấp** (màu sắc, hình dạng, kết cấu, kích thước) trích từ từ điển tĩnh và bộ chiếu đa tầng (*Multi-level Feature Projector*) để bơm khái niệm vào text prompt. **Điểm yếu chí mạng:** (i) từ điển 2.000 từ tĩnh mang tính vật thể chung (*object-centric*), không mô tả được vi cơ mặt hay hành vi học tập; (ii) lấy cache Top-1 không giám sát dễ kéo nhiễu ngữ nghĩa; (iii) chỉ áp dụng cho ảnh tĩnh.
   - **PromptCAD (IEEE TCSVT 2026, `#11`):** Dùng LLM sinh mô tả lớp rồi gom cụm chọn lọc khái niệm đại diện để chưng cất bản đồ chú ý (*Concept-guided Attention Distillation*) giữa Vision và Text — vẫn lệ thuộc vào LLM sinh text tĩnh cho từng lớp.
   - **PTPD (Pattern Recognition 2026, `#12`):** Chưng cất prompt theo bộ ba (*Prototype-Guided Triplet Prompt Distillation*) dùng cụm prototype để tránh sụp đổ tri thức.

2. **Các bài mới nhất 2025–2026 vừa thu thập cho Nhánh 1:**
   - **InPK (`2502.19777`, `#42`):** Chỉ ra nguyên nhân sâu xa làm prompt learning quá khớp là **khởi tạo ngẫu nhiên các token học được và đứt gãy liên kết với tri thức tiền nghiệm qua các tầng Transformer**. Giải pháp: bơm trực tiếp tri thức tiền nghiệm ngay lúc khởi tạo token + củng cố tương tác đa tầng + chiếu Text-to-Vision.
   - **CCPL (`2606.22567`, `#43`):** Giữ nguyên trọng số CLIP đóng băng, dùng **ràng buộc cosine trong không gian text** neo các class prompt học được vào bộ prototype khái niệm đóng băng + **Concept Dropout** để chống lệ thuộc quá mức vào một danh sách khái niệm cố định.
   - **PromptSpLiCE (`2608.24142`, `#44`):** Nghiên cứu giải phẫu bên trong CoOp trên 11 bộ dữ liệu: chứng minh sau khi học CoOp, trung bình **chỉ còn 1,6 / 10 khái niệm ban đầu còn giữ lại trong top-10 hồ sơ khái niệm** — cho thấy soft prompt thuần túy dịch chuyển mạnh sang các hướng không còn đọc hiểu được bằng ngôn ngữ tự nhiên nếu không có ràng buộc khái niệm.

> **Kết luận Nhánh 1:** Nếu chỉ gắn thêm `CoOp/CoCoOp` vào một từ điển khái niệm tĩnh thì đã lỗi thời so với mốc 2025–2026. Để đứng vững, khối Prompt/Concept mới phải **tách phần chia sẻ tổng quát (`DePT`)**, **neo bằng tri thức tiền nghiệm (`InPK`/`CCPL`)**, và **không lệ thuộc hoàn toàn vào từ điển tĩnh**.

---

### Nhánh 2: VLM Concept Bottleneck Models (từ Từ điển LLM $\rightarrow$ Không cần từ điển tĩnh & Video CBM, 2023–2026)

Đây là nhánh phát triển bùng nổ nhất trong 2 năm qua để giải quyết đúng nỗi lo của bạn (*"concept cache phụ thuộc từ điển có sẵn"*):

1. **Thế hệ 1 — Dựa vào từ điển LLM (`LaBo`, CVPR 2023, `#09`):** Dùng GPT-3 sinh tập câu mô tả ứng viên rồi chọn lọc bằng hàm *submodular optimization*. Hạn chế đã chỉ rõ trong báo cáo tiến độ của bạn: tính đúng thực tế (*Factuality* 24,0%) và tính bám ảnh (*Groundability* 14,1%) thấp, chỉ làm cho ảnh tĩnh.
2. **Thế hệ 2 — Vượt qua hạn chế từ điển tĩnh & rò rỉ thông tin (2024, đã tải về `#46–#48`):**
   - **Res-CBM — Incremental Residual CBMs (CVPR 2024, `#47`):** Nhận định thẳng rằng **người hay LLM đều không bao giờ lập nổi một ngân hàng khái niệm đầy đủ**. Giải pháp: giữ một ngân hàng khái niệm gốc rồi **bổ sung các vector dư tự học (optimizable residual concept vectors)** để lấp phần khái niệm bị thiếu, sau đó mới đặt tên tăng dần từ kho ứng viên. *(Đây chính là tiền lệ lý thuyết trực tiếp ủng hộ phương án "Neo chuẩn FACS gọn + Latent Concepts phần bù"!).*
   - **DN-CBM — Discover-then-Name (ECCV 2024, `#46`):** Đảo ngược quy trình CBM bằng **Sparse Autoencoders (SAE)** huấn luyện trực tiếp trên không gian đặc trưng CLIP (không cần biết trước bài toán hay hỏi LLM!) để **tự khám phá các concept tiềm ẩn trước**, rồi *sau đó* mới đối chiếu tên ngữ nghĩa từ từ vựng (*post-hoc naming*).
   - **VLG-CBM (NeurIPS 2024, `#48`):** Chứng minh hai lỗi nặng của label-free CBM cũ: khái niệm không khớp ảnh (*concept mismatch*) và rò rỉ thông tin (khái niệm ngẫu nhiên vẫn đạt accuracy cao). Khắc phục bằng Grounding DINO neo khái niệm đúng vùng ảnh và đề xuất thước đo **NEC (Number of Effective Concepts)**.
3. **Thế hệ 3 — Chiều sâu Xác suất, Nhân quả, Không gian Tiềm ẩn, Thời gian & CLIP Zero-Shot (ICML/ICLR/NeurIPS/CVPR 2025–2026, phần lớn nằm trong `02_Chua_Doc/` `#28–#34` và `#49`, `#60`):**
   - **ProbCBM (ICML 2023, `#28`) & Evi-CEM (MICCAI 2024, `#60`):** Mô hình hóa **độ bất định ngay tại tầng khái niệm** (*concept uncertainty*) bằng embedding xác suất hoặc bằng chứng Dirichlet, tránh ép máy khẳng định 100% một khái niệm đang bị mờ/nhiễu.
   - **EC-CEM (ICML 2026, `#29`):** Giải quyết giả định sai lầm rằng các khái niệm độc lập nhau bằng **Lý thuyết Copula (Gaussian Copula) + Evidential Deep Learning** — vừa đo bất định biên từng khái niệm vừa nắm được sự phụ thuộc giữa các khái niệm (rất sát thực tế khuôn mặt vì các AU hay đi theo cặp!).
   - **C2BMs (NeurIPS 2025, `#30`):** Ép nút cổ chai khái niệm tuân theo **đồ thị nhân quả**, tăng độ bền vững trước chuyển dịch phân phối (*OOD*) và nhiễu giả (*spurious correlations*).
   - **CIBM (ICLR 2026, `#31`):** Áp dụng **Information Bottleneck** ngay tại tầng khái niệm: tối thiểu hóa $I(X; C)$ trong khi bảo toàn $I(C; Y)$ $\rightarrow$ tạo khái niệm **tối thiểu-đủ**, chặn hiện tượng khái niệm ẩn lén gài thông tin rác từ pixel ảnh (*concept leakage*).
   - **MoTIF (NeurIPS 2026, `#32`):** Lần đầu mở rộng CBM sang **Video** bằng **per-concept temporal self-attention** (diagonal temporal attention giữ rạch ròi quỹ đạo từng khái niệm theo thời gian, thay vì trộn đặc trưng dày đặc làm mờ khả năng giải thích!).
   - **EZPC — Explaining CLIP Zero-Shot Through Concepts (CVPR 2026, `#33`):** Học ma trận chiếu đồng thời cả Image và Text của CLIP sang không gian khái niệm qua hàm alignment + reconstruction, giữ nguyên cấu trúc zero-shot của CLIP.
   - **Bridging CBMs & Attribute-Described Object Parts (CVPR 2026, `#34`):** Khắc phục 2 lỗi: *semantic inconsistency* (VLM định vị sai bộ phận mịn) và *object inconsistency*.
   - **CHOQOLATE (`2609.37786`, `#49`):** Dùng tích phân Choquet 2-additive gom các khái niệm tương quan thành các nút gọn, ánh xạ thẳng trọng số sang giá trị Shapley.

> **Điểm mấu chốt rút ra từ Nhánh 2:** Ý tưởng **"Khối Concept lai gồm bộ neo nhỏ + vector dư/latent tự học trực giao"** của bạn hoàn toàn có bệ phóng lý thuyết cực mạnh từ **`Res-CBM` (CVPR 2024) + `DN-CBM` (ECCV 2024) + `MoTIF` (NeurIPS 2026) + `CIBM` (ICLR 2026)**.

---

### Nhánh 3: Action Units (AU) & Concept cho Khuôn mặt + CLIP / Prompt Learning (2023–2026)

**Trả lời thẳng giả thuyết của bạn:** *Đã có hay chưa người đưa Concept / AU vào Prompt Learning cho khuôn mặt?*
**Đáp án chính xác sau khi rà soát toàn bộ arXiv & OpenAlex:**
- **ĐÃ CÓ** một nhóm công trình rất mới (2024–2026) đưa **AU và mô tả khuôn mặt vào CLIP Prompt Learning** cho **Biểu cảm (FER/DFER/Vi-biểu cảm)** và **Chống giả mạo khuôn mặt (Face PAD)**:
  1. **DFER-CLIP (BMVC 2023) & EmoCLIP (`#14`, FG/arXiv 2024) & PE-CLIP (`#15`, ACM TOMM 2026):** Dùng Transformer thời gian trên CLIP + mô tả ngữ cảnh mẫu / PEFT để nhận diện biểu cảm video động (*DFER*).
  2. **Exp-CLIP (WACV 2025):** Chưng cất tri thức biểu cảm từ LLM vào không gian hành động khuôn mặt của CLIP cho Zero-shot FER.
  3. **MPA-FER (ICCV 2025, `2506.21017`, `#55`):** Căn chỉnh prompt mềm–cứng (*soft–hard prompt alignment*) dựa trên mô tả biểu cảm đa cấp độ do ChatGPT sinh ra $\rightarrow$ đạt **`92.51%` trên RAF-DB** và **`67.85%` trên AffectNet-7**.
  4. **MER-CLIP (arXiv 05/2025, `2505.05937`, `#51`):** Đưa **FACS Action Units** thành mô tả văn bản để căn chỉnh CLIP không gian-thời gian cho **Vi-biểu cảm (Micro-Expression Recognition)**, kết hợp tăng cường dữ liệu *LocalStaticFaceMix*.
  5. **Micro-AU CLIP (arXiv 03/2026, `2603.16302`, `#52`):** Tách học tương phản CLIP cho AU theo cơ chế **Từ độc lập cục bộ (*local independence* theo vùng cơ mặt) $\rightarrow$ Phụ thuộc toàn cục (*global dependency* giữa các AU)**.
  6. **CLIP-AU & CLIP-AUTT (LNCS 2026, `2603.27999`, `#50`):** **Bài gần nhất về kỹ thuật AU Prompting!** Thay LLM bằng danh sách **46 AU/cử chỉ mặt dạng text có cấu trúc** (ví dụ `AU01 inner_eyebrows_raised`, `AU06 eyelids_tightened`, `AU25 eyes_slitted`), kết hợp chọn cửa sổ thời gian theo entropy và **tinh chỉnh AU prompt lúc suy luận (*Test-Time Personalization*)**. Benchmark trên 3 tập y-sinh/cảm xúc vi mô: đạt **`81.5%` WAR trên BioVid** (so với `78.0%` CLIP-AU và `70.2%` Exp-CLIP), StressID và BAH.
  7. **BiAU / Structured Semantic Mapping (IEEE TAFFC 2026, `2604.10541`, `#53`):** Học hai chiều AU $\leftrightarrow$ Biểu cảm xuyên tập dữ liệu không đồng nhất.
  8. **TAG (arXiv 02/2026, `2602.18763`, `#54`):** Ép Multimodal LLM (`TAG-7B`) suy luận lập luận gắn tọa độ hộp `<bbox>` của các vùng AU khuôn mặt (`92.80%` RAF-DB, `91.50%` FERPlus).
  9. **CPG-PAD (`2607.01303`, 07/2026):** Dùng Concept-Informed Prompt cho bài toán nhận diện khuôn mặt chống giả mạo (*Face Anti-Spoofing / PAD*).

- **NHƯNG TẠI SAO ĐÂY CHƯA PHẢI LÀ BÀI TOÁN ĐÃ ĐƯỢC GIẢI CHO BẠN?**
  1. **Tất cả các bài AU+CLIP trên đều chỉ làm trên mặt cận cảnh rõ nét** (`RAF-DB`, `AffectNet`, `BioVid`, `CAS(ME)3`) và dùng **tập AU text cứng cố định** — hoàn toàn **chưa có** phần **Latent Concept tự học (*dictionary-free residual*)** để bù đắp khi khuôn mặt bị che khuất/nghiêng/mặt trung tính (vốn chiếm đa số trong lớp học online!).
  2. **Chưa có bất kỳ bài báo nào đưa `Hybrid Concept Bottleneck (AU/Gaze + Residual Latent) + Evidential Uncertainty + MARLIN DS Fusion`** vào bài toán **Student Engagement Recognition (`EngageNet`)**.
  3. **Về Face Recognition (nhận diện danh tính):** Hầu như chưa có công trình CBM/AU+CLIP tiêu chuẩn nào phổ biến cho nhận diện danh tính (chỉ có Face PAD `CPG-PAD`); tuy nhiên bạn đã xác định bài toán đích là **`EngageNet` (Student Engagement)** nên đây mới là chiến trường cần thắng.

---

### Nhánh 4: Benchmark `EngageNet` & `DAiSEE` — So sánh Trung thực Chuẩn Đánh giá (2023–2026)

Khi đọc số liệu SOTA trên **EngageNet**, **tuyệt đối phải tách bạch 3 giao thức (*protocols*) khác nhau**, nếu gộp chung sẽ bị phản biện bắt lỗi nặng:

| Công trình & Nơi công bố | Giao thức / Split đánh giá | Kiến trúc & Modality | Độ chính xác (`Acc %`) | Chỉ số phụ (`mF1 / wF1`) | Điểm yếu cốt lõi |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **EngageNet Baseline** (Singh et al., ACM ICMI'23, `#01`) | Subject-Independent **Test** (4 lớp) | OpenFace Transformer / MARLIN / Concat | `67.61%` (OF) / `65.2%` (MARLIN) / `66.5%` (Concat) | Chưa tối ưu lệch lớp | Ghép tĩnh `concat` bị tụt điểm hơn nhánh đơn |
| **TCCT-Net** (Vedernikov et al., CVPRW'24, `#08`) | Subject-Independent **Val** (20 feat. / HP) | Hybrid TCN + Conv-Transformer | `68.91%` (Val, HP) | Chưa giải thích bằng ngôn ngữ | Mô hình đóng, thuần tọa độ đầu/hành vi |
| **ST-GCN / OST-GCN** (Abedi & Khan, MTA'24) | Subject-Independent **Val** | Đồ thị mốc 3D + Ordinal Loss | `69.37%` / `71.24%` (Val) | Không dùng màu/vân cơ mặt | Mất hoàn toàn thông tin ảnh mặt & ngữ cảnh |
| **EngageCLIP** (Jiang et al., Elsevier EAAI'26, `#04`) | **5-run** (báo trong EngageNet++ dưới cột **Val**) | CLIP ViT-B/32 + Message Token + VPLM + VTPLM (`47.2M` params) | `70.71% ± 1.52%` | Chỉ báo Acc | Prompt ẩn khó giải thích; gộp `AvgPool`; không có AU/MARLIN/bất định/ordinal |
| **EngageNet++** (Singh et al., IEEE TAFFC'26, `#03`) | Subject-Independent **Val & Test** (+ Train+Val $\rightarrow$ Test) | TCN $\parallel$ Transformer + OpenFace 2.0 (`G+H+AU`) + EmoNet | `68.1%` Test mean (`69.2%` best); **`69.63%` Test** (Train+Val) | **Macro-F1 chỉ `0.54` (`0.56`)** trên Test | Thiếu VLM ngữ nghĩa; lọc cứng OpenFace `conf > 0.95`; bỏ ngỏ *dynamic fusion* |
| **VLM Noise Handlers** (Vedernikov et al., arXiv `2511.14749`, `#56`) | Subject-Independent **Val** | InternVL2-8B chấm nhiễu + Curriculum Soft Label + TCCT-Net | InternVL2 ZS: `45.28%`; TCCT+VLM: `68.16%` Val (`82.06%` tập sạch) | Nêu rõ lỗi biên *Engaged vs Highly Engaged* | Không dùng VLM làm classifier chính mà chỉ làm bộ lọc dữ liệu train |
| **PriorNet** (Vedernikov, arXiv `2605.03615` / MVA'26, `#05`) | Subject-Independent **Val** (ghi rõ trên p.11!) | SVFAP đóng băng + Zero-Frame Placeholder + Prior-LoRA + Evidential & UFCE | **`73.58%` (Val)** (`69.06%` DAiSEE Test) | `wF1 = 0.515` (Val) | Đơn luồng khuôn mặt; không có khái niệm ngôn ngữ; chưa có Ordinal loss hay nhánh bối cảnh |
| **Subject Unlearning** (Vedernikov, arXiv `2605.04713`, `#58`) | Subject-Independent **Val** (EngageNet) / Test (DAiSEE) | TCCT-Net + xóa ảnh hưởng top-$K=3$ người học nhiễu | `70.49%` (Val, từ `68.91%`) | — | Phương pháp hậu xử lý làm sạch người học nhiễu trên mô hình có sẵn |
| **UAPE-CLIP** (Lu & Jiang, JKSUCIS'26, `#62`) | **DAiSEE** (4 nhãn nhị phân B/E/C/F) & AFEW | CLIP + Uncertainty-Aware Prompt Learning + Video-only inference | `70.63%` (DAiSEE) / `64.75%` (AFEW) | `ECE = 0.047` | Chưa thử EngageNet 4 mức ordinal; không có CBM, không có AU, không có MARLIN |
| **Mind the Student** (Kantarcı et al., ACM ICMI'26, `#57`) | CASED / Aff-Wild2 / DAiSEE | V-JEPA 2 + CLIP + Gaze/HP/AU + Perceiver IO + Bayesian Context + NIG/SNGP | Bối cảnh đa tác nhân (1-1) | `F1-macro = 0.498` (CASED) | Nặng tính toán (V-JEPA2 + nhiều backbone), đòi hỏi video giảng viên & slide |

> **Phát hiện cực quan trọng sau khi soi kỹ PDF gốc:**
> - **EngageNet++ (`68.1%` Test mean / `69.63%` Train+Val Test, `mF1 = 0.54`)** là mốc **Test set** công bố minh bạch nhất hiện tại cho bài toán 4 lớp *Subject-Independent*.
> - **PriorNet (`73.58%`)** và **OST-GCN (`71.24%`)** được báo cáo trên **Validation set (11 người học)**. Bạn phải báo cáo cả **Val lẫn Test** (đặc biệt là **Macro-F1, QWK, MAE, ECE**) — tuyệt đối không so `Val` của mình với `Test` của người khác!

---

### Nhánh 5: Bất định, Hợp nhất Bằng chứng Đa luồng & Thứ tự Tuyến tính (2021–2026)

- **Nền tảng Hợp nhất Tin cậy:** `TMC` (Han et al., ICLR 2021, `#59`) chuẩn hóa Luật **Dempster–Shafer (DST)** trên phân phối Dirichlet để đánh giá độ bất định từng góc nhìn (*view-specific uncertainty*) — góc nhìn nào mờ/nhiễu có $u$ cao tự động bị giảm tiếng nói.
- **Cảnh báo mới nhất năm 2026 (vừa loot về `#61`):** Bài `Correlation-Aware Evidential Fusion` (`2611.33900`, 25/11/2026) chứng minh nếu **hai nhánh tương quan quá cao** mà vẫn ghép DST giả định độc lập hoàn toàn thì phần thông tin trùng bị **đếm lặp (*double-counting*)** gây tự tin thái quá (**overconfidence**).
  - *Hệ quả thực tế cho thiết kế của bạn:* Nếu giữ **Nhánh 1 = CLIP (toàn khung + hành vi/ngữ cảnh)** và **Nhánh 2 = MARLIN (chuyên sâu khuôn mặt)**, chính việc **tách nguồn tín hiệu khác nhau** + thêm kiểm tra/giảm tương quan giúp phép hợp nhất DS vừa sạch lý thuyết vừa không bị lỗi double-counting!
- **Bất định trên dữ liệu cảm xúc & missing modalities:** `UA-FER` (`#16`, Neurocomputing'25), `Beyond Missing Modalities / HyperEF` (`#35`, CVPR'26 dùng Hypergraph Diffusion + DCEF cho hội thoại MERC), `NLA` (`#36`, AAAI'25 vừa giải quyết nhãn mơ hồ vừa chống lệch lớp cho FER).
- **Nhãn có thứ tự (Ordinal) + CLIP + Bất định:**
  - `COLD Fusion` (`#37`, IEEE TPAMI'24): Ràng buộc phương sai phân phối tiềm ẩn theo thứ tự (*Calibrated & Ordinal Latent Distribution*) để điều chỉnh trọng số đa phương thức.
  - `OLDL` (`#38`, ICCV'23), `NumCLIP` (`#39`, ECCV'24), `Interpretable VLM Ordinal` (`#40`, ICLR'25), `Zero-Shot Rankability` (`#41`, ICML'26): Chứng minh CLIP thuần bị yếu trục thứ tự số (*number sense* / mức độ $0 < 1 < 2 < 3$), nên cần **hàm mất mát thứ tự (như $\text{EMD}^2$ hoặc rank loss)** và hướng dẫn ngữ nghĩa có thứ tự thay vì chỉ Cross-Entropy rời rạc!

---

## 3. Ma trận Khoảng trống Tổng hợp (Master Gap Matrix — 7 Trụ cột)

Ký hiệu: `✓` Có đầy đủ | `△` Có một phần / còn thô hoặc tĩnh | `✗` Không có.

| Công trình tiêu biểu | Không phụ thuộc từ điển tĩnh | Có FACS AU / vi cơ mặt | Vượt CoOp / CoCoOp | Video Thời gian + Trọng số $w_t$ | Đo Bất định (Evidential) | Học Thứ tự (Ordinal) | Hợp nhất DS + Nhánh MARLIN riêng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CoOp / CoCoOp** (CVPR'22) | ✗ *(không có concept)* | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **LaBo** (CVPR'23, `#09`) | ✗ *(GPT-3 sinh từ điển)* | ✗ | △ | ✗ | ✗ | ✗ | ✗ |
| **CPL** (AAAI'24, `#10`) | ✗ *(từ điển 2.000 từ tĩnh)* | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| **Res-CBM** (CVPR'24, `#47`) | ✓ *(Residual tự học bù)* | ✗ | — | ✗ | ✗ | ✗ | ✗ |
| **DN-CBM** (ECCV'24, `#46`) | ✓ *(SAE Discover-then-Name)* | ✗ | — | ✗ | ✗ | ✗ | ✗ |
| **CIBM** (ICLR'26, `#31`) & **EC-CEM** (ICML'26, `#29`) | ✗ *(dùng concept có sẵn)* | ✗ | — | ✗ | ✓ (`EC-CEM`) | ✗ | ✗ |
| **MoTIF** (NeurIPS'26, `#32`) | △ *(LLM/VLM discovery)* | ✗ | — | ✓ *(Temporal CBM)* | ✗ | ✗ | ✗ |
| **MER-CLIP** (`#51`) / **CLIP-AUTT** (`#50`) | ✗ *(list AU text cố định)* | ✓ | ✓ | △ *(window TTA)* | ✗ *(chỉ entropy)* | ✗ | ✗ |
| **MPA-FER** (ICCV'25, `#55`) | ✗ *(ChatGPT sinh prompt)* | △ | ✓ | ✗ | ✗ | ✗ | ✗ |
| **OST-GCN** (MTA'24) | ✗ | ✗ *(chỉ mốc 3D)* | — | ✓ | ✗ | ✓ | ✗ |
| **EngageNet++** (TAFFC'26, `#03`) | ✗ | ✓ *(OpenFace)* | — | ✓ *(TCN∥Trans)* | ✗ | ✗ | △ *(lọc cứng, chưa DS)* |
| **EngageCLIP** (EAAI'26, `#04`) | ✗ *(prompt ẩn)* | ✗ | △ | △ *(AvgPool cuối)* | ✗ | ✗ | ✗ |
| **PriorNet** (arXiv'26, `#05`) | ✗ *(không có concept)* | ✗ | △ *(LoRA)* | ✓ *(SVFAP)* | ✓ *(Dirichlet)* | ✗ | ✗ |
| **UAPE-CLIP** (JKSUCIS'26, `#62`) | ✗ *(nhãn text DAiSEE)* | ✗ | ✓ | ✓ | ✓ *(gating)* | ✗ | ✗ |
| **Kiến trúc đề xuất của bạn (`UR-CBM-Engage` + `MARLIN` DS)** | **✓ (Neo gọn + Latent trực giao)** | **✓ (FACS + MARLIN)** | **✓ (Deep/Prior Concept Adapter)** | **✓ (Temporal + $w_t$)** | **✓ (Dirichlet EDL)** | **✓ ($\text{EMD}^2$ + LDAM)** | **✓ (DS Fusion độc lập)** |

---

## 4. Khuyến nghị Chiến lược sau khi hoàn tất Survey

### A. Những gì KHÔNG ĐƯỢC tự nhận là "đầu tiên trên thế giới" (để tránh bị Reviewer đánh rớt)
1. **Không claim:** *"Chúng tôi là người đầu tiên đưa AU vào CLIP Prompt Learning."* $\rightarrow$ Sai, vì `MER-CLIP` (2025), `Micro-AU CLIP` (2026) và `CLIP-AUTT` (LNCS 2026) đã làm cho biểu cảm/vi-biểu cảm.
2. **Không claim:** *"Chúng tôi là người đầu tiên đề xuất vector ẩn bù cho thiếu hụt từ điển CBM."* $\rightarrow$ Sai, vì `Res-CBM` (CVPR 2024) và `DN-CBM` (ECCV 2024) đã đặt nền tảng này cho ảnh tổng quát.
3. **Không claim:** *"Chúng tôi là người đầu tiên dùng Evidential Dirichlet trên EngageNet."* $\rightarrow$ Sai, vì `PriorNet` (2026) đã dùng Evidential + Zero-frame trên video khuôn mặt SVFAP (nhưng mới dừng ở đơn luồng mặt và mới báo cáo Validation).

### B. 3 Đóng góp Bất khả Xâm phạm (Defensible Novelty) cho Luận văn & Bài báo của bạn
1. **Khối Concept Lai Định hướng Miền Học tập Không Lệ Thuộc Từ điển Mở (*Hybrid Orthogonal Action-Concept Bottleneck*):** Kết hợp bộ neo chuẩn giải phẫu/hành vi siêu gọn (**FACS AU + Gaze/Posture**, không dùng từ điển 2.000 từ chung như `CPL` hay sinh tràn lan từ GPT như `LaBo`) với **Latent Concept Prototypes tự học qua Cross-Attention lên Patch Tokens**, kèm **ràng buộc trực giao kép** ($\mathcal{L}_{\text{ortho}}$ ép tách biệt nội bộ $\mathbf{Q}$ và trực giao với phần bù $\mathbf{C}^{\text{exp}}$) + tinh thần **Minimal-Sufficient Bottleneck** của `CIBM` (tránh rò rỉ thông tin).
2. **Mở rộng sang Chuỗi Thời gian Tin cậy & Thứ tự Lệch lớp trên `EngageNet`:** Đưa bảng điểm khái niệm $T \times M$ qua cơ chế tổng hợp thời gian có trọng số tin cậy $w_t$ (giải quyết điểm yếu `AvgPool` của `EngageCLIP` và ảnh tĩnh của `LaBo`/`CPL`/`Res-CBM`/`DN-CBM`), gắn liền với đầu **Evidential–Ordinal–Imbalance** ($\mathcal{L}_{\text{EDL-LDAM}} + \lambda \mathcal{L}_{\text{EMD}^2}$) xử lý đồng thời độ lệch lớp $3.95\times$, nhãn bất định (QWK 0.73–0.79) và 4 mức thứ tự của `EngageNet`.
3. **Kiến trúc Song nhánh Tin cậy `VLM-Concept` $\oplus_{\text{DS}}$ `MARLIN` Khắc phục Điểm nghẽn $\rho = 0.72$:** Giữ `MARLIN` (tín hiệu vi cơ mặt cận cảnh tương đương AU động học) làm **nhánh bằng chứng độc lập bổ sung** thay vì ghép thô `concat`. Hợp nhất bằng Luật **Dempster–Shafer** (lưu ý kiểm tra thêm điều kiện giảm trùng lặp/tương quan lấy cảm hứng từ `#61 Correlation-Aware Evidential Fusion`) giúp hệ thống **tự tin cậy VLM-bối cảnh khi che mặt**, và **nhường quyền cho MARLIN khi mặt trung tính**.

### C. Lời khuyên chốt bước tiếp theo (để không sa lầy thử nghiệm dàn trải)
- **Từ bỏ hẳn việc xây từ điển lớn hay chạy LLM sinh hàng trăm mô tả.**
- **Chốt thiết kế theo Phương án Lai (20 neo FACS-Hành vi chuẩn + 12 Latent Concept Prototypes trực giao)** — đây là điểm cân bằng chuẩn xác nhất giữa tính khả giải của `UR-CBM-Engage` và sức mạnh tổng quát vượt từ điển tĩnh.
- **Thứ tự thực thi sạch:** Viết đặc tả toán học đầy đủ (công thức từng tầng + kích thước tensor) $\rightarrow$ chạy khóa mốc `M0` trên Kaggle (lưu ý báo cáo đủ **cả Val lẫn Test** trên 11.206 clip hợp lệ với `Accuracy, Macro-F1, QWK, MAE, ECE`) $\rightarrow$ lắp lần lượt đúng 3 mốc tiếp theo (`M1: Hybrid Concept`, `M2: Temporal w_t + Evidential-Ordinal`, `M3: + MARLIN DS Fusion`).

---

## 5. Phụ lục: Nguồn Dữ liệu, Thông báo Bản quyền & Danh sách URL Tham chiếu

### Thông báo điều khoản API (`literature-search-arxiv` & `literature-search-openalex`)
- Dữ liệu tìm kiếm và tệp PDF mới tải về sử dụng từ **arXiv API** (`https://info.arxiv.org/help/api/index.html`) và **OpenAlex API** (`https://help.openalex.org/`). Người dùng vui lòng kiểm tra điều khoản sử dụng và giấy phép riêng của từng bài báo trước khi phân phối lại hoặc sử dụng thương mại.

### Toàn bộ URL bài báo đã truy xuất & xác minh trong Survey
- `[#42 InPK]` https://arxiv.org/abs/2502.19777 | PDF: https://arxiv.org/pdf/2502.19777v2
- `[#43 CCPL]` https://arxiv.org/abs/2606.22567 | PDF: https://arxiv.org/pdf/2606.22567v1
- `[#44 PromptSpLiCE]` https://arxiv.org/abs/2608.24142 | PDF: https://arxiv.org/pdf/2608.24142v1
- `[#45 DePT]` https://arxiv.org/abs/2309.07439 | PDF: https://arxiv.org/pdf/2309.07439v2
- `[#46 DN-CBM]` https://arxiv.org/abs/2407.14499 | PDF: https://arxiv.org/pdf/2407.14499v2
- `[#47 Res-CBM]` https://arxiv.org/abs/2404.08978 | PDF: https://arxiv.org/pdf/2404.08978v2
- `[#48 VLG-CBM]` https://arxiv.org/abs/2408.01432 | PDF: https://arxiv.org/pdf/2408.01432v3
- `[#49 CHOQOLATE]` https://arxiv.org/abs/2609.37786 | PDF: https://arxiv.org/pdf/2609.37786v2
- `[#50 CLIP-AUTT]` https://arxiv.org/abs/2603.27999 | PDF: https://arxiv.org/pdf/2603.27999v3 | DOI: https://doi.org/10.1007/978-3-032-37095-2_37
- `[#51 MER-CLIP]` https://arxiv.org/abs/2505.05937 | PDF: https://arxiv.org/pdf/2505.05937v1
- `[#52 Micro-AU CLIP]` https://arxiv.org/abs/2603.16302 | PDF: https://arxiv.org/pdf/2603.16302v1
- `[#53 BiAU / SSM]` https://arxiv.org/abs/2604.10541 | PDF: https://arxiv.org/pdf/2604.10541v3 | DOI: https://doi.org/10.1109/taffc.2026.3722867
- `[#54 TAG]` https://arxiv.org/abs/2602.18763 | PDF: https://arxiv.org/pdf/2602.18763v1
- `[#55 MPA-FER]` https://arxiv.org/abs/2506.21017 | PDF: https://arxiv.org/pdf/2506.21017v1 | DOI: https://doi.org/10.1109/iccv51701.2025.01169
- `[#56 VLM Noise Handlers]` https://arxiv.org/abs/2511.14749 | PDF: https://arxiv.org/pdf/2511.14749v1
- `[#57 Mind the Student]` https://arxiv.org/abs/2608.24340 | PDF: https://arxiv.org/pdf/2608.24340v1
- `[#58 Subject Unlearning]` https://arxiv.org/abs/2605.04713 | PDF: https://arxiv.org/pdf/2605.04713v2
- `[#59 TMC]` https://arxiv.org/abs/2102.02051 | PDF: https://arxiv.org/pdf/2102.02051v1
- `[#60 evi-CEM]` https://arxiv.org/abs/2406.19130 | PDF: https://arxiv.org/pdf/2406.19130v1
- `[#61 Correlation-Aware TMVC]` https://arxiv.org/abs/2611.33900 | PDF: https://arxiv.org/pdf/2611.33900v1
- `[#62 UAPE-CLIP]` https://doi.org/10.1007/s44443-026-01216-1 | PDF: https://link.springer.com/content/pdf/10.1007/s44443-026-01216-1.pdf
- **Các bài liên quan khác đã truy xuất metadata/tóm tắt trên arXiv & OpenAlex:**
  - `PriorNet` (`#05`): https://arxiv.org/abs/2605.03615 | DOI: https://doi.org/10.1007/s00138-026-01918-6
  - `CPL` (`#10`): https://doi.org/10.1609/aaai.v38i7.28568
  - `HESP` (ACM MM 2024): https://arxiv.org/abs/2404.17100 | DOI: https://doi.org/10.1145/3664647.3681583
  - `AAPL` (CVPRW 2024): https://arxiv.org/abs/2404.16804
  - `CPG-PAD` (Face PAD 2026): https://arxiv.org/abs/2607.01303
  - `Concept-wise Attention CBM` (2026): https://arxiv.org/abs/2604.15748
  - `Multimodal Concept Bottleneck Models` (2026): https://arxiv.org/abs/2606.19882
  - `Unified Routing TMVC` (2026): https://arxiv.org/abs/2604.09288
  - `TMVC Dynamic Evidential Fusion` (2022): https://arxiv.org/abs/2204.11423
  - `Generalized TMVC` (2024): https://arxiv.org/abs/2411.03713
