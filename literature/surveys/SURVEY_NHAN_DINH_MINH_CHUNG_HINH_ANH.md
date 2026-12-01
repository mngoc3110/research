# SURVEY $\rightarrow$ NHẬN ĐỊNH CÓ MINH CHỨNG HÌNH ẢNH TRỰC TIẾP TỪ BÀI BÁO GỐC (2023–2026)

- **Ngày tổng hợp:** 27/11/2026
- **Người thực hiện:** Nguyễn Lê Minh Ngọc (`KHMT_K37_NC`, HCMUE)
- **Mục đích tài liệu:** Mọi nhận định về **Điểm mạnh (đáng kế thừa)** và **Điểm yếu / Lỗ hổng / Giao thức đánh giá** của 14 công trình then chốt đều đi kèm **ảnh chụp cắt trực tiếp từ file PDF gốc có bôi màu đối chứng**, giúp kiểm tra lại nhanh và trích dẫn chính xác khi viết đề cương, luận văn hoặc trả lời phản biện.
- **Quy ước màu bôi trong ảnh minh chứng:**
  - **Khung xanh lá:** Điểm mạnh, cơ chế cốt lõi, hoặc con số benchmark cần ghi nhận/kế thừa.
  - **Khung đỏ cam:** Điểm yếu tự thừa nhận trong bài báo, giả định giới hạn, hoặc chi tiết giao thức cần cảnh giác (Val vs. Test, binarized labels, AvgPool, từ điển tĩnh…).

---

## Nhận định 1 — Vì sao BỎ `CoOp` và từ điển 2.000 từ tĩnh (`CPL` `#10` + `PromptSpLiCE` `#44`)

### 1.1. Bằng chứng 1 — `CPL` (Zhang et al., AAAI 2024, `#10`, tr. 3)
*File gốc:* [10_CPL_Concept-Guided_Prompt_Learning_AAAI_2024.pdf](../papers/01_Da_Doc/10_CPL_Concept-Guided_Prompt_Learning_AAAI_2024.pdf)

![Minh chứng CPL - trang 3](./survey_evidence_imgs/ev_01_cpl.png)

- **Điểm mạnh (Xanh lá):** Đưa ra *Visual Concept Cache* + *multi-level visual context* nhằm khắc phục việc `CoOp/CoCoOp` chỉ chiếu một đặc trưng toàn cục duy nhất.
- **Điểm yếu (Đỏ cam):** Đoạn *"Visual Concept Cache"* viết rõ bộ nhớ khái niệm dựa vào danh sách tĩnh **`2000 common text descriptions`** xoay quanh **`materials, colors, shapes`** — các khái niệm vật thể tổng quát, không mô tả được vi cơ mặt (AU) hay hành vi học tập, lại ghép chuỗi văn bản tĩnh `"The photo is ..."` chỉ chạy cho ảnh tĩnh.

### 1.2. Bằng chứng 2 — `PromptSpLiCE` (Kamiya et al., arXiv 08/2026, `#44`, tr. 1)
*File gốc:* [44_PromptSpLiCE_Concept_Analysis_Prompt_Learning_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/44_PromptSpLiCE_Concept_Analysis_Prompt_Learning_2026.pdf)

![Minh chứng PromptSpLiCE - trang 1](./survey_evidence_imgs/ev_02_promptsplice.png)

- **Điểm mạnh (Xanh lá):** Đề xuất công cụ phân giải tuyến tính thưa *PromptSpLiCE* để đọc lại xem soft prompt thực sự học được gì sau huấn luyện.
- **Điểm yếu của CoOp (Đỏ cam):** Ngay trong Abstract, bài báo chứng minh trên 11 bộ dữ liệu rằng prompt liên tục vừa **`difficult to interpret in natural language`**, vừa dịch chuyển mạnh đến mức trung bình **`only 1.6 of the initial top-10 concepts remain in the top 10`** sau khi học CoOp!
- **Nhận định rút ra cho thiết kế:** Quyết định **bỏ `CoOp`** và **không phụ thuộc từ điển 2.000 từ tĩnh** của bạn có bằng chứng thực nghiệm rõ ràng đứng hậu thuẫn.

---

## Nhận định 2 — Hướng đi mới thay thế Từ điển Tĩnh & Vượt qua CBM cổ điển (2024–2026)

### 2.1. Bằng chứng 3 — `Res-CBM` (Shang et al., CVPR 2024, `#47`, tr. 1)
*File gốc:* [47_Res-CBM_Incremental_Residual_CBM_CVPR_2024.pdf](../papers/03_Moi_Bo_Sung_Survey/47_Res-CBM_Incremental_Residual_CBM_CVPR_2024.pdf)

![Minh chứng Res-CBM - trang 1](./survey_evidence_imgs/ev_03_rescbm.png)

- **Điểm yếu được chỉ mặt (Đỏ cam):** Con người lẫn LLM **`challenging to construct a comprehensive concept bank`**, và sự thiếu hụt khái niệm **`severely limits the performance of CBMs`**.
- **Giải pháp kế thừa (Xanh lá):** Bổ sung các **`optimizable residual concept vectors`** để tự học nốt phần khái niệm bị thiếu ngoài bộ từ điển có sẵn.

### 2.2. Bằng chứng 4 — `DN-CBM` (Rao et al., ECCV 2024, `#46`, tr. 1)
*File gốc:* [46_DN-CBM_Discover_then_Name_ECCV_2024.pdf](../papers/03_Moi_Bo_Sung_Survey/46_DN-CBM_Discover_then_Name_ECCV_2024.pdf)

![Minh chứng DN-CBM - trang 1](./survey_evidence_imgs/ev_04_dncbm.png)

- **Điểm yếu của CBM đặt trước (Đỏ cam):** Nếu ép trước một tập khái niệm từ LLM (`typically require first coming up with a set of concepts`), thậm chí với CLIP thì **`no guarantees that the specified concepts are detectable`** trong ảnh.
- **Giải pháp kế thừa (Xanh lá):** Đảo ngược quy trình bằng **Sparse Autoencoders (SAE)** để tự khám phá khái niệm tiềm ẩn trong CLIP rồi mới đặt tên.

### 2.3. Bằng chứng 5 — `CIBM` (Galliamov et al., ICLR 2026, `#31`, tr. 1)
*File gốc:* [31_CIBM_Concepts_Information_Bottleneck_ICLR_2026.pdf](../papers/02_Chua_Doc/31_CIBM_Concepts_Information_Bottleneck_ICLR_2026.pdf)

![Minh chứng CIBM - trang 1](./survey_evidence_imgs/ev_05_cibm.png)

- **Điểm yếu của CBM thường (Đỏ cam):** Khi thêm vector tự học hoặc lớp bottleneck, CBM rất dễ bị **`concept leakage that undermines faithfulness`** (vector khái niệm lén mang thông tin rác/nền thay vì ngữ nghĩa thật).
- **Giải pháp kế thừa (Xanh lá):** Phạt $I(X; C)$ trong khi bảo toàn $I(C; Y)$ để ép ra biểu diễn khái niệm **tối thiểu-đủ** (*minimal-sufficient*).

### 2.4. Bằng chứng 6 — `MoTIF` (Knab et al., NeurIPS 2026, `#32`, tr. 2)
*File gốc:* [32_MoTIF_Concepts_in_Motion_Temporal_CBM_Video_NeurIPS_2026.pdf](../papers/02_Chua_Doc/32_MoTIF_Concepts_in_Motion_Temporal_CBM_Video_NeurIPS_2026.pdf)

![Minh chứng MoTIF - trang 2](./survey_evidence_imgs/ev_06_motif.png)

- **Điểm yếu của Transformer trộn chuỗi (Đỏ cam):** Dù Transformer bắt tốt phụ thuộc dài hạn, **`dense temporal feature mixing obscures concept-level attributions`** — làm mất khả năng truy vết khái niệm nào xuất hiện ở giây nào.
- **Giải pháp kế thừa (Xanh lá):** Dùng **`per-concept temporal`** attention để giữ nguyên dấu vết từng khái niệm theo thời gian video.
- **Nhận định rút ra cho thiết kế:** Bốn bằng chứng trên dựng sẵn bộ khung toán học cực sạch: **(Neo chuẩn FACS/Gaze gọn + Residual Latent Prototypes bù thiếu + Ràng buộc trực giao/IB chống rò rỉ + Theo dõi theo thời gian từng khái niệm)**.

---

## Nhận định 3 — `AU + CLIP` cho Cảm xúc đã làm tới đâu và hở chỗ nào?

### 3.1. Bằng chứng 7 — `CLIP-AU / CLIP-AUTT` (Zeeshan et al., LNCS 2026, `#50`, tr. 6)
*File gốc:* [50_CLIP-AUTT_AU_Prompting_Video_ER_LNCS_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/50_CLIP-AUTT_AU_Prompting_Video_ER_LNCS_2026.pdf)

![Minh chứng CLIP-AUTT - trang 6](./survey_evidence_imgs/ev_07_clipautt.png)

- **Họ đã làm được gì (Xanh lá):** Đã **bỏ CoOp**, đưa **Action Units Prompts** + **`AU adapter`** nhẹ $\mathcal{A}_t$ + **`1D-CNN`** thời gian cho video cảm xúc (`BioVid`, `StressID`, `BAH`). *(Vì vậy ta tuyệt đối không được nhận vơ là "lần đầu đưa AU vào CLIP"!)*
- **Điểm hở lộ rõ ngay trong Fig. 2 & đoạn dưới (Đỏ cam):**
  1. Nhánh video gộp bằng **`average pooling operation`** thành **1 vector $\mathbf{z}_v$ duy nhất** trước khi nhân với AU $\implies$ mất hoàn toàn quỹ đạo AU theo từng frame và dễ hỏng nếu có vài frame che mặt.
  2. Chỉ dùng **tập AU text viết sẵn** chiếu qua CLIP `[CLS]` toàn ảnh, **không có Latent Concept bù thiếu**, **không có độ bất định Dirichlet/Ordinal**, và **chưa giải quyết bối cảnh ngoài mặt** (cúi ghi chép, che mặt, ánh nhìn màn hình).

### 3.2. Bằng chứng 8 — `Micro-AU CLIP` (Wei et al., arXiv 03/2026, `#52`, tr. 1)
*File gốc:* [52_Micro-AU_CLIP_Contrastive_Local_Global_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/52_Micro-AU_CLIP_Contrastive_Local_Global_2026.pdf)

![Minh chứng Micro-AU CLIP - trang 1](./survey_evidence_imgs/ev_08_microau.png)

- **Điểm yếu của CLIP chuẩn (Đỏ cam):** Học AU từ **`whole facial image/video`** xung đột trực tiếp với bản chất cục bộ của AU (**`conflicts with the inherent locality of AU`**).
- **Giải pháp kế thừa (Xanh lá):** Bắt buộc phải dùng **Patch Tokens** (cơ chế `local independence` $\rightarrow$ `global dependency`) để từng AU nhìn đúng vùng cơ mặt cục bộ rồi mới trao đổi ngữ cảnh giữa các AU.

---

## Nhận định 4 — Giải mã "Ảo giác SOTA" & Lỗi Mặt Trung tính trên `EngageNet` / `DAiSEE`

### 4.1. Bằng chứng 9 & 10 — `EngageCLIP` (Jiang et al., EAAI 2026, `#04`, tr. 6 & tr. 8)
*File gốc:* [04_EngageCLIP_Prompting_Multimodal_VLM_EAAI_2026.pdf](../papers/01_Da_Doc/04_EngageCLIP_Prompting_Multimodal_VLM_EAAI_2026.pdf)

![Minh chứng EngageCLIP Table 1 - trang 8](./survey_evidence_imgs/ev_09_engageclip.png)

![Minh chứng EngageCLIP Method - trang 6](./survey_evidence_imgs/ev_09b_engageclip_method.png)

- **Điểm mạnh (Xanh lá):** Đưa bài toán Engagement sang luồng `Video–Text` trên CLIP với `video-aware prompting module` (`MHSA`), đạt **`70.71 ± 1.52%`** trên EngageNet (bảng dưới `Val` ở EngageNet++).
- **Điểm yếu (Đỏ cam):**
  1. Ở trang 6, biểu diễn video $\bar{\mathbf{z}}$ là **`average of {z_t} along the temporal dimension`** (`AvgPool` đều các khung hình, không phân biệt frame mờ/che mặt).
  2. Thống kê đo trên `5-fold` / `5 independent runs` với duy nhất **Top-1 Accuracy**, bỏ qua hoàn toàn **Macro-F1, QWK, ECE**, không có khái niệm giải thích được (prompt vector ẩn) và không có AU/MARLIN.

### 4.2. Bằng chứng 11 — `EngageNet++` (Singh et al., IEEE TAFFC 2026, `#03`, tr. 4)
*File gốc:* [03_EngageNet++_Interpretable_Multimodal_TAFFC_2026.pdf](../papers/01_Da_Doc/03_EngageNet++_Interpretable_Multimodal_TAFFC_2026.pdf)

![Minh chứng EngageNet++ TABLE I - trang 4](./survey_evidence_imgs/ev_10_engagenetpp.png)

- **Điểm mạnh (Xanh lá):** Minh bạch tách rõ hai cột **`Val` và `Test`**, kết hợp hành vi `G+H+AU` (OpenFace 2.0) + cảm xúc `EmoNet` đạt **`68.1% ± 0.7%`** Test mean (chạy `Train+Val` $\rightarrow$ `69.63%` Test).
- **Bằng chứng "lệch chuẩn so sánh" & lệch lớp (Đỏ cam):**
  1. Trên chính cột **Test**, **Macro-F1 chỉ đạt `.54` (`(.56)` best)** — chứng tỏ dù Accuracy ~68% nhưng khả năng phân biệt lớp thiểu số rất yếu.
  2. Bảng tự tố giác một sự thật ít người để ý: **`OST-GCN (71.24%)`** và **`EngageCLIP (70.71%)`** thực chất đều nằm ở cột **`Val`**, bỏ trống cột `Test`!

### 4.3. Bằng chứng 12 — `PriorNet` (Vedernikov, arXiv / MVA 2026, `#05`, tr. 11)
*File gốc:* [05_PriorNet_Prior-Guided_Engagement_arXiv_2026.pdf](../papers/01_Da_Doc/05_PriorNet_Prior-Guided_Engagement_arXiv_2026.pdf)

![Minh chứng PriorNet Sec 4.2 - trang 11](./survey_evidence_imgs/ev_11_priornet.png)

- **Điểm mạnh (Xanh lá):** Tuân thủ **`official subject-independent split`**, đưa Evidential Dirichlet + Zero-frame placeholder đạt `73.58%` (Val).
- **Cảnh báo giao thức (Đỏ cam):** Tác giả thừa nhận thẳng ở Mục 4.2 rằng con số `73.58%` **`should be interpreted as validation-set benchmark results`**, **KHÔNG phải** kết quả trên tập test ẩn (`hidden test labels`)! Bên cạnh đó, `PriorNet` thuần đơn luồng mặt (`SVFAP`), chưa có Concept ngôn ngữ hay nhánh bối cảnh toàn khung hình.

### 4.4. Bằng chứng 13 — `VLM Noise Handlers` (Vedernikov et al., arXiv 11/2025, `#56`, tr. 10)
*File gốc:* [56_VLM_Noise_Handlers_Engagement_2025.pdf](../papers/03_Moi_Bo_Sung_Survey/56_VLM_Noise_Handlers_Engagement_2025.pdf)

![Minh chứng VLM Noise Handlers Table 1 - trang 10](./survey_evidence_imgs/ev_12_vlmnoise.png)

- **Phát hiện thực nghiệm sống còn:**
  - Dùng thẳng VLM khổng lồ **`InternVL2 (8B)` zero-shot** trên EngageNet Val chỉ đạt **`45.28%`** (Đỏ cam) $\rightarrow$ VLM tổng quát tự thân rất kém ở ranh giới cảm xúc/tập trung tinh tế!
  - Cùng một mô hình `TCCT-Net`, trên nhóm mẫu nhiễu/mơ hồ (`Rejected`) tụt xuống **`58.02%` (`-10.89`)**, trong khi trên nhóm rõ ràng (`Accepted`) vọt lên **`82.06%` (`+13.15`)** (Xanh lá) $\rightarrow$ Chứng minh dữ liệu EngageNet bị phân hóa độ bất định rất mạnh, cực kỳ cần **Evidential Head + Trọng số khung hình $w_t$**.

### 4.5. Bằng chứng 14 — `UAPE-CLIP` (Lu & Jiang, JKSUCIS 2026, `#62`, tr. 4)
*File gốc:* [62_UAPE-CLIP_Uncertainty_Prompt_Engagement_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/62_UAPE-CLIP_Uncertainty_Prompt_Engagement_2026.pdf)

![Minh chứng UAPE-CLIP Sec 3.1 - trang 4](./survey_evidence_imgs/ev_13_uapeclip.png)

- **Điểm mạnh (Xanh lá):** Đưa Uncertainty gating vào CLIP cho bài toán nhận diện trạng thái học tập (`70.63%`, `ECE = 0.047` trên DAiSEE).
- **Giới hạn ẩn (Đỏ cam):** Bài báo tự ghi rõ ở Mục 3.1: **`Instead of predicting ordinal intensity levels, we binarize the labels`** (nhị phân hóa $0$ vs $1\text{–}3$ thành 4 bit nhị phân), **không** làm bài toán thứ tự 4 bậc của EngageNet, không có Concept Bottleneck và không có AU/MARLIN.

---

## Nhận định 5 — Cảnh báo toán học mới nhất (11/2026) cho nhánh `MARLIN` + Hợp nhất DS

### 5.1. Bằng chứng 15 — `Correlation-Aware Evidential Fusion` (Wang et al., arXiv 25/11/2026, `#61`, tr. 1)
*File gốc:* [61_Correlation_Aware_Evidential_TMVC_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/61_Correlation_Aware_Evidential_TMVC_2026.pdf)

![Minh chứng Correlation-Aware Evidential Fusion - trang 1](./survey_evidence_imgs/ev_14_corrtmvc.png)

- **Cảnh báo toán học (Đỏ cam):** Các phương pháp Trusted Multi-View (`TMC`) truyền thống thường **`treat different views as independent information sources`**, nên nếu hai nhánh nhìn cùng một thông tin tương quan cao sẽ bị **`repeatedly count consistent information`**, dẫn tới giảm ảnh hưởng thông tin bổ trợ và gây **`overconfidence`** (lệch hiệu chỉnh ECE).
- **Cách ứng dụng vào nhánh `MARLIN` của bạn (Xanh lá):**
  1. Không dùng `MARLIN` để lặp lại y hệt bối cảnh toàn khung hình của CLIP; phải **tách rạch ròi vai trò**: Nhánh 1 (`CLIP + Hybrid AU/Gaze-Concept`) nắm **hành vi/ngữ cảnh toàn khung**, Nhánh 2 (`MARLIN`) nắm **động học vi-cơ mặt cận cảnh**.
  2. Có thể bổ sung 1 ràng buộc giảm đếm lặp / cân chỉnh bất định tương quan giữa 2 nhánh khi gộp Dempster–Shafer để tăng độ tin cậy ECE.

---

## Bảng Tổng kết Hành động: Từ Bằng chứng PDF $\rightarrow$ 5 Quyết định Chốt Thiết kế

| Bằng chứng PDF đã xác minh | Lỗ hổng của các bài trước | Quyết định chốt cho Kiến trúc của bạn |
| :--- | :--- | :--- |
| `CPL` (`ev_01`), `PromptSpLiCE` (`ev_02`) | CoOp làm mất còn 1,6/10 concept gốc; CPL phụ thuộc từ điển 2.000 từ tĩnh | **Bỏ `CoOp`**, bỏ từ điển 2.000 từ chung chung |
| `Res-CBM` (`ev_03`), `DN-CBM` (`ev_04`), `CIBM` (`ev_05`) | Bộ neo cố định luôn thiếu; thêm vector tự học dễ rò rỉ thông tin | Dùng **Khối Concept Lai**: ~20 neo FACS-Gaze chuẩn **+** ~10 Latent Prototypes ép trực giao + IB/Ortho loss |
| `CLIP-AUTT` (`ev_07`), `Micro-AU CLIP` (`ev_08`), `MoTIF` (`ev_06`) | CLIP toàn ảnh làm mờ AU; AvgPool / Transformer trộn mất dấu vết từng frame | Chiếu **Patch-Level Attention** trên từng frame $t$ $\rightarrow$ Ma trận $T \times M$ $\rightarrow$ Temporal + Trọng số tin cậy $w_t$ |
| `EngageCLIP` (`ev_09`), `EngageNet++` (`ev_10`), `PriorNet` (`ev_11`), `VLM Noise` (`ev_12`), `UAPE` (`ev_13`) | Chỉ đo Acc trên Val; Macro-F1 Test chỉ `0.54`; VLM zero-shot `45.28%`; UAPE nhị phân hóa nhãn | Báo cáo đủ **cả Val & Test** (Acc, Macro-F1, QWK, MAE, ECE); dùng **Evidential + Ordinal ($\text{EMD}^2$) + Cân bằng lớp** |
| `Correlation-Aware TMVC` (`ev_14`) | Ghép DS các nhánh tương quan cao gây đếm lặp & overconfidence | Giữ **MARLIN làm nhánh bằng chứng độc lập chuyên vi-cơ mặt**, tách vai trò khỏi CLIP bối cảnh trước khi gộp DS |
