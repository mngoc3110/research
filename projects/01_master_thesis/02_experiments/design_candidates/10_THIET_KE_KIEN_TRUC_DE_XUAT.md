# 10 Thiết Kế Kiến Trúc Đề Xuất — Họp Team Lọc Kiến Trúc Luận Văn (`Concept + AU + CLIP` cho Cảm Xúc Học Thuật)

Tài liệu này tổng hợp **10 phương án kiến trúc riêng biệt**, thiết kế trực tiếp từ bằng chứng thực nghiệm của 8 bài báo trụ cột (`[1] CPL`, `[2] PromptSpLiCE`, `[3] Res-CBM`, `[4] DN-CBM`, `[5] CIBM`, `[6] MoTIF`, `[7] CLIP-AUTT`, `[8] Micro-AU CLIP`) để nhóm họp đối chiếu và lọc xuống **1 kiến trúc lõi + 1–2 biến thể nâng cấp**.

---

## Bảng so sánh nhanh phục vụ họp nhóm lọc phương án

| # | Tên thiết kế | Vai trò đề xuất | Cần nhãn AU tay? | Giải thích Không gian (Heatmap) | Giải thích Thời gian (Giây) | Chống rò rỉ danh tính | Chi phí train |
| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
| **1** | **Patch-AU Temporal CBM** | **Lõi ưu tiên #1** | Không | Cao | Cao | Trung bình | Nhẹ |
| **2** | **Honest Residual AU-CBM** | **Flagship toàn diện nhất** | Không | Cao | Cao | **Rất cao** | Vừa |
| **3** | **Landmark-Prior AU-CBM** | Nâng cấp định vị giải phẫu | Không (MediaPipe) | **Rất cao** | Cao | Trung bình | Vừa |
| **4** | **Discover-then-Name Hybrid CBM** | Tự đặt tên phần dư bằng SAE | Không | Trung bình | Cao | Trung bình | Trung bình–Cao |
| **5** | **OpenFace-Distilled CIBM** | Chưng cất nhãn giả OpenFace | Nhãn giả lúc train | Cao | Cao | **Rất cao** | Vừa |
| **6** | **Multi-Layer CPL Projector** | Bắt nếp nhăn mảnh đa tầng ViT | Không | Cao | Cao | Trung bình | Vừa |
| **7** | **Dual-Stream Motion-Delta Graph** | Khử khuôn mặt tĩnh (*resting face*) | Không | Cao | Cao | Cao | Vừa |
| **8** | **Safe-TTA Personalized AU-CBM** | Cá nhân hóa lúc test (chữa lỗi BAH) | Không | Cao | Cao | Cao | Nhẹ (chậm hơn lúc test) |
| **9** | **Polarity-Contrast AU-CLIP** | Khử mù chữ `"not"` & dị hướng CLIP | Không | Cao | Cao | Trung bình | Vừa |
| **10** | **Lightweight Real-Time Edge CBM** | **Baseline chuẩn & Real-time** | Không | Thấp | Cao | Trung bình | **Rất nhẹ (<50K)** |

---

## Chi tiết từng Thiết kế (1/10 → 10/10)

### Thiết kế 1 — `Patch-AU Temporal CBM` *(Khung Lõi Đề Xuất Số 1)*
![Thiết kế 1](./diagrams/d01_patch_au_temporal_cbm.png)
- **Kế thừa từ 8 bài báo:** `[7] CLIP-AUTT` (cụm từ AU ngắn `Phrase-level`, thắng câu dài `+4.8%` WAR) + `[8] Micro-AU CLIP` (soi **Patch Tokens cục bộ** thay vì `[CLS]` toàn ảnh) + `[6] MoTIF` (**Diagonal Temporal Attention** không trộn chéo khái niệm + **LSE Pooling**).
- **Cách hoạt động từng bước:**
  1. Đưa từng khung hình $I_t$ qua `CLIP ViT-B/16` đóng băng lấy lưới **196 Patch Tokens** $P_t \in \mathbb{R}^{196 \times d}$ (mịn gấp 4 lần lưới $7\times 7$ của `ViT-B/32`).
  2. Mã hóa $N = 46$ cụm AU ngắn nguyên tử (không dùng câu phủ định `"not"`) thành $T_{\text{au}} \in \mathbb{R}^{N \times d}$ bằng Text Encoder đóng băng.
  3. Dùng **Patch-to-AU Cross-Attention** để mỗi cụm AU tự tìm đúng vùng cơ mặt tương ứng (chạy ổn kể cả khi học sinh chống cằm/quay nghiêng mà không gãy như `Dlib`) $\Rightarrow$ tạo ma trận kích hoạt theo thời gian $X \in \mathbb{R}^{T \times N}$.
  4. Đưa $X$ qua **MoTIF Diagonal Attention** (mỗi kênh AU tự chú ý theo thời gian của chính nó, không trộn chéo) + `Softplus` + **Linear Head thưa** + **LSE Pooling** để dự đoán cảm xúc và xuất đồng thời **heatmap cơ mặt** lẫn **đường cong AU theo từng giây $\pi_t$**.
- **Công thức cốt lõi:**
  $$X_{t,n} = \cos\!\Big(\sum_{m=1}^{196} \alpha_{t,n,m}\, P_{t,m},\; T_{\text{au},n}\Big), \qquad \hat{\ell} = \tau \log\sum_{t=1}^{T} m_t \exp\!\left(\frac{W_{\text{cls}} Z_{t,:}^\top + b}{\tau}\right)$$
- **Ưu / Nhược điểm & Khi nào chọn:** Giải quyết trọn 3 điểm yếu chí tử của `CLIP-AUTT` (`AvgPool` sớm, `[CLS]` thô, thiếu minh bạch) mà vẫn rất gọn, dễ train; nhược điểm là chưa có nhánh bù hành vi ngoài khuôn mặt và chưa có giám thị chống rò rỉ. **Nên chọn làm trục lõi chính để nâng cấp.**

---

### Thiết kế 2 — `Honest Residual AU-CBM` *(Flagship Toàn Diện Nhất Cho Bài Báo Q1)*
![Thiết kế 2](./diagrams/d02_honest_residual_au_cbm.png)
- **Kế thừa từ 8 bài báo:** Thiết kế 1 + `[3] Res-CBM` (nhánh phần dư $U$ huấn luyện **Two-Pass**) + `[5] CIBM` (Variational Information Bottleneck chặn rò rỉ danh tính).
- **Cách hoạt động từng bước:**
  1. Tách thành **2 nhánh song song**: **Nhánh 1** là 46 cụm AU khuôn mặt trên Patch Tokens; **Nhánh 2** là $D$ vector phần dư $U$ hứng các hành vi học thuật ngoài AU (*chống cằm, cúi gằm mặt, ngáp, nhìn lệch khỏi màn hình*).
  2. Huấn luyện **2 lượt mỗi batch (`Two-Pass`)**: Lượt 1 tối ưu nhánh AU chính; Lượt 2 **đóng băng nhánh AU**, chỉ cho nhánh phần dư $U$ học đúng phần sai số còn thừa $\Rightarrow$ cấm phần dư cướp việc của AU.
  3. Cắm **"giám thị" `CIBM` (Variational IB)** ngay trên cổ chai của cả 2 nhánh (phạt $\text{KL}(q(c|z)\,\|\,\mathcal{N}(0,I))$) để vắt bỏ danh tính khuôn mặt học sinh và phông nền phòng học, kèm **loss trực giao** ép $U$ vuông góc với không gian AU.
  4. Chạy `MoTIF Diagonal Attention` + `LSE Pooling` rồi cộng logit 2 nhánh: $\hat{y} = \Psi_c(\text{AU}) + \Psi_r(\text{Res})$.
- **Công thức cốt lõi:**
  $$\mathcal{L}_{\text{Pass2}} = \text{CE}\big(\Psi_c(Z_{\text{AU}}) + \Psi_r(Z_{\text{res}}), y\big) + \beta_{\text{IB}}\,\text{KL}\big(q(c|z)\,\|\,\mathcal{N}(0, I)\big) + \gamma_{\text{orth}}\|U T_{\text{au}}^\top\|_F^2$$
- **Ưu / Nhược điểm & Khi nào chọn:** Toàn diện nhất (giải quyết cả 4 khoảng trống nghiên cứu, có câu chuyện học thuật cực mạnh cho bài báo Q1/hội nghị lớn); nhược điểm là nhiều siêu tham số ($\beta_{\text{IB}}, \gamma_{\text{orth}}, D$) cần chạy Ablation cẩn thận từng bước.

---

### Thiết kế 3 — `Landmark-Prior AU-CBM` *(Dẫn Hướng Giải Phẫu Mềm + `GSD`)*
![Thiết kế 3](./diagrams/d03_landmark_prior_au_cbm.png)
- **Kế thừa từ 8 bài báo:** `[8] Micro-AU CLIP` (`LSI + PTA` theo giải phẫu cơ mặt + `GSD` cộng phần dư `Add`) + `[6] MoTIF`.
- **Cách hoạt động từng bước:**
  1. Trích 68 điểm mốc khuôn mặt bằng **MediaPipe / FAN** (ổn định hơn `Dlib`), biến mỗi vùng cơ mặt thành **mặt nạ ưu tiên Gaussian mềm $M_n \in \mathbb{R}^{14 \times 14}$** thay vì cắt cứng tọa độ.
  2. Cộng ưu tiên giải phẫu mềm vào điểm chú ý của `Patch-to-AU`: $\text{Attn}_n = \text{softmax}(Q_n K^\top / \sqrt{d} + \alpha M_n)$. Khi khuôn mặt bị che khuất không detect được landmark, tự động đặt $M_n = 0$ để lùi an toàn về Cross-Attention thuần!
  3. Chạy khối **`GSD` (`GDA` + cộng phần dư `Add`)** giúp các AU mờ mượn ngữ cảnh từ các AU đồng xuất hiện rõ (ví dụ `AU6 + AU12`) rồi đưa qua trục thời gian `MoTIF`.
- **Công thức cốt lõi:**
  $$A_{t,n} = \text{softmax}\!\left(\frac{q_n K_t^\top}{\sqrt{d}} + \alpha M_{t,n}\right), \qquad \tilde{F}_n = F_G + \sum_m A_{t,n,m} P_{t,m}$$
- **Ưu / Nhược điểm & Khi nào chọn:** Cho **heatmap cơ mặt chính xác nhất về mặt giải phẫu** (cấm AU vùng mày nhìn nhầm xuống vùng miệng); nhược điểm là tốn thêm bước tiền xử lý landmark trên toàn tập video.

---

### Thiết kế 4 — `Discover-then-Name Hybrid AU-CBM` *(SAE Tách Thưa & Tự Đặt Tên Phần Dư)*
![Thiết kế 4](./diagrams/d04_discover_name_hybrid_cbm.png)
- **Kế thừa từ 8 bài báo:** `[4] DN-CBM` (Sparse Autoencoder $h \gg d$ + tự đặt tên bằng cột decoder $W_D$) + `[3] Res-CBM` (`Two-Pass` + $\mathcal{L}_{\text{sim}}$).
- **Cách hoạt động từng bước:**
  1. Giữ **Nhánh 1** là 46 cụm AU chuyên ngành cố định (*Top-down*).
  2. **Nhánh 2** train một **SAE thưa nhỏ gọn** (`d → 4d`, ReLU + phạt $\ell_1$) trên đặc trưng CLIP khung hình lớp học để gỡ rối các yếu tố bối cảnh thành nút đơn nghĩa (*Bottom-up*).
  3. Lấy từng cột giải mã $\vec{p}_k = [W_D]_k$ so cosine trực tiếp với **kho từ hành vi học thuật $W^*$** (*resting chin, looking away, yawning, leaning back, writing notes...*) để **tự động đặt tên** cho từng nút phần dư, rồi đưa cả 2 nhánh sạch qua `MoTIF`.
- **Công thức cốt lõi:**
  $$\mathcal{L}_{\text{SAE}} = \|W_D^\top \text{ReLU}(W_E^\top f) - f\|_2^2 + \lambda_1 \|\text{ReLU}(W_E^\top f)\|_1, \qquad s_k = \arg\max_{v \in W^*} \cos\big([W_D]_k, T(v)\big)$$
- **Ưu / Nhược điểm & Khi nào chọn:** Đạt **100% tính giải thích bằng ngôn ngữ thật** cho cả nhánh chính lẫn nhánh phần dư (không còn vector ẩn vô danh); nhược điểm là cần lượng khung hình đủ đa dạng để SAE hội tụ sạch và không sinh nút chết (*dead latents*).

---

### Thiết kế 5 — `Weakly-Supervised OpenFace-Distilled CIBM` *(Chưng Cất Nhãn Giả AU + `CIBM IBE`)*
![Thiết kế 5](./diagrams/d05_openface_distilled_cibm.png)
- **Kế thừa từ 8 bài báo:** `[5] CIBM` (dùng trọn sức mạnh `IBB` / `IBE` có giám sát khái niệm) + `[8] Micro-AU CLIP` (`MiAUCL` đối sánh cục bộ từng AU).
- **Cách hoạt động từng bước:**
  1. **Chỉ ở bước tiền xử lý tập Train:** chạy **OpenFace / Py-Feat** offline trích nhãn giả cường độ AU ($\tilde{y}_{\text{AU}}$) kèm điểm độ tin cậy góc mặt $w_{\text{conf}} \in [0, 1]$ (tự giảm trọng số khung hình mờ/nghiêng).
  2. Huấn luyện nhánh `Patch-AU` bằng tổ hợp loss: giám sát yếu theo độ tin cậy + **`CIBM (IBE)`** phạt tường minh $I(X; C)$ + đối sánh cục bộ **`MiAUCL`**, sau đó đi qua `MoTIF` đoán cảm xúc.
  3. **Lúc kiểm thử (Test/Inference):** **BỎ HOÀN TOÀN OpenFace**, chỉ chạy duy nhất CLIP + mạng nhẹ nên tốc độ cực nhanh!
- **Công thức cốt lõi:**
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}(y) + \lambda_{\text{au}}\, w_{\text{conf}}\,\text{BCE}\big(q(c|z), \tilde{y}_{\text{AU}}\big) + \beta\, I(X; C) + \alpha\,\mathcal{L}_{\text{MiAUC}}$$
- **Ưu / Nhược điểm & Khi nào chọn:** Bảo đảm chặt chẽ nhất rằng từng kênh AU học **đúng AU thật theo FACS** (không bị trôi nghĩa) và khai thác tối đa khả năng giảm rò rỉ của `CIBM`; nhược điểm là phụ thuộc chất lượng nhãn giả của OpenFace/Py-Feat trên webcam mờ.

---

### Thiết kế 6 — `Multi-Layer Visual Concept Projector` *(Đặc Trưng ViT Đa Tầng Kiểu `CPL`)*
![Thiết kế 6](./diagrams/d06_multilayer_cpl_projector.png)
- **Kế thừa từ 8 bài báo:** `[1] CPL` (khai thác đặc trưng **nhiều tầng ẩn ViT** + Projector + cổng residual khởi tạo $\alpha = 10^{-4}$) + `[7] CLIP-AUTT` + `[6] MoTIF`.
- **Cách hoạt động từng bước:**
  1. Tầng cuối (tầng 12) của `CLIP ViT-B/16` thiên về ngữ nghĩa vật thể lớn nên hay làm mờ các nếp nhăn vi tế (nhíu đầu mày nhẹ, nheo mí).
  2. Trích đồng thời Patch Tokens từ **3 tầng {6, 9, 12}** của `CLIP ViT-B/16` đóng băng: tầng 6 giữ cạnh/nếp nhăn mảnh, tầng 9 giữ cấu trúc mắt/mày/miệng, tầng 12 giữ ngữ cảnh.
  3. Gom qua **Multi-Level Projector** kiểu `CPL` và cộng phần dư bằng cổng học được $\alpha$ khởi tạo nhỏ $10^{-4}$ (giữ nguyên tri thức gốc CLIP khi mới train), sau đó so với 46 cụm AU và chạy `MoTIF`.
- **Công thức cốt lõi:**
  $$\tilde{P}_t = P_t^{(12)} + \alpha \cdot \text{Proj}\!\left(\text{Concat}\big[P_t^{(6)}, P_t^{(9)}, P_t^{(12)}\big]\right), \qquad \alpha_{\text{init}} = 10^{-4}$$
- **Ưu / Nhược điểm & Khi nào chọn:** Nhạy vượt trội với **biểu cảm cường độ rất yếu** trên webcam nén mờ; nhược điểm là tăng bộ nhớ lưu trữ nếu muốn cache trước đặc trưng 3 tầng ra đĩa.

---

### Thiết kế 7 — `Dual-Stream Static + Motion-Delta AU Graph` *(Khử Khuôn Mặt Tĩnh `Resting Face`)*
![Thiết kế 7](./diagrams/d07_dual_stream_motion_delta.png)
- **Kế thừa từ 8 bài báo:** `[8] Micro-AU CLIP` (nhánh chuyển động + đồ thị `GDA` cộng phần dư) + `[7] CLIP-AUTT` (`1D-CNN + GLU`) — thay Optical Flow `200 fps` phòng lab bằng **chênh lệch đặc trưng trực tiếp trên webcam**.
- **Cách hoạt động từng bước:**
  1. Tách đặc trưng chuỗi khung hình $\{v_t\}_{t=1}^{T}$ thành **2 luồng**: **Luồng Tĩnh** giữ $v_t$ (trạng thái hiện tại) và **Luồng Động (`Delta`)** tính chênh lệch tức thời $\Delta v_t = v_t - v_{t-1}$ kết hợp **trừ trung bình chính video đó** ($v_t - \bar{v}_{\text{video}}$).
  2. Phép trừ $v_t - \bar{v}_{\text{video}}$ có tác dụng cực hay: **tự động triệt tiêu "khuôn mặt trung tính bẩm sinh" (*resting face*) của từng học sinh** (người vốn lông mày rậm/hơi cau bẩm sinh sẽ không bị đoán nhầm thành `Frustrated`!).
  3. Hợp nhất 2 luồng qua khối **`GDA` + `Add`** học quan hệ đồng xuất hiện AU rồi đưa qua `1D-CNN + GLU` / `LSE Pooling`.
- **Công thức cốt lõi:**
  $$\Delta v_t = v_t - v_{t-1}, \qquad \tilde{v}_t^{\text{dyn}} = v_t - \frac{1}{T}\sum_{u=1}^{T} v_u, \qquad H_t = \text{GDA}\big(\text{AU}(v_t) + \beta\,\text{AU}(\tilde{v}_t^{\text{dyn}})\big)$$
- **Ưu / Nhược điểm & Khi nào chọn:** Đánh trúng nỗi đau lớn nhất của nhận diện cảm xúc lớp học (**khác biệt gương mặt giữa từng học sinh**), không cần Optical Flow nặng; nhược điểm là nếu cả đoạn clip 10 giây học sinh đứng im một biểu cảm duy nhất (ví dụ ngủ gục suốt 10 giây), phép trừ trung bình cần dựa vào **Luồng Tĩnh** giữ lại thông tin!

---

### Thiết kế 8 — `Safe-TTA Personalized AU-CBM` *(Cá Nhân Hóa Test-Time An Toàn Chữa Lỗi Sập `BAH`)*
![Thiết kế 8](./diagrams/d08_safe_tta_personalized.png)
- **Kế thừa từ 8 bài báo:** `[7] CLIP-AUTT` (cá nhân hóa lúc test theo chủ thể) + `[2] PromptSpLiCE` (ràng buộc neo chống trôi nghĩa).
- **Cách hoạt động từng bước:**
  1. Giữ nguyên cơ chế cá nhân hóa lúc test trên học sinh mới chưa từng thấy của `CLIP-AUTT` (cập nhật 5–10 bước trên vector $z_{\text{au}}$ rồi **reset** sau mỗi học sinh).
  2. **Cài 3 "van an toàn" chữa dứt điểm lỗi sập `UAR = 50.2%` trên webcam `BAH`:**
     - *Van 1 (Confidence Gate):* Chỉ kích hoạt cập nhật TTA trên những cửa sổ có Entropy thấp hơn ngưỡng tin cậy $\tau_{\text{conf}}$ (bỏ qua đoạn biểu cảm quá mơ hồ).
     - *Van 2 (Marginal Entropy Maximization):* Trừ thêm $-\lambda_1 H(\bar{p})$ trên phân phối dự đoán trung bình của cả học sinh để **cấm mô hình sụp toàn bộ dự đoán về 1 lớp đa số**!
     - *Van 3 (Prompt Anchor từ `PromptSpLiCE`):* Cộng phạt $\lambda_2 \|z_{\text{au}} - z_{\text{au}}^{(0)}\|_2^2$ để khóa vector AU không bị trôi xa khỏi nghĩa AU gốc.
- **Công thức cốt lõi:**
  $$\mathcal{L}_{\text{Safe-TTA}} = \mathbb{I}[H(p) < \tau_{\text{conf}}]\cdot H(p) - \lambda_1 H(\bar{p}) + \lambda_2 \|Z_{\text{au}} - Z_{\text{au}}^{(0)}\|_2^2$$
- **Ưu / Nhược điểm & Khi nào chọn:** Tiềm năng tạo bước nhảy vọt cho đánh giá **cross-subject** (tương tự cú nhảy `66.5% → 80.8%` trên `StressID` của `CLIP-AUTT`) mà vẫn an toàn trên webcam mơ hồ; nhược điểm là tăng thời gian suy luận và cần có nhiều hơn 1 đoạn clip của cùng 1 học sinh lúc test để tính $H(\bar{p})$ hiệu quả.

---

### Thiết kế 9 — `Polarity-Contrast AU-CLIP` *(Cặp Cực Đối Lập Khử Bệnh Mù Chữ `"not"` Của CLIP)*
![Thiết kế 9](./diagrams/d09_polarity_contrast_au.png)
- **Kế thừa từ 8 bài báo:** `[8] Micro-AU CLIP` (phát hiện CLIP đóng băng cho `TextSi = +0.994` với chữ `"not"`) + `[2] PromptSpLiCE` (khử dị hướng bằng trừ trung bình $\mu$).
- **Cách hoạt động từng bước:**
  1. Thay vì 1 cụm từ đơn lẻ (khiến điểm cosine của mọi AU bị tụm hẹp trong khoảng `0.22–0.28` do tính dị hướng của CLIP) hay câu phủ định `"not lowering"` (khiến CLIP bị mù), thiết kế **cặp khái niệm đối cực tự nhiên** cho từng AU: ví dụ `(+)` `"eyebrows knitted tightly"` $\leftrightarrow$ `(-)` `"relaxed smooth forehead"`, `(+)` `"eyes heavy and closing"` $\leftrightarrow$ `(-)` `"eyes wide open and alert"`.
  2. Khử dị hướng trung tâm (trừ $\mu$) **hoặc** gắn **LoRA nhẹ trên 2–3 tầng cuối Text Encoder** với loss đẩy cực $\mathcal{L}_{\text{polar}}$ để tách rõ hai cực đối lập.
  3. Tính điểm phân cực $s_{t,n} = \cos(v_{t,n}, t_n^+) - \cos(v_{t,n}, t_n^-)$ trải rộng sắc nét quanh `0` (dương = AU bật, âm = AU nghỉ) rồi đưa vào `MoTIF`.
- **Công thức cốt lõi:**
  $$s_{t,n} = \cos(\tilde{v}_{t,n}, \tilde{t}_n^+) - \cos(\tilde{v}_{t,n}, \tilde{t}_n^-), \qquad \mathcal{L}_{\text{polar}} = \frac{1}{N}\sum_{n=1}^{N}\max\!\big(0,\; \cos(\tilde{t}_n^+, \tilde{t}_n^-) + m\big)$$
- **Ưu / Nhược điểm & Khi nào chọn:** Giúp tín hiệu nút thắt AU **rõ ràng, sắc nét, phân tách 0/1 tự nhiên** mà không cần nhãn AU tay; nhược điểm là cần soạn kỹ bộ cặp cực đối lập chuẩn ngôn ngữ học cho từng AU (tránh dùng chữ `"not"`).

---

### Thiết kế 10 — `Lightweight Real-Time Edge AU-CBM` *(Bản Tinh Gọn & Mốc Chuẩn Baseline Bắt Buộc)*
![Thiết kế 10](./diagrams/d10_lightweight_baseline_cbm.png)
- **Kế thừa từ 8 bài báo:** `[7] CLIP-AUTT` (đóng băng 100% CLIP) + `[6] MoTIF` (`Diagonal Attention` siêu nhẹ $O(CT^2)$ + `LSE Pooling` + Linear Head thưa).
- **Cách hoạt động từng bước:**
  1. Cố ý lược bỏ toàn bộ nhánh phụ nặng (`SAE`, `OpenFace`, `Optical Flow`, `TTA`, `Cross-Attention đa tầng`).
  2. Chạy `CLIP ViT-B/16` đóng băng **1 lần duy nhất** (cache toàn bộ feature video ra đĩa), tính cosine trực tiếp với **56 cụm từ cố định** (`46 AU` + `10 hành vi học tập ngắn gọn`).
  3. Đưa ma trận $X \in \mathbb{R}^{T \times 56}$ qua **1 tầng `MoTIF Diagonal Attention` + `Softplus` + `LSE Pooling` + `Linear Head thưa`** — tổng tham số cần huấn luyện **chưa tới `50K`**!
- **Công thức cốt lõi:**
  $$X_t = \cos\big(f_t,\; T_{\text{56}}\big) \in \mathbb{R}^{56}, \qquad \mathcal{L} = \text{CE}(\hat{\ell}, y) + \lambda_1 \|W_{\text{cls}}\|_1 + \lambda_2 \|Z\|_1$$
- **Ưu / Nhược điểm & Khi nào chọn:** **Cực nhanh** (train xong trong vài phút trên 1 GPU Kaggle), **ít overfit nhất** trên dữ liệu giáo dục nhỏ/nhiễu, chạy real-time mượt trên laptop thường; nhược điểm là chưa có heatmap cơ mặt ở mức patch. **Bắt buộc cài đặt đầu tiên làm mốc Baseline chuẩn** để mọi mô-đun ở Thiết kế 1–9 phải chứng minh thắng được nó trên bảng Ablation!
