# Mổ xẻ chi tiết Bài 01 — `CLIP-AUTT` (Zeeshan et al., LNCS / arXiv:2603.27999v3, 07/2026)

- **Tiêu đề gốc:** *CLIP-AUTT: Test-Time Personalization with Action Unit Prompting for Fine-Grained Video Emotion Recognition*
- **Dịch sát tiêu đề:** *CLIP-AUTT: Cá nhân hóa tại thời điểm kiểm thử bằng câu nhắc Đơn vị Hành động (Action Unit) cho Nhận diện Cảm xúc Video Mức độ Tinh tế*
- **Tác giả & Đơn vị:** Muhammad Osama Zeeshan, Masoumeh Sharafi, Benoît Savary, Alessandro Lameiras Koerich, Marco Pedersoli, Eric Granger (ETS Montreal & École Polytechnique).
- **File PDF gốc:** [50_CLIP-AUTT_AU_Prompting_Video_ER_LNCS_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/50_CLIP-AUTT_AU_Prompting_Video_ER_LNCS_2026.pdf)
- **Source code chính thức của tác giả:** https://github.com/osamazeeshan/CLIP-AUTT

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh trong bài | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong ngữ cảnh bài báo |
| :--- | :--- | :--- |
| **Fine-Grained / Subtle Facial Expressions** | Biểu cảm khuôn mặt mức độ tinh tế / vi tế | Biểu cảm cường độ thấp, thoáng qua (như đau nhẹ, căng thẳng, do dự), khác với 6 cảm xúc cơ bản rõ rệt (*prototypical macro-emotions*). |
| **Action Units (AUs)** | Đơn vị hành động cơ mặt | Các chuyển động nguyên tử của từng nhóm cơ mặt trong hệ mã hóa FACS (ví dụ: nhướn đầu mày, nheo mí, kéo khóe môi). |
| **Structured Textual Prompts** | Câu nhắc văn bản có cấu trúc | Các cụm từ mô tả cố định từng chuyển động cơ mặt (46 cụm từ ngắn) thay cho câu nhắc chung chung kiểu *"a person with an expression of [CLS]"*. |
| **Subject-Agnostic Representation** | Biểu diễn không phụ thuộc chủ thể | Biểu diễn học chung trên tập người huấn luyện (source subjects), chưa tinh chỉnh riêng cho từng gương mặt mới. |
| **Test-Time Personalization / Adaptation (TTA)** | Cá nhân hóa / Thích ứng tại thời điểm suy luận | Tự điều chỉnh nhẹ một phần tham số ngay trên video chưa gán nhãn của **một người mới** lúc test, sau đó reset lại để không nhiễu sang người khác. |
| **AU Adapter ($\mathcal{A}_t$)** | Bộ thích ứng AU (phía văn bản) | Mạng MLP 2 lớp đặt ngay sau Text Encoder đóng băng của CLIP để tinh chỉnh vector câu nhắc AU cho sát bài toán biểu cảm. |
| **Gated Linear Unit (GLU)** | Khối tuyến tính có cổng | Cơ chế nhân cổng (*gating*) sau 1D-CNN giúp tự khuếch đại khung hình giàu thông tin chuyển động và đè khung hình trung tính/nhiễu. |
| **Entropy-Guided Temporal Window Selection** | Chọn cửa sổ thời gian dẫn hướng bằng Entropy | Trượt cửa sổ dài $L$ khung hình trên video, chọn đúng đoạn có **độ bất định (Shannon entropy) thấp nhất** — tức đoạn biểu cảm rõ và nhất quán nhất. |
| **Entropy Minimization ($\mathcal{L}_{\text{ent}}$)** | Tối thiểu hóa Entropy | Hàm mất mát không giám sát ép phân phối xác suất đầu ra sắc nét (tự tin hơn) bằng cách xoay nhẹ vector AU về phía video của chủ thể đích. |
| **WAR / UAR** | Độ hồi tưởng trung bình có trọng số / không trọng số | `WAR` = tổng độ chính xác (Accuracy); `UAR` = trung bình Recall từng lớp (phát hiện ngay việc đoán lệch về lớp đa số!). |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp từ PDF gốc

### 2.1. Đặt vấn đề & Động lực (Section 1 — tr. 1–3)
![Fig. 1 CLIP-AUTT Overview](./figures/01_clipautt_fig1_overview.png)

- Các mô hình Video ER dựa trên CLIP trước đây dùng **câu nhắc theo nhãn lớp tĩnh** (*"a person with an expression of [CLS]"*) hoặc dùng **LLM sinh mô tả dài**. Cách này vừa nhiễu, vừa tốn chi phí, lại bỏ sót các chuyển động cơ mặt cục bộ tạo nên biểu cảm tinh tế.
- Biểu cảm tinh tế có **quan hệ một–nhiều (*one-to-many*)** với AU: một trạng thái cảm xúc phát sinh từ tổ hợp nhiều AU, và **cùng một AU** (ví dụ nhướn mày AU01) ở người này là biểu hiện đau, còn ở người khác chỉ là trạng thái bình thường (*inter-subject variability*).
- Tác giả đề xuất 2 giai đoạn:
  1. **`CLIP-AU`:** Huấn luyện trên tập nguồn (*source subjects*) bằng 46 cụm từ AU + `AU Adapter` + `1D-CNN + GLU` (giữ nguyên CLIP đóng băng, **không cần nhãn AU gốc**).
  2. **`CLIP-AUTT`:** Tại lúc test trên người mới chưa từng thấy (*unseen target subject*), chọn cửa sổ thời gian có entropy thấp nhất rồi tối ưu nhẹ các vector AU bằng tối thiểu hóa entropy.

### 2.2. Giai đoạn 1 — `CLIP-AU`: Căn chỉnh Video–AU mức tinh tế (Section 3.1 — tr. 6–7)
![Fig. 2 CLIP-AU Architecture](./figures/01_clipautt_fig2_clip_au.png)

- **Đầu vào:** Video nguồn $X = \{I_t\}_{t=1}^{T} \in \mathbb{R}^{T \times H \times W \times 3}$ và tập $N = 46$ cụm mô tả AU $\{a_i\}_{i=1}^{N}$ (Supp. Table 1, tr. 22 — ví dụ `inner_eyebrows_raised`, `eyebrows_lowered_and_pulled_together`, `head_turn_left`, `eyes_look_down`...).
  - *Lưu ý kỹ thuật khi đọc kỹ Supp. Table 1:* Tác giả đánh số tuần tự `AU01..AU46` **không trùng mã FACS chuẩn** và gộp cả hướng đầu (`AU30–33`) cùng hướng nhìn mắt (`AU34–37`) vào danh sách 46 AU!
- Cả bộ mã hóa ảnh $\mathcal{E}_v$ và bộ mã hóa văn bản $\mathcal{E}_t$ của `CLIP ViT-B/32` đều **đóng băng hoàn toàn** (biểu tượng bông tuyết trên Fig. 2). Chỉ có **3 khối được huấn luyện** (biểu tượng ngọn lửa): `AU Adapter` $\mathcal{A}_t$ (MLP 2 lớp), `Temporal Module` (`1D-CNN + GLU + Pool`), và bộ phân loại cảm xúc $\mathcal{C}_{\text{MLP}}$ (MLP 2 lớp).

### 2.3. Giai đoạn 2 — `CLIP-AUTT`: Cá nhân hóa theo video tại Test-Time (Section 3.2 — tr. 7–10)
![Fig. 3 CLIP-AUTT Architecture](./figures/01_clipautt_fig3_clip_autt.png)

- Vì biểu cảm tinh tế thường xuất hiện từ từ rồi đạt đỉnh (*peak*) ở một đoạn ngắn giữa video, tác giả trượt cửa sổ dài $L$ khung hình (tối ưu $L=16$) tạo $M = T - L + 1$ đoạn $W_i$.
- Mỗi đoạn đi qua `Temporal Module` (đóng băng) $\to$ tính tương đồng cosine với $Z_{\text{au}}$ $\to$ qua $\mathcal{C}_{\text{MLP}}$ (đóng băng) $\to$ tính Shannon entropy $h_i$.
- Chọn đúng **1 cửa sổ tự tin nhất** $W_{i^*}$ (entropy thấp nhất) rồi chạy **10 bước gradient descent** với hàm mất mát $\mathcal{L}_{\text{ent}}$, **chỉ cập nhật trực tiếp phần AU Prompts / embeddings** (giữ đóng băng toàn bộ $\mathcal{E}_v, \mathcal{E}_t, \mathcal{A}_t$, Temporal Module và $\mathcal{C}_{\text{MLP}}$). Sau mỗi video/chủ thể thì **reset** lại trạng thái ban đầu.

### 2.4. Trực quan định tính Top-AU đối chiếu OpenFace (Section 4.3 — tr. 12–13)
![Fig. 4 CLIP-AUTT Qualitative AU](./figures/01_clipautt_fig4_qualitative.png)

- Vì 3 bộ dữ liệu (`BioVid`, `StressID`, `BAH`) không có nhãn AU thủ công, tác giả chạy thêm `OpenFace` để ước lượng AU bên ngoài rồi đối chiếu định tính Top-3 AU có trọng số cao nhất. Trên các mẫu minh họa của `BioVid` và `StressID`, `CLIP-AUTT` sau thích ứng cho tập Top-AU trùng khớp với OpenFace tốt hơn `CLIP-AU`.

---

## 3. Toàn bộ Công thức Toán học trong Bài báo (Eq. 1–13)

### Giai đoạn 1: `CLIP-AU`
- **Eq. (1) — Mã hóa từng khung hình bằng CLIP Image Encoder đóng băng:**
  $$\mathbf{v}_t = \mathcal{E}_v(I_t), \qquad V = [\mathbf{v}_1, \mathbf{v}_2, \dots, \mathbf{v}_T] \in \mathbb{R}^{T \times d}$$
  *(Trong đó $d=512$ với CLIP ViT-B/32, $\mathbf{v}_t$ là vector `[CLS]` toàn khung hình.)*

- **Eq. (2) — Mã hóa thời gian và gộp thành 1 vector video duy nhất:**
  $$\mathbf{z}_v = \text{Pool}\Big(\mathrm{GLU}\big(\mathcal{T}(V)\big)\Big) \in \mathbb{R}^{d}$$
  *(Đây chính là chỗ gộp `AvgPool` toàn bộ chuỗi $T$ frame thành 1 vector $\mathbf{z}_v$ trước khi so sánh với AU.)*

- **Eq. (3) — Mã hóa 46 cụm từ AU và tinh chỉnh qua AU Adapter:**
  $$\mathbf{z}_{\text{au}, i} = \mathcal{A}_t\big(\mathcal{E}_t(a_i)\big), \qquad Z_{\text{au}} = [\mathbf{z}_{\text{au}, 1}, \dots, \mathbf{z}_{\text{au}, N}] \in \mathbb{R}^{N \times d}$$

- **Eq. (4) — Tính vector tương đồng Cosine giữa video và từng AU:**
  $$z_{\text{sm}, i} = \frac{\mathbf{z}_v^\top \mathbf{z}_{\text{au}, i}}{\|\mathbf{z}_v\|\,\|\mathbf{z}_{\text{au}, i}\|}, \qquad \mathbf{z}_{\text{sm}} = [z_{\text{sm}, 1}, \dots, z_{\text{sm}, N}] \in \mathbb{R}^{N}$$

- **Eq. (5) — Hàm mất mát Cross-Entropy có giám sát trên nhãn cảm xúc:**
  $$\mathcal{L}_{\text{sup}} = -\frac{1}{M}\sum_{m=1}^{M}\sum_{c=1}^{C} y_{m,c}\log p_{m,c}, \qquad \mathbf{p}_m = \text{softmax}\big(\mathcal{C}_{\text{MLP}}(\mathbf{z}_{\text{sm}, m})\big)$$

### Giai đoạn 2: `CLIP-AUTT` (Test-Time Personalization)
- **Eq. (6) — Trích $M = T - L + 1$ cửa sổ trượt dài $L$ khung hình:**
  $$W_i = \{\mathbf{v}_t\}_{t=i}^{i+L-1}, \qquad i = 1, \dots, M$$

- **Eq. (7) — Biểu diễn thời gian của từng cửa sổ $W_i$:**
  $$\mathbf{z}_i = \text{Pool}\Big(\mathrm{GLU}\big(\mathcal{T}(W_i)\big)\Big) \in \mathbb{R}^{d}$$

- **Eq. (8) — Vector tương đồng AU của cửa sổ thứ $i$:**
  $$s_{i,k} = \frac{\mathbf{z}_i^\top \mathbf{z}_{\text{au}, k}}{\|\mathbf{z}_i\|\,\|\mathbf{z}_{\text{au}, k}\|}, \qquad \mathbf{s}_i = [s_{i,1}, \dots, s_{i,N}] \in \mathbb{R}^{N}$$

- **Eq. (9)–(10) — Phân phối xác suất & Shannon Entropy để chọn cửa sổ tối ưu $i^*$:**
  $$\mathbf{p}_i = \text{softmax}\big(\mathcal{C}_{\text{MLP}}(\mathbf{s}_i)\big), \qquad h_i = -\sum_{c=1}^{C} p_i(c)\log p_i(c), \qquad i^* = \arg\min_i h_i$$

- **Eq. (11)–(13) — Tinh chỉnh AU Prompt trên cửa sổ $W_{i^*}$ bằng Tối thiểu hóa Entropy:**
  $$\mathbf{z}_v = \text{Pool}\Big(\mathrm{GLU}\big(\mathcal{T}(W_{i^*})\big)\Big), \qquad z'_{\text{sm}, i} = \frac{\mathbf{z}_v^\top \mathbf{z}_{\text{au}, i}}{\|\mathbf{z}_v\|\,\|\mathbf{z}_{\text{au}, i}\|}, \qquad \mathcal{L}_{\text{ent}} = -\sum_{c=1}^{C} p(c|\mathbf{X})\log p(c|\mathbf{X})$$
  *(Phụ lục Mục 1 chứng minh gradient $\nabla_{\mathbf{z}_{\text{au},i}}\mathcal{L}_{\text{ent}} \propto (\sum_c p_c \mathbf{M}_{c,i} - \mathbf{M}_{y^*,i})\frac{\partial \cos(\mathbf{z}_v, \mathbf{z}_{\text{au},i})}{\partial \mathbf{z}_{\text{au},i}}$ sẽ kéo các AU ủng hộ lớp dự đoán $y^*$ lại gần $\mathbf{z}_v$ và đẩy AU đối lập ra xa.)*

---

## 4. Kết quả Thực nghiệm & Phản biện Lỗ hổng

| Phương pháp | BioVid (WAR / F1) | StressID (WAR / F1) | BAH (WAR / UAR / F1) | FERV39K (WAR / F1) |
| :--- | :---: | :---: | :---: | :---: |
| CLIP-ViT-B/32 Zero-shot | `50.0 / 33.3` | `60.4 / 34.8` | `39.5 / — / 28.1` | — |
| CLIP-ViT-B/32 Full Fine-tune | `69.7 / 66.6` | `67.0 / 44.5` | `60.4 / — / 39.8` | — |
| EmoCLIP (FG'24) | `67.7 / 63.4` | `63.5 / 35.9` | `56.2 / — / 36.5` | `41.5 / 36.6` |
| Exp-CLIP (WACV'25, LLM) | `70.2 / 66.7` | `63.1 / 44.5` | `62.2 / — / 38.5` | — |
| **CLIP-AU** | **`78.0 / 74.8`** | `66.5 / 58.5` | `68.3 / — / 40.3` | `47.3 / 41.4` |
| **CLIP-AUTT** | **`81.5 / 78.0`** | **`80.8 / 77.9`** | `69.8 / 50.2 / 41.1` | **`51.1 / 44.7`** |

### Các phát hiện thực nghiệm đáng kế thừa
1. **Cụm từ AU ngắn (`Phrase-level`) thắng mô tả câu dài (`Sentence-level`) rõ rệt** *(Supp. Table 7b)*: `78.0%` vs `73.2%` WAR (**+4.8%**).
2. **AU-only thắng cả Class Prompt lẫn ghép CP+AU** *(Supp. Fig. 2 & Table 4)*: thay 46 AU bằng 46 CP khiến TTA sập từ `80.8%` xuống `44.1%` trên StressID.
3. **1D-CNN + GLU ổn định hơn Transformer** cho biểu cảm tinh tế *(Supp. Sec. 3.1)*: Transformer nhẹ dễ overfit nhiễu ngắn hạn.

### 5 Lỗ hổng cốt lõi cần phản biện
1. **AvgPool sớm (Eq. 2)** trộn toàn bộ $T$ frame thành 1 vector $\mathbf{z}_v$ trước khi so AU $\to$ mất hoàn toàn diễn biến AU theo từng frame.
2. **Chỉ dùng `[CLS]` toàn ảnh trên `ViT-B/32`** $\to$ không có định vị patch cục bộ, không xuất được heatmap trên cơ mặt.
3. **Sụp đổ trên video webcam thực tế `BAH` (Supp. Table 4):** `UAR = 50.2%` (**9/10 chủ thể đúng `50.0%` — tương đương đoán ngẫu nhiên**), `F1 = 41.1%` vì tối ưu entropy mù trên biểu cảm mơ hồ gây *over-adaptation*.
4. **Không giám sát AU & không chống trôi nghĩa:** `AU Adapter` và `CLIP-AUTT` tự do xoay vector AU theo nhãn lớp, không có ràng buộc giữ đúng nghĩa AU gốc.
5. **Classifier $C_{\text{MLP}}$ phi tuyến (MLP 2 lớp)** $\to$ giảm tính minh bạch so với đầu tuyến tính thưa của CBM.

---

## 5. Source Code Tham chiếu PyTorch (Bám sát từng phương trình Eq. 1–13)

```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalModule(nn.Module):
    """Eq. (2) & (7): 1D-CNN + GLU + Average Pooling -> z_v in R^d."""

    def __init__(self, dim: int = 512, kernel_size: int = 3):
        super().__init__()
        # 1D-CNN xuất 2*dim để cấp cho Gated Linear Unit (GLU chia đôi kênh)
        self.conv1d = nn.Conv1d(dim, dim * 2, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, v_seq: torch.Tensor) -> torch.Tensor:
        # v_seq: (B, T, d) -> (B, d, T)
        x = self.conv1d(v_seq.transpose(1, 2))      # (B, 2d, T)
        x = F.glu(x, dim=1)                         # (B, d, T): lọc khung hình giàu chuyển động
        z_v = x.mean(dim=-1)                        # (B, d): AvgPool toàn chuỗi thời gian
        return z_v


class CLIP_AU(nn.Module):
    """Giai đoạn 1: CLIP-AU (Eq. 1 - Eq. 5).
    Giữ đóng băng CLIP visual/text encoders; chỉ train AU Adapter, TemporalModule, Classifier.
    """

    def __init__(self, dim: int = 512, num_aus: int = 46, num_classes: int = 2, hidden: int = 256):
        super().__init__()
        # Eq. (3): AU Adapter A_t (MLP 2 lớp)
        self.au_adapter = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )
        self.temporal = TemporalModule(dim=dim)
        # Eq. (5): Emotion classifier C_MLP (MLP 2 lớp)
        self.classifier = nn.Sequential(
            nn.Linear(num_aus, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def compute_au_similarity(self, z_v: torch.Tensor, z_au: torch.Tensor) -> torch.Tensor:
        # Eq. (4) & (8): Cosine similarity giữa z_v (B, d) và Z_au (N, d) -> (B, N)
        z_v_norm = F.normalize(z_v, dim=-1)
        z_au_norm = F.normalize(z_au, dim=-1)
        return z_v_norm @ z_au_norm.t()

    def forward(self, frame_embs: torch.Tensor, raw_au_text_embs: torch.Tensor):
        """
        frame_embs:       (B, T, d) đầu ra từ CLIP Image Encoder đóng băng E_v(I_t) [Eq. 1]
        raw_au_text_embs: (N, d)    đầu ra từ CLIP Text Encoder đóng băng E_t(a_i)
        """
        z_v = self.temporal(frame_embs)                           # (B, d) [Eq. 2]
        z_au = self.au_adapter(raw_au_text_embs)                  # (N, d) [Eq. 3]
        z_sm = self.compute_au_similarity(z_v, z_au)              # (B, N) [Eq. 4]
        logits = self.classifier(z_sm)                            # (B, C) [Eq. 5]
        return logits, z_sm, z_au


def clip_autt_personalize(
    model: CLIP_AU,
    video_frame_embs: torch.Tensor,   # (1, T, d) của 1 video chủ thể đích
    raw_au_text_embs: torch.Tensor,   # (N, d)
    window_len: int = 16,
    tta_steps: int = 10,
    lr: float = 1e-3,
):
    """Giai đoạn 2: CLIP-AUTT (Eq. 6 - Eq. 13).
    1) Chọn cửa sổ trượt L=16 có Shannon entropy thấp nhất.
    2) Đóng băng toàn bộ model, chỉ tối ưu trực tiếp z_au bằng Entropy Minimization.
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _, T, d = video_frame_embs.shape
    L = min(window_len, T)

    # Bước 1: Trượt cửa sổ W_i và tính entropy h_i [Eq. 6 - Eq. 10]
    with torch.no_grad():
        base_z_au = model.au_adapter(raw_au_text_embs)            # (N, d)
        windows = [video_frame_embs[:, i : i + L, :] for i in range(T - L + 1)]
        entropies = []
        for w in windows:
            z_i = model.temporal(w)                               # (1, d) [Eq. 7]
            s_i = model.compute_au_similarity(z_i, base_z_au)     # (1, N) [Eq. 8]
            p_i = F.softmax(model.classifier(s_i), dim=-1)        # (1, C) [Eq. 9]
            h_i = -(p_i * (p_i.clamp_min(1e-8)).log()).sum(dim=-1)  # [Eq. 10]
            entropies.append(h_i.item())

        best_idx = int(torch.tensor(entropies).argmin().item())
        best_window = windows[best_idx]                           # W_{i^*}
        z_v_star = model.temporal(best_window).detach()           # [Eq. 11]

    # Bước 2: Chỉ tối ưu bản sao của AU embeddings (reset sau mỗi video) [Eq. 12 - Eq. 13]
    adapted_z_au = base_z_au.detach().clone().requires_grad_(True)
    optimizer = torch.optim.AdamW([adapted_z_au], lr=lr, weight_decay=1e-4)

    for _ in range(tta_steps):
        optimizer.zero_grad()
        z_sm_prime = model.compute_au_similarity(z_v_star, adapted_z_au)  # [Eq. 12]
        probs = F.softmax(model.classifier(z_sm_prime), dim=-1)
        loss_ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()  # [Eq. 13]
        loss_ent.backward()
        optimizer.step()

    with torch.no_grad():
        final_sim = model.compute_au_similarity(z_v_star, adapted_z_au)
        final_probs = F.softmax(model.classifier(final_sim), dim=-1)
    return final_probs, final_sim, best_idx
```
