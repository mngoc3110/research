# Mổ xẻ chi tiết — `CPL` (Zhang et al., AAAI 2024)

- **Tiêu đề gốc:** *Concept-Guided Prompt Learning for Generalization in Vision-Language Models*
- **Dịch sát tiêu đề:** *Học câu nhắc dẫn hướng bằng khái niệm để tổng quát hóa trong các mô hình Thị giác – Ngôn ngữ*
- **Tác giả:** Yi Zhang, Ce Zhang, Ke Yu, Yushun Tang, Zhihai He (HIT, SUSTech, CMU, Pengcheng Lab).
- **File PDF gốc:** [10_CPL_Concept-Guided_Prompt_Learning_AAAI_2024.pdf](../papers/01_Da_Doc/10_CPL_Concept-Guided_Prompt_Learning_AAAI_2024.pdf)

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong bài báo |
| :--- | :--- | :--- |
| **Base-to-Novel Generalization** | Tổng quát hóa từ lớp gốc sang lớp mới | Huấn luyện trên tập lớp đã thấy (*base*), kiểm thử zero-shot trên tập lớp hoàn toàn mới (*novel*). |
| **Visual Concept Cache** | Bộ nhớ đệm khái niệm thị giác | Bảng tra `key–value`: lưu vector ảnh khớp nhất từ tập train làm `key` và từ mô tả khái niệm (từ danh sách 2.000 từ) làm `value`. |
| **Multi-Level Visual Features ($\hat{E}(x)$)** | Đặc trưng thị giác đa mức | Nối đặc trưng đã Global Average Pooling từ tất cả các tầng $1 \dots Q$ của CLIP Visual Encoder (tầng nông bắt màu/cạnh, tầng sâu bắt ngữ nghĩa lớp). |
| **Projector ($P$)** | Bộ chiếu Thị giác $\to$ Ngôn ngữ | Một Transformer Decoder dùng Cross-Attention đưa ngữ cảnh thị giác đa mức $\hat{E}(x)$ sang tinh chỉnh đặc trưng văn bản $f_t$. |
| **Task Adapter ($A$)** | Bộ thích ứng tác vụ | Ma trận học được $A$ cộng phần dư trực tiếp lên vector phân loại văn bản để tách tri thức tiền huấn luyện khỏi tri thức tác vụ mới. |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp

![CPL Fig. 2 So sánh CoOp, CoCoOp, TaskRes và CPL](./figures/01_cpl_fig2_compare.png)

![CPL Fig. 3 Kiến trúc tổng thể CPL](./figures/01_cpl_fig3_overview.png)

- **Động lực:** `CoOp` và `CoCoOp` chỉnh trực tiếp vector prompt đầu vào của Text Encoder làm hư hại tri thức tiền huấn luyện và chỉ chiếu 1 đặc trưng toàn cục duy nhất, bỏ quên các khái niệm thị giác bậc thấp (màu sắc, hình dạng, chất liệu, kích thước) có khả năng chuyển giao mạnh sang miền mới.
- **3 bước của `CPL` (Fig. 3):**
  1. **(a) Dựng Visual Concept Cache:** Chuẩn bị từ điển tĩnh $\Psi_t$ gồm **2.000 mô tả thị giác phổ biến** (màu sắc, chất liệu, kích thước, hình dạng) gắn vào mẫu `"The photo is ..."`, mã hóa qua $\mathcal{E}_t$; tìm ảnh khớp nhất trong tập train làm `key` và từ khái niệm làm `value`.
  2. **(b) Truy xuất Concept-Guided Prompt:** Với ảnh đầu vào $x$, lấy Top-$K$ `key` gần nhất theo cosine để ghép chuỗi `"A {concepts} photo of a {class}"`.
  3. **(c) Tinh chỉnh bằng Projector đa tầng + Task Adapter:** Giữ đóng băng cả hai encoder CLIP, chỉ học Transformer Decoder `Projector` $P$ và ma trận `Task Adapter` $A$ với hệ số phần dư $\alpha, \beta$ khởi tạo cực nhỏ ($10^{-4}$).

---

## 3. Công thức Toán học Đầy đủ (Eq. 1–5)

- **Eq. (1) — Sinh ngữ cảnh thị giác đa mức qua Transformer Decoder $P$:**
  $$\hat{E}(x) = [\hat{E}_v^1(x); \dots; \hat{E}_v^Q(x)], \qquad f_{tv} = P\big(f_t,\; \hat{E}(x)\big)$$
- **Eq. (2) — Tinh chỉnh đặc trưng văn bản bằng kết nối phần dư ($\alpha, \beta$ init $10^{-4}$):**
  $$\tilde{f}_t = f_t + \alpha f_{tv} + \beta A$$
- **Eq. (3)–(5) — Xác suất dự đoán & Cross-Entropy Loss:**
  $$p(y = i \mid x) = \frac{\exp(\text{sim}(\tilde{f}_t^i, f_v)/\tau)}{\sum_{j=1}^{K}\exp(\text{sim}(\tilde{f}_t^j, f_v)/\tau)}, \qquad \mathcal{L}_{ce} = -\mathbb{E}_{(x,y)\in D_{tr}}\sum_{k=1}^{Y_{tr}} y_k \log p(y_k \mid x)$$

---

## 4. Kết quả Thực nghiệm & Lỗ hổng Phản biện
- **Điểm mạnh (Table 1a, trung bình 11 bộ dữ liệu Base-to-Novel):** `CPL` đạt **84.38% Base / 78.03% Novel / 81.08% HM**, vượt xa `CoOp` (**82.69% / 63.22% / 71.66%**) và `MaPLe` (**82.28% / 75.14% / 78.55%**).
- **Lỗ hổng phản biện cho bài toán của bạn:**
  1. Từ điển tĩnh **2.000 từ chung chung** (*materials, colors, shapes, sizes*) không mô tả được AU cơ mặt hay hành vi học tập.
  2. Ghép chuỗi văn bản tĩnh `"The photo is ..."` chỉ chạy trên **ảnh tĩnh**, không có mô hình hóa chuỗi thời gian video.
  3. Dùng **Global Average Pooling** ở từng tầng nên mất định vị không gian cục bộ của từng vùng cơ mặt.

---

## 5. Source Code PyTorch Tham chiếu (Bám sát Eq. 1–4)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class CPLModule(nn.Module):
    """Concept-Guided Prompt Learning (Eq. 1 - Eq. 4)."""

    def __init__(self, dim: int = 512, num_classes: int = 10, num_heads: int = 8):
        super().__init__()
        # Projector P: Transformer Decoder đưa multi-level visual context sang không gian text
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=num_heads, batch_first=True
        )
        self.projector = nn.TransformerDecoder(decoder_layer, num_layers=1)
        # Task Adapter A học riêng cho từng lớp
        self.task_adapter = nn.Parameter(torch.zeros(num_classes, dim))
        # Hệ số residual khởi tạo siêu nhỏ (1e-4) giữ tri thức tiền huấn luyện
        self.alpha = nn.Parameter(torch.tensor(1e-4))
        self.beta = nn.Parameter(torch.tensor(1e-4))

    def forward(self, f_v: torch.Tensor, multi_level_v: torch.Tensor, f_t: torch.Tensor, tau: float = 0.01):
        """
        f_v:           (B, d)       đặc trưng ảnh toàn cục CLIP E_v(x)
        multi_level_v: (B, Q, d)    đặc trưng đa tầng [E_v^1(x); ...; E_v^Q(x)]
        f_t:           (B, K, d)    đặc trưng text của concept-guided prompt cho K lớp
        """
        f_tv = self.projector(tgt=f_t, memory=multi_level_v)              # Eq. (1): (B, K, d)
        f_t_refined = f_t + self.alpha * f_tv + self.beta * self.task_adapter.unsqueeze(0)  # Eq. (2)

        f_v_norm = F.normalize(f_v, dim=-1).unsqueeze(1)                  # (B, 1, d)
        f_t_norm = F.normalize(f_t_refined, dim=-1)                       # (B, K, d)
        logits = (f_v_norm * f_t_norm).sum(dim=-1) / tau                  # Eq. (3): (B, K)
        return logits
```
