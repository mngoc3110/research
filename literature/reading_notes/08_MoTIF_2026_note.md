# Mổ xẻ chi tiết — `MoTIF` (Knab et al., NeurIPS 2026)

- **Tiêu đề gốc:** *Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification*
- **Dịch sát tiêu đề:** *Khái niệm trong Chuyển động: Mô hình Nút thắt Khái niệm theo Thời gian cho Phân loại Video có thể Giải thích*
- **Tác giả:** Patrick Knab, Sascha Marton, Philipp J. Schubert, Drago Guggiana, Christian Bartelt (Clausthal Univ. of Technology & Ramblr.ai Research).
- **File PDF gốc:** [32_MoTIF_Concepts_in_Motion_Temporal_CBM_Video_NeurIPS_2026.pdf](../papers/02_Chua_Doc/32_MoTIF_Concepts_in_Motion_Temporal_CBM_Video_NeurIPS_2026.pdf)
- **Source code chính thức của tác giả:** https://github.com/patrick-knab/MoTIF

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong bài báo |
| :--- | :--- | :--- |
| **Dense Temporal Feature Mixing** | Trộn đặc trưng thời gian dày đặc | Nhược điểm của Transformer chuẩn: ma trận chiếu $W_Q \in \mathbb{R}^{C \times C}$ trộn chéo mọi kênh khái niệm với nhau, khiến ta không còn quy kết được khái niệm nào gây ra quyết định. |
| **Per-Channel Temporal Self-Attention (Diagonal Attention)** | Tự chú ý thời gian theo từng kênh (Chú ý đường chéo) | Mỗi khái niệm $c$ chỉ có bộ hệ số vô hướng riêng $\theta_Q^{(c)}, \theta_K^{(c)}, \theta_V^{(c)}$ (depthwise $1\times 1$), chỉ tự chú ý dọc theo thời gian của chính nó, **không trộn chéo giữa các khái niệm**. |
| **Per-Concept Affine + Softplus** | Biến đổi tuyến tính riêng từng khái niệm + Softplus | Căn chỉnh biên độ ($\gamma_c$) và ngưỡng ($\delta_c$) riêng cho từng khái niệm rồi qua `Softplus` để đảm bảo kích hoạt luôn dương và khả vi mọi nơi. |
| **Log-Sum-Exp (LSE) Pooling** | Gộp Log-Sum-Exp theo thời gian | Phép gộp mượt xấp xỉ max-pooling theo nhiệt độ $\tau$, xử lý được video độ dài thay đổi và tự động sinh ra **trọng số tầm quan trọng từng thời điểm $\pi_t^{(k)}$**. |
| **3 Explanation Modes (Global / Local / Temporal Map)** | 3 góc nhìn giải thích (Toàn cục / Cục bộ / Bản đồ thời gian) | Cho biết (1) khái niệm nào quan trọng nhất cả video, (2) khái niệm nào bật ở cửa sổ $t$ nào, và (3) khung hình nào làm ngữ cảnh hỗ trợ cho khung hình nào. |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp

![MoTIF Fig. 2 Kiến trúc tổng thể MoTIF](./figures/06_motif_fig2_pipeline.png)

![MoTIF Fig. 4 Ví dụ 3 chế độ giải thích trên Breakfast và UCF101](./figures/06_motif_fig4_explanations.png)

- **Pipeline (Fig. 2):** Video chia thành $T$ cửa sổ thời gian $w_t$, mã hóa bằng backbone VLM đóng băng và tính tương đồng cosine với ngân hàng khái niệm $\mathcal{C}$ $\to$ thu được **ma trận kích hoạt $X \in \mathbb{R}^{T \times C}$** (mỗi cột $c$ là chuỗi diễn biến của 1 khái niệm duy nhất!).
- **Khối `MoTIF Transformer Block`:** Cộng mã hóa vị trí hình sin cố định (*sinusoidal positional encoding*) rồi áp dụng **Diagonal Attention** (tự chú ý riêng từng cột $c$, độ phức tạp $O(CT^2)$) $\to$ LayerNorm $\to$ Per-concept Affine + Softplus $\to$ Linear Head từng thời điểm $\ell_t = W_{\text{cls}} Z_{t,:}^\top + b$ $\to$ **LSE Pooling** ra dự đoán cả video $\hat{\ell}$.
- **Đánh đổi Chính xác – Giải thích (Sec. 3.2.1):** Trong khảo sát mù 400 mẫu (cùng đoán đúng 1 lớp), lời giải thích của **Diagonal Attention được ưa thích `67.3%` so với chỉ `17.3%` của Full Attention** (`15.4%` hòa), dù Full Attention có thể cao hơn tới `10.1%` điểm trên tập phụ thuộc tương tác phức tạp như `SSv2`.

---

## 3. Công thức Toán học Đầy đủ (Eq. 2–6)

- **Eq. (2)–(3) — Chiếu QKV theo từng kênh độc lập (Diagonal Attention, không trộn khái niệm):**
  $$Q_{:,c} = X_{:,c}\,\theta_Q^{(c)},\qquad K_{:,c} = X_{:,c}\,\theta_K^{(c)},\qquad V_{:,c} = X_{:,c}\,\theta_V^{(c)}$$
  $$W_{c,t,u} = \text{softmax}_u\big(Q_{t,c}\,K_{u,c}\big), \qquad X_{t,c}^{(L)} = \sum_{u=1}^{T} W_{c,t,u}\,V_{u,c}$$
- **Biến đổi Affine riêng từng khái niệm & Softplus:**
  $$Z_{t,c} = \text{Softplus}\big(\gamma_c X_{t,c}^{(L)} + \delta_c\big)$$
- **Eq. (4) — Log-Sum-Exp (LSE) Pooling cho video độ dài thay đổi (mặt nạ $m_t \in \{0, 1\}$):**
  $$\ell_t = W_{\text{cls}} Z_{t,:}^\top + b, \qquad \hat{c} = \tau \log\sum_{t=1}^{T} m_t e^{Z_{t,:}/\tau}, \qquad \hat{\ell} = \tau \log\sum_{t=1}^{T} m_t e^{\ell_t / \tau}$$
- **Eq. (5) — Hàm mất mát huấn luyện (CE + phạt thưa $\ell_1$ trọng số + phạt thưa kích hoạt):**
  $$\mathcal{L} = \text{CE}(\hat{\ell}, y) + \lambda_{\ell_1}\|W_{\text{cls}}\|_1 + \lambda_{\text{sparse}}\frac{1}{(\sum_t m_t)C}\sum_{t,c} m_t |Z_{t,c}|$$
- **Eq. (6) — Trọng số tầm quan trọng từng thời điểm & Quy kết khái niệm toàn cục:**
  $$c_t^{(k)} = Z_{t,:} \odot W_{\text{cls}, k, :}, \qquad \pi_t^{(k)} = \frac{m_t \exp(s_t^{(k)}/\tau)}{\sum_{u=1}^{T} m_u \exp(s_u^{(k)}/\tau)}, \qquad \bar{c}^{(k)} = \sum_{t=1}^{T}\pi_t^{(k)} c_t^{(k)}$$

---

## 4. Kết quả Thực nghiệm & Lỗ hổng Phản biện
- **Table 1 & Table 3:**
  - Trên `Breakfast Actions`, `MoTIF PE-G/14` đạt **87.5%**, bỏ xa `Global CBM` (`75.8%`, **+11.7 điểm**) và vượt cả 2 mô hình hộp đen `TSM` (`59.1%`), `NoFrame` (`62.0%`).
  - Trên benchmark tổng hợp kiểm tra thứ tự thời gian (*Table 3*), `MoTIF` đạt **87.0%** khi đúng thứ tự và rơi về **21.1%** khi tráo ngẫu nhiên khung hình (ngưỡng ngẫu nhiên `20%`), còn `Global CBM` đứng yên ở `35.5%` $\to$ chứng minh **MoTIF thật sự học được thứ tự thời gian**.
- **Lỗ hổng khi mang sang bài toán AU + Cảm xúc học tập:**
  1. Xây dựng cho nhận diện hành động tổng quát (`Breakfast`, `HMDB51`, `UCF101`, `SSv2`) với từ điển sinh bởi `Qwen 3 30B` / `GPT-5` — **chưa làm với AU cơ mặt** và vẫn dùng đặc trưng toàn khung hình của từng cửa sổ (chưa có patch-level AU).
  2. Không có vector khái niệm phần dư (`Res-CBM`) và không có kiểm soát rò rỉ kiểu `CIBM`.

---

## 5. Source Code PyTorch Tham chiếu (Diagonal Attention + Softplus + LSE Pooling — Eq. 2–6)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiagonalTemporalAttention(nn.Module):
    """Eq. (2)-(3): Per-channel temporal self-attention (KHÔNG trộn chéo giữa C khái niệm)."""

    def __init__(self, num_concepts: int):
        super().__init__()
        self.theta_q = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.theta_k = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.theta_v = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.norm = nn.LayerNorm(num_concepts)

    @staticmethod
    def sinusoidal_pe(T: int, C: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(T, device=device).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, C, 2, device=device).float() * (-math.log(10000.0) / max(C, 2)))
        pe = torch.zeros(T, C, device=device)
        pe[:, 0::2] = torch.sin(pos * div[: (C + 1) // 2])
        if C > 1:
            pe[:, 1::2] = torch.cos(pos * div[: C // 2])
        return pe.unsqueeze(0)

    def forward(self, X: torch.Tensor, mask: torch.Tensor | None = None):
        # X: (B, T, C) ma trận kích hoạt concept theo thời gian
        B, T, C = X.shape
        X_pos = X + self.sinusoidal_pe(T, C, X.device)
        Q = X_pos * self.theta_q                               # Eq. (2): (B, T, C)
        K = X_pos * self.theta_k
        V = X_pos * self.theta_v

        # Tính bản đồ chú ý (B, C, T, T) độc lập cho từng khái niệm c
        scores = torch.einsum("btc,buc->bctu", Q, K)
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, None, :] == 0, -1e9)
        attn = F.softmax(scores, dim=-1)                       # W_{c,t,u} in R^{B x C x T x T}
        out = torch.einsum("bctu,buc->btc", attn, V)           # (B, T, C)
        return self.norm(out), attn


class MoTIFModel(nn.Module):
    """Eq. (2) - Eq. (6): Diagonal Attention + Per-Concept Affine/Softplus + LSE Pooling."""

    def __init__(self, num_concepts: int, num_classes: int, tau: float = 0.5):
        super().__init__()
        self.tau = tau
        self.attn = DiagonalTemporalAttention(num_concepts)
        self.gamma = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.delta = nn.Parameter(torch.zeros(1, 1, num_concepts))
        self.cls_head = nn.Linear(num_concepts, num_classes)

    def forward(self, X: torch.Tensor, mask: torch.Tensor | None = None):
        B, T, C = X.shape
        if mask is None:
            mask = torch.ones(B, T, device=X.device)
        h, attn_map = self.attn(X, mask)
        Z = F.softplus(self.gamma * h + self.delta)            # (B, T, C) >= 0
        logits_t = self.cls_head(Z)                            # (B, T, K)

        # Eq. (4): Log-Sum-Exp pooling có mặt nạ theo thời gian
        masked_logits = logits_t / self.tau + (mask.unsqueeze(-1).clamp_min(1e-8).log())
        video_logits = self.tau * torch.logsumexp(masked_logits, dim=1)  # (B, K)
        return video_logits, logits_t, Z, attn_map

    def loss(self, video_logits, y, Z, mask, lam_l1=1e-4, lam_sp=1e-4):
        """Eq. (5): CE + L1 trên W_cls + L1 trên kích hoạt Z."""
        ce = F.cross_entropy(video_logits, y)
        l1_w = self.cls_head.weight.abs().sum()
        denom = (mask.sum() * Z.size(-1)).clamp_min(1.0)
        l1_z = (mask.unsqueeze(-1) * Z.abs()).sum() / denom
        return ce + lam_l1 * l1_w + lam_sp * l1_z
```
