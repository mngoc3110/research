# Mổ xẻ chi tiết — `CIBM` (Galliamov et al., ICLR 2026)

- **Tiêu đề gốc:** *Concepts' Information Bottleneck Models*
- **Dịch sát tiêu đề:** *Mô hình Nút thắt Thông tin cho Khái niệm*
- **Tác giả:** Karim Galliamov, Syed M Ahsan Kazmi, Adil Khan, Adín Ramírez Rivera (Univ. of Amsterdam, UWE, Hull, Univ. of Oslo).
- **File PDF gốc:** [31_CIBM_Concepts_Information_Bottleneck_ICLR_2026.pdf](../papers/02_Chua_Doc/31_CIBM_Concepts_Information_Bottleneck_ICLR_2026.pdf)

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong bài báo |
| :--- | :--- | :--- |
| **Concept Leakage** | Rò rỉ khái niệm | Hiện tượng vector kích hoạt khái niệm $C$ mã hóa lén thông tin thừa/nhiễu từ ảnh đầu vào $X$ (ngoài ngữ nghĩa khái niệm thật), làm hỏng tính trung thực và hiệu quả can thiệp. |
| **Information Bottleneck (IB)** | Nguyên lý Nút thắt Thông tin | Ép biểu diễn trung gian nén tối đa thông tin từ đầu vào ($\downarrow I(X; C)$) đồng thời bảo toàn tối đa thông tin cần để đoán nhãn ($\uparrow I(C; Y)$). |
| **Minimal-Sufficient Representation** | Biểu diễn tối thiểu–đủ | Gọn nhất có thể về thông tin đầu vào nhưng vừa đủ để dự đoán chính xác nhãn đích. |
| **IBB / IBE** | Biến thể Cận biến phân / Biến thể Ước lượng MI | 2 dạng hàm điều chuẩn cắm-là-chạy (*plug-and-play*): `IBB` biến đổi thành hiệu entropy; `IBE` giữ nguyên ước lượng tường minh $I(X; C)$ giúp kiểm soát rò rỉ chặt hơn. |
| **OIS / NIS (Oracle / Niche Impurity Score)** | Điểm tạp chất khái niệm (cục bộ / phân tán) | Hai chỉ số định lượng mức độ **rò rỉ khái niệm** (*càng thấp càng sạch*): `OIS` đo tạp chất trong từng khái niệm lẻ, `NIS` đo tạp chất rải rác trên toàn tập khái niệm. |
| **Test-Time Intervention (TTI)** | Can thiệp khái niệm tại lúc kiểm thử | Người dùng ghi đè giá trị khái niệm dự đoán sai bằng giá trị đúng lúc test; CBM trung thực phải tăng độ chính xác **đơn điệu** khi số nhóm khái niệm được sửa tăng lên. |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp

![CIBM Fig. 1 & Fig. 2 Pipeline và đồ thị xác suất biến phân](./figures/05_cibm_fig1_2_pipeline.png)

![CIBM Fig. 3 Đường cong can thiệp Test-Time Intervention trên CUB và AwA2](./figures/05_cibm_fig3_tti.png)

- **Điểm đột phá cốt lõi (Fig. 1 & Fig. 2):** Các phương pháp IB cũ chỉ nén $I(X; Z)$ trên không gian ẩn chung $Z$ — điều này vẫn để hở đường rò rỉ khi ánh xạ $Z \to C$. `CIBM` áp đặt ràng buộc **trực tiếp lên tầng khái niệm $C$**: tối đa hóa $I(Z; C) + I(C; Y)$ đồng thời phạt trực tiếp $-\beta I(X; C)$.
- **Tính chất cắm-là-chạy (*architecture-agnostic*):** Không cần sửa kiến trúc, không cần nhánh phụ hay nhãn bổ sung — chỉ cộng thêm thành phần điều chuẩn `IBB` hoặc `IBE` vào hàm mất mát của 6 họ CBM (`Hard/Soft Joint/Independent CBM`, `ProbCBM`, `IntCEM`, `AR-CBM`).
- **Hiệu quả trên can thiệp (Fig. 3):** Trên `AwA2`, `CBM (SJ)` không điều chuẩn bị **tụt sâu ở giữa đường cong can thiệp** do rò rỉ khái niệm; sau khi thêm `IBB`/`IBE`, độ chính xác tăng mượt và đơn điệu tới gần `1.0`.

---

## 3. Công thức Toán học Đầy đủ (Eq. 1–6)

- **Eq. (1)–(2) — Mục tiêu Information Bottleneck đặt trực tiếp trên tầng khái niệm $C$:**
  $$\mathcal{L}_{\text{CIB}} = I(Z; C) + I(C; Y) - \beta I(X; Z) \;\longrightarrow\; \mathcal{L}_{\text{CIBM}} = I(Z; C) + I(C; Y) - \beta I(X; C)$$
- **Eq. (3)–(4) — Biến thể 1: `IBB` (Bounded CIB — cận dưới biến phân theo Entropy):**
  $$\mathcal{L}_{\text{S-CIBM}} = \mathbb{E}_{p(c)}\big[H(p(y|c), q(y|c))\big] - (1 - \beta)\,\mathbb{E}_{p(z)}\Big[H\big(p(c|z)\big) - H\big(p(c|z), q(c|z)\big)\Big]$$
- **Eq. (5)–(6) — Biến thể 2: `IBE` (Estimator-based CIB — giữ tường minh $I(X; C)$):**
  $$\mathcal{L}_{\text{E-CIB}} = \mathbb{E}_{p(c)}\big[H(p(y|c), q(y|c))\big] + \mathbb{E}_{p(z)}\big[H(p(c|z), q(c|z))\big] - \beta\big(\rho - I(X; C)\big)$$

---

## 4. Kết quả Thực nghiệm & Lỗ hổng Phản biện
- **Table 1 & Table 2 (`CUB`, `AwA2`, `aPY`, 5 lần chạy):**
  - Giảm rò rỉ cực mạnh trên `CUB`: `CBM (SJ)` giảm **OIS từ `4.69 → 2.00`** (`NIS: 66.25 → 62.31`); `IntCEM` giảm **OIS từ `8.74 → 6.07`**.
  - Đồng thời **tăng độ chính xác phân loại**: trên `CUB`, `CBM (HI)` tăng **`64.4% → 69.1%`**, `ProbCBM` tăng **`71.8% → 74.1%`**; trên `aPY`, `CBM (SJ)` tăng **`79.7% → 86.0%`** và `AR-CBM + IBE` đạt **`87.9%`** (vượt cả Black-box `86.6%`!).
- **Lưu ý phản biện cho thiết kế của bạn:**
  1. `CIBM` trong bài gốc đánh giá trên các bộ có **nhãn khái niệm thật** (`CUB`, `AwA2`, `aPY`) để tính $H(p(c|z), q(c|z))$. Với dữ liệu học tập không có nhãn AU tay, ta phải thay $p(c|z)$ bằng nhãn giả yếu từ OpenFace hoặc áp dụng dạng variational IB ($\text{KL}(q(c|z)\,\|\,r(c))$) trên các vector khái niệm.
  2. `CIBM` chỉ cung cấp **Information Bottleneck** — **không có ràng buộc trực giao** (ràng buộc trực giao giữa residual và AU neo là phần mở rộng của bạn!).

---

## 5. Source Code PyTorch Tham chiếu (Plug-in `IBB` & `IBE` Regularizers — Eq. 2–6)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VariationalConceptHead(nn.Module):
    """Ánh xạ đặc trưng ẩn z -> phân phối khái niệm q(c|z) (hỗ trợ cả Bernoulli hoặc Gaussian VIB)."""

    def __init__(self, d_in: int, num_concepts: int):
        super().__init__()
        self.mu_head = nn.Linear(d_in, num_concepts)
        self.logvar_head = nn.Linear(d_in, num_concepts)

    def forward(self, z: torch.Tensor):
        mu = self.mu_head(z)
        logvar = self.logvar_head(z).clamp(-6.0, 2.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            c = mu + std * torch.randn_like(std)
        else:
            c = mu
        # Cận trên biến phân của I(X; C) ~ KL(N(mu, var) || N(0, I))
        kl_xc = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        return c, kl_xc


def cibm_ibb_loss(
    y_logits: torch.Tensor,    # (B, K) đầu ra q(y|c)
    y_true: torch.Tensor,      # (B,)
    c_logits: torch.Tensor,    # (B, M) đầu ra q(c|z)
    c_true: torch.Tensor,      # (B, M) nhãn khái niệm (hoặc nhãn giả OpenFace)
    beta: float = 0.1,
):
    """Eq. (3)-(4): Bounded CIB (IBB) dùng trực tiếp trên bài toán khái niệm nhị phân/mềm."""
    loss_y = F.cross_entropy(y_logits, y_true)
    loss_c = F.binary_cross_entropy_with_logits(c_logits, c_true.float())
    # H(q(c|z)) xấp xỉ entropy phân phối khái niệm dự đoán
    probs = torch.sigmoid(c_logits).clamp(1e-6, 1.0 - 1e-6)
    ent_c = -(probs * probs.log() + (1.0 - probs) * (1.0 - probs).log()).mean()
    # Eq. (4): tối thiểu hóa CE(y) + (1 - beta) * (CE(c) - H(c))
    return loss_y + (1.0 - beta) * (loss_c - ent_c)


def cibm_ibe_loss(
    y_logits: torch.Tensor,
    y_true: torch.Tensor,
    kl_xc: torch.Tensor,       # Ước lượng / cận trên I(X; C)
    c_logits: torch.Tensor | None = None,
    c_true: torch.Tensor | None = None,
    beta: float = 1e-2,
):
    """Eq. (6): Estimator-based CIB (IBE) — phạt trực tiếp I(X; C) để giảm rò rỉ."""
    loss = F.cross_entropy(y_logits, y_true) + beta * kl_xc
    if c_logits is not None and c_true is not None:
        loss = loss + F.binary_cross_entropy_with_logits(c_logits, c_true.float())
    return loss
```
