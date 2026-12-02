# Mổ xẻ chi tiết — `PromptSpLiCE` (Kamiya et al., arXiv:2608.24142v1, 08/2026)

- **Tiêu đề gốc:** *What Does Prompt Learning Change? A Natural-Language Concept Analysis of Vision-Language Models*
- **Dịch sát tiêu đề:** *Học câu nhắc thực sự thay đổi điều gì? Phân tích khái niệm ngôn ngữ tự nhiên cho các mô hình Thị giác – Ngôn ngữ*
- **Tác giả:** Ryo Kamiya, Hiroshi Kera, Kazuhiko Kawamoto (Chiba University, Japan).
- **File PDF gốc:** [44_PromptSpLiCE_Concept_Analysis_Prompt_Learning_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/44_PromptSpLiCE_Concept_Analysis_Prompt_Learning_2026.pdf)

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong bài báo |
| :--- | :--- | :--- |
| **Post-hoc Concept Decomposition** | Phân giải khái niệm hậu kiểm | Đứng bên ngoài mô hình đã huấn luyện xong (như CoOp), chiếu vector prompt lên từ điển ngôn ngữ cố định để đọc lại nó đã biến đổi thành khái niệm gì. |
| **Anisotropy** | Tính dị hướng (của không gian embedding) | Các vector văn bản của CLIP tụm lại theo một phương chung $\mu$; phải trừ trung bình $\mu$ và chuẩn hóa trước khi phân giải để tránh phương chung lấn át. |
| **Nonnegative Sparse Linear Combination (Lasso)** | Tổ hợp tuyến tính thưa không âm | Biểu diễn vector prompt $\tilde{z} \approx \tilde{C}w$ với $w \ge 0$ và phạt $\ell_1$ ($\lambda\|w\|_1$) để chỉ giữ vài từ giải thích chính. |
| **High$\to$High / High$\to$Low / Low$\to$High** | Nhóm chuyển hạng khái niệm | Đo xem Top-10 khái niệm ban đầu còn giữ được trong Top-10 sau khi học CoOp hay rơi xuống dưới hạng 100, và từ lạ nào nhảy vọt vào Top-10. |
| **Orthogonal Tangent Projection ($I - z_i z_i^\top$)** | Phép chiếu lên không gian tiếp tuyến trực giao | Chiếu hướng khái niệm $\tilde{c}_j$ vuông góc với prompt hiện tại $z_i$ để giải thích về mặt hình học tại sao các từ khác prompt ban đầu lại có độ nhạy gradient lớn hơn. |
| **Jensen–Shannon (JS) Divergence** | Độ phân kỳ Jensen–Shannon | Đo mức độ thay đổi phân phối trọng số khái niệm giữa trước (CLIP gốc) và sau khi học CoOp. |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp

![PromptSpLiCE Fig. 1 Trực giác hình học về sự trôi khái niệm](./figures/02_promptsplice_fig1_geom.png)

![PromptSpLiCE Table 1 Thống kê chuyển hạng khái niệm trên 11 tập dữ liệu](./figures/02_promptsplice_fig4_drift.png)

- **Vấn đề nghiên cứu:** `CoOp` tối ưu prompt thành chuỗi vector liên tục $z' = (0.29, 0.21, \dots)$ khiến con người không thể biết prompt đã dịch chuyển sang ngữ nghĩa gì.
- **Cách làm:** Xây từ điển $M = 10.000$ từ phổ biến nhất từ chú thích `LAION-400M`, trừ vector trung bình $\mu$ để khử tính dị hướng, rồi giải bài toán **Nonnegative Lasso** bằng thuật toán ADMM ($\lambda = 0.01$) cho cả prompt **trước** và **sau** khi học `CoOp` (RN50, 16-shot) trên **11 bộ dữ liệu**.
- **Phát hiện chấn động (Table 1):**
  - Trung bình trên 11 bộ dữ liệu, **chỉ còn `1.6 / 10` khái niệm Top-10 ban đầu giữ được vị trí Top-10** sau khi học CoOp; **`6.8` từ rơi tụt xuống dưới hạng 100**, và **`6.8` từ lạ nhảy từ dưới hạng 100 lên Top-10**!
  - Trên `EuroSAT` (lớp *"Annual Crop Land"*), chỉ còn **`0.3 / 10`** khái niệm giữ hạng: các từ đúng nghĩa như `farmland`, `crops` rơi dưới hạng 100, còn các từ vô nghĩa với ảnh vệ tinh như `defend`, `baseman` lại vọt lên Top-10!
  - Mức thay đổi hồ sơ khái niệm (JS divergence) tương quan thuận với độ tăng Accuracy của CoOp ($r = 0.64, p = 0.035$) — nghĩa là **càng cố ép CoOp tăng điểm thì ngữ nghĩa prompt càng trôi xa khỏi ngôn ngữ tự nhiên**.

---

## 3. Công thức Toán học Đầy đủ (Eq. 1–16)

- **Eq. (1)–(4) — Khử dị hướng (Centering & Normalization) cho từ điển $C \in \mathbb{R}^{D \times M}$ và prompt $z$:**
  $$\mu = \frac{1}{M}\sum_{j=1}^{M} c_j, \qquad \tilde{c}_j = \frac{c_j - \mu}{\|c_j - \mu\|_2}, \qquad \tilde{z} = \frac{z - \mu}{\|z - \mu\|_2}$$
- **Eq. (5) & (7) — Ước lượng hệ số khái niệm thưa không âm (Nonnegative Lasso) và tái tạo:**
  $$w^* = \arg\min_{w \ge 0}\;\frac{1}{2}\|\tilde{C}w - \tilde{z}\|_2^2 + \lambda\|w\|_1, \qquad z \approx \frac{\tilde{C}w^* + \mu}{\|\tilde{C}w^* + \mu\|_2}$$
- **Eq. (13)–(14) — Độ nhạy gradient cục bộ trong tọa độ khái niệm (giải thích hình học sự trôi nghĩa):**
  $$\frac{\partial \mathcal{L}}{\partial w_{ij}} = \frac{p_i - t_i}{\tau \|u_i\|_2}\, f^\top \big(I - z_i z_i^\top\big)\tilde{c}_j = \frac{p_i - t_i}{\tau \|u_i\|_2}\big(f^\top \tilde{c}_j - s_i z_i^\top \tilde{c}_j\big)$$
  *(Nếu khái niệm $\tilde{c}_j$ gần song song với prompt gốc $z_i$ thì phép chiếu vuông góc $(I - z_i z_i^\top)\tilde{c}_j \approx 0$ nên ít đổi; ngược lại các từ nằm lệch hướng prompt nhưng trùng hướng ảnh $f$ có độ nhạy lớn nên bị kéo vọt lên!)*
- **Eq. (16) — Độ phân kỳ Jensen–Shannon đo độ trôi hồ sơ khái niệm:**
  $$\text{JS}(P \| Q) = \frac{1}{2}\text{KL}(P \| M) + \frac{1}{2}\text{KL}(Q \| M), \qquad M = \frac{1}{2}(P + Q)$$

---

## 4. Ý nghĩa cho Luận văn & Giới hạn của Bài báo
- **Bằng chứng đanh thép nhất để BỎ `CoOp`:** Chứng minh trực tiếp bằng số liệu trên 11 tập dữ liệu rằng tối ưu soft prompt kiểu `CoOp` phá vỡ hoàn toàn tính diễn giải ngôn ngữ (`1.6/10` khái niệm sống sót).
- **Giới hạn tự thừa nhận của tác giả:** Ở $\lambda = 0.01$ để đạt cosine tái tạo `0.98`, mỗi prompt cần tới **~450 hệ số khác 0** (vẫn quá dài cho giải thích ngắn gọn); và từ điển `LAION-400M` chứa nhiều từ sai chính tả/nhiễu, thiếu từ chuyên ngành.

---

## 5. Source Code PyTorch Tham chiếu (Phân giải PromptSpLiCE — Eq. 1–7 & 16)

```python
import torch
import torch.nn.functional as F


def prompt_splice_decompose(
    z: torch.Tensor,          # (D,) vector prompt embedding cần phân tích
    C: torch.Tensor,          # (D, M) từ điển M concept embeddings từ CLIP Text Encoder
    lam: float = 0.01,
    steps: int = 400,
    lr: float = 0.05,
):
    """Phân giải Nonnegative Lasso của PromptSpLiCE (Eq. 1 - Eq. 7) bằng Proximal Gradient (ISTA)."""
    # Eq. (2)-(4): Centering & L2-normalizing để khử tính dị hướng CLIP
    mu = C.mean(dim=1, keepdim=True)                                # (D, 1)
    C_tilde = F.normalize(C - mu, dim=0)                            # (D, M)
    z_tilde = F.normalize(z.unsqueeze(1) - mu, dim=0).squeeze(1)    # (D,)

    # Eq. (5): min_{w >= 0} 0.5 ||C_tilde w - z_tilde||_2^2 + lam ||w||_1
    w = torch.zeros(C.size(1), device=z.device)
    for _ in range(steps):
        grad = C_tilde.t() @ (C_tilde @ w - z_tilde)                # gradient của 0.5 ||Cw - z||^2
        w = torch.clamp(w - lr * (grad + lam), min=0.0)             # soft-thresholding + ràng buộc w >= 0

    # Eq. (7) & (15): Tái tạo hướng và tính cosine fidelity
    recon = F.normalize(C_tilde @ w + mu.squeeze(1), dim=0)
    cos_fid = F.cosine_similarity(F.normalize(z, dim=0), recon, dim=0).item()
    return w, recon, cos_fid


def js_divergence(w_before: torch.Tensor, w_after: torch.Tensor, eps: float = 1e-8) -> float:
    """Eq. (16): Đo độ dịch chuyển phân phối khái niệm trước và sau prompt learning."""
    P = (w_before + eps) / (w_before.sum() + eps * w_before.numel())
    Q = (w_after + eps) / (w_after.sum() + eps * w_after.numel())
    M = 0.5 * (P + Q)
    kl_pm = (P * (P / M).log()).sum()
    kl_qm = (Q * (Q / M).log()).sum()
    return (0.5 * (kl_pm + kl_qm)).item()
```
