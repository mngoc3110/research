# Mổ xẻ chi tiết — `Res-CBM` (Shang et al., CVPR 2024)

- **Tiêu đề gốc:** *Incremental Residual Concept Bottleneck Models*
- **Dịch sát tiêu đề:** *Mô hình Nút thắt Khái niệm Phần dư Tăng tiến*
- **Tác giả:** Chenming Shang, Shiji Zhou, Hengyuan Zhang, Xinzhe Ni, Yujiu Yang, Yuwang Wang (Tsinghua University & Shanghai AI Laboratory).
- **File PDF gốc:** [47_Res-CBM_Incremental_Residual_CBM_CVPR_2024.pdf](../papers/03_Moi_Bo_Sung_Survey/47_Res-CBM_Incremental_Residual_CBM_CVPR_2024.pdf)
- **Source code chính thức của tác giả:** https://github.com/HelloSCM/Res-CBM

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong bài báo |
| :--- | :--- | :--- |
| **Purity / Precision / Completeness** | Độ thuần khiết / Độ chính xác / Độ đầy đủ | 3 tiêu chuẩn vàng của ngân hàng khái niệm: nguyên tử đơn giản (*purity*), CLIP & người đều hiểu đúng (*precision*), và không bỏ sót thông tin thị giác quan trọng (*completeness*). |
| **Candidate Concept Bank ($W^*$)** | Ngân hàng khái niệm ứng viên | Kho khái niệm nguyên tử (danh từ & tính từ từ Scene Graph) dùng để đối chiếu đặt tên cho các vector phần dư tìm được. |
| **Optimizable Residual Concept Vectors ($U$)** | Các vector khái niệm phần dư có thể tối ưu | Tập $D$ vector ngẫu nhiên cùng số chiều $d$ với CLIP, tự học phần thông tin thị giác mà bộ khái niệm gốc $W_0$ còn thiếu. |
| **Incremental Concept Discovery** | Khám phá khái niệm tăng tiến | Chuyển đổi lần lượt từng vector phần dư vô nghĩa thành khái niệm đọc hiểu được trong $W^*$ bằng hàm mất mát tương đồng $\mathcal{L}_{\text{sim}}$. |
| **Concept Utilization Efficiency (CUE)** | Hiệu suất sử dụng khái niệm | Chỉ số đo hiệu quả mô tả của CBM (đạt độ chính xác cao với số khái niệm ít và độ dài chuỗi ngắn). |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp

![Res-CBM Fig. 2 So sánh các dòng CBM](./figures/03_rescbm_fig2_family.png)

![Res-CBM Fig. 3 Kiến trúc Incremental Res-CBM](./figures/03_rescbm_fig3_arch.png)

- **Lỗ hổng của CBM trước (Fig. 2):** `PCBM-h` thêm lớp tuyến tính phần dư $\Psi_r(f)$ trực tiếp từ đặc trưng ảnh thô $f$ nên **mất tính giải thích**; còn `LaBo` hay `Label-free CBM` tạo quá nhiều khái niệm dài (độ dài 27 ký tự, tới 2.000 từ cho CIFAR-100) nhưng vẫn thiếu khái niệm cốt lõi.
- **Cơ chế 2 bước của `Res-CBM` (Fig. 3):**
  1. **Residual CBM (Huấn luyện 2 lượt mỗi batch):** Khởi tạo $D$ vector tự học $U \in \mathbb{R}^{D \times d}$. Lượt 1 chỉ dùng khái niệm gốc $W \cdot f$ tối ưu $\Psi_c$; Lượt 2 **đóng băng $\Psi_c$**, chỉ tối ưu $\Psi_r$ và $U$ để học đúng phần còn thiếu (*residual*).
  2. **Incremental Concept Discovery:** Lần lượt thay 1 vector vô danh trong $U$ bằng vector $v_d$, ép $v_d$ tiến sát Top-$M$ khái niệm gần nhất trong kho ứng viên $W^*$ bằng $\mathcal{L}_{\text{sim}}$ rồi thay thế bằng từ thật gần nhất $\to$ vừa giữ độ chính xác ngang hộp đen, vừa 100% giải thích được!

---

## 3. Công thức Toán học Đầy đủ (Eq. 5–14)

- **Eq. (7) — Dự đoán kết hợp khái niệm gốc và khái niệm phần dư:**
  $$\hat{y} = \Psi_c(c) + \Psi_r(r) = \Psi_c(W \cdot f) + \Psi_r(U \cdot f), \qquad f = \Phi_I(x)$$
- **Eq. (8)–(9) — Tối ưu 2 lượt trên mỗi batch (tránh phần dư cướp mất vai trò của khái niệm gốc):**
  $$\text{Lượt 1: } \min_{\Psi_c}\;\mathbb{E}\big[\mathcal{L}(\Psi_c(W \cdot f), y)\big] + \lambda\,\Omega(\Psi_c)$$
  $$\text{Lượt 2 (cố định }\Psi_c\text{): } \min_{\Psi_r,\, U}\;\mathbb{E}\big[\mathcal{L}(\Psi_c(W \cdot f) + \Psi_r(U \cdot f), y)\big] + \lambda\,\Omega(\Psi_r)$$
- **Eq. (11)–(14) — Khám phá tăng tiến & Concept Similarity Loss ép $v_d$ về sát kho từ ứng viên $W^*$:**
  $$\mathcal{L}_{\text{sim}} = 1 - \mathbb{E}\!\left[\text{Rank}\!\left(W^* \cdot \frac{v_d^\top}{\|v_d\|_2},\; M\right)\right]$$
  $$\hat{y}_{\text{org}} = \Psi_c(W \cdot f) + \Psi_d(v_d \cdot f), \qquad \min_{\Psi_c,\Psi_d,v_d}\;\mathbb{E}[\mathcal{L}(\hat{y}_{\text{org}}, y)] + \alpha\,\mathcal{L}_{\text{sim}} + \lambda\,\Omega(\Psi_c, \Psi_d)$$

---

## 4. Kết quả Thực nghiệm & Lỗ hổng Phản biện
- **Table 1 (CLIP-RN50):** Trên `CIFAR-10`, `Res-CBM` đạt **88.03%** (`237+10` khái niệm, độ dài TB `7`), tiệm cận hộp đen `Linear Probing` (**88.58%**) và vượt `PCBM-1r` (`80.44%`), `Lf-CBM` (`86.77%`), `LaBo-30c` (`87.52%`). Trên `CIFAR-100`, `Res-CBM` đạt **67.91%** (`372+15` khái niệm, `CUE = 2.54` — gấp 20 lần `LaBo-20c` `CUE = 0.12`).
- **Lỗ hổng khi áp dụng sang AU + Video:**
  1. Nếu chỉ giữ nhánh phần dư $U$ mà không qua bước đối chiếu $W^*$ hoặc không có ràng buộc chống rò rỉ (`CIBM`), các vector $U$ dễ hút thông tin nền/danh tính người học.
  2. Chỉ xử lý trên ảnh tĩnh toàn cục $f = \Phi_I(x)$, chưa có định vị patch và chưa có trục thời gian video.

---

## 5. Source Code PyTorch Tham chiếu (Two-Pass Residual CBM + $\mathcal{L}_{\text{sim}}$ — Eq. 7–14)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualCBM(nn.Module):
    """Residual CBM (Eq. 7 - Eq. 9) + Concept Similarity Loss (Eq. 12)."""

    def __init__(self, W_base: torch.Tensor, num_residual: int, num_classes: int):
        super().__init__()
        # W_base: (N, d) đã chuẩn hóa L2, đóng băng
        self.register_buffer("W_base", F.normalize(W_base, dim=-1))
        N, d = W_base.shape
        # U: (D, d) các vector khái niệm phần dư tối ưu được
        self.U = nn.Parameter(torch.randn(num_residual, d) * 0.02)
        self.psi_c = nn.Linear(N, num_classes)
        self.psi_r = nn.Linear(num_residual, num_classes)

    def _cosine_bottleneck(self, f: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        return F.normalize(f, dim=-1) @ F.normalize(bank, dim=-1).t()

    def forward_base(self, f: torch.Tensor) -> torch.Tensor:
        c = self._cosine_bottleneck(f, self.W_base)         # (B, N)
        return self.psi_c(c)

    def forward_full(self, f: torch.Tensor) -> torch.Tensor:
        c = self._cosine_bottleneck(f, self.W_base)         # (B, N)
        r = self._cosine_bottleneck(f, self.U)              # (B, D)
        return self.psi_c(c) + self.psi_r(r)                # Eq. (7)


def two_pass_train_step(model: ResidualCBM, f: torch.Tensor, y: torch.Tensor, opt_c, opt_r, lam: float = 1e-4):
    """Huấn luyện 2 lượt mỗi batch theo Eq. (8) & Eq. (9)."""
    # Pass 1: chỉ cập nhật classifier gốc psi_c
    opt_c.zero_grad()
    loss1 = F.cross_entropy(model.forward_base(f), y) + lam * model.psi_c.weight.abs().mean()
    loss1.backward()
    opt_c.step()

    # Pass 2: cố định psi_c, tối ưu U và psi_r để bù phần thiếu
    for p in model.psi_c.parameters(): p.requires_grad_(False)
    opt_r.zero_grad()
    loss2 = F.cross_entropy(model.forward_full(f), y) + lam * model.psi_r.weight.abs().mean()
    loss2.backward()
    opt_r.step()
    for p in model.psi_c.parameters(): p.requires_grad_(True)
    return loss1.item(), loss2.item()


def concept_similarity_loss(v_d: torch.Tensor, W_cand: torch.Tensor, top_m: int = 5) -> torch.Tensor:
    """Eq. (12): Ép vector khám phá v_d tiến sát Top-M khái niệm trong kho ứng viên W*."""
    sims = F.normalize(W_cand, dim=-1) @ F.normalize(v_d, dim=-1)  # (|W*|)
    top_vals, _ = torch.topk(sims, k=top_m)
    return 1.0 - top_vals.mean()
```
