# Mổ xẻ chi tiết — `DN-CBM` (Rao et al., ECCV 2024)

- **Tiêu đề gốc:** *Discover-then-Name: Task-Agnostic Concept Bottlenecks via Automated Concept Discovery*
- **Dịch sát tiêu đề:** *Khám phá rồi mới Đặt tên: Nút thắt Khái niệm Độc lập Tác vụ thông qua Tự động Khám phá Khái niệm*
- **Tác giả:** Sukrut Rao, Sweta Mahajan, Moritz Böhle, Bernt Schiele (Max Planck Institute for Informatics).
- **File PDF gốc:** [46_DN-CBM_Discover_then_Name_ECCV_2024.pdf](../papers/03_Moi_Bo_Sung_Survey/46_DN-CBM_Discover_then_Name_ECCV_2024.pdf)
- **Source code chính thức của tác giả:** https://github.com/neuroexplicit-saar/discover-then-name

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong bài báo |
| :--- | :--- | :--- |
| **Task-Agnostic Concept Bottleneck** | Nút thắt khái niệm độc lập tác vụ | Học 1 bộ tách khái niệm duy nhất trên dữ liệu không nhãn lớn (`CC3M`), rồi đóng băng dùng chung cho nhiều tập dữ liệu đích mà không cần gọi LLM sinh từ điển riêng. |
| **Mechanistic Interpretability** | Khả năng giải thích cơ chế bên trong | Phân rã biểu diễn bên trong mạng để tìm các đơn vị đơn nghĩa (*monosemantic*) thay vì áp đặt nhãn từ bên ngoài. |
| **Polysemanticity / Superposition** | Đa nghĩa / Chồng chập đặc trưng | Một neuron thường bị ép mã hóa nhiều khái niệm không liên quan cùng lúc; giải quyết bằng cách chiếu lên không gian ẩn chiều lớn hơn ($h \gg d$) và ép thưa. |
| **Sparse Autoencoder (SAE)** | Bộ tự mã hóa thưa | Mạng `Linear Encoder → ReLU → Linear Decoder` có chiều ẩn rất lớn ($h \gg d$) kèm phạt $\ell_1$, tách biểu diễn CLIP thành các chiều kích hoạt thưa dễ giải thích. |
| **Dictionary Vector ($\vec{p}_c$)** | Vector từ điển của neuron khái niệm $c$ | Chính là cột thứ $c$ của ma trận giải mã $W_D$; dùng trực tiếp để so tương đồng cosine với từ vựng CLIP nhằm đặt tên tự động cho neuron $c$. |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp

![DN-CBM Fig. 1 Quy trình 3 bước Khám phá -> Đặt tên -> CBM](./figures/04_dncbm_fig1_overview.png)

![DN-CBM Fig. 2 Tổng quan kiến trúc SAE và đặt tên tự động](./figures/04_dncbm_fig2_sae.png)

- **Đảo ngược tư duy CBM:** CBM truyền thống hỏi LLM/con người danh sách khái niệm trước rồi ép CLIP phát hiện — nhưng **không có gì đảm bảo các khái niệm chỉ định đó là thứ CLIP thực sự nhận diện được** (*no guarantees that the specified concepts are detectable*).
- **Quy trình 3 bước của `DN-CBM` (Fig. 2):**
  1. **Bước 1 — Tự động khám phá (SAE):** Huấn luyện một Sparse Autoencoder (`h >> d`) trên tập ảnh không nhãn lớn `CC3M` để tái tạo đặc trưng CLIP với ràng buộc thưa $\ell_1$.
  2. **Bước 2 — Tự động đặt tên:** Lấy cột $\vec{p}_c = [W_D]_c$ của bộ giải mã SAE, đối chiếu cosine trực tiếp với **20.000 từ tiếng Anh phổ biến nhất** mã hóa bằng CLIP Text Encoder — từ nào gần nhất thì gán làm tên cho khái niệm $c$ (không cần LLM!).
  3. **Bước 3 — Xây CBM:** Đóng băng cả CLIP và SAE Encoder, chỉ huấn luyện 1 lớp tuyến tính thưa (*linear probe*) $h(\cdot)$ trên kích hoạt khái niệm cho từng tập dữ liệu đích.

---

## 3. Công thức Toán học Đầy đủ (Eq. 1–6)

- **Eq. (1)–(2) — Sparse Autoencoder và hàm mất mát tái tạo + độ thưa $\ell_1$ ($h \gg d$):**
  $$\text{SAE}(\vec{a}) = (g \circ \phi \circ f)(\vec{a}) = W_D^\top\,\phi\big(W_E^\top \vec{a}\big), \qquad \mathcal{L}_{\text{SAE}}(\vec{a}) = \|\text{SAE}(\vec{a}) - \vec{a}\|_2^2 + \lambda_1 \|\phi(f(\vec{a}))\|_1$$
- **Eq. (3)–(4) — Đặt tên tự động cho khái niệm $c$ bằng cột giải mã $W_D$:**
  $$\vec{p}_c = [W_D]_c \in \mathbb{R}^{d}, \qquad s_c = \arg\max_{v \in \mathcal{V}}\;\cos\big(\vec{p}_c,\; T(v)\big)$$
  *(Ghi chú khi đọc PDF gốc: Eq. 4 trong PDF in nhầm dấu `argmin` cho khoảng cách cosine, trong khi văn bản Mục 3.2 và Fig. 2 nêu rõ chọn từ có **cosine similarity cao nhất**.)*
- **Eq. (5)–(6) — Dự đoán CBM & Loss phân loại tuyến tính thưa:**
  $$t(\vec{x}_i) = \big(h_{\text{Probe}} \circ \phi \circ f \circ \mathcal{I}_{\text{CLIP}}\big)(\vec{x}_i), \qquad \mathcal{L}_{\text{probe}}(\vec{x}_i) = \text{CE}\big(t(\vec{x}_i), y_i\big) + \lambda_2 \|\omega\|_1$$

---

## 4. Kết quả Thực nghiệm & Lỗ hổng Phản biện
- **Table 1 (CLIP ViT-B/16, hoàn toàn task-agnostic):** ImageNet **79.5%**, Places365 **55.1%**, CIFAR-10 **96.0%**, CIFAR-100 **82.1%** — ngang ngửa `Linear Probe` (`80.2 / 55.1 / 96.2 / 83.1%`) và vượt các CBM sinh từ điển riêng theo tác vụ như `LF-CBM`, `LaBo`, `CDM`.
- **Lỗ hổng khi mang sang bài toán AU + Cảm xúc học tập:**
  1. Đòi tập không nhãn khổng lồ (như `CC3M`) để huấn luyện SAE — khó áp trực tiếp trên bộ dữ liệu lớp học quy mô nhỏ.
  2. Chất lượng tên gán phụ thuộc mạnh vào độ mịn của từ điển $\mathcal{V}$ (Fig. 5: cùng 1 từ `"bridge"` gộp chung cả cầu vòm và cầu treo); một số nút căn chỉnh thấp không ứng với khái niệm đọc hiểu được.
  3. Chạy trên đặc trưng ảnh toàn cục, chưa xử lý patch cục bộ hay chuỗi video.

---

## 5. Source Code PyTorch Tham chiếu (SAE + Auto-Naming + Sparse Linear CBM — Eq. 1–6)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """Eq. (1) & (2): SAE với chiều ẩn h >> d và ràng buộc thưa L1."""

    def __init__(self, d_in: int = 512, expansion: int = 8):
        super().__init__()
        h = d_in * expansion
        self.encoder = nn.Linear(d_in, h)
        self.decoder = nn.Linear(h, d_in, bias=False)

    def encode(self, a: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(a))                         # phi(f(a)) >= 0

    def forward(self, a: torch.Tensor):
        concepts = self.encode(a)                              # (B, h)
        recon = self.decoder(concepts)                         # Eq. (1): (B, d_in)
        return recon, concepts

    @staticmethod
    def loss(a: torch.Tensor, recon: torch.Tensor, concepts: torch.Tensor, lam1: float = 1e-3):
        return F.mse_loss(recon, a) + lam1 * concepts.abs().mean()  # Eq. (2)


@torch.no_grad()
def auto_name_concepts(sae: SparseAutoencoder, vocab_embs: torch.Tensor, vocab_words: list[str]):
    """Eq. (3) & (4): So khớp từng cột decoder W_D với CLIP text embeddings của từ điển V."""
    # sae.decoder.weight: (d_in, h) -> chuyển vị thành (h, d_in)
    dict_vecs = F.normalize(sae.decoder.weight.t(), dim=-1)    # (h, d_in)
    v_norm = F.normalize(vocab_embs, dim=-1)                   # (|V|, d_in)
    sims = dict_vecs @ v_norm.t()                              # (h, |V|)
    best_sim, best_idx = sims.max(dim=-1)
    return [(vocab_words[i], s.item()) for i, s in zip(best_idx.tolist(), best_sim)]


class DNCBM(nn.Module):
    """Eq. (5) & (6): Đóng băng SAE, train linear probe thưa cho phân loại."""

    def __init__(self, frozen_sae: SparseAutoencoder, num_classes: int):
        super().__init__()
        self.sae = frozen_sae
        for p in self.sae.parameters():
            p.requires_grad_(False)
        self.probe = nn.Linear(self.sae.encoder.out_features, num_classes)

    def forward(self, clip_img_feat: torch.Tensor):
        with torch.no_grad():
            c = self.sae.encode(clip_img_feat)
        return self.probe(c), c

    def probe_loss(self, logits: torch.Tensor, y: torch.Tensor, lam2: float = 1e-4):
        return F.cross_entropy(logits, y) + lam2 * self.probe.weight.abs().mean()  # Eq. (6)
```
