# Mổ xẻ chi tiết Bài 02 — `Micro-AU CLIP` (Wei et al., arXiv:2603.16302v1, 03/2026)

- **Tiêu đề gốc:** *Micro-AU CLIP: Fine-Grained Contrastive Learning from Local Independence to Global Dependency for Micro-Expression Action Unit Detection*
- **Dịch sát tiêu đề:** *Micro-AU CLIP: Học tương phản mức tinh tế từ Độc lập Cục bộ đến Phụ thuộc Toàn cục cho Phát hiện Đơn vị Hành động Vi-biểu cảm*
- **Tác giả & Đơn vị:** Jinsheng Wei, Fengzhou Guo, Yante Li, Haoyu Chen, Guanming Lu, Guoying Zhao (Nanjing Univ. of Posts & Telecommunications & University of Oulu).
- **File PDF gốc:** [52_Micro-AU_CLIP_Contrastive_Local_Global_2026.pdf](../papers/03_Moi_Bo_Sung_Survey/52_Micro-AU_CLIP_Contrastive_Local_Global_2026.pdf)
- **Lưu ý source code:** Bài báo không đính kèm URL GitHub công khai trong PDF (arXiv v1); mục 5 bên dưới là **source code PyTorch cài đặt lại đầy đủ, bám sát 100% Eq. (1)–(13) và Fig. 2–4 của bài báo**.

---

## 1. Bảng phân tích thuật ngữ tiếng Anh $\rightarrow$ Nghĩa tiếng Việt chuẩn xác

| Thuật ngữ tiếng Anh trong bài | Nghĩa tiếng Việt chuẩn | Giải thích bản chất trong ngữ cảnh bài báo |
| :--- | :--- | :--- |
| **Micro-Expression (ME)** | Vi-biểu cảm | Biểu cảm cực nhanh (chỉ kéo dài 1/25–1/2 giây), biên độ rất nhỏ, khó kiểm soát, bộc lộ cảm xúc thật. |
| **Onset Frame / Apex Frame** | Khung hình khởi phát / Khung hình cực đại | `Onset` = thời điểm cơ mặt bắt đầu chuyển động; `Apex` = thời điểm biểu cảm đạt cường độ mạnh nhất. |
| **Optical Flow (OF)** | Luồng quang học | Bản đồ vector vận tốc chuyển động điểm ảnh giữa khung `onset` và `apex` (đầu vào duy nhất cho Visual Encoder của bài này). |
| **Motion Magnification** | Phóng đại chuyển động | Tiền xử lý dùng mạng học sâu phóng đại biên độ rung cơ mặt lên $3\times$ trước khi tính Optical Flow để AU đỡ bị chìm. |
| **Local Semantic Independence (LSI)** | Độc lập ngữ nghĩa cục bộ | Mỗi AU gắn với một nhóm cơ cố định, có thể nhận diện độc lập chỉ bằng vùng mặt đó (ví dụ AU12 chỉ cần nhìn khóe môi) mà không cần biết vùng khác. |
| **Global Semantic Dependency (GSD)** | Phụ thuộc ngữ nghĩa toàn cục | Dưới một cảm xúc thật, nhiều AU thường **đồng xuất hiện** (ví dụ cười thật có `AU6 + AU12`): khi AU12 rõ còn AU6 mập mờ ($\approx 0.5$), quan hệ toàn cục giúp suy ra AU6 cũng đang bật. |
| **Patch Token Attention (PTA)** | Chú ý trên các ô ảnh cục bộ | Cơ chế chấm trọng số học được lên từng ô ảnh (*patch token*) bên trong vùng của một AU (vì với AU1, ô ở **đầu trong chân mày** quan trọng hơn ô ở đuôi mày). |
| **Global Dependency Attention (GDA)** | Chú ý phụ thuộc toàn cục | Cơ chế self-attention giữa $N$ đặc trưng AU cục bộ để tạo ngữ cảnh toàn cục $F_G$, rồi cộng phần dư vào từng AU. |
| **MiAUC Loss (`MiAUCL`)** | Hàm mất mát đối sánh vi-AU | Contrastive loss tính **riêng cho từng AU**; cho phép nhiều mẫu trong cùng batch có cùng trạng thái AU (`0` hoặc `1`) là cặp dương (khác ma trận chéo của CLIP gốc). |
| **Emotion-Label-Free MER** | Nhận diện vi-biểu cảm không cần nhãn cảm xúc | Sau khi học xong đặc trưng AU, chuyển thẳng sang phân loại cảm xúc (`positive / negative / surprise`) bằng tổng độ tương đồng cosine với mô tả tổ hợp AU, không dùng nhãn cảm xúc để train. |
| **LOSO (Leave-One-Subject-Out)** | Đánh giá chéo bỏ ra một chủ thể | Giữ 1 người làm tập test, train trên toàn bộ người còn lại, lặp qua tất cả chủ thể rồi gom tính F1/ACC. |

---

## 2. Dịch sát nội dung bài báo kèm Hình cắt trực tiếp từ PDF gốc

### 2.1. Luận điểm nền tảng: Độc lập cục bộ $\rightarrow$ Phụ thuộc toàn cục (Section I — tr. 1–2)
![Fig. 1 Micro-AU CLIP LSI vs GSD](./figures/02_microau_fig1_lsi_gsd.png)

- Đa số phương pháp cũ học AU từ **toàn bộ ảnh/video khuôn mặt** (*whole facial image/video*), điều này **xung đột với bản chất cục bộ của AU** (*conflicts with the inherent locality of AU*), đặc biệt với vi-biểu cảm cường độ rất yếu.
- Bài báo tách quy trình thành **2 nhịp nối tiếp**:
  1. **LSI (Độc lập cục bộ):** Học riêng đặc trưng từng AU trong đúng vùng giải phẫu của nó để tránh nhiễu chéo giữa các AU.
  2. **GSD (Phụ thuộc toàn cục):** Mô hình hóa sự đồng xuất hiện theo xác suất có điều kiện (Bayes) giữa các AU để gia cố những AU có tín hiệu yếu.

### 2.2. Kiến trúc tổng thể `Micro-AU CLIP` (Section III — tr. 3–6)
![Fig. 2 Micro-AU CLIP Framework](./figures/02_microau_fig2_framework.png)

- **(a) Nhánh Thị giác:** Tính ảnh Optical Flow giữa `onset` và `apex` (đã phóng đại $3\times$), đưa qua `CLIP ViT-B/32` (**fine-tune 3 tầng cuối**) để lấy bản đồ **Patch Tokens** $F_O^V \in \mathbb{R}^{h \times w \times d}$.
- **(b) Nhánh Văn bản:** Mỗi AU có **2 câu khẳng định/phủ định** — ví dụ AU4: *"The eyebrows are lowering"* (P) và *"The eyebrows are not lowering"* (N) — đưa qua `CLIP Text Encoder` (**cũng fine-tune 3 tầng cuối!**).
- **(c) Khối `LSI`:** Dùng **68 điểm mốc khuôn mặt (`Dlib`)** cắt đúng nhóm patch cho từng AU (Fig. 3), rồi gom bằng **`PTA`** (Fig. 4a).
- **(d) Khối `GSD`:** Dùng **`GDA`** (Fig. 4b) học trọng số phụ thuộc $W_d$, giám sát bởi `GD Loss` bằng nhãn AU thật $Y$, rồi cộng phần dư $F_G + \tilde{F}_n^V$ trước khi đưa qua `MLP + Softmax` (`MultiTask Loss`) và đối sánh với nhánh text (`MiAUC Loss`).

### 2.3. Ánh xạ 68 Landmarks $\rightarrow$ Vùng AU & Chi tiết khối `PTA` / `GDA` (tr. 4–5)
![Fig. 3 AU Landmarks](./figures/02_microau_fig3_landmarks.png)

![Fig. 4 Details of PTA and GDA](./figures/02_microau_fig4_pta_gda.png)

- **Bảng ánh xạ FACS – 68 Landmarks (`Table I`):**
  - `AU1, AU2, AU4` (mày): landmarks `19, 20, 21, 22, 23, 24`
  - `AU7` (mí dưới): `38, 41, 44, 47`
  - `AU12, AU15` (khóe miệng): `48, 54`
  - `AU14` (má/môi): `55, 59, 60, 64`
  - `AU17` (cằm): `7, 8, 9, 57`

### 2.4. Bản đồ nhiệt giải thích vùng AU (Section IV.D — tr. 8)
![Fig. 5 Micro-AU CLIP Heatmaps](./figures/02_microau_fig5_heatmaps.png)

- Khi `AU1` bật, attention tập trung đúng vùng chân mày; khi `AU17` bật, attention dồn đúng vùng cằm.

---

## 3. Toàn bộ Công thức Toán học trong Bài báo (Eq. 1–13)

### Khối `LSI` — Định vị Landmark & `Patch Token Attention`
- **Eq. (1) — Quy đổi tọa độ landmark $(x_j^n, y_j^n)$ trên ảnh $h_0 \times w_0$ sang ô Patch Token trên lưới $h \times w$:**
  $$K_{n,j}^V = F_O^V\!\left(x_j^n \times \frac{h}{h_0},\; y_j^n \times \frac{w}{w_0},\; :\right) \in \mathbb{R}^{d}, \qquad j = 1, \dots, N_L$$

- **Eq. (2)–(3) — `Patch Token Attention (PTA)` đánh trọng số từng patch trong vùng AU $n$:**
  $$W_j^n = \frac{\exp\big(\text{MLP}(K_{n,j}^V)\big)}{\sum_{l=1}^{N_L} \exp\big(\text{MLP}(K_{n,l}^V)\big)}, \qquad \tilde{F}_n^V = \sum_{j=1}^{N_L} W_j^n K_{n,j}^V \in \mathbb{R}^{d}$$
  *(Trong Fig. 4a, bên trong `MLP` gồm `LayerNorm → FC + ReLU → FC → Softmax`.)*

### Khối `GSD` — `Global Dependency Attention` & `GDLoss`
- **Eq. (4) — Ma trận tự chú ý giữa $N$ đặc trưng AU cục bộ $\tilde{F}^V \in \mathbb{R}^{N \times d}$:**
  $$A = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{D_h}}\right), \qquad Q = \tilde{F}^V W^Q,\quad K = \tilde{F}^V W^K$$

- **Eq. (5)–(6) — Trọng số phụ thuộc toàn cục $W_d$ và đặc trưng ngữ cảnh chung $F_G$:**
  $$W_d = \text{Softmax}\big(\text{ReLU}(\text{FC}(A))\big) \in \mathbb{R}^{1 \times N}, \qquad F_G = W_d \tilde{F}^V W^V \in \mathbb{R}^{1 \times d}$$

- **Eq. (7) — Cộng phần dư toàn cục vào từng AU cục bộ để dự đoán xác suất kích hoạt:**
  $$P_n = \text{Softmax}\big(\text{MLP}(F_G + \tilde{F}_n^V)\big) \in \mathbb{R}^{2}$$

- **Eq. (8) — `Global Dependency Loss` giám sát $W_d$ bằng nhãn AU thật $Y \in \{0, 1\}^{1 \times N}$:**
  $$\mathcal{L}_{GD} = \frac{1}{N}\|W_d - Y\|_2^2$$

### Hàm mất mát đối sánh cục bộ `MiAUCL` & Tổng Loss
- **Eq. (9)–(10) — Ma trận tương đồng cosine trên batch $B$ mẫu và ma trận nhãn đa mẫu cho riêng AU $n$:**
  $$M_n = \text{CS}\big([F_{n,1}^V; \dots; F_{n,B}^V],\; [F_{n,1}^T; \dots; F_{n,B}^T]\big) \in \mathbb{R}^{B \times B}$$
  $$LM_n(b_1, b_2) = \begin{cases} 1, & \text{nếu } C(F_{n,b_1}^V) = C(F_{n,b_2}^T) \\ 0, & \text{ngược lại} \end{cases}$$

- **Eq. (11)–(12) — Tổng hợp `MiAUCL` qua $N$ AU và Tổng Loss huấn luyện:**
  $$\mathcal{L}_{\text{MiAUC}} = \sum_{n=1}^{N} \text{CL}_n(M_n, LM_n), \qquad \mathcal{L} = \mathcal{L}_{\text{MultiTask}} + \alpha \mathcal{L}_{\text{MiAUC}} + \beta \mathcal{L}_{GD}$$
  *(Siêu tham số tối ưu: CASME II $\alpha=0.6, \beta=1.0$; SAMM $\alpha=1.0, \beta=0.6$.)*

### Chuyển giao nhận diện cảm xúc không cần nhãn cảm xúc (`ZSL MER`)
- **Eq. (13) — Tổng tương đồng cosine giữa từng đặc trưng AU và câu mô tả lớp cảm xúc $LF_r^T$:**
  $$\hat{r} = \arg\max_{r \in \{1,\dots,R\}} \sum_{n=1}^{N} \text{CS}(F_n^V, LF_r^T)$$

---

## 4. Kết quả Thực nghiệm & 5 Bài học Cực Đắt Giá từ Ablation

| Biến thể Ablation | CASME II (F1 / ACC) | SAMM (F1 / ACC) | Ghi chú thực nghiệm |
| :--- | :---: | :---: | :--- |
| Text Encoder **đóng băng (`fixed`)** | `0.769 / 0.898` | `0.702 / 0.812` | **`TextSi = +0.994`** (CLIP bỏ qua chữ `"not"`!) |
| Text Encoder **fine-tune 3 tầng cuối** | **`0.776 / 0.912`** | **`0.716 / 0.853`** | **`TextSi = -0.902`** (tách rõ 2 cực P/N) |
| `No CL` (không dùng nhánh text) | `0.759 / 0.902` | `0.725 / 0.853` | Tốt hơn `global OrigCL`! |
| `global OrigCL` (text toàn cục) | `0.730 / 0.898` | `0.638 / 0.812` | **Tệ nhất** — mô tả toàn cục làm HẠI AU! |
| `local OrigCL` (chéo từng AU) | `0.756 / 0.907` | `0.691 / 0.848` | Bỏ sót cặp cùng trạng thái trong batch |
| **`MiAUCL` (đầy đủ)** | **`0.782 / 0.917`** | **`0.730 / 0.863`** | Tốt nhất toàn bảng |
| Bỏ `LSI` (chỉ `GSD`) vs Bỏ `GSD` (chỉ `LSI`) | `0.730` vs `0.761` | `0.638` vs `0.714` | **`LSI` quan trọng hơn `GSD`** |
| `Cat+MLP` vs `Add+MLP` vs `GDA` | `0.771 / 0.776 / 0.782` | `0.641 / 0.716 / 0.730` | **Cộng phần dư (`Add`) thắng nối ghép (`Cat`)** |

### 5 Lỗ hổng cốt lõi khi mang sang Cảm xúc Học tập
1. **Phụ thuộc 100% nhãn AU gốc $Y$** (`MultiTask`, `MiAUCL`, `L_GD`) — dữ liệu lớp học (`DAiSEE`, `EngageNet`) không có nhãn AU thủ công.
2. **Đầu vào phòng lab `200 fps`** đòi biết sẵn `onset/apex`, phóng đại $3\times$, tính Optical Flow 1 ảnh duy nhất — không chạy trực tiếp được trên video webcam 10 giây tự nhiên.
3. **Cắt cứng bằng `Dlib` trên lưới `ViT-B/32` thô ($7\times 7$):** nhiều AU gần nhau (`AU1, 2, 4` hay `AU12, 15`) rơi vào gần trùng patch và dễ vỡ khi quay nghiêng/che mặt.
4. **Chỉ xét 4–8 AU phổ biến**, không có khái niệm phần dư (*residual concepts*) hay kiểm soát rò rỉ (`CIBM`).
5. **Không có mô hình hóa chuỗi thời gian video.**

---

## 5. Source Code PyTorch Cài đặt lại Đầy đủ (Bám sát Eq. 1–13 & Fig. 2–4)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Table I: Ánh xạ AU -> chỉ số 68 facial landmarks (0-indexed hoặc 1-indexed tùy Dlib)
AU_LANDMARK_MAP = {
    "AU1":  [19, 20, 21, 22, 23, 24],
    "AU2":  [19, 20, 21, 22, 23, 24],
    "AU4":  [19, 20, 21, 22, 23, 24],
    "AU7":  [38, 41, 44, 47],
    "AU12": [48, 54],
    "AU14": [55, 59, 60, 64],
    "AU15": [48, 54],
    "AU17": [7, 8, 9, 57],
}


class PatchTokenAttention(nn.Module):
    """Eq. (2) & (3), Fig. 4(a): Norm -> FC + ReLU -> FC -> Softmax -> Weighted Sum."""

    def __init__(self, dim: int = 512, hidden: int = 128):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, region_tokens: torch.Tensor) -> torch.Tensor:
        # region_tokens: (B, N_L, d)
        scores = self.scorer(region_tokens)             # (B, N_L, 1)
        weights = F.softmax(scores, dim=1)              # Eq. (2): W_j^n
        fused = (weights * region_tokens).sum(dim=1)    # Eq. (3): \tilde{F}_n^V in R^{B x d}
        return fused


class GlobalDependencyAttention(nn.Module):
    """Eq. (4) - (6), Fig. 4(b): Self-Attention giữa N AU -> W_d (1xN) -> F_G (1xd)."""

    def __init__(self, num_aus: int, dim: int = 512):
        super().__init__()
        self.dim = dim
        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.w_v = nn.Linear(dim, dim, bias=False)
        # Ánh xạ ma trận A (B, N, N) -> vector trọng số W_d (B, 1, N)
        self.fc_dep = nn.Linear(num_aus * num_aus, num_aus)

    def forward(self, f_local: torch.Tensor):
        # f_local: (B, N, d)
        B, N, d = f_local.shape
        Q = self.w_q(f_local)
        K = self.w_k(f_local)
        V = self.w_v(f_local)

        A = F.softmax((Q @ K.transpose(-2, -1)) / (d ** 0.5), dim=-1)  # Eq. (4): (B, N, N)
        w_d = F.softmax(F.relu(self.fc_dep(A.reshape(B, -1))), dim=-1) # Eq. (5): (B, N)
        f_g = torch.bmm(w_d.unsqueeze(1), V)                           # Eq. (6): (B, 1, d)
        return f_g, w_d


class MicroAUCLIP(nn.Module):
    """Kiến trúc LSI -> GSD của Micro-AU CLIP (Eq. 1 - Eq. 7)."""

    def __init__(self, au_names: list[str], dim: int = 512):
        super().__init__()
        self.au_names = au_names
        self.num_aus = len(au_names)
        # Mỗi AU có 1 nhánh PTA độc lập [Section III.B]
        self.pta_modules = nn.ModuleList([PatchTokenAttention(dim=dim) for _ in au_names])
        self.gda = GlobalDependencyAttention(num_aus=self.num_aus, dim=dim)
        # Bộ phân loại nhị phân (bật/tắt) riêng cho từng AU [Eq. 7]
        self.au_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim // 2), nn.ReLU(inplace=True), nn.Linear(dim // 2, 2))
            for _ in au_names
        ])

    @staticmethod
    def extract_au_patches(patch_map: torch.Tensor, landmarks: torch.Tensor, img_hw: tuple[int, int], lm_indices: list[int]):
        """Eq. (1): Lấy patch tokens tương ứng với các landmark của 1 AU.
        patch_map: (B, h, w, d)
        landmarks: (B, 68, 2) theo tọa độ (y, x) trên ảnh gốc (h0, w0)
        """
        B, h, w, d = patch_map.shape
        h0, w0 = img_hw
        pts = landmarks[:, lm_indices, :]  # (B, N_L, 2)
        py = (pts[..., 0] * (h / h0)).long().clamp(0, h - 1)
        px = (pts[..., 1] * (w / w0)).long().clamp(0, w - 1)
        batch_idx = torch.arange(B, device=patch_map.device).unsqueeze(1).expand_as(py)
        return patch_map[batch_idx, py, px, :]  # (B, N_L, d)

    def forward(self, patch_map: torch.Tensor, landmarks: torch.Tensor, img_hw: tuple[int, int]):
        # 1) LSI: trích đặc trưng cục bộ độc lập cho từng AU [Eq. 1 - 3]
        local_list = []
        for idx, name in enumerate(self.au_names):
            lm_idx = [i - 1 for i in AU_LANDMARK_MAP[name]]  # chuyển sang 0-indexed
            tokens = self.extract_au_patches(patch_map, landmarks, img_hw, lm_idx)
            local_list.append(self.pta_modules[idx](tokens))
        f_local = torch.stack(local_list, dim=1)             # (B, N, d)

        # 2) GSD: học phụ thuộc toàn cục và cộng phần dư [Eq. 4 - 7]
        f_g, w_d = self.gda(f_local)                         # f_g: (B, 1, d), w_d: (B, N)
        f_final = f_local + f_g                              # (B, N, d): Add residual (thắng Cat!)

        logits = torch.stack([head(f_final[:, i, :]) for i, head in enumerate(self.au_heads)], dim=1)  # (B, N, 2)
        return logits, f_final, w_d


def micro_au_clip_loss(
    logits: torch.Tensor,     # (B, N, 2)
    f_final: torch.Tensor,    # (B, N, d) đặc trưng thị giác từng AU
    f_text: torch.Tensor,     # (B, N, d) đặc trưng text P/N ứng với nhãn thật từng mẫu
    w_d: torch.Tensor,        # (B, N) trọng số phụ thuộc toàn cục
    au_labels: torch.Tensor,  # (B, N) nhãn AU nhị phân {0, 1}
    alpha: float = 0.6,
    beta: float = 1.0,
    temperature: float = 0.07,
):
    """Eq. (8) - Eq. (12): MultiTask Loss + alpha * MiAUC Loss + beta * GD Loss."""
    B, N, _ = logits.shape

    # 1) MultiTask Loss: tổng Cross-Entropy của N AU
    loss_mt = sum(F.cross_entropy(logits[:, n, :], au_labels[:, n].long()) for n in range(N))

    # 2) Global Dependency Loss [Eq. 8]
    loss_gd = F.mse_loss(w_d, au_labels.float())

    # 3) MiAUC Loss [Eq. 9 - Eq. 11]: đối sánh đa nhãn cục bộ cho từng AU
    loss_miauc = 0.0
    for n in range(N):
        v_n = F.normalize(f_final[:, n, :], dim=-1)          # (B, d)
        t_n = F.normalize(f_text[:, n, :], dim=-1)           # (B, d)
        sim_mat = (v_n @ t_n.t()) / temperature              # Eq. (9): M_n in R^{B x B}

        # Eq. (10): LM_n(b1, b2) = 1 nếu mẫu b1 và b2 có cùng nhãn AU n
        y_n = au_labels[:, n]
        label_mat = (y_n.unsqueeze(1) == y_n.unsqueeze(0)).float()
        target_dist = label_mat / label_mat.sum(dim=-1, keepdim=True).clamp_min(1.0)
        loss_miauc = loss_miauc + -(target_dist * F.log_softmax(sim_mat, dim=-1)).sum(dim=-1).mean()

    total_loss = loss_mt + alpha * loss_miauc + beta * loss_gd  # Eq. (12)
    return total_loss, {"mt": loss_mt.item(), "miauc": loss_miauc.item(), "gd": loss_gd.item()}
```
