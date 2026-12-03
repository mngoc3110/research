# 10 Thiết Kế Kiến Trúc Riêng Cho **Khối Concept** (`Concept Block`) — Tổng Hợp Từ 8 Bài Báo Lõi

Tài liệu này **chỉ tập trung thiết kế kiến trúc bên trong của riêng Khối Concept (`Concept Block`)** — mô-đun đứng giữa đặc trưng thị giác (`V`) / từ điển khái niệm (`T`) và bộ phân loại hoặc mạch thời gian phía sau (`C_out`).

---

## Giải đáp trực diện câu hỏi cốt lõi trước khi chọn kiến trúc

### 1. Những cải tiến Concept từ 8 bài báo có **nhúng vào được với Action Units (AU)** không?
**Có — khớp trực tiếp 100%**, vì bản chất **mỗi AU (AU1, AU4, AU6, AU12...)** là một khái niệm nguyên tử (*atomic facial concept*) đã chuẩn hóa theo FACS:
- **`[7] CLIP-AUTT`:** Dùng thẳng 46 cụm từ AU ngắn làm bộ khái niệm văn bản cho CLIP (thắng câu dài `+4.8%` WAR và bỏ xa Class Prompt `80.8%` vs `44.1%` trên `StressID`).
- **`[8] Micro-AU CLIP`:** Cung cấp cơ chế gán từng AU vào **đúng ô ảnh cơ mặt cục bộ (`LSI/PTA`)** + mô hình hóa **đồng xuất hiện giữa các AU (`GSD` cộng phần dư `Add`)**, đồng thời chỉ ra CLIP Text Encoder đóng băng bị mù chữ `"not"` (`TextSi = +0.994`).
- **`[2] PromptSpLiCE`:** Khử tính dị hướng không gian CLIP (trừ trung bình $\mu$) và giữ tổ hợp thưa không âm để các vector AU không bị trôi nghĩa.
- **`[3] Res-CBM` & `[4] DN-CBM`:** Tách bạch **nhánh AU chuẩn (Lượt 1)** với **nhánh phần dư/SAE (Lượt 2)** để bù thêm các dấu hiệu ngoài cơ mặt (*chống cằm, cúi đầu, ngáp, đảo mắt*) mà không làm bẩn slot AU.
- **`[5] CIBM`:** Ép nút thắt AU và phần dư nén bỏ thông tin rác/danh tính học sinh (`-\beta I(X; C)`).
- **`[6] MoTIF`:** Hiệu chỉnh biên độ & ngưỡng riêng từng kênh AU (`Softplus`) mà không trộn chéo kênh khái niệm với nhau.

### 2. Khối Concept này có **cải tiến thêm để VƯỢT `CoOp`** được không?
**Có — nhưng KHÔNG được dùng "CBM thuần đóng băng"**, vì số liệu từ chính 8 bài báo chứng minh 2 mặt rõ rệt:
- **Nếu chỉ lấy cos(ảnh, 46 câu AU đóng băng) thô:** Rất dễ **thua `CoOp`** về Accuracy trên tập đã thấy (*in-domain*), vì (1) 46 chữ chưa đủ hết chi tiết thị giác (*Incompleteness*, `[3]`), (2) điểm cosine của CLIP bị nén cụm trong khoảng hẹp `0.22–0.28` và mù phủ định (*Anisotropy & Negation*, `[2]`, `[8]`), (3) vector `[CLS]` toàn ảnh trộn nền phòng học với cơ mặt (`0.730 < 0.759 No CL`, `[8]`).
- **Ngược lại, `CoOp` thắng cục bộ bằng "học mẹo" nên rất yếu khi gặp người mới (`cross-subject` / `novel`):** Trên 11 bộ dữ liệu, `CoOp` tụt thê thảm từ `82.69% Base` xuống chỉ còn **`63.22% Novel`** (`[1]`), đồng thời phá hủy hoàn toàn nghĩa ngôn ngữ (chỉ còn **`1.6 / 10`** khái niệm ban đầu trụ lại Top-10, `EuroSAT` còn `0.3/10`, `[2]`).
- **3 nâng cấp bắt buộc trong Khối Concept để VƯỢT `CoOp` cả về Accuracy lẫn tính giải thích:**
  1. **Thích ứng có neo/bù thay cho prompt tự do của CoOp:** Dùng `CPL` Visual Cache + Projector ($\alpha,\beta = 10^{-4}$ đã chứng minh vượt `CoOp` cả Base **`84.38% > 82.69%`** lẫn Novel **`78.03% > 63.22%`**) hoặc `Two-Pass Residual` (`Res-CBM` `88.03%` bám sát hộp đen `88.58%`) thay vì cho `CoOp` bẻ tự do vector text.
  2. **Khử dị hướng & Phân cực AU + Soi Patch cục bộ:** Trừ trung bình $\mu$, tách cặp cực đối lập không dùng chữ `"not"`, và chiếu từng AU lên lưới Patch Tokens (`14x14`) để từng AU phát tín hiệu sắc nét thay vì bị nhiễu toàn ảnh.
  3. **Khóa rò rỉ (`CIBM`) & Bảo toàn kênh (`MoTIF`):** Vắt bỏ danh tính khuôn mặt/ánh sáng ở tầng bottleneck `C` (từng giúp `CIBM` nâng `aPY` lên **`87.9%` vượt cả hộp đen `86.6%`**) giúp tổng quát hóa vượt trội sang học sinh chưa từng gặp!

---

## Bảng so sánh 10 Thiết Kế cho Riêng Khối Concept

| # | Tên Khối Concept | Nguồn gốc chính (trong 8 bài) | Cơ chế cốt lõi bên trong khối | Cách nhúng AU | Điểm giúp VƯỢT `CoOp` |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **CPL-AU Concept-Guided Prompt Block** | `[1] CPL`, `[7] CLIP-AUTT` | Visual Cache (top-$K$ AU) + Projector đa tầng + Adapter ($\alpha,\beta=10^{-4}$) | AU làm Value trong Cache & Prompt `"có {AU}"` | Chứng minh vượt `CoOp` Base `84.38%` & Novel `78.03%` (`+14.81%`) |
| **2** | **SpLiCE-AU Sparse Basis Block** | `[2] PromptSpLiCE`, `[7]` | Trừ $\mu$ khử dị hướng + Học trọng số không âm $W_+ \ge 0$ trong cơ sở AU | Từ điển AU đã centering làm trục cơ sở cố định | Triệt tiêu hoàn toàn trôi nghĩa (`1.6/10 -> 100%` đọc hiểu) |
| **3** | **Polarity-Contrast AU-Text Block** | `[8] Micro-AU CLIP`, `[2]`, `[7]` | Cặp cực $(T^+, T^-)$ không chữ `"not"` + Text Adapter / LoRA + đẩy cực | Mỗi AU có 2 cực khẳng định / đối lập tự nhiên | Sửa `TextSi=+0.994` & giãn điểm cosine từ `0.22–0.28` ra quanh `0` |
| **4** | **Two-Pass Hybrid AU + Residual Block** | `[3] Res-CBM`, `[7]` | Nhánh AU (Lượt 1) + Nhánh phần dư $U$ (Lượt 2) + $\mathcal{L}_{\text{sim}}$ gán tên $W^*$ | `W_au` cố định ở Lượt 1, cấm `U` cướp việc | Đủ thông tin ngang hộp đen (`88.03%`), lấp chỗ thiếu ngoài AU |
| **5** | **SAE-AU Anchored Disentangling Block** | `[4] DN-CBM`, `[7]` | Autoencoder thưa $h \gg d$ ($\ell_1$) + khóa $N$ cột đầu giải mã neo AU | Nút `[1..N]` neo cột decoder vào $T_{\text{au}}$ | Chỉ giữ khái niệm CLIP thật sự nhìn thấy, tách đơn nghĩa |
| **6** | **CIBM Information Bottleneck Block** | `[5] CIBM`, `[3]` | Cổ chai biến phân $q(c|z) = \mathcal{N}(\mu,\sigma^2)$ + phạt $-\beta I(X;C)$ | Bắt buộc kích hoạt AU/Res quên danh tính HS | Chặt rò rỉ `OIS > 50%`, tổng quát cross-subject vượt hộp đen (`87.9%`) |
| **7** | **Patch-to-AU Local Cross-Attention** | `[8] Micro-AU CLIP`, `[7]` | $T_{\text{au}}$ làm Query soi từng ô Patch Token thay cho `[CLS]` | Mỗi AU có bản đồ attention vùng cơ mặt riêng | Vượt `CoOp` toàn ảnh nhờ tách bạch vùng mày/mắt/miệng khỏi nền |
| **8** | **LSI → GSD Structured AU Graph Block** | `[8] Micro-AU CLIP`, `[6]` | Nhịp 1 `LSI/PTA` cục bộ $\rightarrow$ Nhịp 2 `GDA` đồ thị AU + `Add` phần dư | Học đồng xuất hiện AU FACS (`AU6+12`, `AU4+7`) | AU yếu mượn ngữ cảnh đồng xuất hiện mà không làm mờ bản sắc |
| **9** | **Channel-Isolated Affine Block** | `[6] MoTIF` | QKV riêng kênh (`depthwise`) + `Affine + Softplus` từng khái niệm | Mỗi AU có thang $\gamma_c, \delta_c$ riêng, không trộn $C \times C$ | Giải thích rõ gấp 4x Transformer trộn (`67.3%` vs `17.3%`) & giữ dấu `>0` |
| **10** | **AU-CPL-CIBM Flagship Concept Block** | **Hội tụ cả 8 bài** | Patch-AU + `CPL` Projector + Cực đối lập + `Two-Pass U` + `CIBM` + Affine | Giữ trọn AU neo, cặp cực & từng kênh sạch | Đánh bại `CoOp` đồng thời về **Seen, Cross-Subject, Độ đủ ý & Trung thực** |

---

## Chi tiết 10 Thiết Kế Kiến Trúc Riêng Cho Khối Concept

### Thiết kế 1/10 — `CPL-AU Concept-Guided Prompt Block` *(Vượt `CoOp` trực tiếp nhờ Cache AU + Projector $\alpha,\beta=10^{-4}$)*
![Thiết kế Khối Concept 1/10](./diagrams/d01_patch_au_temporal_cbm.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận đặc trưng thị giác $f_v$ cùng đa tầng $\hat{E}(x) \in \mathbb{R}^{Q \times d}$ và kho 46 cụm AU $\rightarrow$ Xuất vector/logits khái niệm AU tinh chỉnh $\tilde{f}_t$ (không bị phá hủy tri thức tiền huấn luyện).
- **Cơ chế bên trong & Cách nhúng AU:** Xây **AU Visual Concept Cache** (key = vector ảnh mẫu tập train, value = Top-$K$ cụm AU đặc trưng nhất của mẫu đó). Với mỗi ảnh mới, truy xuất Top-$K$ cụm AU gần nhất ghép thành câu nhắc *Concept-Guided*, đưa qua Cross-Attention `Projector` $P$ lấy ngữ cảnh thị giác đa tầng $f_{tv} = P(f_t, \hat{E}(x))$ cộng cùng `Task Adapter` $A$ với hệ số phần dư cực nhỏ ($\alpha, \beta$ khởi tạo $10^{-4}$).
- **Tại sao VƯỢT `CoOp`:** Thay hoàn toàn soft token vô nghĩa của `CoOp` bằng truy xuất cụm AU + hiệu chỉnh phần dư $\alpha,\beta = 10^{-4}$, giữ nguyên hướng gốc của CLIP text — trong bài gốc `CPL`, cơ chế này đã thắng `CoOp` cả ở Base (`84.38% > 82.69%`) lẫn Novel (`78.03% > 63.22%`, `+14.81%`).
- **Công thức Toán học:**
  $$f_{tv} = P\big(f_t,\; \hat{E}(x)\big), \qquad \tilde{f}_t = f_t + \alpha\, f_{tv} + \beta\, A \quad (\alpha_{\text{init}}=\beta_{\text{init}}=10^{-4}), \qquad C_i = \cos\big(f_v, \tilde{f}_t^i\big)$$
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CPLAUConceptBlock(nn.Module):
    """[1] CPL + [7] AU Phrases: Thay soft prompt CoOp bằng Cache AU + Projector + Task Adapter."""
    def __init__(self, cache_keys: torch.Tensor, cache_au_embeds: torch.Tensor, num_slots: int, dim: int = 512):
        super().__init__()
        self.register_buffer("cache_keys", F.normalize(cache_keys, dim=-1))       # (M_cache, d)
        self.register_buffer("cache_au", F.normalize(cache_au_embeds, dim=-1))  # (M_cache, d)
        layer = nn.TransformerDecoderLayer(d_model=dim, nhead=8, batch_first=True)
        self.projector = nn.TransformerDecoder(layer, num_layers=1)
        self.task_adapter = nn.Parameter(torch.zeros(num_slots, dim))
        self.alpha = nn.Parameter(torch.tensor(1e-4))
        self.beta = nn.Parameter(torch.tensor(1e-4))

    def forward(self, f_v: torch.Tensor, multi_level_v: torch.Tensor, base_t: torch.Tensor, top_k: int = 4):
        # Truy xuất Top-K khái niệm AU từ cache thị giác
        sim = F.normalize(f_v, dim=-1) @ self.cache_keys.t()                      # (B, M_cache)
        _, idx = sim.topk(top_k, dim=-1)
        retrieved = self.cache_au[idx].mean(dim=1, keepdim=True)                  # (B, 1, d)
        f_t = F.normalize(base_t.unsqueeze(0) + 0.3 * retrieved, dim=-1)          # (B, N, d)
        f_tv = self.projector(tgt=f_t, memory=multi_level_v)                      # Eq. (1) CPL
        f_tilde = F.normalize(f_t + self.alpha * f_tv + self.beta * self.task_adapter.unsqueeze(0), dim=-1)
        concepts = (F.normalize(f_v, dim=-1).unsqueeze(1) * f_tilde).sum(dim=-1)  # (B, N)
        return concepts, f_tilde
```

---

### Thiết kế 2/10 — `SpLiCE-AU Sparse Basis Block` *(Học trọng số không âm trong cơ sở AU đã khử dị hướng)*
![Thiết kế Khối Concept 2/10](./diagrams/d02_honest_residual_au_cbm.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận vector thị giác $v \in \mathbb{R}^d$ và từ điển AU $T_{\text{au}} \in \mathbb{R}^{N \times d}$ $\rightarrow$ Xuất vector khái niệm sạch $\tilde{c}_{\text{au}}$ và các prototype giải thích hoàn toàn trong tọa độ từ điển AU.
- **Cơ chế bên trong & Cách nhúng AU:** Áp dụng công thức chuẩn hóa của `PromptSpLiCE` để trừ đi vector trung bình $\mu = \frac{1}{N}\sum T_{\text{au}, j}$ cho cả thị giác lẫn từ điển AU nhằm xóa tính dị hướng (hướng chung khiến các vector CLIP bị tụm vào 1 góc nón hẹp). Thay vì tối ưu vector tự do như `CoOp`, mọi thích ứng $z_k$ bắt buộc phải là **tổ hợp tuyến tính không âm thưa** $\tilde{z}_k = \text{norm}(W_+ \tilde{T}_{\text{au}})$ với $W_+ = \text{ReLU}(W_{\text{raw}}) \ge 0$ và phạt $\ell_1$.
- **Tại sao VƯỢT `CoOp` về độ tin cậy & chống trôi:** `CoOp` đẩy vector trượt ra khỏi nghĩa ban đầu theo mặt phẳng tiếp tuyến trực giao $(I - z z^\top)$ (`1.6/10` khái niệm sống sót); còn thiết kế này **cấm tuyệt đối từ vô nghĩa chen vào** — mọi trọng số học được đều chính là tỷ lệ phần trăm kích hoạt của đúng các AU trong từ điển!
- **Công thức Toán học:**
  $$\mu = \frac{1}{N}\sum_{j=1}^{N} t_j, \qquad \tilde{T}_j = \frac{t_j - \mu}{\|t_j - \mu\|_2}, \qquad \tilde{v} = \frac{v - \mu}{\|v - \mu\|_2}, \qquad \tilde{z}_k = \frac{\tilde{T}^\top w_k^+ + \mu}{\|\tilde{T}^\top w_k^+ + \mu\|_2}\;\;(w_k^+ \ge 0)$$
```python
class SpLiCEAUBasisBlock(nn.Module):
    """[2] PromptSpLiCE + [7] AU: Khử dị hướng (Centering) & Học trong cơ sở AU không âm thưa."""
    def __init__(self, au_text_embeds: torch.Tensor, num_prototypes: int, lam_l1: float = 1e-2):
        super().__init__()
        self.lam_l1 = lam_l1
        mu = au_text_embeds.mean(dim=0, keepdim=True)                             # (1, d)
        T_tilde = F.normalize(au_text_embeds - mu, dim=-1)                        # (N, d)
        self.register_buffer("mu", mu)
        self.register_buffer("T_tilde", T_tilde)
        self.W_raw = nn.Parameter(torch.randn(num_prototypes, au_text_embeds.size(0)) * 0.02)

    def forward(self, v: torch.Tensor):
        v_tilde = F.normalize(v - self.mu, dim=-1)                                # (B, d)
        c_au = v_tilde @ self.T_tilde.t()                                         # (B, N) kích hoạt AU sạch dị hướng
        W_pos = F.relu(self.W_raw)                                                # w >= 0 không âm
        proto = F.normalize(W_pos @ self.T_tilde + self.mu, dim=-1)               # (K, d) giải thích 100% qua AU
        aux_loss = self.lam_l1 * W_pos.sum()
        return c_au, proto, W_pos, aux_loss
```

---

### Thiết kế 3/10 — `Polarity-Contrast AU-Text Block` *(Cặp cực đối lập khử bệnh mù chữ `"not"` & giãn biên độ cosine)*
![Thiết kế Khối Concept 3/10](./diagrams/d03_landmark_prior_au_cbm.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận vector thị giác $v \in \mathbb{R}^d$ và $N$ cặp cực AU đối lập tự nhiên $(T^+, T^-)$ không chứa chữ `"not"` $\rightarrow$ Xuất vector phân cực $C_{\text{polar}} \in \mathbb{R}^N$ có dấu (`> 0` là AU bật, `< 0` là AU nghỉ).
- **Cơ chế bên trong & Cách nhúng AU:** Trong `[8] Micro-AU CLIP`, đóng băng Text Encoder làm cho câu khẳng định và câu phủ định (`"lowering"` vs `"not lowering"`) có cosine gần bằng `+0.994`! Giải pháp bên trong Khối Concept: (1) Viết cặp cực đối lập tự nhiên không chứa `"not"` (`(+)` `"eyebrows knitted tightly"` vs `(-)` `"relaxed smooth forehead"`); (2) Đưa qua `Text Adapter` có **Neo chống trôi** ($\| \hat{T} - T_0 \|_2^2$) và **Loss đẩy cực** ép $\cos(\hat{t}_n^+, \hat{t}_n^-)$ tách âm rõ rệt; (3) Lấy hiệu $s_n^+ - s_n^-$.
- **Tại sao VƯỢT `CoOp`:** Thay vì điểm cosine AU bị dồn nén chung vào vùng `0.22–0.28`, tín hiệu phân cực trải rộng sắc nét quanh số 0 giúp lớp tuyến tính phía sau phân tách nhạy ngang `CoOp` mà giữ 100% nhãn giải phẫu AU.
- **Công thức Toán học:**
  $$c_n = \frac{\cos(\tilde{v}, \hat{t}_n^+) - \cos(\tilde{v}, \hat{t}_n^-)}{\tau}, \qquad \mathcal{L}_{\text{polar}} = \frac{1}{N}\sum_{n=1}^{N}\max\big(0, \cos(\hat{t}_n^+, \hat{t}_n^-) + m\big) + \lambda \|\hat{T} - T_0\|_F^2$$
```python
class PolarityContrastAUBlock(nn.Module):
    """[8] TextSi fix + [7] AU Adapter + [2] Anchor: Cặp cực AU đối lập khử mù phủ định."""
    def __init__(self, T_pos: torch.Tensor, T_neg: torch.Tensor, margin: float = 0.3, lam_anchor: float = 0.05):
        super().__init__()
        self.margin, self.lam_anchor = margin, lam_anchor
        self.register_buffer("T_pos0", F.normalize(T_pos, dim=-1))                # (N, d)
        self.register_buffer("T_neg0", F.normalize(T_neg, dim=-1))                # (N, d)
        d = T_pos.size(-1)
        self.delta_pos = nn.Parameter(torch.zeros(T_pos.size(0), d))
        self.delta_neg = nn.Parameter(torch.zeros(T_neg.size(0), d))
        self.tau = nn.Parameter(torch.tensor(0.07))

    def forward(self, v: torch.Tensor):
        t_pos = F.normalize(self.T_pos0 + 0.1 * self.delta_pos, dim=-1)
        t_neg = F.normalize(self.T_neg0 + 0.1 * self.delta_neg, dim=-1)
        v_norm = F.normalize(v, dim=-1)
        c_polar = (v_norm @ t_pos.t() - v_norm @ t_neg.t()) / self.tau.clamp_min(0.01)
        polar_loss = F.relu((t_pos * t_neg).sum(dim=-1) + self.margin).mean()
        anchor_loss = self.lam_anchor * (self.delta_pos.pow(2).mean() + self.delta_neg.pow(2).mean())
        return c_polar, polar_loss + anchor_loss
```

---

### Thiết kế 4/10 — `Two-Pass Hybrid AU + Residual Concept Block` *(Bù phần ngữ cảnh còn thiếu để bắt kịp & vượt `CoOp`)*
![Thiết kế Khối Concept 4/10](./diagrams/d04_discover_name_hybrid_cbm.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận đặc trưng thị giác $f \in \mathbb{R}^d$, bộ từ điển AU cố định $W_{\text{au}}$ và kho hành vi ứng viên $W^*$ $\rightarrow$ Xuất vector ghép sạch $[c_{\text{au}} \,;\, c_{\text{res}}] \in \mathbb{R}^{N + D}$.
- **Cơ chế bên trong & Cách nhúng AU:** Tách Khối Concept thành **Nhánh 1 (`W_au`)** mô tả các AU khuôn mặt và **Nhánh 2 (`U` — $D$ vector phần dư tối ưu được)** hứng các tín hiệu học thuật ngoài AU (*chống cằm, cúi gằm, ngáp, xoay vai*). Áp dụng **Two-Pass** của `Res-CBM`: Lượt 1 chỉ cho nhánh AU học; Lượt 2 **đóng băng nhánh AU**, chỉ tối ưu $U$ và đầu phần dư để bù đúng phần sai số còn sót lại, đồng thời dùng $\mathcal{L}_{\text{sim}}$ ép các vector $u_d$ kéo sát về Top-$M$ từ thật trong $W^*$.
- **Tại sao VƯỢT `CoOp`:** Khoảng cách Accuracy giữa CBM cố định với hộp đen/`CoOp` đến từ việc từ điển ban đầu thiếu dấu hiệu ngoài khuôn mặt. Nhánh phần dư `Two-Pass` bù trọn phần năng lực biểu diễn thiếu hụt đó (`88.03%` vs `88.58%` black-box) mà vẫn giữ nhánh AU **sạch 100% không bị cướp việc**.
- **Công thức Toán học:**
  $$c = \big[\cos(f, W_{\text{au}});\; \cos(f, U)\big], \qquad \mathcal{L}_{\text{sim}} = 1 - \frac{1}{D}\sum_{d=1}^{D} \text{mean}\!\left(\text{Top}_M\big(W^* \cdot \hat{u}_d^\top\big)\right), \qquad \mathcal{L}_{\text{orth}} = \| \hat{U} W_{\text{au}}^\top \|_F^2$$
```python
class TwoPassHybridAUBlock(nn.Module):
    """[3] Res-CBM + [7] AU: Nhánh AU cố định (Pass 1) + Phần dư U học bù (Pass 2) + L_sim."""
    def __init__(self, W_au: torch.Tensor, W_cand: torch.Tensor, num_res: int = 16):
        super().__init__()
        self.register_buffer("W_au", F.normalize(W_au, dim=-1))       # (N, d)
        self.register_buffer("W_cand", F.normalize(W_cand, dim=-1))   # (|W*|, d) kho hành vi học thuật
        self.U = nn.Parameter(torch.randn(num_res, W_au.size(1)) * 0.02)

    def forward(self, f: torch.Tensor, use_residual: bool = True, top_m: int = 3):
        f_n = F.normalize(f, dim=-1)
        c_au = f_n @ self.W_au.t()                                    # (B, N)
        if not use_residual:                                          # Pass 1: chỉ AU gốc
            return torch.cat([c_au, torch.zeros(f.size(0), self.U.size(0), device=f.device)], dim=-1), f.new_tensor(0.0)
        U_n = F.normalize(self.U, dim=-1)                             # Pass 2: kích hoạt thêm phần dư U
        c_res = f_n @ U_n.t()                                         # (B, D)
        top_sims, _ = (U_n @ self.W_cand.t()).topk(top_m, dim=-1)
        l_sim = 1.0 - top_sims.mean()                                 # Ép phần dư hướng về từ thật W*
        l_orth = (U_n @ self.W_au.t()).pow(2).mean()                  # Chống học trùng không gian AU
        return torch.cat([c_au, c_res], dim=-1), 0.1 * l_sim + 0.05 * l_orth
```

---

### Thiết kế 5/10 — `SAE-AU Anchored Disentangling Block` *(Gỡ chồng chập vector CLIP thành nút đơn nghĩa & Tự đặt tên)*
![Thiết kế Khối Concept 5/10](./diagrams/d05_openface_distilled_cibm.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận vector CLIP $a \in \mathbb{R}^d$, bộ vector $T_{\text{au}}$ và từ điển tên hành vi $W^*$ $\rightarrow$ Xuất vector khái niệm thưa đơn nghĩa $c \in \mathbb{R}^{N+K}$ cùng tên tự động gắn cho từng nút ẩn.
- **Cơ chế bên trong & Cách nhúng AU:** Mở rộng không gian bằng **Sparse Autoencoder (`h = 4d >> d`)** kèm hàm ReLU + phạt $\ell_1$ để tách các chiều chồng chập đa nghĩa của CLIP. Điểm nâng cấp cốt lõi từ `DN-CBM`: **khóa $N$ cột đầu tiên của ma trận giải mã $[W_D]_{1:N}$ bám sát vào vector text $T_{\text{au}}$** để buộc $N$ nút đầu đóng đúng vai trò phát hiện AU, còn các nút dư `[N+1..h]` tự khám phá dấu hiệu lớp học rồi đối chiếu cosine $[W_D]_c \leftrightarrow W^*$ để tự động đặt tên!
- **Tại sao VƯỢT `CoOp`:** Giải quyết tận gốc bài toán của CBM cổ điển ("từ bạn viết ra chắc gì CLIP đã nhìn thấy"): SAE chỉ bật kích hoạt cho những mẫu hình ảnh mà biểu diễn CLIP thật sự nhạy, trong khi vẫn giữ độ chính xác tương đương Linear Probe/CoOp (`96.0% vs 96.2%` CIFAR-10).
- **Công thức Toán học:**
  $$c = \text{ReLU}(W_E^\top a + b) \in \mathbb{R}^h, \qquad \mathcal{L}_{\text{SAE}} = \|W_D^\top c - a\|_2^2 + \lambda_1\|c\|_1 + \lambda_{\text{anc}}\sum_{n=1}^{N}\big(1 - \cos([W_D]_n, T_{\text{au},n})\big)$$
```python
class SAEAUAnchoredBlock(nn.Module):
    """[4] DN-CBM + [7] AU Anchoring: SAE h >> d gỡ rối CLIP + Neo N cột đầu vào AU."""
    def __init__(self, T_au: torch.Tensor, expansion: int = 4, lam_l1: float = 1e-3):
        super().__init__()
        self.n_au, d = T_au.shape
        h = d * expansion
        self.lam_l1 = lam_l1
        self.register_buffer("T_au", F.normalize(T_au, dim=-1))
        self.encoder = nn.Linear(d, h)
        self.decoder = nn.Linear(h, d, bias=False)
        with torch.no_grad():
            self.decoder.weight[:, :self.n_au] = self.T_au.t()        # Khởi tạo N cột đầu bằng AU

    def forward(self, a: torch.Tensor):
        c = F.relu(self.encoder(a))                                   # (B, h) kích hoạt đơn nghĩa thưa
        recon = self.decoder(c)
        w_d_au = F.normalize(self.decoder.weight[:, :self.n_au].t(), dim=-1)
        l_anchor = (1.0 - (w_d_au * self.T_au).sum(dim=-1)).mean()   # Giữ N slot đầu là AU thật
        aux_loss = F.mse_loss(recon, a) + self.lam_l1 * c.abs().mean() + 0.2 * l_anchor
        return c, aux_loss
```

---

### Thiết kế 6/10 — `CIBM Information Bottleneck Concept Block` *(Giám thị nén thông tin rò rỉ ngay tại tầng Concept)*
![Thiết kế Khối Concept 6/10](./diagrams/d06_multilayer_cpl_projector.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận vector điểm khái niệm thô $s \in \mathbb{R}^M$ (gồm điểm AU và/hoặc phần dư) $\rightarrow$ Xuất vector khái niệm biến phân $C_{\text{clean}} \in \mathbb{R}^M$ đã được vắt sạch thông tin nhiễu/danh tính.
- **Cơ chế bên trong & Cách nhúng AU:** Đặt thẳng **nút thắt thông tin biến phân (`Variational CIBM`)** lên tầng concept $C$: ánh xạ điểm concept thô qua cặp đầu trung bình và log-phương sai $(\mu_c, \log\sigma_c^2)$ để lấy mẫu qua reparameterization lúc train. Hàm mất mát $\mathcal{L}_{\text{IB}} = \beta\,\text{KL}(q(c|z)\,\|\,\mathcal{N}(0,I))$ (hoặc `IBB` khi có nhãn giả AU) ép các slot AU và slot phần dư **chỉ được giữ đúng những bit thông tin liên quan tới khái niệm**, cấm lén tuồn khuôn mặt hay ánh sáng phòng học của tập train.
- **Tại sao VƯỢT `CoOp`:** `CoOp` rất dễ học thuộc bối cảnh nền và khuôn mặt sinh viên ở tập nguồn rồi rớt mạnh khi sang người mới; `CIBM` chặn đứng đường rò rỉ này ngay trong Khối Concept (từng giảm hơn 50% tạp chất OIS và đưa `aPY` lên **`87.9%`** vượt hộp đen **`86.6%`**).
- **Công thức Toán học:**
  $$\mathcal{L}_{\text{CIBM}} = I(Z; C) + I(C; Y) - \beta\, I(X; C), \qquad \text{KL}\big(q(c|z)\,\|\,\mathcal{N}(0,I)\big) = -\frac{1}{2}\sum_{j=1}^{M}\big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big)$$
```python
class CIBMConceptBottleneck(nn.Module):
    """[5] CIBM (ICLR'26): Đặt cổ chai thông tin biến phân trực tiếp lên tầng khái niệm C."""
    def __init__(self, num_concepts: int, beta_ib: float = 0.05):
        super().__init__()
        self.beta_ib = beta_ib
        self.mu_proj = nn.Linear(num_concepts, num_concepts)
        self.logvar_proj = nn.Linear(num_concepts, num_concepts)

    def forward(self, raw_scores: torch.Tensor):
        mu = raw_scores + 0.1 * self.mu_proj(raw_scores)              # Giữ neo quanh raw AU scores
        logvar = self.logvar_proj(raw_scores).clamp(-6.0, 2.0)
        if self.training:
            c_clean = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            c_clean = mu
        kl_xc = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        return c_clean, self.beta_ib * kl_xc
```

---

### Thiết kế 7/10 — `Patch-to-AU Local Cross-Attention Block` *(Mỗi khái niệm AU tự soi đúng vùng cơ mặt cục bộ)*
![Thiết kế Khối Concept 7/10](./diagrams/d07_dual_stream_motion_delta.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận lưới Patch Tokens $P \in \mathbb{R}^{B \times M \times d}$ (ví dụ $M = 196$ ô trên ViT-B/16) và $N$ vector cụm AU $T_{\text{au}} \in \mathbb{R}^{N \times d}$ $\rightarrow$ Xuất kích hoạt cục bộ $C_{\text{local}} \in \mathbb{R}^{B \times N}$ kèm $N$ bản đồ nhiệt $A \in \mathbb{R}^{B \times N \times M}$.
- **Cơ chế bên trong & Cách nhúng AU:** Giải quyết thực nghiệm của `[8]` (*đối sánh với vector `[CLS]` toàn ảnh làm hại AU: `0.730 < 0.759 No CL`*). Biến từng vector mô tả AU thành một **Concept Query** ($Q_{\text{au}} = T_{\text{au}} + \epsilon\,\Delta_Q$), chiếu attention lên tất cả ô ảnh $P$ để gom riêng vector thị giác vùng mặt $v_n = \sum_m A_{n,m} P_m$ cho đúng AU thứ $n$, rồi tính cosine cục bộ $\cos(v_n, T_{\text{au},n})$. Kèm 2 loss phạt trong khối: phạt độ lệch Query $\|\Delta_Q\|_2^2$ (tránh trôi nghĩa kiểu `CoOp`) và phạt Entropy trên $A_n$ (ép chú ý tập trung gọn vào vùng cơ mặt).
- **Tại sao VƯỢT `CoOp`:** `CoOp` chỉ so 1 prompt với 1 vector toàn ảnh `[CLS]` nên vùng mày bị trộn với nền áo, tóc; ngược lại, mỗi slot AU trong khối này sở hữu một "ống kính zoom cục bộ" riêng biệt và cho ra heatmap giải phẫu minh bạch.
- **Công thức Toán học:**
  $$A_{n,m} = \text{softmax}_m\!\left(\frac{(T_{\text{au},n} + \epsilon\Delta_{Q,n}) (P_m W_K)^\top}{\sqrt{d}}\right), \qquad v_n = \sum_{m=1}^{M} A_{n,m} (P_m W_V), \qquad c_n = \cos(v_n, T_{\text{au},n})$$
```python
class PatchToAUConceptBlock(nn.Module):
    """[8] Patch Tokens Local + [7] AU Phrases + [2] Query Anchor: Mỗi AU tự soi vùng cơ mặt."""
    def __init__(self, T_au: torch.Tensor, dim: int = 512, eps: float = 0.05):
        super().__init__()
        self.register_buffer("T_au", F.normalize(T_au, dim=-1))       # (N, d)
        self.eps = eps
        self.delta_q = nn.Parameter(torch.zeros_like(T_au))
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.k_proj.weight)
        nn.init.eye_(self.v_proj.weight)

    def forward(self, patch_tokens: torch.Tensor):
        # patch_tokens: (B, M, d)
        Q = F.normalize(self.T_au + self.eps * self.delta_q, dim=-1)  # (N, d)
        K = self.k_proj(patch_tokens)                                 # (B, M, d)
        V = self.v_proj(patch_tokens)                                 # (B, M, d)
        attn = F.softmax(torch.einsum("nd,bmd->bnm", Q, K) / (Q.size(-1) ** 0.5), dim=-1)
        v_local = torch.einsum("bnm,bmd->bnd", attn, V)               # (B, N, d)
        c_local = (F.normalize(v_local, dim=-1) * self.T_au.unsqueeze(0)).sum(dim=-1)
        ent_attn = -(attn.clamp_min(1e-8) * attn.clamp_min(1e-8).log()).sum(dim=-1).mean()
        aux_loss = 0.05 * self.delta_q.pow(2).mean() + 0.01 * ent_attn
        return c_local, attn, aux_loss
```

---

### Thiết kế 8/10 — `LSI -> GSD Structured AU Concept Graph Block` *(Từ Độc lập cục bộ đến Đồng xuất hiện AU qua Cộng phần dư)*
![Thiết kế Khối Concept 8/10](./diagrams/d08_safe_tta_personalized.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận Patch Tokens $P \in \mathbb{R}^{B \times M \times d}$ (tùy chọn kèm mặt nạ giải phẫu mềm $M_n$) và $N$ cụm AU $T_{\text{au}}$ $\rightarrow$ Xuất vector khái niệm AU $C_{\text{graph}} \in \mathbb{R}^{B \times N}$ mang tri thức tổ hợp cơ mặt FACS.
- **Cơ chế bên trong & Cách nhúng AU:** Tái hiện chuẩn mực quy trình 2 nhịp của `[8] Micro-AU CLIP`:
  - **Nhịp 1 (`LSI` — Độc lập cục bộ):** Mỗi AU tự gom đặc trưng vùng mặt của riêng nó $\tilde{F}_n$ (chưa cho nhìn sang các AU khác) $\rightarrow$ tách sạch từng vùng cơ mặt.
  - **Nhịp 2 (`GSD` — Phụ thuộc toàn cục với `Add Residual`):** Cho $N$ đặc trưng AU cục bộ trao đổi thông tin đồng xuất hiện qua khối `GDA` tạo ngữ cảnh $F_G$, sau đó **cộng phần dư trực tiếp** $\tilde{F}_n + \gamma F_G$ (bắt buộc giữ hệ số $\gamma \le 0.3$ để tuân thủ cảnh báo của `[6] MoTIF` không trộn quá tay làm mất danh tính từng AU; trong `[8]`, phép `Add` thắng `Cat` tới `+7.5%` trên SAMM!).
- **Tại sao VƯỢT `CoOp`:** Biểu cảm học thuật luôn xuất hiện theo **tổ hợp AU** (ví dụ `Bối rối = AU4 nhíu mày + AU7 nheo mí`). Nhờ đồ thị `LSI -> GSD`, khi một vùng cơ mặt hơi khuất hoặc yếu, AU đó vẫn mượn được bằng chứng từ các AU đồng xuất hiện — điều mà các prompt rời rạc của `CoOp` không làm được.
- **Công thức Toán học:**
  $$F_n^{\text{loc}} = \text{PTA}_n(P, M_n), \qquad A_{GG} = \text{softmax}\!\left(\frac{F^{\text{loc}} W^Q (F^{\text{loc}} W^K)^\top}{\sqrt{d}}\right), \qquad F_n = F_n^{\text{loc}} + \gamma\, W_d(A_{GG}) F^{\text{loc}} W^V$$
```python
class LSIToGSDConceptGraphBlock(nn.Module):
    """[8] LSI + GDA (Add Residual) + [6] Bounded Mixing: Đồ thị đồng xuất hiện AU."""
    def __init__(self, T_au: torch.Tensor, dim: int = 512, gamma_max: float = 0.25):
        super().__init__()
        self.register_buffer("T_au", F.normalize(T_au, dim=-1))       # (N, d)
        self.gamma_max = gamma_max
        self.pta_gate = nn.Sequential(nn.Linear(dim * 2, dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.gamma_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, patch_tokens: torch.Tensor, region_bias: torch.Tensor | None = None):
        B, M, d = patch_tokens.shape
        N = self.T_au.size(0)
        # Nhịp 1 (LSI / PTA): từng AU gom cục bộ trên patch
        q_exp = self.T_au[None, :, None, :].expand(B, N, M, d)
        p_exp = patch_tokens[:, None, :, :].expand(B, N, M, d)
        w_logits = self.pta_gate(torch.cat([p_exp, q_exp], dim=-1)).squeeze(-1)  # (B, N, M)
        if region_bias is not None:
            w_logits = w_logits + region_bias
        F_loc = torch.einsum("bnm,bmd->bnd", F.softmax(w_logits, dim=-1), patch_tokens)
        # Nhịp 2 (GSD / GDA): tự chú ý giữa N AU + Cộng phần dư (Add > Cat)
        attn_au = F.softmax((self.q_proj(F_loc) @ self.k_proj(F_loc).transpose(-1, -2)) / (d ** 0.5), dim=-1)
        F_G = attn_au @ self.v_proj(F_loc)
        gamma = self.gamma_max * torch.sigmoid(self.gamma_raw)        # Giới hạn trộn bảo vệ bản sắc AU
        F_final = F.normalize(F_loc + gamma * F_G, dim=-1)
        return (F_final * self.T_au.unsqueeze(0)).sum(dim=-1), attn_au
```

---

### Thiết kế 9/10 — `Channel-Isolated Per-Concept Block (MoTIF)` *(Hiệu chỉnh & tách bạch từng kênh khái niệm không trộn chéo)*
![Thiết kế Khối Concept 9/10](./diagrams/d09_polarity_contrast_au.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận ma trận điểm khái niệm thô theo thời gian $X \in \mathbb{R}^{B \times T \times C}$ (từ bất kỳ bộ so khớp CLIP–AU nào) $\rightarrow$ Xuất ma trận khái niệm dương, sắc nét, đã hiệu chỉnh từng kênh $Z \in \mathbb{R}^{B \times T \times C} \ge 0$.
- **Cơ chế bên trong & Cách nhúng AU:** `MoTIF` phát hiện rằng ma trận chú ý dày đặc thông thường (`W_Q in R^{C x C}`) trộn nát mọi kênh khái niệm khiến giải thích mất ý nghĩa (`chỉ còn 17.3% người hiểu` so với `67.3%`). Do đó, Khối Concept này chỉ dùng **chiếu vô hướng riêng từng kênh** ($\theta_Q^{(c)}, \theta_K^{(c)}, \theta_V^{(c)}$ — độ phức tạp chỉ $O(CT^2)$) để mỗi kênh AU tự chú ý theo diễn biến thời gian của chính nó, tiếp theo là **Per-Concept Affine + Softplus** ($\text{Softplus}(\gamma_c H_{t,c} + \delta_c)$) để chỉnh riêng ngưỡng kích hoạt cho từng AU kèm phạt thưa $|Z|_1$.
- **Tại sao VƯỢT `CoOp`:** Mỗi AU vốn có độ nhạy cosine nền khác nhau trên CLIP (ví dụ `"yawning"` dễ có cosine cao hơn `"eyebrows lowered"`); việc hiệu chỉnh $\gamma_c, \delta_c$ riêng cho từng kênh đưa mọi AU về cùng mặt bằng công bằng và cho đường diễn biến AU cực sạch mà không cần trộn thành hộp đen.
- **Công thức Toán học:**
  $$Q_{:,c} = X_{:,c}\,\theta_Q^{(c)}, \qquad W_{c,t,u} = \text{softmax}_u(Q_{t,c}K_{u,c}), \qquad Z_{t,c} = \text{Softplus}\!\left(\gamma_c \sum_u W_{c,t,u} V_{u,c} + \delta_c\right)$$
```python
import math

class ChannelIsolatedConceptBlock(nn.Module):
    """[6] MoTIF (NeurIPS'26): Chiếu từng kênh khái niệm độc lập + Per-Concept Affine/Softplus."""
    def __init__(self, num_concepts: int, lam_sparse: float = 1e-3):
        super().__init__()
        self.lam_sparse = lam_sparse
        self.theta_q = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.theta_k = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.theta_v = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.norm = nn.LayerNorm(num_concepts)
        self.gamma = nn.Parameter(torch.ones(1, 1, num_concepts))
        self.delta = nn.Parameter(torch.zeros(1, 1, num_concepts))

    def forward(self, X: torch.Tensor, mask: torch.Tensor | None = None):
        B, T, C = X.shape
        pos = torch.arange(T, device=X.device).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, C, 2, device=X.device).float() * (-math.log(10000.0) / max(C, 2)))
        pe = torch.zeros(T, C, device=X.device)
        pe[:, 0::2] = torch.sin(pos * div[: (C + 1) // 2])
        if C > 1:
            pe[:, 1::2] = torch.cos(pos * div[: C // 2])
        Xp = X + pe.unsqueeze(0)
        # Depthwise Self-Attention: TUYỆT ĐỐI không trộn chéo C khái niệm
        scores = torch.einsum("btc,buc->bctu", Xp * self.theta_q, Xp * self.theta_k)
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, None, :] == 0, -1e9)
        H = self.norm(torch.einsum("bctu,buc->btc", F.softmax(scores, dim=-1), Xp * self.theta_v))
        Z = F.softplus(self.gamma * H + self.delta)                   # >= 0, cân biên từng AU
        return Z, self.lam_sparse * Z.abs().mean()
```

---

### Thiết kế 10/10 — `AU-CPL-CIBM Flagship Concept Block` *(Tổng hợp tinh hoa 8 bài — Tối ưu nhất để nhúng AU & Vượt `CoOp` toàn diện)*
![Thiết kế Khối Concept 10/10](./diagrams/d10_lightweight_baseline_cbm.png)
- **Đầu vào $\rightarrow$ Đầu ra Khối Concept:** Nhận Patch Tokens $P_t$ + đa tầng $\hat{E}(x)$, $N$ cặp cực AU đối lập $(T^+, T^-)$ không chữ `"not"` và kho hành vi $W^*$ $\rightarrow$ Xuất vector khái niệm hoàn chỉnh $Z \in \mathbb{R}^{N + D} \ge 0$ hội tụ đủ 5 phẩm chất: **định vị đúng cơ mặt, giàu thông tin bù, không trôi nghĩa, sạch rò rỉ danh tính và hiệu chỉnh riêng từng kênh**.
- **Cấu trúc 5 tầng tinh lọc liên hoàn bên trong Khối Concept:**
  1. **Grounding Patch-AU + `CPL` Projector (`[1, 7, 8]`):** Mỗi cặp AU đối lập soi đúng ô Patch cơ mặt (`LSI`), đồng thời cho phép tinh chỉnh văn bản cực nhẹ bằng `CPL` đa tầng với $\alpha$ khởi tạo $10^{-4}$ (bảo toàn tri thức CLIP).
  2. **Khử dị hướng $\mu$ & Phép trừ phân cực (`[2, 8]`):** Tính $s_n^+ - s_n^-$ trong không gian đã trừ trung bình $\mu$, loại bỏ nén biên và bệnh mù phủ định.
  3. **Two-Pass Residual Vectors $U$ (`[3, 4]`):** Học thêm $D$ vector phần dư ở Lượt 2 (khi nhánh AU đã khóa) kèm $\mathcal{L}_{\text{sim}}$ ép bám sát kho hành vi học thuật $W^*$.
  4. **Giám thị `CIBM` + Neo AU + Trực giao (`[2, 5]`):** Áp cổ chai biến phân $-\beta\,\text{KL}$ lên toàn bộ $[C_{\text{au}}; C_{\text{res}}]$ để chặn rò rỉ danh tính sinh viên, kèm trực giao $U \perp T_{\text{au}}$ và neo prompt.
  5. **Channel-Isolated Affine + Softplus (`[6]`):** Cân chỉnh biên độ & ngưỡng độc lập từng kênh $\text{Softplus}(\gamma_c c + \delta_c)$ trước khi trả về cho đầu phân loại/mạch thời gian.
- **Tại sao đây là ứng cử viên mạnh nhất để VƯỢT `CoOp` toàn diện:** Có độ nhạy Base & Novel của `CPL`, độ chính xác sát hộp đen nhờ `Res-CBM`, định vị cơ mặt sạch của `Micro-AU CLIP`, sức chống nhiễu cross-subject của `CIBM`, và độ minh bạch 1-1 của `PromptSpLiCE` + `MoTIF`!
- **Công thức Tổng Loss Khối Concept:**
  $$\mathcal{L}_{\text{Concept}} = \beta_{\text{IB}}\,\text{KL}\big(q(c|z)\,\|\,\mathcal{N}(0,I)\big) + \lambda_{\text{sim}}\,\mathcal{L}_{\text{sim}}(U, W^*) + \lambda_{\text{orth}}\|\hat{U} T_+^\top\|_F^2 + \lambda_{\text{pol}}\,\mathcal{L}_{\text{polar}} + \lambda_1\|Z\|_1$$
```python
class FlagshipAUConceptBlock(nn.Module):
    """Tổng hợp tinh hoa 8 bài CHỈ trong 1 Khối Concept để nhúng AU & vượt CoOp toàn diện."""
    def __init__(self, T_pos: torch.Tensor, T_neg: torch.Tensor, W_cand: torch.Tensor,
                 dim: int = 512, num_res: int = 12, beta_ib: float = 0.03):
        super().__init__()
        self.n_au, self.beta_ib = T_pos.size(0), beta_ib
        mu = T_pos.mean(dim=0, keepdim=True)
        self.register_buffer("mu", mu)
        self.register_buffer("Tp0", F.normalize(T_pos - mu, dim=-1))
        self.register_buffer("Tn0", F.normalize(T_neg - mu, dim=-1))
        self.register_buffer("W_cand", F.normalize(W_cand - mu, dim=-1))
        # 1. Patch-to-AU + CPL alpha-gated visual projector
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.cpl_proj = nn.Linear(dim, dim)
        self.alpha = nn.Parameter(torch.tensor(1e-4))
        # 2. Polarity adapter & Two-Pass Residual slots
        self.delta_t = nn.Parameter(torch.zeros_like(T_pos))
        self.U = nn.Parameter(torch.randn(num_res, dim) * 0.02)
        # 3. CIBM variational bottleneck + Per-concept Affine (MoTIF)
        total_c = self.n_au + num_res
        self.logvar_head = nn.Linear(total_c, total_c)
        self.gamma = nn.Parameter(torch.ones(1, total_c))
        self.delta = nn.Parameter(torch.zeros(1, total_c))

    def forward(self, patch_tokens: torch.Tensor, f_cls: torch.Tensor, use_residual: bool = True):
        P_n = F.normalize(patch_tokens - self.mu.unsqueeze(1), dim=-1)
        f_n = F.normalize(f_cls - self.mu, dim=-1)
        # Nhánh 1: AU cục bộ + CPL tinh chỉnh có neo
        Tp = F.normalize(self.Tp0 + self.alpha * self.cpl_proj(self.Tp0) + 0.05 * self.delta_t, dim=-1)
        attn = F.softmax(torch.einsum("nd,bmd->bnm", Tp, self.k_proj(P_n)) / (Tp.size(-1) ** 0.5), dim=-1)
        v_loc = F.normalize(torch.einsum("bnm,bmd->bnd", attn, P_n), dim=-1)
        c_au = (v_loc * Tp.unsqueeze(0)).sum(dim=-1) - (v_loc * self.Tn0.unsqueeze(0)).sum(dim=-1)
        # Nhánh 2: Phần dư Two-Pass
        U_n = F.normalize(self.U, dim=-1)
        c_res = (f_n @ U_n.t()) if use_residual else f_n.new_zeros(f_n.size(0), self.U.size(0))
        c_raw = torch.cat([c_au, c_res], dim=-1)
        # Giám thị CIBM + Hiệu chỉnh kênh MoTIF
        logvar = self.logvar_head(c_raw).clamp(-6.0, 2.0)
        c_ib = c_raw + torch.exp(0.5 * logvar) * torch.randn_like(c_raw) if self.training else c_raw
        Z = F.softplus(self.gamma * c_ib + self.delta)
        # Auxiliary concept losses
        l_ib = -0.5 * (1.0 + logvar - c_raw.pow(2) - logvar.exp()).sum(dim=-1).mean()
        l_sim = 1.0 - (U_n @ self.W_cand.t()).topk(3, dim=-1).values.mean()
        l_orth = (U_n @ Tp.t()).pow(2).mean()
        aux_loss = self.beta_ib * l_ib + 0.1 * l_sim + 0.05 * l_orth + 0.01 * self.delta_t.pow(2).mean() + 1e-3 * Z.abs().mean()
        return Z, attn, aux_loss
```
