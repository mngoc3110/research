# 4 Thiết Kế **Khối Concept** Đã Chắt Lọc (Mỗi Thiết Kế Giải Quyết Nhiều Vấn Đề)

Bộ tài liệu này tổng hợp và **chắt lọc từ 10 phương án đơn nhiệm xuống đúng 4 kiến trúc Khối Concept hoàn chỉnh**, trong đó mỗi kiến trúc **xử lý đồng thời 4–6 vấn đề cốt lõi** rút ra từ 8 bài báo nền tảng (`[1] CPL`, `[2] PromptSpLiCE`, `[3] Res-CBM`, `[4] DN-CBM`, `[5] CIBM`, `[6] MoTIF`, `[7] CLIP-AUTT`, `[8] Micro-AU CLIP`), sẵn sàng **cắm thay thế trực tiếp `PromptLearner (CoOp)`** trong mô hình lớp học realtime (`RAPT-CLIP-RAER`).

---

## Bảng so sánh 4 phương án đã lọc phục vụ họp nhóm chốt kiến trúc

| # | Tên Khối Concept | Số vấn đề giải được cùng lúc | Tốc độ Realtime (`CPU INT8`) | Có Heatmap cơ mặt? | Chống rò rỉ danh tính | Vai trò đề xuất |
| :-: | :--- | :--- | :-: | :-: | :-: | :--- |
| **1** | **Clean-AU Polarity + SpLiCE Block** | **4 vấn đề:** Mù `"not"` (`[8]`) + Dị hướng CLIP (`[2]`) + Trôi nghĩa CoOp (`[2]`) + Lệch thang/Trộn kênh (`[6]`) | **Nhanh nhất (~0 ms trễ thêm)** | Không | Trung bình | **Bản Realtime cắm ngay** |
| **2** | **CPL-AU Residual Concept Block** | **4 vấn đề:** Yếu người mới `Novel` (`[1]`) + Thiếu ý ngoài AU (`[3]`) + Phần dư hộp đen (`[3,4]`) + Cướp việc AU (`[3]`) | Nhanh | Không | Cao (Trực giao + Two-Pass) | **Vượt CoOp mạnh về Accuracy** |
| **3** | **Patch-Graph Honest AU-CIBM Block** | **4 vấn đề:** `[CLS]` nhiễu nền (`[8]`) + AU thiếu liên kết FACS (`[8]`) + Rò rỉ danh tính HS (`[5]`) + Mù `"not"` | Trung bình (trích Patch) | **Có (46 heatmap)** | **Rất cao (`CIBM VIB`)** | **Chuyên sâu Heatmap & Trung thực** |
| **4** | **Unified Flagship AU-CPL-CIBM Block** | **Trọn 6 vấn đề:** Không `"not"` + Trừ $\mu$ + Patch `LSI/GSD` + `CPL` $\alpha=10^{-4}$ + `Two-Pass` + `CIBM` + `Affine` | Trung bình | **Có** | **Rất cao** | **Kiến trúc đích Q1 (1+2+3)** |

---

## Chi tiết từng Thiết kế (1/4 → 4/4)

### Thiết kế 1/4 — `Clean-AU Polarity + SpLiCE Concept Block` *(Bản Tinh Gọn Realtime — Giải Quyết 4 Vấn Đề)*
![Thiết kế 1/4](./diagrams_4_filtered/f1_clean_au_realtime.png)
- **Hợp nhất từ:** `[2] PromptSpLiCE` + `[6] MoTIF` + `[7] CLIP-AUTT` + `[8] Micro-AU CLIP (TextSi fix)`.
- **4 vấn đề giải quyết đồng thời:**
  1. **Mù chữ phủ định `"not"` (`TextSi = +0.994`):** Thay bằng **46 cặp cực đối lập tự nhiên $(T^+, T^-)$** không chứa `"not"` + Loss đẩy cực.
  2. **Dị hướng CLIP & dải điểm bị nén hẹp `0.22–0.28`:** Trừ vector trung bình $\mu = \text{mean}(T_{\text{au}})$ kết hợp hiệu phân cực $c_n = s_n^+ - s_n^-$ trải rộng sắc nét quanh $0$.
  3. **Trôi nghĩa kiểu `CoOp` (`1.6/10` từ sống sót):** Thay `PromptLearner` bằng học trọng số **không âm thưa $W_+ \ge 0$ trong chính cơ sở AU** + Adapter cực nhỏ có neo $\|\Delta_T\|^2$.
  4. **Lệch thang nhạy giữa từng AU & trộn chéo $C \times C$:** Dùng **Per-Concept Affine + Softplus** độc lập từng kênh $\gamma_c, \delta_c$.
- **Khớp vào `RAPT-CLIP-RAER` realtime:** Do cặp cực từ điển $(T^+, T^-)$ chỉ encode 1 lần, suy luận CPU `INT8` giữ nguyên tốc độ (**~0 ms độ trễ thêm**), dùng được ngay trên `face_feat` (46 AU) và `body_feat` (10 hành vi tư thế).
- **Công thức:**
  $$\tilde{v} = \text{norm}(v - \mu), \qquad c_n = \cos(\tilde{v}, \hat{t}_n^+) - \cos(\tilde{v}, \hat{t}_n^-), \qquad Z_c = \text{Softplus}(\gamma_c c_c + \delta_c), \qquad \tilde{z}_k = \text{norm}(W_{+,k}\tilde{T} + \mu)$$
```python
import torch, torch.nn as nn, torch.nn.functional as F

class CleanAURealtimeBlock(nn.Module):
    """[1/4] Giai quyet 4 van de: Mu 'not' + Di huong mu + Troi nghia CoOp + Lech thang AU."""
    def __init__(self, T_pos: torch.Tensor, T_neg: torch.Tensor, num_classes: int = 5):
        super().__init__()
        mu = T_pos.mean(dim=0, keepdim=True)
        self.register_buffer("mu", mu)
        self.register_buffer("Tp0", F.normalize(T_pos - mu, dim=-1))
        self.register_buffer("Tn0", F.normalize(T_neg - mu, dim=-1))
        N = T_pos.size(0)
        self.delta_t = nn.Parameter(torch.zeros_like(T_pos))
        self.W_raw = nn.Parameter(torch.randn(num_classes, N) * 0.02)     # SpLiCE w >= 0
        self.gamma = nn.Parameter(torch.ones(1, N))
        self.delta = nn.Parameter(torch.zeros(1, N))

    def forward(self, v: torch.Tensor):
        v_t = F.normalize(v - self.mu, dim=-1)
        tp = F.normalize(self.Tp0 + 0.05 * self.delta_t, dim=-1)
        tn = self.Tn0
        c_polar = (v_t @ tp.t()) - (v_t @ tn.t())                         # Trải rộng quanh 0
        Z = F.softplus(self.gamma * c_polar + self.delta)                 # Kênh độc lập >= 0
        W_pos = F.relu(self.W_raw)                                        # Tổ hợp không âm AU
        logits = Z @ W_pos.t()
        aux_loss = F.relu((tp * tn).sum(-1) + 0.3).mean() + 1e-2 * W_pos.sum() + 0.05 * self.delta_t.pow(2).mean()
        return Z, logits, aux_loss
```

---

### Thiết kế 2/4 — `CPL-AU Residual Concept Block` *(Bản Đột Phá Độ Chính Xác Vượt `CoOp` — Giải Quyết 4 Vấn Đề)*
![Thiết kế 2/4](./diagrams_4_filtered/f2_cpl_residual_surpass_coop.png)
- **Hợp nhất từ:** `[1] CPL` + `[3] Res-CBM` + `[4] DN-CBM (naming)` + `[7] CLIP-AUTT`.
- **4 vấn đề giải quyết đồng thời:**
  1. **`CoOp` yếu trên người mới / miền mới (`Novel 63.22%`):** Dùng **AU Visual Concept Cache** + Cross-Attention Projector $P$ trên đặc trưng đa tầng $\hat{E}(x)$ với cổng residual khởi tạo $10^{-4}$ (đã vượt `CoOp` cả Base `84.38%` & Novel `78.03%`).
  2. **Thiếu ngữ cảnh ngoài khuôn mặt (*Incompleteness*):** Bổ sung **Nhánh phần dư $U$ (`Two-Pass`: Lượt 1 học nhánh AU, Lượt 2 khóa nhánh AU mới học $U$)** — nhận thẳng `f_body` từ `RAPT-CLIP-RAER` để bắt *chống cằm, cúi đầu, ngáp*.
  3. **Nhánh phần dư dễ biến thành hộp đen:** Ép $U$ kéo sát kho từ hành vi thật $W^*$ bằng $\mathcal{L}_{\text{sim}}$ (đọc tên được $100\%$).
  4. **Phần dư cướp vai trò của nhánh AU:** Đóng băng nhánh AU ở Lượt 2 + phạt trực giao $U \perp T_{\text{au}}$.
- **Công thức:**
  $$c_{\text{au}} = \cos\big(f_{\text{face}}, f_t + \alpha P(f_t, \hat{E}(x))\big) - \cos(f_{\text{face}}, T^-), \qquad \mathcal{L}_{\text{res}} = \lambda_1\mathcal{L}_{\text{sim}}(U, W^*) + \lambda_2\|\hat{U} T_+^\top\|_F^2$$
```python
class CPLResidualConceptBlock(nn.Module):
    """[2/4] Giai quyet 4 van de: Yeu cross-subject + Thieu ngu canh Body + Hop den du + Cuop viec AU."""
    def __init__(self, Tp: torch.Tensor, Tn: torch.Tensor, W_cand: torch.Tensor, dim: int = 512, num_res: int = 12):
        super().__init__()
        mu = Tp.mean(dim=0, keepdim=True)
        self.register_buffer("mu", mu)
        self.register_buffer("Tp", F.normalize(Tp - mu, dim=-1))
        self.register_buffer("Tn", F.normalize(Tn - mu, dim=-1))
        self.register_buffer("W_cand", F.normalize(W_cand - mu, dim=-1))
        dec = nn.TransformerDecoderLayer(d_model=dim, nhead=8, batch_first=True)
        self.projector = nn.TransformerDecoder(dec, num_layers=1)        # CPL Projector P
        self.alpha = nn.Parameter(torch.tensor(1e-4))
        self.U = nn.Parameter(torch.randn(num_res, dim) * 0.02)           # Phần dư Two-Pass
        self.gamma = nn.Parameter(torch.ones(1, Tp.size(0) + num_res))
        self.delta = nn.Parameter(torch.zeros(1, Tp.size(0) + num_res))

    def forward(self, f_face: torch.Tensor, multi_v: torch.Tensor, f_body: torch.Tensor, use_residual: bool = True):
        f_fn = F.normalize(f_face - self.mu, dim=-1)
        f_bn = F.normalize(f_body - self.mu, dim=-1)
        t0 = self.Tp.unsqueeze(0).expand(f_face.size(0), -1, -1)
        t_ref = F.normalize(t0 + self.alpha * self.projector(t0, multi_v), dim=-1)
        c_au = (f_fn.unsqueeze(1) * t_ref).sum(-1) - (f_fn @ self.Tn.t())
        Un = F.normalize(self.U, dim=-1)
        c_res = (f_bn @ Un.t()) if use_residual else f_fn.new_zeros(f_fn.size(0), self.U.size(0))
        Z = F.softplus(self.gamma * torch.cat([c_au, c_res], dim=-1) + self.delta)
        l_sim = 1.0 - (Un @ self.W_cand.t()).topk(3, dim=-1).values.mean()
        l_orth = (Un @ self.Tp.t()).pow(2).mean()
        return Z, 0.1 * l_sim + 0.05 * l_orth
```

---

### Thiết kế 3/4 — `Patch-Graph Honest AU-CIBM Block` *(Bản Định Vị Cơ Mặt & Chống Rò Rỉ Danh Tính — Giải Quyết 4 Vấn Đề)*
![Thiết kế 3/4](./diagrams_4_filtered/f3_patch_graph_cibm.png)
- **Hợp nhất từ:** `[8] Micro-AU CLIP (LSI + GSD + Add)` + `[5] CIBM (Variational IB)` + `[7] CLIP-AUTT`.
- **4 vấn đề giải quyết đồng thời:**
  1. **Vector `[CLS]` toàn ảnh trộn nhiễu nền (`0.730 < 0.759 No CL`):** Mỗi cụm AU làm Query soi trực tiếp trên **196 Patch Tokens** (`Patch-to-AU Local Attention` — `LSI`) cho ra bản đồ nhiệt từng vùng mặt.
  2. **Các AU rời rạc thiếu liên kết sinh học FACS:** Chạy khối **Đồ thị đồng xuất hiện `GDA` + Cộng phần dư (`Add`)** giới hạn $\gamma \le 0.25$ giúp AU yếu (*AU6 nheo mắt*) mượn bằng chứng từ AU rõ (*AU12 cười*).
  3. **Rò rỉ danh tính sinh viên & phông nền lớp học (*Concept Leakage*):** Áp thẳng **Cổ chai biến phân `CIBM` ($-\beta\,\text{KL}(q(c|z)\,\|\,\mathcal{N}(0,I))$)** lên đầu ra tầng khái niệm (cắt `>50%` tạp chất OIS và thắng hộp đen trên `aPY`).
  4. **Trôi Query AU & Mù `"not"`:** Kết hợp cặp cực đối lập không chữ `"not"` + Neo Query + phạt Entropy tập trung lên heatmap $A_n$.
- **Công thức:**
  $$F_n = F_n^{\text{loc}}(P) + \gamma\, F_{G,n}, \qquad c_n = \cos(F_n, T_n^+) - \cos(F_n, T_n^-), \qquad \mathcal{L}_{\text{IB}} = \beta\,\text{KL}\big(q(c|z)\,\|\,\mathcal{N}(0,I)\big) + \lambda_{\text{ent}} H(A)$$
```python
class PatchGraphCIBMBlock(nn.Module):
    """[3/4] Giai quyet 4 van de: Nhieu [CLS] + Thieu dong xuat hien AU + Ro ri danh tinh + Mu 'not'."""
    def __init__(self, Tp: torch.Tensor, Tn: torch.Tensor, dim: int = 512, beta_ib: float = 0.03):
        super().__init__()
        self.beta_ib = beta_ib
        mu = Tp.mean(dim=0, keepdim=True)
        self.register_buffer("mu", mu)
        self.register_buffer("Tp", F.normalize(Tp - mu, dim=-1))
        self.register_buffer("Tn", F.normalize(Tn - mu, dim=-1))
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.q_au, self.k_au, self.v_au = [nn.Linear(dim, dim, bias=False) for _ in range(3)]
        self.gamma_raw = nn.Parameter(torch.tensor(0.0))
        self.logvar = nn.Linear(Tp.size(0), Tp.size(0))

    def forward(self, patch_tokens: torch.Tensor):
        Pn = F.normalize(patch_tokens - self.mu.unsqueeze(1), dim=-1)
        attn_p = F.softmax(torch.einsum("nd,bmd->bnm", self.Tp, self.k_proj(Pn)) / (Pn.size(-1) ** 0.5), dim=-1)
        F_loc = torch.einsum("bnm,bmd->bnd", attn_p, Pn)                  # Nhịp 1: LSI cục bộ từng AU
        attn_g = F.softmax((self.q_au(F_loc) @ self.k_au(F_loc).transpose(-1, -2)) / (Pn.size(-1) ** 0.5), dim=-1)
        F_fin = F.normalize(F_loc + (0.25 * torch.sigmoid(self.gamma_raw)) * (attn_g @ self.v_au(F_loc)), dim=-1)
        c_raw = (F_fin * self.Tp.unsqueeze(0)).sum(-1) - (F_fin * self.Tn.unsqueeze(0)).sum(-1)
        lv = self.logvar(c_raw).clamp(-6.0, 2.0)                          # Giám thị CIBM chống rò rỉ
        c_clean = c_raw + torch.exp(0.5 * lv) * torch.randn_like(c_raw) if self.training else c_raw
        l_ib = -0.5 * (1.0 + lv - c_raw.pow(2) - lv.exp()).sum(-1).mean()
        l_ent = -(attn_p.clamp_min(1e-8) * attn_p.clamp_min(1e-8).log()).sum(-1).mean()
        return c_clean, attn_p, self.beta_ib * l_ib + 0.01 * l_ent
```

---

### Thiết kế 4/4 — `Unified Flagship AU-CPL-CIBM Block` *(Bản Tổng Hợp Đích — Giải Quyết Trọn 6 Vấn Đề Trong 1 Khối)*
![Thiết kế 4/4](./diagrams_4_filtered/f4_unified_flagship.png)
- **Hợp nhất có chọn lọc (không trùng lặp) toàn bộ 8 bài báo:** Thiết kế `1 + 2 + 3` ghép lại thành kiến trúc mục tiêu hoàn chỉnh cho Khối Concept (làm đích cuối cùng trong bài báo Q1, còn `1, 2, 3` đóng vai 3 bước Ablation + phương án triển khai theo cấp độ tài nguyên):
  1. **Mù `"not"` & Dị hướng (`[2, 8]`):** Cặp cực AU tự nhiên + trừ trung bình $\mu$.
  2. **Nhiễu `[CLS]` toàn ảnh & Liên kết AU (`[8]`):** Patch-to-AU `LSI` + `GSD Add`.
  3. **Tổng quát hóa Cross-Subject vượt `CoOp` (`[1, 7]`):** Tinh chỉnh AU nhẹ bằng `CPL Projector` ($\alpha = 10^{-4}$).
  4. **Thiếu dấu hiệu ngoài khuôn mặt (`[3, 4]`):** Nhánh phần dư `Two-Pass` $U$ nối với `f_body` + $\mathcal{L}_{\text{sim}}$ tự gán tên từ $W^*$.
  5. **Rò rỉ danh tính & phông nền (`[5]`):** Cổ chai `CIBM` biến phân + trực giao $U \perp T_+$.
  6. **Lệch thang nhạy & trộn chéo kênh (`[6]`):** `Per-Concept Affine + Softplus` xuất $Z \in \mathbb{R}^{N + D} \ge 0$.
- **Công thức Tổng Loss Khối Concept:**
  $$\mathcal{L}_{\text{Flagship}} = \beta_{\text{IB}}\,\text{KL}\big(q(c|z)\,\|\,\mathcal{N}(0,I)\big) + \lambda_{\text{sim}}\,\mathcal{L}_{\text{sim}}(U, W^*) + \lambda_{\text{orth}}\|\hat{U} T_+^\top\|_F^2 + \lambda_{\text{ent}} H(A) + \lambda_1 \|Z\|_1$$
```python
class UnifiedFlagshipConceptBlock(nn.Module):
    """[4/4] Hop nhat khong trung lap ca 8 bai cho rieng Khoi Concept: giai quyet tron 6 van de."""
    def __init__(self, Tp: torch.Tensor, Tn: torch.Tensor, W_cand: torch.Tensor,
                 dim: int = 512, num_res: int = 12, beta_ib: float = 0.03):
        super().__init__()
        self.beta_ib = beta_ib
        mu = Tp.mean(dim=0, keepdim=True)
        self.register_buffer("mu", mu)
        self.register_buffer("Tp0", F.normalize(Tp - mu, dim=-1))
        self.register_buffer("Tn0", F.normalize(Tn - mu, dim=-1))
        self.register_buffer("W_cand", F.normalize(W_cand - mu, dim=-1))
        self.k_proj, self.cpl_proj = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim)
        self.q_au, self.k_au, self.v_au = [nn.Linear(dim, dim, bias=False) for _ in range(3)]
        self.alpha = nn.Parameter(torch.tensor(1e-4))
        self.gamma_gsd = nn.Parameter(torch.tensor(0.0))
        self.U = nn.Parameter(torch.randn(num_res, dim) * 0.02)
        tot = Tp.size(0) + num_res
        self.logvar = nn.Linear(tot, tot)
        self.gamma = nn.Parameter(torch.ones(1, tot))
        self.delta = nn.Parameter(torch.zeros(1, tot))

    def forward(self, P_face: torch.Tensor, f_body: torch.Tensor, use_residual: bool = True):
        Pn = F.normalize(P_face - self.mu.unsqueeze(1), dim=-1)
        f_bn = F.normalize(f_body - self.mu, dim=-1)
        Tp = F.normalize(self.Tp0 + self.alpha * self.cpl_proj(self.Tp0), dim=-1)
        attn_p = F.softmax(torch.einsum("nd,bmd->bnm", Tp, self.k_proj(Pn)) / (Pn.size(-1) ** 0.5), dim=-1)
        F_loc = torch.einsum("bnm,bmd->bnd", attn_p, Pn)
        attn_g = F.softmax((self.q_au(F_loc) @ self.k_au(F_loc).transpose(-1, -2)) / (Pn.size(-1) ** 0.5), dim=-1)
        F_fin = F.normalize(F_loc + (0.25 * torch.sigmoid(self.gamma_gsd)) * (attn_g @ self.v_au(F_loc)), dim=-1)
        c_au = (F_fin * Tp.unsqueeze(0)).sum(-1) - (F_fin * self.Tn0.unsqueeze(0)).sum(-1)
        Un = F.normalize(self.U, dim=-1)
        c_res = (f_bn @ Un.t()) if use_residual else f_bn.new_zeros(f_bn.size(0), self.U.size(0))
        c_raw = torch.cat([c_au, c_res], dim=-1)
        lv = self.logvar(c_raw).clamp(-6.0, 2.0)
        c_ib = c_raw + torch.exp(0.5 * lv) * torch.randn_like(c_raw) if self.training else c_raw
        Z = F.softplus(self.gamma * c_ib + self.delta)
        l_ib = -0.5 * (1.0 + lv - c_raw.pow(2) - lv.exp()).sum(-1).mean()
        l_sim = 1.0 - (Un @ self.W_cand.t()).topk(3, dim=-1).values.mean()
        l_orth = (Un @ Tp.t()).pow(2).mean()
        l_ent = -(attn_p.clamp_min(1e-8) * attn_p.clamp_min(1e-8).log()).sum(-1).mean()
        loss = self.beta_ib * l_ib + 0.1 * l_sim + 0.05 * l_orth + 0.01 * l_ent + 1e-3 * Z.abs().mean()
        return Z, attn_p, loss
```
