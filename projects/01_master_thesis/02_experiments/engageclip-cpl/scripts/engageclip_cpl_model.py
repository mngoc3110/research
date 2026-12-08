"""Mô hình đề xuất **EngageCLIP + CPL** (ghép nối chuẩn xác EngageCLIP 47M + Concept-Guided Prompt Learning, AAAI 2024):

Giữ nguyên 100% Video Branch chuẩn EngageCLIP (khớp Table 4 & 7 + Vita-CLIP + X-CLIP):
  - Khóa 12 block Transformer ViT (`freeze_vit_backbone=True`), mở `ln_post` + `proj`.
  - `time_embed` + `CrossFrameMessageBlock` (`CTA`, 12 heads, zero-init `out_proj`, Eq. 5) + `IIA` (Eq. 6–7).
  - `LFP` (broadcast đủ `T` local prompts cộng `cls_prev` sang mọi khung hình, Eq. 8) + `GVP` (`M_v = 10`, Eq. 9–10).
  - `MultiframeIntegrationTransformer` (MIT, Eq. 4) với outer residual `+ ori_x`, đồng bộ ở cả `e2e_vplm` và `fast_frozen`.

Nâng cấp hoàn chỉnh Nhánh Ngôn ngữ & Tương tác đa phương thức theo CPL (Zhang et al., AAAI 2024):
  1. Từ điển khái niệm sinh từ LLM + lọc 3 tầng (LaBo / LF-CBM) chỉ trên tập Train.
  2. Visual Concept Cache khử hubness + Z-score theo tập Train (truy hồi Top-K khái niệm mỗi video).
  3. Concept-Guided Prompt qua Frozen CLIP Text Encoder sinh `f_t = normalize(E_t(P_c))` (B, 4, D').
  4. Multi-level Visual Projector `P` (Transformer Decoder `norm=None` + `layer_pos`) ánh xạ đặc trưng đa tầng
     ViT -> `f_tv_unit = normalize(P(f_t, E_hat))` (||f_tv_unit|| = 1.0, không bị phình biên độ LayerNorm).
  5. Task Adapter `A` (norm khởi tạo ~1.0) & hợp nhất residual `f_t_tilde = f_t + alpha * f_tv_unit + beta * A`,
     cuối cùng phân loại bằng `cos_sim(v, f_t_tilde) / tau` (Eq. 1–3).
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scripts.cpl_concept_cache import ENGAGENET_CLASS_NAMES
except ImportError:
    from cpl_concept_cache import ENGAGENET_CLASS_NAMES


def _load_clip_backbone_and_tokenizer(backbone: str, pretrained: str) -> tuple[Any, Any]:
    """Ưu tiên `open_clip` (Colab/Kaggle); tự động fallback sang OpenAI `clip` nếu chạy local."""
    try:
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(
            backbone,
            pretrained=pretrained,
            force_quick_gelu=(pretrained == "openai"),
        )
        tokenizer = open_clip.get_tokenizer(backbone)
        return clip_model, tokenizer
    except ImportError:
        import clip

        name_map = {
            "ViT-B-32": "ViT-B/32",
            "ViT-B-16": "ViT-B/16",
            "ViT-L-14": "ViT-L/14",
        }
        clip_model, _ = clip.load(name_map.get(backbone, backbone), device="cpu", jit=False)
        clip_model = clip_model.float()
        if not hasattr(clip_model, "attn_mask"):
            clip_model.register_buffer("attn_mask", clip_model.build_attention_mask(), persistent=False)
        if hasattr(clip_model, "visual") and hasattr(clip_model.visual, "transformer"):
            clip_model.visual.transformer.batch_first = False
        if hasattr(clip_model, "transformer"):
            clip_model.transformer.batch_first = False
        return clip_model, clip.tokenize


def _interpolate_temporal_param(param: torch.Tensor, target_t: int, dim: int) -> torch.Tensor:
    """Nội suy tham số thời gian khi số frame thực tế `T` vượt kích thước mặc định."""
    cur_t = param.shape[dim]
    if target_t <= cur_t:
        return param.narrow(dim, 0, target_t)
    perm = list(range(param.ndim))
    perm.remove(dim)
    perm.append(dim)
    flat = param.permute(*perm).reshape(-1, 1, cur_t)
    resized = F.interpolate(flat, size=target_t, mode="linear", align_corners=False)
    out_shape = [param.shape[i] for i in perm[:-1]] + [target_t]
    inv_perm = [perm.index(i) for i in range(param.ndim)]
    return resized.reshape(*out_shape).permute(*inv_perm)


@dataclass
class EngageCLIPCPLConfig:
    backbone: str = "ViT-B-32"
    pretrained: str = "openai"
    num_frames: int = 20
    num_global_prompts: int = 10      # GVP M_v = 10 (EngageCLIP)
    num_text_prompts: int = 8         # M_t = 8 vector ngữ cảnh CoOp [u_1..u_8, {class}]
    use_coop_prompt: bool = True
    freeze_vit_backbone: bool = True  # Khóa 12 ViT blocks (Sec 3.3.1 & Table 7 ~44-47M params)
    use_temporal: bool = True         # T.M. (CTA + IIA + Multiframe Integration Transformer)
    use_vplm: bool = True             # VPLM (LFP + GVP)
    use_local_prompts: bool = True
    use_global_prompts: bool = True
    # Tham số nguyên khối CPL (Zhang et al., AAAI 2024)
    use_cgp: bool = True              # True = prompt có Top-K concept; False = "A facial sequence of a {class} student."
    use_projector: bool = True        # P (Transformer Decoder)
    use_task_adapter: bool = True     # A (Task Adapter)
    top_k_concepts: int = 6           # K = 6 vừa trọn 77 token CLIP với cụm từ FACS 7-9 từ
    projector_layers: int = 1
    projector_heads: int = 8
    alpha_init: float = 0.10          # Khởi tạo 0.10 giúp Projector P nhận gradient mạnh ngay từ đầu
    beta_init: float = 0.05           # Khởi tạo 0.05 cho Task Adapter A
    max_residual_scale: float = 0.50  # Giới hạn biên độ |alpha_eff|, |beta_eff| <= 0.50 giữ ngôn ngữ prior ổn định
    temperature: float = 0.05         # tau = 0.05 ổn định độ dốc logit chống overfit 79 chủ thể
    cta_heads: int = 12               # 768 // 64 = 12 heads chuẩn ViT-B
    temporal_heads: int = 8
    temporal_layers: int = 1
    dropout: float = 0.15             # Dropout nhánh Video (CTA, MIT)
    cpl_dropout: float = 0.30         # Dropout cho CPL Projector P
    class_names: tuple[str, ...] = ENGAGENET_CLASS_NAMES


class CrossFrameMessageBlock(nn.Module):
    """Cross-frame Temporal Attention (CTA) qua message token (EngageCLIP Eq. 5) với zero-init đầu ra."""

    def __init__(self, width: int, num_heads: int = 12, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_proj = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)
        self.cta = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.msg_proj.weight, std=0.02)
        nn.init.zeros_(self.msg_proj.bias)
        nn.init.trunc_normal_(self.cta.in_proj_weight, std=0.02)
        if self.cta.in_proj_bias is not None:
            nn.init.zeros_(self.cta.in_proj_bias)
        nn.init.zeros_(self.cta.out_proj.weight)
        nn.init.zeros_(self.cta.out_proj.bias)

    def forward(self, cls_tokens: torch.Tensor) -> torch.Tensor:
        m = self.msg_proj(cls_tokens)
        m_norm = self.ln(m)
        attn_out, _ = self.cta(m_norm, m_norm, m_norm, need_weights=False)
        return m + attn_out


class _MITBlock(nn.Module):
    """Một tầng Transformer Pre-LN trong Multiframe Integration Transformer (X-CLIP MIT)."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n1 = self.ln_1(x)
        x = x + self.attn(n1, n1, n1, need_weights=False)[0]
        h = self.drop1(self.act(self.fc1(self.ln_2(x))))
        x = x + self.drop2(self.fc2(h))
        return x


class MultiframeIntegrationTransformer(nn.Module):
    """Tổng hợp đặc trưng chuỗi frame bằng MIT (PosEmbed + Transformer + outer skip `+ ori_x`)."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_frames: int = 20,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.empty(1, num_frames, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([_MITBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)])
        self._init_weights()

    def _init_weights(self) -> None:
        for blk in self.blocks:
            nn.init.trunc_normal_(blk.attn.in_proj_weight, std=0.02)
            if blk.attn.in_proj_bias is not None:
                nn.init.zeros_(blk.attn.in_proj_bias)
            nn.init.trunc_normal_(blk.attn.out_proj.weight, std=0.02)
            nn.init.zeros_(blk.attn.out_proj.bias)
            nn.init.trunc_normal_(blk.fc1.weight, std=0.02)
            nn.init.zeros_(blk.fc1.bias)
            nn.init.zeros_(blk.fc2.weight)
            nn.init.zeros_(blk.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ori_x = x
        t_len = x.shape[1]
        pos = _interpolate_temporal_param(self.pos_embed, t_len, dim=1).to(dtype=x.dtype, device=x.device)
        h = x + pos
        for blk in self.blocks:
            h = blk(h)
        return (h + ori_x).mean(dim=1)


class MultiLevelVisualProjector(nn.Module):
    """Projector `P` (Transformer Decoder) chiếu đặc trưng đa tầng ViT sang không gian văn bản (CPL Eq. 1)."""

    def __init__(
        self,
        vision_width: int,
        embed_dim: int,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
        max_layers: int = 24,
    ) -> None:
        super().__init__()
        self.layer_proj = nn.Sequential(
            nn.Linear(vision_width, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.layer_pos = nn.Parameter(torch.empty(1, max_layers, embed_dim))
        nn.init.trunc_normal_(self.layer_pos, std=0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Bỏ LayerNorm cuối cùng để tránh phình biên độ vector output (~22.6x)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers, norm=None)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, f_t: torch.Tensor, multi_level_vis: torch.Tensor) -> torch.Tensor:
        # f_t: (B, K_cls, D'), multi_level_vis: (B, Q_layers, D_vis)
        q_len = multi_level_vis.shape[1]
        memory = self.layer_proj(multi_level_vis) + self.layer_pos[:, :q_len, :].to(
            dtype=f_t.dtype, device=f_t.device
        )
        return self.decoder(tgt=f_t, memory=memory)


class CPLPredictionHead(nn.Module):
    """Khối CPL Stage (c) dùng chung: Projector P + Task Adapter A + Cosine Similarity (Eq. 1–3)."""

    def __init__(
        self,
        vision_width: int,
        embed_dim: int,
        num_classes: int,
        use_projector: bool = True,
        use_task_adapter: bool = True,
        projector_heads: int = 8,
        projector_layers: int = 1,
        alpha_init: float = 0.10,
        beta_init: float = 0.05,
        max_residual_scale: float = 0.50,
        temperature: float = 0.05,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.max_residual_scale = max(float(max_residual_scale), 1e-4)

        def _inv_tanh_param(val: float) -> nn.Parameter:
            ratio = min(max(float(val) / self.max_residual_scale, -0.95), 0.95)
            return nn.Parameter(torch.full((embed_dim,), math.atanh(ratio)))

        if use_projector:
            self.projector = MultiLevelVisualProjector(
                vision_width=vision_width,
                embed_dim=embed_dim,
                num_heads=projector_heads,
                num_layers=projector_layers,
                dropout=dropout,
            )
            self.alpha = _inv_tanh_param(alpha_init)
        else:
            self.projector = None
            self.alpha = None

        if use_task_adapter:
            self.task_adapter = nn.Parameter(torch.empty(num_classes, embed_dim))
            nn.init.normal_(self.task_adapter, std=float(embed_dim) ** -0.5)
            self.beta = _inv_tanh_param(beta_init)
        else:
            self.task_adapter = None
            self.beta = None

        self.temperature = float(temperature)

    def forward(
        self,
        video_emb: torch.Tensor,
        f_t: torch.Tensor,
        multi_level_vis: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Chuẩn hóa L2 cả f_t và f_tv về chuẩn đơn vị để alpha_eff/beta_eff kiểm soát đúng tỷ lệ residual (Eq. 1–2)
        f_t_unit = F.normalize(f_t.float(), dim=-1, eps=1e-6).to(f_t.dtype)
        f_t_tilde = f_t_unit
        if self.projector is not None and self.alpha is not None:
            f_tv = self.projector(f_t_unit, multi_level_vis)
            f_tv_unit = F.normalize(f_tv.float(), dim=-1, eps=1e-6).to(f_t.dtype)
            alpha_eff = self.max_residual_scale * torch.tanh(self.alpha).to(f_t.dtype)
            f_t_tilde = f_t_tilde + alpha_eff * f_tv_unit
        if self.task_adapter is not None and self.beta is not None:
            beta_eff = self.max_residual_scale * torch.tanh(self.beta).to(f_t.dtype)
            f_t_tilde = f_t_tilde + beta_eff * self.task_adapter.unsqueeze(0)

        v_norm = F.normalize(video_emb, dim=-1, eps=1e-6)
        t_norm = F.normalize(f_t_tilde, dim=-1, eps=1e-6)
        cos_sim = torch.einsum("bd,bkd->bk", v_norm, t_norm)
        logits = cos_sim / self.temperature
        return {
            "logits": logits,
            "cos_sim": cos_sim,
            "video_emb": v_norm,
            "text_emb": t_norm,
            "prior_text_emb": f_t_unit,
        }


class LearnableClassPromptEncoder(nn.Module):
    """Bộ học `M_t = 8` vector ngữ cảnh CoOp `[u_1..u_{M_t}, {class}]` qua Frozen CLIP Text Encoder."""

    def __init__(
        self,
        frozen_text_clip: nn.Module,
        tokenizer: Any,
        class_names: tuple[str, ...],
        text_attn_mask: torch.Tensor,
        accepts_attn_mask: bool,
        num_text_prompts: int = 8,
    ) -> None:
        super().__init__()
        self.frozen_text_clip = frozen_text_clip
        self.num_classes = len(class_names)
        self.num_text_prompts = int(num_text_prompts)
        self._accepts_attn_mask = accepts_attn_mask
        self.register_buffer("text_attn_mask", text_attn_mask.clone(), persistent=False)

        ctx_dim = int(frozen_text_clip.token_embedding.weight.shape[1])
        prefix_str = " ".join(["X"] * self.num_text_prompts)
        prompts_text = [f"{prefix_str} {name}." for name in class_names]
        tokenized = tokenizer(prompts_text)

        with torch.no_grad():
            embedding = frozen_text_clip.token_embedding(tokenized.cpu())

        self.register_buffer("token_prefix", embedding[:, :1, :].clone())
        self.register_buffer("token_suffix", embedding[:, 1 + self.num_text_prompts :, :].clone())
        self.register_buffer("tokenized_prompts", tokenized.clone())

        self.coop_ctx = nn.Parameter(torch.empty(self.num_text_prompts, ctx_dim))
        nn.init.normal_(self.coop_ctx, std=0.02)

    def forward(self) -> torch.Tensor:
        ctx = self.coop_ctx.unsqueeze(0).expand(self.num_classes, -1, -1)
        x = torch.cat(
            [
                self.token_prefix.to(dtype=ctx.dtype, device=ctx.device),
                ctx,
                self.token_suffix.to(dtype=ctx.dtype, device=ctx.device),
            ],
            dim=1,
        )
        x = x + self.frozen_text_clip.positional_embedding.to(dtype=x.dtype, device=x.device)

        batch_first = bool(getattr(self.frozen_text_clip.transformer, "batch_first", True))
        if not batch_first:
            x = x.permute(1, 0, 2)
        if self._accepts_attn_mask:
            x = self.frozen_text_clip.transformer(x, attn_mask=self.text_attn_mask.to(device=x.device))
        else:
            x = self.frozen_text_clip.transformer(x)
        if not batch_first:
            x = x.permute(1, 0, 2)

        x = self.frozen_text_clip.ln_final(x).to(self.frozen_text_clip.text_projection.dtype)
        eot_idx = self.tokenized_prompts.argmax(dim=-1).to(x.device)
        x = x[torch.arange(self.num_classes, device=x.device), eot_idx]
        x = x @ self.frozen_text_clip.text_projection
        return F.normalize(x.float(), dim=-1, eps=1e-6)


class FrozenFastCLIPCPL(nn.Module):
    """Chế độ siêu nhanh cho Colab/Kaggle (đúng Fig. 3c CPL khóa cả Visual & Text Encoder):
    nhận đặc trưng trích sẵn `frame_embs (B, T, D')`, `multi_level_vis (B, Q, D_vis)`, `text_features (B, K, D')`
    và chỉ huấn luyện `MIT + Projector P + Task Adapter A` (~1–2 phút / 50 epoch).
    """

    def __init__(self, cfg: EngageCLIPCPLConfig, vision_width: int = 768, embed_dim: int = 512) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision_width = vision_width
        self.embed_dim = embed_dim
        self.num_classes = len(cfg.class_names)

        if cfg.use_temporal:
            self.temporal_head = MultiframeIntegrationTransformer(
                embed_dim=embed_dim,
                num_frames=cfg.num_frames,
                num_heads=cfg.temporal_heads,
                num_layers=cfg.temporal_layers,
                dropout=cfg.dropout,
            )
        else:
            self.temporal_head = None

        self.cpl_head = CPLPredictionHead(
            vision_width=vision_width,
            embed_dim=embed_dim,
            num_classes=self.num_classes,
            use_projector=cfg.use_projector,
            use_task_adapter=cfg.use_task_adapter,
            projector_heads=cfg.projector_heads,
            projector_layers=cfg.projector_layers,
            alpha_init=cfg.alpha_init,
            beta_init=cfg.beta_init,
            max_residual_scale=cfg.max_residual_scale,
            temperature=cfg.temperature,
            dropout=cfg.cpl_dropout,
        )

    def forward(
        self,
        frame_embs: torch.Tensor,
        multi_level_vis: torch.Tensor,
        text_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = frame_embs.float()
        if self.temporal_head is not None:
            video_emb = self.temporal_head(x)
        else:
            video_emb = x.mean(dim=1)
        return self.cpl_head(video_emb, text_features.to(video_emb.dtype), multi_level_vis.to(video_emb.dtype))

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EngageCLIPCPL(nn.Module):
    """EngageCLIP Video Branch chuẩn ~44M kết hợp nguyên khối Concept-Guided Prompt Learning (CPL)."""

    def __init__(
        self,
        cfg: EngageCLIPCPLConfig,
        clip_model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg

        if clip_model is None or tokenizer is None:
            clip_model, tokenizer = _load_clip_backbone_and_tokenizer(cfg.backbone, cfg.pretrained)

        self.tokenizer = tokenizer
        self.visual = clip_model.visual
        self.vision_width = int(self.visual.conv1.out_channels)
        self.embed_dim = int(self.visual.proj.shape[1]) if self.visual.proj is not None else self.vision_width
        self.num_layers = len(self.visual.transformer.resblocks)
        self.num_classes = len(cfg.class_names)

        # Khóa 12 block Transformer ViT (Sec 3.3.1 & Table 7 ~47M params); giữ ln_post & proj khả huấn
        if cfg.freeze_vit_backbone:
            for name, p in self.visual.named_parameters():
                if not name.startswith(("ln_post", "proj")):
                    p.requires_grad = False

        # Lưu Text Encoder của CLIP nhưng ĐÓNG BĂNG 100%
        self.frozen_text_clip = nn.Module()
        self.frozen_text_clip.token_embedding = clip_model.token_embedding
        self.frozen_text_clip.positional_embedding = clip_model.positional_embedding
        self.frozen_text_clip.transformer = clip_model.transformer
        self.frozen_text_clip.ln_final = clip_model.ln_final
        self.frozen_text_clip.text_projection = clip_model.text_projection
        self.register_buffer("text_attn_mask", clip_model.attn_mask.clone(), persistent=False)
        self._text_accepts_attn_mask = "attn_mask" in inspect.signature(
            self.frozen_text_clip.transformer.forward
        ).parameters
        for p in self.frozen_text_clip.parameters():
            p.requires_grad = False

        cta_heads = cfg.cta_heads if self.vision_width % cfg.cta_heads == 0 else cfg.temporal_heads
        patch_k = tuple(self.visual.conv1.kernel_size)
        patch_area = int(patch_k[0] * patch_k[1])
        vpt_bound = math.sqrt(6.0 / float(3 * patch_area + self.vision_width))

        # 1. EngageCLIP Temporal Module (CTA + Multiframe Integration Transformer)
        if cfg.use_temporal:
            self.cta_blocks = nn.ModuleList(
                [
                    CrossFrameMessageBlock(self.vision_width, num_heads=cta_heads, dropout=cfg.dropout)
                    for _ in range(self.num_layers)
                ]
            )
            self.temporal_head = MultiframeIntegrationTransformer(
                embed_dim=self.embed_dim,
                num_frames=cfg.num_frames,
                num_heads=cfg.temporal_heads,
                num_layers=cfg.temporal_layers,
                dropout=cfg.dropout,
            )
        else:
            self.cta_blocks = None
            self.temporal_head = None

        if cfg.use_temporal or cfg.use_vplm:
            self.time_embed = nn.Parameter(torch.zeros(1, cfg.num_frames, 1, self.vision_width))
        else:
            self.time_embed = None

        # 2. EngageCLIP Video Prompt Learning Module (LFP + GVP)
        if cfg.use_vplm and cfg.use_local_prompts:
            self.local_prompts = nn.Parameter(torch.empty(self.num_layers, cfg.num_frames, self.vision_width))
            nn.init.uniform_(self.local_prompts, -vpt_bound, vpt_bound)
        else:
            self.local_prompts = None

        if cfg.use_vplm and cfg.use_global_prompts and cfg.num_global_prompts > 0:
            self.global_prompts = nn.Parameter(
                torch.empty(self.num_layers, cfg.num_global_prompts, self.vision_width)
            )
            nn.init.uniform_(self.global_prompts, -vpt_bound, vpt_bound)
        else:
            self.global_prompts = None

        # 3. CPL Stage (c): CoOp context [u_1..u_{M_t}] + Multi-level Visual Projector P + Task Adapter A
        if cfg.use_coop_prompt and cfg.num_text_prompts > 0:
            self.coop_prompter = LearnableClassPromptEncoder(
                frozen_text_clip=self.frozen_text_clip,
                tokenizer=self.tokenizer,
                class_names=cfg.class_names,
                text_attn_mask=self.text_attn_mask,
                accepts_attn_mask=self._text_accepts_attn_mask,
                num_text_prompts=cfg.num_text_prompts,
            )
            self.coop_gamma = nn.Parameter(torch.tensor(0.2))
        else:
            self.coop_prompter = None
            self.coop_gamma = None

        self.cpl_head = CPLPredictionHead(
            vision_width=self.vision_width,
            embed_dim=self.embed_dim,
            num_classes=self.num_classes,
            use_projector=cfg.use_projector,
            use_task_adapter=cfg.use_task_adapter,
            projector_heads=cfg.projector_heads,
            projector_layers=cfg.projector_layers,
            alpha_init=cfg.alpha_init,
            beta_init=cfg.beta_init,
            max_residual_scale=cfg.max_residual_scale,
            temperature=cfg.temperature,
            dropout=cfg.cpl_dropout,
        )

    def _run_resblock_attn(self, block: nn.Module, x_nld: torch.Tensor) -> torch.Tensor:
        batch_first = bool(getattr(self.visual.transformer, "batch_first", True))
        x_in = x_nld if batch_first else x_nld.permute(1, 0, 2)
        x_ln = block.ln_1(x_in)
        attn_out = block.attention(x_ln)
        if hasattr(block, "ls_1"):
            attn_out = block.ls_1(attn_out)
        out = x_in + attn_out
        return out if batch_first else out.permute(1, 0, 2)

    def _run_resblock_mlp(self, block: nn.Module, x_nld: torch.Tensor) -> torch.Tensor:
        batch_first = bool(getattr(self.visual.transformer, "batch_first", True))
        x_in = x_nld if batch_first else x_nld.permute(1, 0, 2)
        mlp_out = block.mlp(block.ln_2(x_in))
        if hasattr(block, "ls_2"):
            mlp_out = block.ls_2(mlp_out)
        out = x_in + mlp_out
        return out if batch_first else out.permute(1, 0, 2)

    @torch.no_grad()
    def encode_prompt_texts(self, prompt_texts: list[str], device: torch.device) -> torch.Tensor:
        """Mã hóa danh sách prompt văn bản qua Frozen CLIP Text Encoder."""
        toks = self.tokenizer(prompt_texts).to(device)
        x = self.frozen_text_clip.token_embedding(toks)
        x = x + self.frozen_text_clip.positional_embedding.to(x.dtype)
        batch_first = bool(getattr(self.frozen_text_clip.transformer, "batch_first", True))
        if not batch_first:
            x = x.permute(1, 0, 2)
        if self._text_accepts_attn_mask:
            x = self.frozen_text_clip.transformer(x, attn_mask=self.text_attn_mask.to(device))
        else:
            x = self.frozen_text_clip.transformer(x)
        if not batch_first:
            x = x.permute(1, 0, 2)
        x = self.frozen_text_clip.ln_final(x).to(self.frozen_text_clip.text_projection.dtype)
        eot_idx = toks.argmax(dim=-1)
        x = x[torch.arange(len(prompt_texts), device=device), eot_idx]
        x = x @ self.frozen_text_clip.text_projection
        return F.normalize(x.float(), dim=-1)

    def encode_video(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Trả về `(video_emb (B, D'), multi_level_feats (B, Q, D_vis))`."""
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)

        x = self.visual.conv1(x)
        x = x.reshape(B * T, self.vision_width, -1).permute(0, 2, 1)
        cls_tok = self.visual.class_embedding.to(x.dtype).view(1, 1, -1).expand(B * T, 1, -1)
        x = torch.cat([cls_tok, x], dim=1)
        x = x + self.visual.positional_embedding.to(x.dtype).unsqueeze(0)
        if self.time_embed is not None:
            te = _interpolate_temporal_param(self.time_embed, T, dim=1).to(dtype=x.dtype, device=x.device)
            x = (x.reshape(B, T, -1, self.vision_width) + te).reshape(B * T, -1, self.vision_width)
        x = self.visual.ln_pre(x)

        num_base_tokens = x.shape[1]
        multi_level_list: list[torch.Tensor] = []

        for l_idx, block in enumerate(self.visual.transformer.resblocks):
            cls_prev = x[:, 0, :].reshape(B, T, self.vision_width)
            extras: list[torch.Tensor] = []

            if self.cta_blocks is not None:
                msg_hat = self.cta_blocks[l_idx](cls_prev)
                extras.append(msg_hat.reshape(B * T, 1, self.vision_width))

            # Local Frame-Level Prompts (Eq. 8 & Vita-CLIP): broadcast đủ T tokens sang mọi frame
            if self.local_prompts is not None:
                l_base = _interpolate_temporal_param(self.local_prompts[l_idx], T, dim=0)  # (T, D)
                l_all = l_base.unsqueeze(0) + cls_prev  # (B, T, D)
                l_tok = l_all.unsqueeze(1).expand(B, T, T, self.vision_width).reshape(B * T, T, self.vision_width)
                extras.append(l_tok)

            if self.global_prompts is not None:
                g_tok = self.global_prompts[l_idx].unsqueeze(0).expand(B * T, -1, -1)
                extras.append(g_tok)

            if extras:
                x_cat = torch.cat([x, *extras], dim=1)
                x_cat = self._run_resblock_attn(block, x_cat)
                x = x_cat[:, :num_base_tokens, :]
            else:
                x = self._run_resblock_attn(block, x)

            x = self._run_resblock_mlp(block, x)

            # CPL Eq. 1: Thu thập GAP đặc trưng không gian–thời gian tại mỗi tầng q = 1..Q
            patch_gap = x[:, 1:, :].mean(dim=1).reshape(B, T, self.vision_width).mean(dim=1)  # (B, D_vis)
            multi_level_list.append(patch_gap)

        multi_level_vis = torch.stack(multi_level_list, dim=1)  # (B, Q=12, D_vis)

        cls_post = self.visual.ln_post(x[:, 0, :])
        if self.visual.proj is not None:
            h_cls = cls_post @ self.visual.proj.to(cls_post.dtype)
        else:
            h_cls = cls_post
        h_cls = h_cls.reshape(B, T, self.embed_dim)

        if self.temporal_head is not None:
            video_emb = self.temporal_head(h_cls)
        else:
            video_emb = h_cls.mean(dim=1)

        return video_emb, multi_level_vis

    def forward(
        self,
        frames: torch.Tensor,
        text_features: torch.Tensor | None = None,
        flat_prompt_texts: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            frames: `(B, T, 3, 224, 224)`
            text_features: `(B, K_cls, D')` đã mã hóa trước từ Frozen CLIP Text Encoder (tăng tốc train).
            flat_prompt_texts: Danh sách dài `B * K_cls` câu prompt (nếu chưa precompute `text_features`).
        """
        B = frames.shape[0]
        video_emb, multi_level_vis = self.encode_video(frames)

        if text_features is None:
            if flat_prompt_texts is None:
                flat_prompt_texts = [
                    f"A facial sequence of a {cname} student."
                    for _ in range(B)
                    for cname in self.cfg.class_names
                ]
            f_t_raw = self.encode_prompt_texts(flat_prompt_texts, frames.device).reshape(B, self.num_classes, self.embed_dim)
            f_t = F.normalize(f_t_raw - 0.85 * f_t_raw.mean(dim=1, keepdim=True), dim=-1, eps=1e-6).to(video_emb.dtype)
        else:
            f_t = text_features.to(device=frames.device, dtype=video_emb.dtype)

        if self.coop_prompter is not None and self.coop_gamma is not None:
            coop_emb = self.coop_prompter()  # (K_cls, D')
            coop_debias = F.normalize(coop_emb - 0.85 * coop_emb.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
            f_t = F.normalize(
                f_t.float() + 0.25 * torch.tanh(self.coop_gamma.float()) * coop_debias.unsqueeze(0),
                dim=-1,
                eps=1e-6,
            ).to(video_emb.dtype)

        return self.cpl_head(video_emb, f_t, multi_level_vis)

    def get_video_and_cpl_param_groups(
        self,
        lr_vision: float = 5e-5,
        lr_temporal: float = 2e-4,
        lr_vplm: float = 5e-4,
        lr_cpl: float = 5e-4,
        weight_decay: float = 1e-2,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Tách 4 tier (`vision`, `temporal`, `vplm`, `cpl`) kèm `decay`/`no_decay` và `base_lr` cho AdamW."""
        buckets: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("vision", True): [],
            ("vision", False): [],
            ("temporal", True): [],
            ("temporal", False): [],
            ("vplm", True): [],
            ("vplm", False): [],
            ("cpl", True): [],
            ("cpl", False): [],
        }
        no_decay_kw = ("bias", "ln", "norm", "prompts", "embed", "pos", "alpha", "beta", "task_adapter", "coop")

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("visual."):
                tier = "vision"
            elif name.startswith(("cta_blocks.", "temporal_head.")):
                tier = "temporal"
            elif name.startswith(("local_prompts", "global_prompts", "time_embed")):
                tier = "vplm"
            else:
                tier = "cpl"

            is_no_decay = p.ndim < 2 or any(kw in name.lower() for kw in no_decay_kw)
            buckets[(tier, not is_no_decay)].append(p)

        lr_map = {
            "vision": float(lr_vision),
            "temporal": float(lr_temporal),
            "vplm": float(lr_vplm),
            "cpl": float(lr_cpl),
        }

        video_groups: list[dict[str, Any]] = []
        for tier in ("vision", "temporal", "vplm"):
            lr_val = lr_map[tier]
            if buckets[(tier, True)]:
                video_groups.append(
                    {
                        "params": buckets[(tier, True)],
                        "lr": lr_val,
                        "base_lr": lr_val,
                        "weight_decay": float(weight_decay),
                        "name": f"{tier}_decay",
                    }
                )
            if buckets[(tier, False)]:
                video_groups.append(
                    {
                        "params": buckets[(tier, False)],
                        "lr": lr_val,
                        "base_lr": lr_val,
                        "weight_decay": 0.0,
                        "name": f"{tier}_nodecay",
                    }
                )

        cpl_groups: list[dict[str, Any]] = []
        lr_cpl_val = lr_map["cpl"]
        if buckets[("cpl", True)]:
            cpl_groups.append(
                {
                    "params": buckets[("cpl", True)],
                    "lr": lr_cpl_val,
                    "base_lr": lr_cpl_val,
                    "weight_decay": float(weight_decay),
                    "name": "cpl_decay",
                }
            )
        if buckets[("cpl", False)]:
            cpl_groups.append(
                {
                    "params": buckets[("cpl", False)],
                    "lr": lr_cpl_val,
                    "base_lr": lr_cpl_val,
                    "weight_decay": 0.0,
                    "name": "cpl_nodecay",
                }
            )

        return video_groups, cpl_groups

    def get_optimizer_param_groups(
        self,
        lr_vision: float = 5e-5,
        lr_temporal: float = 2e-4,
        lr_cpl: float = 5e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Trả về toàn bộ parameter groups (`vision`, `temporal`, `vplm`, `cpl`) dùng chung 1 AdamW."""
        video_groups, cpl_groups = self.get_video_and_cpl_param_groups(
            lr_vision=lr_vision,
            lr_temporal=lr_temporal,
            lr_vplm=lr_cpl,
            lr_cpl=lr_cpl,
            weight_decay=weight_decay,
        )
        return video_groups + cpl_groups

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
