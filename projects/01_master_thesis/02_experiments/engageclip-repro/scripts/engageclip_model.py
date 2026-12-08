"""Tái hiện chuẩn xác kiến trúc EngageCLIP (Jiang et al., EAAI 2026) — khớp Table 4 & 7 (~46–47M tham số khả huấn).

Bám sát mục 3.2–3.4, 4.3 bài báo gốc và hai mã nguồn nền tảng (Vita-CLIP + X-CLIP):
  - Vision Encoder: CLIP ViT-B/32 (`open_clip` pretrained="openai", fallback OpenAI `clip`).
      * Theo Mục 3.3.1 ("frozen self-attention layers") & Table 4/7 (47.2M params vs X-CLIP 132M):
        khóa 12 block Transformer của ViT, mở `ln_post` + `proj` cùng các khối thích ứng video.
  - Text Encoder: 12-layer CLIP Text Transformer (`context_length = 77`), đóng băng hoàn toàn.
  - Temporal Modeling (T.M.):
      * CTA (Cross-frame Temporal Attention, 12 heads, zero-init `out_proj`) qua message token sinh từ [CLS] (Eq. 5).
      * IIA (Intra-frame Interaction Attention) trong tầng ViT, bỏ message token trước FFN (Eq. 6–7).
      * Multiframe Integration Transformer (`MIT`: PosEmbed + Pre-LN Transformer + outer residual `+ ori_x`, Eq. 4).
  - Video Prompt Learning Module (VPLM — Vita-CLIP):
      * Time embedding + LFP (`T` local frame prompts cộng `cls_prev` và broadcast đủ `T` token sang mọi khung hình, Eq. 8).
      * GVP (`M_v = 10` global video-level prompts chèn vào chuỗi token mỗi tầng, Eq. 9–10).
  - Video-aware Text Prompt Learning Module (VTPLM — X-CLIP `VideoSpecificPrompt`):
      * `M_t = 8` learnable text context vectors `[u_1..u_{M_t}, {label}]` (Eq. 11).
      * Dedicated `prompts_visual_ln + prompts_visual_proj` chiếu patch tokens không gian-thời gian.
      * Multi-layer Cross-Attention + FFN (`vtplm_layers = 2`), cộng residual unit-scale `c_hat = c + alpha * normalize(delta)` (Eq. 12–13).
  - Loss: Cosine similarity cross-entropy với nhiệt độ `tau = 0.01` (Eq. 16).
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ENGAGENET_CLASS_NAMES: tuple[str, ...] = (
    "Not Engaged",
    "Barely Engaged",
    "Engaged",
    "Highly Engaged",
)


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
class EngageCLIPConfig:
    backbone: str = "ViT-B-32"
    pretrained: str = "openai"
    num_frames: int = 20
    num_global_prompts: int = 10   # M_v = 10 (Fig. 2, EngageCLIP Sec 4.6)
    num_text_prompts: int = 8      # M_t = 8  (Fig. 3, EngageCLIP Sec 4.6)
    temperature: float = 0.01      # tau = 0.01 (Sec 4.3)
    freeze_vit_backbone: bool = True  # Khóa 12 ViT blocks (Sec 3.3.1 & Table 7 ~47M params)
    use_temporal: bool = True      # T.M.
    use_vplm: bool = True          # VPLM (GVP + LFP)
    use_local_prompts: bool = True
    use_global_prompts: bool = True
    use_vtplm: bool = True         # Video-aware Text Prompt Learning
    alpha_init: float = 0.1        # Eq. 13
    cta_heads: int = 12            # 768 // 64 = 12 heads chuẩn ViT-B
    temporal_heads: int = 8        # 512 // 64 = 8 heads chuẩn MIT
    temporal_layers: int = 1
    vtplm_heads: int = 8
    vtplm_layers: int = 2          # X-CLIP VideoSpecificPrompt mặc định 2 lớp
    dropout: float = 0.1
    class_names: tuple[str, ...] = ENGAGENET_CLASS_NAMES


class CrossFrameMessageBlock(nn.Module):
    """Cross-frame Temporal Attention (CTA) qua message token (Eq. 5) với zero-init đầu ra."""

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
        # cls_tokens: (B, T, D)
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
            # Zero-init lớp ra cuối để Epoch 1 bảo toàn trung bình đặc trưng CLIP gốc
            nn.init.zeros_(blk.fc2.weight)
            nn.init.zeros_(blk.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D')
        ori_x = x
        t_len = x.shape[1]
        pos = _interpolate_temporal_param(self.pos_embed, t_len, dim=1).to(dtype=x.dtype, device=x.device)
        h = x + pos
        for blk in self.blocks:
            h = blk(h)
        return (h + ori_x).mean(dim=1)


class _VTPLMBlock(nn.Module):
    """Một khối Cross-Attention + FFN trong Video-aware Text Prompt Learning Module."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q_text: torch.Tensor, kv_visual: torch.Tensor) -> torch.Tensor:
        q = self.ln_q(q_text)
        x = q_text + self.cross_attn(q, kv_visual, kv_visual, need_weights=False)[0]
        x = x + self.ffn(self.ln_ffn(x))
        return x


class VideoAwareTextPrompter(nn.Module):
    """Video-aware Text Prompt Learning Module (VTPLM, Eq. 12–13 & X-CLIP VideoSpecificPrompt)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        alpha_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_kv = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([_VTPLMBlock(dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)])
        self.alpha = nn.Parameter(torch.full((dim,), float(alpha_init)))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)

    def forward(self, text_emb: torch.Tensor, visual_tokens: torch.Tensor) -> torch.Tensor:
        # text_emb: (B, K, D'), visual_tokens: (B, N, D')
        kv = self.norm_kv(visual_tokens)
        delta = text_emb
        for blk in self.blocks:
            delta = blk(delta, kv)
        delta_unit = F.normalize(delta.float(), dim=-1).to(text_emb.dtype)
        return text_emb + self.alpha * delta_unit


class FrozenTextPromptEncoder(nn.Module):
    """Learnable context vectors `[u_1..u_{M_t}, {label}]` + frozen 12-layer CLIP text encoder (Eq. 11)."""

    def __init__(
        self,
        clip_model: Any,
        tokenizer: Any,
        class_names: tuple[str, ...],
        num_text_prompts: int = 8,
    ) -> None:
        super().__init__()
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.num_text_prompts = int(num_text_prompts)

        # Lưu giữ các thành phần text encoder của CLIP và đóng băng toàn bộ
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.register_buffer("attn_mask", clip_model.attn_mask.clone(), persistent=False)
        self._accepts_attn_mask = "attn_mask" in inspect.signature(self.transformer.forward).parameters

        for p in self.parameters():
            p.requires_grad = False

        ctx_dim = int(self.token_embedding.weight.shape[1])
        prefix_str = " ".join(["X"] * self.num_text_prompts)
        prompts_text = [f"{prefix_str} {name}." for name in self.class_names]
        tokenized = tokenizer(prompts_text)  # (K, 77)

        with torch.no_grad():
            embedding = self.token_embedding(tokenized)  # (K, 77, ctx_dim)

        # Tách SOS (vị trí 0), context learnable (1..M_t), và phần tên lớp + EOS + pad (M_t+1..76)
        self.register_buffer("token_prefix", embedding[:, :1, :].clone())
        self.register_buffer("token_suffix", embedding[:, 1 + self.num_text_prompts :, :].clone())
        self.register_buffer("tokenized_prompts", tokenized.clone())

        # Khởi tạo context vectors khả huấn (Eq. 11)
        self.ctx = nn.Parameter(torch.empty(self.num_text_prompts, ctx_dim))
        nn.init.normal_(self.ctx, std=0.02)

    def forward(self) -> torch.Tensor:
        ctx = self.ctx.unsqueeze(0).expand(self.num_classes, -1, -1)  # (K, M_t, ctx_dim)
        x = torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)  # (K, 77, ctx_dim)
        x = x + self.positional_embedding.to(x.dtype)

        batch_first = bool(getattr(self.transformer, "batch_first", True))
        if not batch_first:
            x = x.permute(1, 0, 2)  # NLD -> LND
        if self._accepts_attn_mask:
            x = self.transformer(x, attn_mask=self.attn_mask.to(x.device))
        else:
            x = self.transformer(x)
        if not batch_first:
            x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_final(x).to(self.text_projection.dtype)
        eot_idx = self.tokenized_prompts.argmax(dim=-1)
        x = x[torch.arange(self.num_classes, device=x.device), eot_idx]
        x = x @ self.text_projection
        return x  # (K, D')


class EngageCLIP(nn.Module):
    """Full EngageCLIP model matching Jiang et al. (EAAI 2026) ~46–47M trainable params."""

    def __init__(self, cfg: EngageCLIPConfig, clip_model: Any | None = None, tokenizer: Any | None = None) -> None:
        super().__init__()
        self.cfg = cfg

        if clip_model is None or tokenizer is None:
            clip_model, tokenizer = _load_clip_backbone_and_tokenizer(cfg.backbone, cfg.pretrained)

        self.visual = clip_model.visual
        self.vision_width = int(self.visual.conv1.out_channels)
        self.embed_dim = int(self.visual.proj.shape[1]) if self.visual.proj is not None else self.vision_width
        self.num_layers = len(self.visual.transformer.resblocks)

        # Khóa 12 block Transformer ViT (Sec 3.3.1 & Table 7 ~47.2M params); giữ ln_post & proj khả huấn
        if cfg.freeze_vit_backbone:
            for name, p in self.visual.named_parameters():
                if not name.startswith(("ln_post", "proj")):
                    p.requires_grad = False

        cta_heads = cfg.cta_heads if self.vision_width % cfg.cta_heads == 0 else cfg.temporal_heads
        patch_k = tuple(self.visual.conv1.kernel_size)
        patch_area = int(patch_k[0] * patch_k[1])
        vpt_bound = math.sqrt(6.0 / float(3 * patch_area + self.vision_width))

        # 1. Cross-frame Temporal Attention (CTA, Eq. 5) + Multiframe Integration Transformer (Eq. 4)
        if cfg.use_temporal:
            self.cta_blocks = nn.ModuleList(
                [CrossFrameMessageBlock(self.vision_width, num_heads=cta_heads, dropout=cfg.dropout)
                 for _ in range(self.num_layers)]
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

        # Time embedding chuẩn Vita-CLIP thêm trước các block ViT khi bật temporal hoặc VPLM
        if cfg.use_temporal or cfg.use_vplm:
            self.time_embed = nn.Parameter(torch.zeros(1, cfg.num_frames, 1, self.vision_width))
        else:
            self.time_embed = None

        # 2. Video Prompt Learning Module: Local Frame Prompts (LFP) + Global Video Prompts (GVP) (Eq. 8–10)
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

        # 3. Frozen Text Encoder + Learnable Text Prompts (Eq. 11)
        self.text_encoder = FrozenTextPromptEncoder(
            clip_model=clip_model,
            tokenizer=tokenizer,
            class_names=cfg.class_names,
            num_text_prompts=cfg.num_text_prompts,
        )

        # 4. Video-aware Text Prompt Learning Module (Eq. 12–13 + X-CLIP spatial visual projection)
        if cfg.use_vtplm:
            self.prompts_visual_ln = nn.LayerNorm(self.vision_width)
            self.prompts_visual_proj = nn.Parameter(torch.empty(self.vision_width, self.embed_dim))
            nn.init.trunc_normal_(self.prompts_visual_proj, std=0.02)
            self.vtplm = VideoAwareTextPrompter(
                dim=self.embed_dim,
                num_heads=cfg.vtplm_heads,
                num_layers=cfg.vtplm_layers,
                dropout=cfg.dropout,
                alpha_init=cfg.alpha_init,
            )
        else:
            self.prompts_visual_ln = None
            self.prompts_visual_proj = None
            self.vtplm = None

        self.temperature = float(cfg.temperature)

    def _run_resblock_attn(self, block: nn.Module, x_nld: torch.Tensor) -> torch.Tensor:
        """Apply CLIP ResidualAttentionBlock's pretrained self-attention safely across open_clip & openai clip."""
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

    def encode_video(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode video frames `(B, T, 3, H, W)` -> `(video_emb (B, D'), spatial_avg (B, N_patch, D'))`."""
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)

        # Patch embedding + [CLS] + spatial positional embedding + temporal embedding (Eq. 1)
        x = self.visual.conv1(x)  # (BT, D, gh, gw)
        x = x.reshape(B * T, self.vision_width, -1).permute(0, 2, 1)  # (BT, N_patch, D)
        cls_tok = self.visual.class_embedding.to(x.dtype).view(1, 1, -1).expand(B * T, 1, -1)
        x = torch.cat([cls_tok, x], dim=1)  # (BT, 1 + N_patch, D)
        x = x + self.visual.positional_embedding.to(x.dtype).unsqueeze(0)
        if self.time_embed is not None:
            te = _interpolate_temporal_param(self.time_embed, T, dim=1).to(dtype=x.dtype, device=x.device)
            x = (x.reshape(B, T, -1, self.vision_width) + te).reshape(B * T, -1, self.vision_width)
        x = self.visual.ln_pre(x)

        num_base_tokens = x.shape[1]

        for l_idx, block in enumerate(self.visual.transformer.resblocks):
            cls_prev = x[:, 0, :].reshape(B, T, self.vision_width)  # (B, T, D)
            extras: list[torch.Tensor] = []

            # CTA message token (Eq. 5)
            if self.cta_blocks is not None:
                msg_hat = self.cta_blocks[l_idx](cls_prev)  # (B, T, D)
                extras.append(msg_hat.reshape(B * T, 1, self.vision_width))

            # Local Frame-Level Prompts (Eq. 8 & Vita-CLIP): broadcast đủ T tokens sang mọi frame
            if self.local_prompts is not None:
                l_base = _interpolate_temporal_param(self.local_prompts[l_idx], T, dim=0)  # (T, D)
                l_all = l_base.unsqueeze(0) + cls_prev  # (B, T, D)
                l_tok = l_all.unsqueeze(1).expand(B, T, T, self.vision_width).reshape(B * T, T, self.vision_width)
                extras.append(l_tok)

            # Global Video-Level Prompts (Eq. 9)
            if self.global_prompts is not None:
                g_tok = self.global_prompts[l_idx].unsqueeze(0).expand(B * T, -1, -1)  # (BT, M_v, D)
                extras.append(g_tok)

            if extras:
                x_cat = torch.cat([x, *extras], dim=1)
                x_cat = self._run_resblock_attn(block, x_cat)
                # Loại bỏ message token & prompt tokens trước khi qua FFN (Eq. 7 & 10)
                x = x_cat[:, :num_base_tokens, :]
            else:
                x = self._run_resblock_attn(block, x)

            x = self._run_resblock_mlp(block, x)

        # Chiếu [CLS] qua ln_post @ visual.proj (Eq. 3)
        cls_post = self.visual.ln_post(x[:, 0, :])
        if self.visual.proj is not None:
            h_cls = cls_post @ self.visual.proj.to(cls_post.dtype)
        else:
            h_cls = cls_post
        h_cls = h_cls.reshape(B, T, self.embed_dim)  # (B, T, D')

        # Multiframe Integration Transformer + AvgPool (Eq. 4)
        if self.temporal_head is not None:
            video_emb = self.temporal_head(h_cls)
        else:
            video_emb = h_cls.mean(dim=1)

        # Chiếu patch tokens riêng cho VTPLM (X-CLIP prompts_visual_ln + prompts_visual_proj)
        if self.prompts_visual_ln is not None and self.prompts_visual_proj is not None:
            sp_tokens = self.prompts_visual_ln(x[:, 1:, :]) @ self.prompts_visual_proj.to(x.dtype)
            spatial_avg = sp_tokens.reshape(B, T, -1, self.embed_dim).mean(dim=1)
        else:
            spatial_avg = h_cls

        return video_emb, spatial_avg

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        video_emb, spatial_avg = self.encode_video(frames)
        text_emb = self.text_encoder().unsqueeze(0).expand(frames.shape[0], -1, -1)  # (B, K, D')

        if self.vtplm is not None:
            text_hat = self.vtplm(text_emb, spatial_avg)  # (B, K, D')
        else:
            text_hat = text_emb

        v_norm = F.normalize(video_emb, dim=-1)
        t_norm = F.normalize(text_hat, dim=-1)
        cos_sim = torch.einsum("bd,bkd->bk", v_norm, t_norm)  # (B, K)
        logits = cos_sim / self.temperature
        return {"logits": logits, "cos_sim": cos_sim, "video_emb": v_norm, "text_emb": t_norm}

    def get_optimizer_param_groups(
        self,
        lr_vision: float = 5e-5,
        lr_temporal: float = 2e-4,
        lr_prompts: float = 5e-4,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Tách 3 tier LR (`vision`, `temporal`, `prompts`) kèm nhánh `decay`/`no_decay` cho AdamW."""
        buckets: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("vision", True): [],
            ("vision", False): [],
            ("temporal", True): [],
            ("temporal", False): [],
            ("prompts", True): [],
            ("prompts", False): [],
        }
        no_decay_kw = ("bias", "ln", "norm", "prompts", "embed", "pos", "ctx", "alpha")

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("visual."):
                tier = "vision"
            elif name.startswith(("cta_blocks.", "temporal_head.")):
                tier = "temporal"
            else:
                tier = "prompts"

            is_no_decay = (
                p.ndim < 2
                or (
                    name != "prompts_visual_proj"
                    and any(kw in name.lower() for kw in no_decay_kw)
                )
            )
            buckets[(tier, not is_no_decay)].append(p)

        lr_map = {
            "vision": float(lr_vision),
            "temporal": float(lr_temporal),
            "prompts": float(lr_prompts),
        }
        groups: list[dict[str, Any]] = []
        for tier in ("vision", "temporal", "prompts"):
            lr_val = lr_map[tier]
            if buckets[(tier, True)]:
                groups.append(
                    {
                        "params": buckets[(tier, True)],
                        "lr": lr_val,
                        "base_lr": lr_val,
                        "weight_decay": float(weight_decay),
                        "name": f"{tier}_decay",
                    }
                )
            if buckets[(tier, False)]:
                groups.append(
                    {
                        "params": buckets[(tier, False)],
                        "lr": lr_val,
                        "base_lr": lr_val,
                        "weight_decay": 0.0,
                        "name": f"{tier}_nodecay",
                    }
                )
        return groups

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
