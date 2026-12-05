"""Tái hiện nguyên bản kiến trúc EngageCLIP (Jiang et al., EAAI 2026) — CHƯA tích hợp Concept Block.

Bám sát mục 3.2–3.4 và 4.3 bài báo gốc:
  - Vision Encoder: CLIP ViT-B/32 (`open_clip` pretrained="openai").
  - Text Encoder: 12-layer CLIP Text Transformer (`context_length = 77`), đóng băng hoàn toàn.
  - Temporal Modeling (T.M.):
      * CTA (Cross-frame Temporal Attention) qua message token sinh từ [CLS] mỗi tầng (Eq. 5).
      * IIA (Intra-frame Interaction Attention) trong tầng ViT, bỏ message token trước FFN (Eq. 6–7).
      * Temporal Transformer + AvgPool tạo biểu diễn video `v` (Eq. 3–4).
  - Video Prompt Learning Module (VPLM):
      * LFP: T=20 local frame-level prompts có điều kiện theo [CLS] tầng trước (Eq. 8).
      * GVP: M_v=10 global video-level prompts chèn vào chuỗi token mỗi tầng (Eq. 9–10).
  - Video-aware Text Prompt Learning Module (VTPLM):
      * M_t=8 learnable text context vectors `[u_1..u_{M_t}, {label}]` (Eq. 11).
      * Cross-Attention `MHSA(c, z_bar) + FFN`, cộng residual `c_hat = c + alpha * c_tilde` với `alpha_0 = 0.1` (Eq. 12–13).
  - Loss: Cosine similarity cross-entropy với nhiệt độ `tau = 0.01` (Eq. 16).
"""
from __future__ import annotations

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


@dataclass
class EngageCLIPConfig:
    backbone: str = "ViT-B-32"
    pretrained: str = "openai"
    num_frames: int = 20
    num_global_prompts: int = 10   # M_v = 10 (Fig. 2, EngageCLIP Sec 4.6)
    num_text_prompts: int = 8      # M_t = 8  (Fig. 3, EngageCLIP Sec 4.6)
    temperature: float = 0.01      # tau = 0.01 (Sec 4.3)
    use_temporal: bool = True      # T.M.
    use_vplm: bool = True          # VPLM (GVP + LFP)
    use_local_prompts: bool = True
    use_global_prompts: bool = True
    use_vtplm: bool = True         # Video-aware Text Prompt Learning
    alpha_init: float = 0.1        # Eq. 13
    temporal_heads: int = 8
    vtplm_heads: int = 8
    dropout: float = 0.1
    class_names: tuple[str, ...] = ENGAGENET_CLASS_NAMES


class CrossFrameMessageBlock(nn.Module):
    """Cross-frame Temporal Attention (CTA) qua message token (Eq. 5)."""

    def __init__(self, width: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_proj = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)
        self.cta = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)

    def forward(self, cls_tokens: torch.Tensor) -> torch.Tensor:
        # cls_tokens: (B, T, D)
        m = self.msg_proj(cls_tokens)
        m_norm = self.ln(m)
        attn_out, _ = self.cta(m_norm, m_norm, m_norm, need_weights=False)
        return m + attn_out


class VideoAwareTextPrompter(nn.Module):
    """Video-aware Text Prompt Learning Module (VTPLM, Eq. 12–13)."""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1, alpha_init: float = 0.1) -> None:
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.alpha = nn.Parameter(torch.full((dim,), float(alpha_init)))

    def forward(self, text_emb: torch.Tensor, visual_tokens: torch.Tensor) -> torch.Tensor:
        # text_emb: (B, K, D'), visual_tokens: (B, N, D')
        q = self.ln_q(text_emb)
        kv = self.ln_kv(visual_tokens)
        c_bar = text_emb + self.cross_attn(q, kv, kv, need_weights=False)[0]
        c_tilde = c_bar + self.ffn(self.ln_ffn(c_bar))
        return text_emb + self.alpha * c_tilde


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

        # Lưu giữ các thành phần text encoder của open_clip và đóng băng toàn bộ
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.register_buffer("attn_mask", clip_model.attn_mask.clone(), persistent=False)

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

        # open_clip >= 2.26 (gồm 4.x) mặc định batch_first=True (NLD); chỉ bản cũ mới đặt rõ batch_first=False
        batch_first = bool(getattr(self.transformer, "batch_first", True))
        if not batch_first:
            x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, attn_mask=self.attn_mask.to(x.device))
        if not batch_first:
            x = x.permute(1, 0, 2)  # LND -> NLD

        x = self.ln_final(x).to(self.text_projection.dtype)
        eot_idx = self.tokenized_prompts.argmax(dim=-1)
        x = x[torch.arange(self.num_classes, device=x.device), eot_idx]
        x = x @ self.text_projection
        return x  # (K, D')


class EngageCLIP(nn.Module):
    """Full EngageCLIP model matching Jiang et al. (EAAI 2026)."""

    def __init__(self, cfg: EngageCLIPConfig, clip_model: Any | None = None, tokenizer: Any | None = None) -> None:
        super().__init__()
        self.cfg = cfg

        if clip_model is None or tokenizer is None:
            import open_clip

            clip_model, _, _ = open_clip.create_model_and_transforms(
                cfg.backbone,
                pretrained=cfg.pretrained,
                force_quick_gelu=(cfg.pretrained == "openai"),
            )
            tokenizer = open_clip.get_tokenizer(cfg.backbone)

        self.visual = clip_model.visual
        self.vision_width = int(self.visual.conv1.out_channels)
        self.embed_dim = int(self.visual.proj.shape[1]) if self.visual.proj is not None else self.vision_width
        self.num_layers = len(self.visual.transformer.resblocks)

        # 1. Cross-frame Temporal Attention (CTA) mỗi tầng ViT (Eq. 5)
        if cfg.use_temporal:
            self.cta_blocks = nn.ModuleList(
                [CrossFrameMessageBlock(self.vision_width, num_heads=cfg.temporal_heads, dropout=cfg.dropout)
                 for _ in range(self.num_layers)]
            )
            self.temporal_pos_embed = nn.Parameter(torch.zeros(1, cfg.num_frames, self.embed_dim))
            nn.init.normal_(self.temporal_pos_embed, std=0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=cfg.temporal_heads,
                dim_feedforward=self.embed_dim * 4,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_head = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        else:
            self.cta_blocks = None
            self.temporal_pos_embed = None
            self.temporal_head = None

        # 2. Video Prompt Learning Module: Local Frame Prompts (LFP) + Global Video Prompts (GVP) (Eq. 8–10)
        if cfg.use_vplm and cfg.use_local_prompts:
            self.local_prompts = nn.Parameter(torch.empty(self.num_layers, cfg.num_frames, self.vision_width))
            nn.init.normal_(self.local_prompts, std=0.02)
        else:
            self.local_prompts = None

        if cfg.use_vplm and cfg.use_global_prompts and cfg.num_global_prompts > 0:
            self.global_prompts = nn.Parameter(
                torch.empty(self.num_layers, cfg.num_global_prompts, self.vision_width)
            )
            nn.init.normal_(self.global_prompts, std=0.02)
        else:
            self.global_prompts = None

        # 3. Frozen Text Encoder + Learnable Text Prompts (Eq. 11)
        self.text_encoder = FrozenTextPromptEncoder(
            clip_model=clip_model,
            tokenizer=tokenizer,
            class_names=cfg.class_names,
            num_text_prompts=cfg.num_text_prompts,
        )

        # 4. Video-aware Text Prompt Learning Module (Eq. 12–13)
        if cfg.use_vtplm:
            self.vtplm = VideoAwareTextPrompter(
                dim=self.embed_dim,
                num_heads=cfg.vtplm_heads,
                dropout=cfg.dropout,
                alpha_init=cfg.alpha_init,
            )
        else:
            self.vtplm = None

        self.temperature = float(cfg.temperature)

    def _run_resblock_attn(self, block: nn.Module, x_nld: torch.Tensor) -> torch.Tensor:
        """Apply CLIP ResidualAttentionBlock's pretrained self-attention safely across open_clip versions."""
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
        """Encode video frames `(B, T, 3, H, W)` -> `(video_emb (B, D'), spatial_avg (B, N, D'))`."""
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)

        # Patch embedding + [CLS] + spatial positional embedding (Eq. 1)
        x = self.visual.conv1(x)  # (BT, D, gh, gw)
        x = x.reshape(B * T, self.vision_width, -1).permute(0, 2, 1)  # (BT, N_patch, D)
        cls_tok = self.visual.class_embedding.to(x.dtype).view(1, 1, -1).expand(B * T, 1, -1)
        x = torch.cat([cls_tok, x], dim=1)  # (BT, 1 + N_patch, D)
        x = x + self.visual.positional_embedding.to(x.dtype).unsqueeze(0)
        x = self.visual.ln_pre(x)

        num_base_tokens = x.shape[1]

        for l_idx, block in enumerate(self.visual.transformer.resblocks):
            cls_prev = x[:, 0, :].reshape(B, T, self.vision_width)  # (B, T, D)
            extras: list[torch.Tensor] = []

            # CTA message token (Eq. 5)
            if self.cta_blocks is not None:
                msg_hat = self.cta_blocks[l_idx](cls_prev)  # (B, T, D)
                extras.append(msg_hat.reshape(B * T, 1, self.vision_width))

            # Local Frame-Level Prompt conditioned on [CLS] (Eq. 8)
            if self.local_prompts is not None:
                l_tok = self.local_prompts[l_idx, :T, :].unsqueeze(0) + cls_prev  # (B, T, D)
                extras.append(l_tok.reshape(B * T, 1, self.vision_width))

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

        # Chiếu từ D -> D'
        x_post = self.visual.ln_post(x)
        if self.visual.proj is not None:
            proj_w = self.visual.proj.to(x_post.dtype)
            h_tokens = x_post @ proj_w  # (BT, 1 + N_patch, D')
        else:
            h_tokens = x_post

        h_tokens = h_tokens.reshape(B, T, num_base_tokens, self.embed_dim)
        h_cls = h_tokens[:, :, 0, :]  # (B, T, D')

        # Temporal modeling + AvgPool (Eq. 4)
        if self.temporal_head is not None and self.temporal_pos_embed is not None:
            h_seq = h_cls + self.temporal_pos_embed[:, :T, :]
            h_seq = self.temporal_head(h_seq)
            video_emb = h_seq.mean(dim=1)
        else:
            video_emb = h_cls.mean(dim=1)

        # Trung bình không gian theo trục thời gian z_bar (Eq. 12)
        spatial_avg = h_tokens.mean(dim=1)  # (B, 1 + N_patch, D')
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
        lr_vision: float = 1e-5,
        lr_temporal: float = 1e-2,
        lr_prompts: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        """Tách đúng 3 nhóm LR phân tầng như EngageCLIP Sec 4.3."""
        vision_params: list[nn.Parameter] = []
        temporal_params: list[nn.Parameter] = []
        prompt_params: list[nn.Parameter] = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("visual."):
                vision_params.append(p)
            elif name.startswith(("cta_blocks.", "temporal_head.", "temporal_pos_embed")):
                temporal_params.append(p)
            else:
                prompt_params.append(p)

        groups: list[dict[str, Any]] = []
        if vision_params:
            groups.append({"params": vision_params, "lr": lr_vision, "weight_decay": weight_decay, "name": "vision"})
        if temporal_params:
            groups.append({"params": temporal_params, "lr": lr_temporal, "weight_decay": weight_decay, "name": "temporal"})
        if prompt_params:
            groups.append({"params": prompt_params, "lr": lr_prompts, "weight_decay": weight_decay, "name": "prompts"})
        return groups

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
