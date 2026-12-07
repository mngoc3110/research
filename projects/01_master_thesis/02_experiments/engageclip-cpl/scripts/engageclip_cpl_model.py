"""Mô hình EngageCLIP + Concept-Guided Prompt Learning (CPL, Zhang et al., AAAI 2024).

Giữ nguyên 100% Video Branch của EngageCLIP (Jiang et al., EAAI 2026) và THAY THẾ hoàn toàn
nhánh `Text Prompt Learner ([u_1..u_8]) + VTPLM` bằng nguyên khối CPL:
  1. Video Branch (giữ nguyên EngageCLIP):
       - CLIP ViT-B/32 Image Encoder (12 blocks, LR 1e-5)
       - Cross-frame Temporal Attention (CTA message token) + IIA (Eq. 5–7)
       - Video Prompt Learning Module: LFP (T=20) + GVP (M_v=10) (Eq. 8–10)
       - Temporal Head (1-L Transformer) + AvgPool -> vector video `v` (Eq. 4)
       - Đồng thời thu thập đặc trưng đa tầng `E_hat(V)` từ tất cả `Q=12` tầng ViT (GAP không gian + thời gian).
  2. CPL Branch (thay cho CoOp-style Text Prompt Learner + VTPLM):
       - Concept-Guided Prompting (Stage b): "A facial sequence of a {class} student showing {Top-K concepts}."
       - Frozen CLIP Text Encoder (đóng băng 100%, không còn vector ẩn `[u_1..u_8]`) -> `f_t` (B, 4, D').
       - Multi-level Visual Projector `P` (Transformer Decoder, CPL Eq. 1): `f_tv = P(f_t, E_hat(V))`.
       - Task Adapter `A` + Residual Scaling (CPL Eq. 2): `f_t_tilde = f_t + alpha * f_tv + beta * A` (alpha_0=beta_0=1e-4).
  3. Cosine Prediction (CPL Eq. 3 / EngageCLIP Eq. 16):
       - `logits = cos(v, f_t_tilde) / tau` (`tau = 0.01`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scripts.cpl_concept_cache import ENGAGENET_CLASS_NAMES
except ImportError:
    from cpl_concept_cache import ENGAGENET_CLASS_NAMES


@dataclass
class EngageCLIPCPLConfig:
    backbone: str = "ViT-B-32"
    pretrained: str = "openai"
    num_frames: int = 20
    num_global_prompts: int = 10      # GVP M_v = 10 (EngageCLIP)
    use_temporal: bool = True         # T.M. (CTA + IIA + temporal head)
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
    alpha_init: float = 1e-4          # CPL Eq. 2 (khởi tạo nhỏ giữ nguyên tri thức ngôn ngữ CLIP)
    beta_init: float = 1e-4           # CPL Eq. 2
    temperature: float = 0.01         # tau = 0.01 khớp EngageCLIP Sec 4.3 & CPL Eq. 3
    temporal_heads: int = 8
    dropout: float = 0.1              # Giữ nguyên Video Branch (CTA, TemporalHead) y hệt EngageCLIP gốc
    cpl_dropout: float = 0.2          # Dropout riêng cho CPL Projector P
    class_names: tuple[str, ...] = ENGAGENET_CLASS_NAMES


class CrossFrameMessageBlock(nn.Module):
    """Cross-frame Temporal Attention (CTA) qua message token (EngageCLIP Eq. 5)."""

    def __init__(self, width: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.msg_proj = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)
        self.cta = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)

    def forward(self, cls_tokens: torch.Tensor) -> torch.Tensor:
        m = self.msg_proj(cls_tokens)
        m_norm = self.ln(m)
        attn_out, _ = self.cta(m_norm, m_norm, m_norm, need_weights=False)
        return m + attn_out


class MultiLevelVisualProjector(nn.Module):
    """Projector `P` (Transformer Decoder) chiếu đặc trưng đa tầng ViT sang không gian văn bản (CPL Eq. 1)."""

    def __init__(
        self,
        vision_width: int,
        embed_dim: int,
        num_heads: int = 8,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer_proj = nn.Sequential(
            nn.Linear(vision_width, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers, norm=nn.LayerNorm(embed_dim))

    def forward(self, f_t: torch.Tensor, multi_level_vis: torch.Tensor) -> torch.Tensor:
        # f_t: (B, K_cls, D'), multi_level_vis: (B, Q_layers, D_vis)
        memory = self.layer_proj(multi_level_vis)  # (B, Q_layers, D')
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
        alpha_init: float = 1e-4,
        beta_init: float = 1e-4,
        temperature: float = 0.01,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if use_projector:
            self.projector = MultiLevelVisualProjector(
                vision_width=vision_width,
                embed_dim=embed_dim,
                num_heads=projector_heads,
                num_layers=projector_layers,
                dropout=dropout,
            )
            self.alpha = nn.Parameter(torch.full((embed_dim,), float(alpha_init)))
        else:
            self.projector = None
            self.alpha = None

        if use_task_adapter:
            self.task_adapter = nn.Parameter(torch.empty(num_classes, embed_dim))
            nn.init.normal_(self.task_adapter, std=0.02)
            self.beta = nn.Parameter(torch.full((embed_dim,), float(beta_init)))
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
        # Chuẩn hóa f_t về vector đơn vị trước khi chiếu và cộng residual (đúng quy mô Eq. 1–2 CPL)
        f_t_unit = F.normalize(f_t.float(), dim=-1).to(f_t.dtype)
        f_t_tilde = f_t_unit
        if self.projector is not None and self.alpha is not None:
            f_tv = self.projector(f_t_unit, multi_level_vis)
            f_t_tilde = f_t_tilde + self.alpha * f_tv
        if self.task_adapter is not None and self.beta is not None:
            f_t_tilde = f_t_tilde + self.beta * self.task_adapter.unsqueeze(0)

        v_norm = F.normalize(video_emb, dim=-1)
        t_norm = F.normalize(f_t_tilde, dim=-1)
        cos_sim = torch.einsum("bd,bkd->bk", v_norm, t_norm)
        logits = cos_sim / self.temperature
        return {"logits": logits, "cos_sim": cos_sim, "video_emb": v_norm, "text_emb": t_norm}


class FrozenFastCLIPCPL(nn.Module):
    """Chế độ siêu nhanh cho Colab (đúng Fig. 3c CPL khóa cả Visual & Text Encoder):
    nhận đặc trưng trích sẵn `frame_embs (B, T, D')`, `multi_level_vis (B, Q, D_vis)`, `text_features (B, K, D')`
    và chỉ huấn luyện `Temporal Head + Projector P + Task Adapter A` (~1–2 phút / 50 epoch).
    """

    def __init__(self, cfg: EngageCLIPCPLConfig, vision_width: int = 768, embed_dim: int = 512) -> None:
        super().__init__()
        self.cfg = cfg
        self.vision_width = vision_width
        self.embed_dim = embed_dim
        self.num_classes = len(cfg.class_names)

        if cfg.use_temporal:
            self.temporal_pos_embed = nn.Parameter(torch.zeros(1, cfg.num_frames, embed_dim))
            nn.init.normal_(self.temporal_pos_embed, std=0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=cfg.temporal_heads,
                dim_feedforward=embed_dim * 4,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.temporal_head = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        else:
            self.temporal_pos_embed = None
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
            temperature=cfg.temperature,
            dropout=cfg.cpl_dropout,
        )

    def forward(
        self,
        frame_embs: torch.Tensor,
        multi_level_vis: torch.Tensor,
        text_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, T_len, _ = frame_embs.shape
        x = frame_embs.float()
        if self.temporal_head is not None and self.temporal_pos_embed is not None:
            x = self.temporal_head(x + self.temporal_pos_embed[:, :T_len, :])
        video_emb = x.mean(dim=1)
        return self.cpl_head(video_emb, text_features.to(video_emb.dtype), multi_level_vis.to(video_emb.dtype))

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EngageCLIPCPL(nn.Module):
    """EngageCLIP Video Branch kết hợp nguyên khối Concept-Guided Prompt Learning (CPL)."""

    def __init__(
        self,
        cfg: EngageCLIPCPLConfig,
        clip_model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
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

        self.tokenizer = tokenizer
        self.visual = clip_model.visual
        self.vision_width = int(self.visual.conv1.out_channels)
        self.embed_dim = int(self.visual.proj.shape[1]) if self.visual.proj is not None else self.vision_width
        self.num_layers = len(self.visual.transformer.resblocks)
        self.num_classes = len(cfg.class_names)

        # Lưu Text Encoder của CLIP nhưng ĐÓNG BĂNG 100% (không còn vector CoOp [u_1..u_8])
        self.frozen_text_clip = nn.Module()
        self.frozen_text_clip.token_embedding = clip_model.token_embedding
        self.frozen_text_clip.positional_embedding = clip_model.positional_embedding
        self.frozen_text_clip.transformer = clip_model.transformer
        self.frozen_text_clip.ln_final = clip_model.ln_final
        self.frozen_text_clip.text_projection = clip_model.text_projection
        self.register_buffer("text_attn_mask", clip_model.attn_mask.clone(), persistent=False)
        for p in self.frozen_text_clip.parameters():
            p.requires_grad = False

        # 1. EngageCLIP Temporal Module (CTA + Temporal Head)
        if cfg.use_temporal:
            self.cta_blocks = nn.ModuleList(
                [
                    CrossFrameMessageBlock(self.vision_width, num_heads=cfg.temporal_heads, dropout=cfg.dropout)
                    for _ in range(self.num_layers)
                ]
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

        # 2. EngageCLIP Video Prompt Learning Module (LFP + GVP)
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

        # 3. CPL Stage (c): Multi-level Visual Projector P + Task Adapter A (Eq. 1–3)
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
        x = self.frozen_text_clip.transformer(x, attn_mask=self.text_attn_mask.to(device))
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
        x = self.visual.ln_pre(x)

        num_base_tokens = x.shape[1]
        multi_level_list: list[torch.Tensor] = []

        for l_idx, block in enumerate(self.visual.transformer.resblocks):
            cls_prev = x[:, 0, :].reshape(B, T, self.vision_width)
            extras: list[torch.Tensor] = []

            if self.cta_blocks is not None:
                msg_hat = self.cta_blocks[l_idx](cls_prev)
                extras.append(msg_hat.reshape(B * T, 1, self.vision_width))

            if self.local_prompts is not None:
                l_tok = self.local_prompts[l_idx, :T, :].unsqueeze(0) + cls_prev
                extras.append(l_tok.reshape(B * T, 1, self.vision_width))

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

        x_post = self.visual.ln_post(x)
        if self.visual.proj is not None:
            h_tokens = x_post @ self.visual.proj.to(x_post.dtype)
        else:
            h_tokens = x_post

        h_tokens = h_tokens.reshape(B, T, num_base_tokens, self.embed_dim)
        h_cls = h_tokens[:, :, 0, :]

        if self.temporal_head is not None and self.temporal_pos_embed is not None:
            h_seq = h_cls + self.temporal_pos_embed[:, :T, :]
            h_seq = self.temporal_head(h_seq)
            video_emb = h_seq.mean(dim=1)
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
            f_t = self.encode_prompt_texts(flat_prompt_texts, frames.device).reshape(B, self.num_classes, self.embed_dim)
        else:
            f_t = text_features.to(device=frames.device, dtype=video_emb.dtype)

        # CPL Eq. 2–3 dùng chung CPLPredictionHead
        return self.cpl_head(video_emb, f_t, multi_level_vis)

    def get_optimizer_param_groups(
        self,
        lr_vision: float = 1e-5,
        lr_temporal: float = 1e-2,
        lr_cpl: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> list[dict[str, Any]]:
        """Tách 3 nhóm LR: Vision backbone, Temporal module, và VPLM + CPL (Projector, Task Adapter)."""
        vision_params: list[nn.Parameter] = []
        temporal_params: list[nn.Parameter] = []
        cpl_params: list[nn.Parameter] = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("visual."):
                vision_params.append(p)
            elif name.startswith(("cta_blocks.", "temporal_head.", "temporal_pos_embed")):
                temporal_params.append(p)
            else:
                cpl_params.append(p)

        groups: list[dict[str, Any]] = []
        if vision_params:
            groups.append({"params": vision_params, "lr": lr_vision, "weight_decay": weight_decay, "name": "vision"})
        if temporal_params:
            groups.append({"params": temporal_params, "lr": lr_temporal, "weight_decay": weight_decay, "name": "temporal"})
        if cpl_params:
            groups.append({"params": cpl_params, "lr": lr_cpl, "weight_decay": weight_decay, "name": "cpl_vplm"})
        return groups

    def get_video_and_cpl_param_groups(
        self,
        lr_vision: float = 1e-5,
        lr_temporal: float = 1e-2,
        lr_vplm: float = 1e-3,
        lr_cpl: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Tách riêng nhóm Video/VPLM (SGD như EngageCLIP) và nhóm CPL Head (AdamW như CPL AAAI 2024)."""
        vision_params: list[nn.Parameter] = []
        temporal_params: list[nn.Parameter] = []
        vplm_params: list[nn.Parameter] = []
        cpl_decay_params: list[nn.Parameter] = []
        cpl_nodecay_params: list[nn.Parameter] = []

        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("visual."):
                vision_params.append(p)
            elif name.startswith(("cta_blocks.", "temporal_head.", "temporal_pos_embed")):
                temporal_params.append(p)
            elif name.startswith(("local_prompts", "global_prompts")):
                vplm_params.append(p)
            else:
                # Không decay alpha, beta, bias, LayerNorm (1D) để alpha/beta không bị kéo về 0
                if p.ndim < 2:
                    cpl_nodecay_params.append(p)
                else:
                    cpl_decay_params.append(p)

        video_groups: list[dict[str, Any]] = []
        if vision_params:
            video_groups.append({"params": vision_params, "lr": lr_vision, "weight_decay": weight_decay, "name": "vision"})
        if temporal_params:
            video_groups.append({"params": temporal_params, "lr": lr_temporal, "weight_decay": weight_decay, "name": "temporal"})
        if vplm_params:
            video_groups.append({"params": vplm_params, "lr": lr_vplm, "weight_decay": weight_decay, "name": "vplm"})

        cpl_groups: list[dict[str, Any]] = []
        if cpl_decay_params:
            cpl_groups.append({"params": cpl_decay_params, "lr": lr_cpl, "weight_decay": weight_decay, "name": "cpl_decay"})
        if cpl_nodecay_params:
            cpl_groups.append({"params": cpl_nodecay_params, "lr": lr_cpl, "weight_decay": 0.0, "name": "cpl_nodecay"})

        return video_groups, cpl_groups

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
