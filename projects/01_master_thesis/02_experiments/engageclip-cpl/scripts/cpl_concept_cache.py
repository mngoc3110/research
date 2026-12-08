"""Từ điển khái niệm hành vi học tập (Concept Bank) & bộ dựng Visual Concept Cache theo CPL (AAAI 2024).

Thực hiện đúng Giai đoạn (a) & (b) của CPL (Zhang et al., AAAI 2024, Fig. 3a–3b) cho video khuôn mặt EngageNet:
  - Từ điển khái niệm Psi_t (~80 khái niệm tường minh) chia theo 4 nhóm quan sát được
    trên chuỗi ảnh khuôn mặt (Gaze/Eyes, Head Pose, Facial Expression/FACS, Learning Behavior).
  - Giai đoạn (a) Visual Concept Cache (chỉ chạy trên tập Train của split/fold để tránh rò rỉ dữ liệu):
      1. Đưa mỗi khái niệm qua mẫu `"A close-up video frame of a student who is {concept}."` vào Frozen CLIP Text Encoder -> $c_t^i$.
      2. Dùng Frozen CLIP Image Encoder trích đặc trưng trung bình clip trên tập Train -> $v_j$.
      3. Chọn Key khớp nhất cho mỗi khái niệm $\psi_i$ (mặc định `top_m=1` đúng nguyên bản CPL; hỗ trợ `top_m>1` để ablation).
  - Giai đoạn (b) Concept-Guided Prompting:
      1. Dùng đặc trưng video query so khớp cosine với Keys trong Cache.
      2. Chọn Top-$K$ khái niệm (mặc định $K=6$ để vừa trọn 77 token CLIP) đặt tên lớp lên đầu:
         `"A facial sequence of a {class} student showing {c_1}, ..., {c_K}."`
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T
from tqdm.auto import tqdm

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

ENGAGENET_CLASS_NAMES: tuple[str, ...] = (
    "Not Engaged",
    "Barely Engaged",
    "Engaged",
    "Highly Engaged",
)

# Từ điển 80 khái niệm hành vi học tập tường minh chia 4 nhóm (Behavioral / Emotional / Cognitive-proxy)
STUDENT_ENGAGEMENT_CONCEPTS: dict[str, tuple[str, ...]] = {
    "gaze_eyes": (
        "looking steadily at the screen",
        "maintaining direct eye contact with the monitor",
        "reading text carefully on the screen",
        "tracking content smoothly across the screen",
        "looking slightly downward while taking notes",
        "looking down at a desk or notebook",
        "looking away to the side distractedly",
        "glancing repeatedly away from the screen",
        "staring blankly with unfocused eyes",
        "having heavy half-closed eyelids",
        "keeping eyes closed for an extended time",
        "blinking rapidly due to fatigue",
        "squinting eyes while concentrating deeply",
        "opening eyes wide with sudden interest",
        "shifting gaze restlessly around the room",
        "avoiding the screen completely",
        "focusing intently with still pupils",
        "looking up briefly as if recalling something",
        "rubbing eyes from tiredness",
        "peering closely at the monitor",
    ),
    "head_pose": (
        "holding head upright facing forward",
        "leaning forward toward the screen attentively",
        "nodding slowly in understanding",
        "tilting head slightly while thinking",
        "keeping head steady and centered",
        "leaning back far from the screen",
        "slouching down in the chair",
        "resting chin or cheek heavily on a hand",
        "supporting forehead with one hand",
        "drooping head downward sleepily",
        "turning head sideways away from the lesson",
        "turning head back to talk to someone",
        "swaying head restlessly",
        "tilting head up looking at the ceiling",
        "leaning sideways out of the camera frame",
        "lowering head deeply over a phone",
        "bobbing head while nodding off",
        "shifting posture upright to refocus",
        "tilting head down with dropped shoulders",
        "moving head smoothly while reading",
    ),
    "facial_expression": (
        "showing a calm neutral attentive expression",
        "furrowing eyebrows in deep concentration",
        "frowning slightly in confusion",
        "raising eyebrows in curiosity or surprise",
        "smiling gently with positive interest",
        "mouth slightly parted in thoughtful focus",
        "yawning widely from drowsiness",
        "stifling a yawn with tight lips",
        "pressing lips tightly in frustration",
        "tightening jaw and chin in struggle",
        "showing a blank emotionless expression",
        "grimacing in boredom or discomfort",
        "raising cheeks with an engaged smile",
        "biting lower lip while thinking hard",
        "pursing lips carefully while solving a problem",
        "slack facial muscles showing exhaustion",
        "mouthing words silently while reading",
        "sighing deeply with lowered brows",
        "looking tense around the eyes and brow",
        "showing relaxed calm alertness",
    ),
    "learning_behavior": (
        "deeply absorbed in solving a problem",
        "attentively listening with minimal expression",
        "actively taking handwritten notes",
        "typing notes steadily while watching",
        "mentally processing complex information",
        "actively participating in online class",
        "struggling patiently to understand content",
        "losing focus and daydreaming",
        "showing clear signs of sleepiness",
        "fidgeting restlessly in the seat",
        "checking a phone or secondary object",
        "talking to someone off camera",
        "zoning out passively before the screen",
        "feeling visibly bored during the lecture",
        "showing frustration at a difficult step",
        "staying alert and responsive throughout",
        "leaning in to inspect fine details",
        "drifting between brief focus and distraction",
        "recovering attention back to the monitor",
        "completely disengaged from the learning task",
    ),
}


def get_flat_concept_list(concepts_json: Path | None = None) -> list[tuple[str, str]]:
    """Trả về danh sách `[(category, concept_phrase), ...]` từ JSON lọc sẵn hoặc fallback mặc định."""
    if concepts_json is not None:
        raw = json.loads(Path(concepts_json).read_text(encoding="utf-8"))
        items: list[tuple[str, str]] = []
        if isinstance(raw, dict):
            for cat, entries in raw.items():
                for entry in entries:
                    phrase = entry if isinstance(entry, str) else str(entry["phrase"])
                    items.append((str(cat), phrase.strip()))
        elif isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, str):
                    items.append(("general", entry.strip()))
                else:
                    items.append((str(entry.get("region", "general")), str(entry["phrase"]).strip()))
        else:
            raise ValueError(f"Định dạng JSON concept không hợp lệ: {concepts_json}")
        return items

    items = []
    for cat, phrases in STUDENT_ENGAGEMENT_CONCEPTS.items():
        for p in phrases:
            items.append((cat, p))
    return items


@dataclass
class ConceptCacheArtifacts:
    """Chứa toàn bộ Cache và bảng ánh xạ prompt Top-K cho tất cả clip trong 1 split/fold."""

    concepts: list[str]
    categories: list[str]
    key_features: torch.Tensor        # (I, D') normalized visual keys
    text_concept_embs: torch.Tensor   # (I, D') normalized text embeddings
    clip_topk_indices: dict[str, list[int]]
    clip_topk_scores: dict[str, list[float]]
    clip_frozen_visual: dict[str, torch.Tensor]

    def build_prompt_for_indices(self, idxs: list[int], class_name: str) -> str:
        phrases = ", ".join(self.concepts[i] for i in idxs)
        # Đặt class_name lên đầu để bộ tokenize 77-token của CLIP không bao giờ cắt mất nhãn lớp
        return f"A facial sequence of a {class_name} student showing {phrases}."

    def build_prompt_texts_for_clip(self, clip_id: str, class_names: tuple[str, ...]) -> list[str]:
        idxs = self.clip_topk_indices[clip_id]
        return [self.build_prompt_for_indices(idxs, cname) for cname in class_names]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "concepts": self.concepts,
                "categories": self.categories,
                "key_features": self.key_features.cpu(),
                "text_concept_embs": self.text_concept_embs.cpu(),
                "clip_topk_indices": self.clip_topk_indices,
                "clip_topk_scores": self.clip_topk_scores,
                "clip_frozen_visual": {k: v.cpu() for k, v in self.clip_frozen_visual.items()},
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "ConceptCacheArtifacts":
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls(**data)


class _ClipRawVisualDataset(Dataset):
    """Dataset nhẹ chỉ đọc `view_0` của từng clip để trích frozen CLIP visual feature."""

    def __init__(self, clip_ids: list[str], faces_dir: Path, image_size: int = 224) -> None:
        self.clip_ids = clip_ids
        self.faces_dir = faces_dir
        self.transform = T.Compose(
            [
                T.Resize((image_size, image_size), antialias=True),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.clip_ids)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor]:
        clip_id = self.clip_ids[idx]
        with np.load(self.faces_dir / f"{clip_id}.npz", allow_pickle=True) as data:
            if "view_0_jpg" in data:
                blobs = data["view_0_jpg"]
                frames = [
                    cv2.cvtColor(cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    for b in blobs
                ]
                arr = np.stack(frames, axis=0)
            else:
                arr = data["view_0"]
        vid = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)
        return clip_id, self.transform(vid)


@torch.no_grad()
def extract_frozen_clip_visual_features(
    clip_model: Any,
    clip_ids: list[str],
    faces_dir: Path,
    device: torch.device,
    batch_size: int = 16,
    use_amp: bool = True,
    num_workers: int = 0,
) -> dict[str, torch.Tensor]:
    """Trích embedding CLIP đóng băng (trung bình L2-normalized trên T khung hình) cho danh sách clip."""
    ds = _ClipRawVisualDataset(clip_ids, faces_dir)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    visual = clip_model.visual.to(device).eval()

    out: dict[str, torch.Tensor] = {}
    for batch_ids, frames in tqdm(dl, desc="Trích CLIP frozen visual features (Cache)"):
        B, T_len, C, H, W = frames.shape
        x = frames.reshape(B * T_len, C, H, W).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            feat = visual(x)  # (BT, D')
        feat = feat.float().reshape(B, T_len, -1)
        feat = F.normalize(feat.mean(dim=1), dim=-1).cpu()
        for cid, f_vec in zip(batch_ids, feat):
            out[cid] = f_vec
    return out


@torch.no_grad()
def extract_frozen_clip_multi_features(
    clip_model: Any,
    clip_ids: list[str],
    faces_dir: Path,
    device: torch.device,
    batch_size: int = 16,
    use_amp: bool = True,
    num_workers: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Trích 1 lần duy nhất cho toàn bộ clip (đúng Fig. 3c CPL khóa Visual Encoder):
    - `clip_mean`: `(D',)` L2-normalized mean CLIP embedding (dùng cho Concept Cache & LaBo filtering)
    - `frame_embs`: `(T, D')` float16 frame-level CLIP embeddings (dùng cho Temporal Head)
    - `multi_level_vis`: `(Q_layers, D_vis)` float16 GAP đa tầng ViT (dùng cho Projector P)
    """
    ds = _ClipRawVisualDataset(clip_ids, faces_dir)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    visual = clip_model.visual.to(device).eval()
    vision_width = int(visual.conv1.out_channels)
    batch_first = bool(getattr(visual.transformer, "batch_first", True))

    clip_mean_map: dict[str, torch.Tensor] = {}
    frame_embs_map: dict[str, torch.Tensor] = {}
    multi_level_map: dict[str, torch.Tensor] = {}

    for batch_ids, frames in tqdm(dl, desc="Trích CLIP Frozen Multi-Level Features (1 lần)"):
        B, T_len, C, H, W = frames.shape
        x = frames.reshape(B * T_len, C, H, W).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            x_tok = visual.conv1(x)
            x_tok = x_tok.reshape(B * T_len, vision_width, -1).permute(0, 2, 1)
            cls_tok = visual.class_embedding.to(x_tok.dtype).view(1, 1, -1).expand(B * T_len, 1, -1)
            x_tok = torch.cat([cls_tok, x_tok], dim=1)
            x_tok = x_tok + visual.positional_embedding.to(x_tok.dtype).unsqueeze(0)
            x_tok = visual.ln_pre(x_tok)

            layer_gaps: list[torch.Tensor] = []
            h = x_tok
            for block in visual.transformer.resblocks:
                h_in = h if batch_first else h.permute(1, 0, 2)
                h_out = block(h_in)
                h = h_out if batch_first else h_out.permute(1, 0, 2)
                # GAP patch tokens qua không gian và thời gian -> (B, D_vis)
                gap_q = h[:, 1:, :].float().mean(dim=1).reshape(B, T_len, vision_width).mean(dim=1)
                layer_gaps.append(gap_q)

            multi_vis = torch.stack(layer_gaps, dim=1)  # (B, Q, D_vis)
            x_post = visual.ln_post(h[:, 0, :])
            if visual.proj is not None:
                fr_emb = x_post @ visual.proj.to(x_post.dtype)
            else:
                fr_emb = x_post

        fr_emb = fr_emb.float().reshape(B, T_len, -1)
        mean_vec = F.normalize(fr_emb.mean(dim=1), dim=-1)

        fr_cpu = fr_emb.half().cpu()
        mv_cpu = multi_vis.half().cpu()
        mn_cpu = mean_vec.cpu()
        for cid, fv, mv, mn in zip(batch_ids, fr_cpu, mv_cpu, mn_cpu):
            frame_embs_map[cid] = fv
            multi_level_map[cid] = mv
            clip_mean_map[cid] = mn

    return {"clip_mean": clip_mean_map, "frame_embs": frame_embs_map, "multi_level_vis": multi_level_map}


@torch.no_grad()
def build_visual_concept_cache(
    clip_model: Any,
    tokenizer: Any,
    df_all: pd.DataFrame,
    train_clip_ids: list[str],
    faces_dir: Path,
    device: torch.device,
    top_k: int = 10,
    top_m_proto: int = 16,
    prompt_prefix: str = "A close-up video frame of a student",
    concepts_json: Path | None = None,
    use_amp: bool = True,
    num_workers: int = 0,
    precomputed_visual: dict[str, torch.Tensor] | None = None,
) -> ConceptCacheArtifacts:
    """Thực hiện đúng Giai đoạn (a) & (b) của CPL (chỉ lập Key từ `train_clip_ids` để chống rò rỉ)."""
    concept_pairs = get_flat_concept_list(concepts_json)
    categories = [c for c, _ in concept_pairs]
    concepts = [p for _, p in concept_pairs]

    # 1. Mã hóa từ điển khái niệm bằng CLIP Text Encoder đóng băng: c_t^i = E_t(phi; psi_i)
    clip_model = clip_model.to(device).eval()
    concept_texts = [f"{prompt_prefix} {p}." for p in concepts]
    tokens = tokenizer(concept_texts).to(device)
    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
        c_embs = clip_model.encode_text(tokens)
    c_embs = F.normalize(c_embs.float(), dim=-1).cpu()  # (I, D')

    # 2. Lấy đặc trưng CLIP visual đóng băng cho toàn bộ clip trong split
    all_clip_ids = [
        cid
        for cid in tqdm(df_all["clip_id"].tolist(), desc="Kiểm tra .npz (Concept Cache)", leave=False)
        if (faces_dir / f"{cid}.npz").is_file()
    ]
    if precomputed_visual is not None and all(cid in precomputed_visual for cid in all_clip_ids):
        vis_map = precomputed_visual
    else:
        vis_map = extract_frozen_clip_visual_features(
            clip_model=clip_model,
            clip_ids=all_clip_ids,
            faces_dir=faces_dir,
            device=device,
            use_amp=use_amp,
            num_workers=num_workers,
        )

    # 3. Giai đoạn (a): Chỉ duyệt các mẫu TRAIN để tìm Key khớp nhất cho mỗi khái niệm (CPL Fig. 3a)
    # Trừ trung bình miền khuôn mặt Train (domain mean-centering) + khử hubness cột để tránh mọi clip
    # truy vấn trùng về một vài "hub" ngoại lệ trong tập Train.
    valid_train_ids = [cid for cid in train_clip_ids if cid in vis_map]
    train_mat = torch.stack([vis_map[cid] for cid in valid_train_ids], dim=0).float()  # (N_tr, D')

    v_mean = train_mat.mean(dim=0, keepdim=True) if train_mat.shape[0] > 1 else torch.zeros_like(train_mat[:1])

    def _center_vis(v: torch.Tensor) -> torch.Tensor:
        vf = v.float()
        mean_ref = v_mean.squeeze(0) if vf.ndim == 1 else v_mean
        centered = vf - mean_ref
        norms = centered.norm(dim=-1, keepdim=True)
        fallback = F.normalize(vf, dim=-1)
        normalized = centered / norms.clamp_min(1e-6)
        return torch.where(norms > 1e-6, normalized, fallback)

    train_centered = _center_vis(train_mat)  # (N_tr, D')
    if c_embs.shape[0] > 1:
        c_shifted = c_embs.float() - c_embs.float().mean(dim=0, keepdim=True)
        c_norms = c_shifted.norm(dim=-1, keepdim=True)
        c_centered = torch.where(c_norms > 1e-6, c_shifted / c_norms.clamp_min(1e-6), c_embs.float())
    else:
        c_centered = c_embs.float()

    sim_raw = c_centered @ train_centered.T  # (I, N_tr)
    sim_concept_train = sim_raw - sim_raw.mean(dim=0, keepdim=True) if sim_raw.shape[0] > 1 else sim_raw

    top_m = max(1, min(int(top_m_proto), len(valid_train_ids)))
    has_subject = "subject_id" in df_all.columns
    if top_m > 1 and has_subject:
        cid_to_subj = dict(zip(df_all["clip_id"].astype(str), df_all["subject_id"].astype(str)))
        train_subjs = [cid_to_subj.get(str(cid), str(cid)) for cid in valid_train_ids]
        uniq_subjs = sorted(set(train_subjs))
    else:
        train_subjs = []
        uniq_subjs = []

    if top_m > 1 and len(uniq_subjs) >= 2:
        # Subject-deconfounded prototypes: lấy tối đa 1 clip khớp nhất mỗi học viên, rồi trung bình top-M học viên
        subj_to_cols: dict[str, list[int]] = {s: [] for s in uniq_subjs}
        for col_i, sb in enumerate(train_subjs):
            subj_to_cols[sb].append(col_i)
        n_concepts = len(concepts)
        n_subjs = len(uniq_subjs)
        vis_dim = train_centered.shape[1]
        subj_best_sim = torch.empty((n_concepts, n_subjs), dtype=torch.float32)
        subj_best_vec = torch.empty((n_concepts, n_subjs, vis_dim), dtype=torch.float32)
        for s_idx, sb in enumerate(uniq_subjs):
            cols = subj_to_cols[sb]
            mx_val, mx_pos = sim_concept_train[:, cols].max(dim=1)
            subj_best_sim[:, s_idx] = mx_val
            chosen_cols = [cols[int(p)] for p in mx_pos.tolist()]
            subj_best_vec[:, s_idx, :] = train_centered[chosen_cols]
        m_eff = min(top_m, n_subjs)
        _, top_subj_idx = torch.topk(subj_best_sim, k=m_eff, dim=1)  # (I, M_subj)
        gathered = torch.gather(
            subj_best_vec,
            1,
            top_subj_idx.unsqueeze(-1).expand(-1, -1, vis_dim),
        )
        key_features = F.normalize(gathered.mean(dim=1), dim=-1, eps=1e-6)
    elif top_m == 1:
        best_idx = sim_concept_train.argmax(dim=1)  # (I,)
        key_features = train_centered[best_idx]     # (I, D')
    else:
        _, topm_idx = torch.topk(sim_concept_train, k=top_m, dim=1)  # (I, M)
        key_features = F.normalize(train_centered[topm_idx].mean(dim=1), dim=-1, eps=1e-6)

    # 4. Giai đoạn (b): Truy vấn Top-K Keys bằng Z-score hiệu chuẩn trên Train (CPL Fig. 3b)
    if len(valid_train_ids) > 1:
        train_key_sims = key_features @ train_centered.T  # (I, N_tr)
        key_mu = train_key_sims.mean(dim=1)
        key_std = train_key_sims.std(dim=1, unbiased=False).clamp_min(1e-5)
    else:
        key_mu = torch.zeros(len(concepts), dtype=torch.float32)
        key_std = torch.ones(len(concepts), dtype=torch.float32)

    k_sel = max(1, min(int(top_k), len(concepts)))
    clip_topk_indices: dict[str, list[int]] = {}
    clip_topk_scores: dict[str, list[float]] = {}
    for cid in tqdm(all_clip_ids, desc=f"Truy vấn Top-{k_sel} Concepts (CPL Cache)", leave=False):
        q_hat = _center_vis(vis_map[cid])
        raw_sim = key_features @ q_hat  # (I,)
        z_scores = (raw_sim - key_mu) / key_std
        vals, idxs = torch.topk(z_scores, k=k_sel)
        clip_topk_indices[cid] = [int(i) for i in idxs.tolist()]
        clip_topk_scores[cid] = [round(float(v), 5) for v in vals.tolist()]

    return ConceptCacheArtifacts(
        concepts=concepts,
        categories=categories,
        key_features=key_features,
        text_concept_embs=c_embs,
        clip_topk_indices=clip_topk_indices,
        clip_topk_scores=clip_topk_scores,
        clip_frozen_visual=vis_map,
    )
