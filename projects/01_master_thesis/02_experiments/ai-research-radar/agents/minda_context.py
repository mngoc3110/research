"""Read-only bridge to MINDA /research PostgreSQL database + strict paper deduplication."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

from .config import Settings, _parse_env_file

_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
_PAREN_ACRONYM_RE = re.compile(r"\(([A-Za-z0-9][A-Za-z0-9\-+]{1,18})\)")
_COLON_ACRONYM_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9\-+]{1,18})\s*:")

_TITLE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "based",
        "beyond",
        "by",
        "deep",
        "for",
        "framework",
        "from",
        "in",
        "into",
        "is",
        "learning",
        "method",
        "model",
        "models",
        "network",
        "of",
        "on",
        "or",
        "study",
        "the",
        "to",
        "toward",
        "towards",
        "using",
        "via",
        "with",
    }
)

_KNOWN_SYSTEM_ACRONYMS = frozenset(
    {
        "engageclip",
        "engagenet",
        "engagenet++",
        "priornet",
        "probcbm",
        "ec-cem",
        "c2bms",
        "c2bm",
        "cibm",
        "motif",
        "numclip",
        "cold fusion",
        "oldl",
        "prolip",
        "ua-fer",
        "pe-clip",
        "emoclip",
        "tcct-net",
        "marlin",
        "labo",
        "timesformer",
        "clip-adapter",
        "ptpd",
    }
)


@dataclass(frozen=True)
class ExistingPaper:
    id: int
    title: str
    venue: str = ""
    year: int | None = None
    pillar: str = ""
    read_status: str = "unread"
    source_url: str = ""
    summary_novelty: str = ""


@dataclass(frozen=True)
class ProposedModelSummary:
    name: str
    tagline: str = ""
    addressed_gaps: list[str] = field(default_factory=list)
    architecture_overview: str = ""
    key_components: list[str] = field(default_factory=list)
    target_datasets: str = ""
    evaluation_metrics: str = ""


@dataclass(frozen=True)
class MindaThesisContext:
    owner_email: str
    topic_title_vi: str
    topic_title_en: str
    topic_description: str
    keywords: list[str]
    research_gaps: list[dict[str, str]]
    proposed_models: list[ProposedModelSummary]
    existing_papers: list[ExistingPaper]


def extract_arxiv_id(text: str) -> str:
    """Extract normalized numeric arXiv ID (e.g. `2605.03615`) from URL or title."""
    match = _ARXIV_ID_RE.search(text or "")
    return match.group(1) if match else ""


def normalize_url(raw: str) -> str:
    """Normalize a paper URL for exact duplicate detection."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    arx_id = extract_arxiv_id(cleaned)
    if arx_id:
        return f"arxiv:{arx_id}"
    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    path = parsed.path.rstrip("/").lower()
    if host.startswith("www."):
        host = host[4:]
    return f"{host}{path}"


def normalize_title_tokens(title: str) -> set[str]:
    """Extract canonical content tokens from a paper title for overlap comparison."""
    stripped = re.sub(r"\([^)]*\)", " ", title or "").lower()
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", stripped)
    return {t for t in tokens if len(t) >= 2 and t not in _TITLE_STOPWORDS}


def extract_primary_acronyms(title: str) -> set[str]:
    """Extract distinguishing model/framework acronyms defined in a paper title."""
    out: set[str] = set()
    raw = title or ""
    for m in _PAREN_ACRONYM_RE.findall(raw):
        low = m.strip().lower()
        if len(low) >= 3 and low not in {"vlm", "llm", "cbm", "clip", "fer", "cvpr", "icml", "neurips", "iclr", "aaai", "eccv", "iccv"}:
            out.add(low)
    m_col = _COLON_ACRONYM_RE.match(raw)
    if m_col:
        low = m_col.group(1).strip().lower()
        if len(low) >= 3 and low not in {"vlm", "llm", "cbm", "clip", "toward", "towards"}:
            out.add(low)
    lower_raw = raw.lower()
    for known in _KNOWN_SYSTEM_ACRONYMS:
        if " " in known:
            if known in lower_raw:
                out.add(known)
        else:
            if re.search(r"(?<![a-z0-9])" + re.escape(known) + r"(?![a-z0-9])", lower_raw):
                out.add(known)
    return out


def _titles_match(
    cand_title: str,
    cand_tokens: set[str],
    cand_acronyms: set[str],
    existing_title: str,
) -> bool:
    norm_cand = " ".join(re.findall(r"[a-z0-9]+", (cand_title or "").lower()))
    norm_exist = " ".join(re.findall(r"[a-z0-9]+", (existing_title or "").lower()))
    if norm_cand and norm_exist and norm_cand == norm_exist:
        return True

    exist_tokens = normalize_title_tokens(existing_title)
    if len(cand_tokens) >= 4 and len(exist_tokens) >= 4:
        inter = len(cand_tokens & exist_tokens)
        union = len(cand_tokens | exist_tokens)
        if union > 0 and (inter / union) >= 0.72:
            return True

    exist_acronyms = extract_primary_acronyms(existing_title)
    shared_acronyms = cand_acronyms & exist_acronyms
    if shared_acronyms:
        # Match if same acronym appears with overlapping topic tokens or is a unique known acronym
        overlap = len(cand_tokens & exist_tokens)
        if overlap >= 2 or any(a in _KNOWN_SYSTEM_ACRONYMS for a in shared_acronyms):
            return True

    return False


def is_duplicate_paper(
    title: str,
    url: str,
    existing_papers: Sequence[ExistingPaper] = (),
    already_recommended_urls: set[str] | None = None,
    already_recommended_titles: Sequence[str] = (),
) -> bool:
    """Return True if candidate matches an existing MINDA paper or a previously recommended report item."""
    norm_u = normalize_url(url)
    cand_arx = extract_arxiv_id(f"{url} {title}")
    cand_tokens = normalize_title_tokens(title)
    cand_acronyms = extract_primary_acronyms(title)

    norm_rec_urls = {normalize_url(u) for u in (already_recommended_urls or set()) if normalize_url(u)}
    if norm_u and norm_u in norm_rec_urls:
        return True

    for prev_t in already_recommended_titles:
        if _titles_match(title, cand_tokens, cand_acronyms, prev_t):
            return True

    for ep in existing_papers:
        ep_norm_u = normalize_url(ep.source_url)
        if norm_u and ep_norm_u and norm_u == ep_norm_u:
            return True
        ep_arx = extract_arxiv_id(f"{ep.source_url} {ep.venue} {ep.title}")
        if cand_arx and ep_arx and cand_arx == ep_arx:
            return True
        if _titles_match(title, cand_tokens, cand_acronyms, ep.title):
            return True

    return False


def _resolve_minda_db_uri(settings: Settings) -> str:
    direct = os.getenv("MINDA_DATABASE_URI", "").strip()
    if direct:
        return direct.replace("postgresql+psycopg2://", "postgresql://", 1)

    env_path = settings.minda_db_env_file or os.getenv("GEMINI_ENV_FILE", "").strip()
    if not env_path:
        return ""
    parsed = _parse_env_file(Path(env_path).expanduser())
    raw_uri = (parsed.get("SQLALCHEMY_DATABASE_URI") or "").strip().strip("\"'")
    if not raw_uri:
        return ""
    return raw_uri.replace("postgresql+psycopg2://", "postgresql://", 1)


def load_minda_thesis_context(settings: Settings) -> MindaThesisContext | None:
    """Load owner's live topic, research gaps, proposed model, and existing papers from MINDA PostgreSQL (read-only)."""
    uri = _resolve_minda_db_uri(settings)
    if not uri:
        return None
    try:
        import psycopg2
    except ImportError:
        return None

    conn = None
    try:
        conn = psycopg2.connect(uri, connect_timeout=6)
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, email FROM users WHERE LOWER(email) = LOWER(%s) LIMIT 1",
                (settings.owner_email,),
            )
            user_row = cur.fetchone()
            if not user_row:
                return None
            owner_id, owner_email = int(user_row[0]), str(user_row[1])

            cur.execute(
                """
                SELECT topic_title_vi, topic_title_en, topic_description, keywords, research_gaps
                FROM research_topic_configs
                WHERE owner_id = %s
                LIMIT 1
                """,
                (owner_id,),
            )
            cfg_row = cur.fetchone()

            cur.execute(
                """
                SELECT name, tagline, addressed_gaps, architecture_overview, key_components, target_datasets, evaluation_metrics
                FROM research_proposed_models
                WHERE owner_id = %s
                ORDER BY id ASC
                """,
                (owner_id,),
            )
            model_rows = cur.fetchall()

            cur.execute(
                """
                SELECT id, title, venue, year, pillar, read_status, source_url, summary_novelty
                FROM research_papers
                WHERE owner_id = %s
                ORDER BY id ASC
                """,
                (owner_id,),
            )
            paper_rows = cur.fetchall()

        topic_vi = str(cfg_row[0] or "") if cfg_row else ""
        topic_en = str(cfg_row[1] or "") if cfg_row else ""
        topic_desc = str(cfg_row[2] or "") if cfg_row else ""
        keywords = [str(k) for k in (cfg_row[3] or [])] if cfg_row and cfg_row[3] else []
        raw_gaps = cfg_row[4] if cfg_row and cfg_row[4] else []
        gaps: list[dict[str, str]] = [
            {
                "code": str(g.get("code") or ""),
                "title": str(g.get("title") or ""),
                "description": str(g.get("description") or ""),
            }
            for g in raw_gaps
            if isinstance(g, dict)
        ]

        proposed_models: list[ProposedModelSummary] = []
        for mr in model_rows:
            proposed_models.append(
                ProposedModelSummary(
                    name=str(mr[0] or ""),
                    tagline=str(mr[1] or ""),
                    addressed_gaps=[str(x) for x in (mr[2] or [])],
                    architecture_overview=str(mr[3] or ""),
                    key_components=[str(x) for x in (mr[4] or [])],
                    target_datasets=str(mr[5] or ""),
                    evaluation_metrics=str(mr[6] or ""),
                )
            )

        existing_papers: list[ExistingPaper] = []
        for pr in paper_rows:
            existing_papers.append(
                ExistingPaper(
                    id=int(pr[0]),
                    title=str(pr[1] or ""),
                    venue=str(pr[2] or ""),
                    year=int(pr[3]) if pr[3] is not None else None,
                    pillar=str(pr[4] or ""),
                    read_status=str(pr[5] or "unread"),
                    source_url=str(pr[6] or ""),
                    summary_novelty=str(pr[7] or "")[:240],
                )
            )

        return MindaThesisContext(
            owner_email=owner_email,
            topic_title_vi=topic_vi,
            topic_title_en=topic_en,
            topic_description=topic_desc,
            keywords=keywords,
            research_gaps=gaps,
            proposed_models=proposed_models,
            existing_papers=existing_papers,
        )
    except Exception as exc:
        print(f"[warn] Không đọc được ngữ cảnh MINDA PostgreSQL: {type(exc).__name__}")
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def format_thesis_context_prompt(ctx: MindaThesisContext) -> str:
    """Render concise structured thesis context for Gemini prompts."""
    gap_lines = "\n".join(
        f"  - {g.get('code', '')} {g.get('title', '')}: {g.get('description', '')}"
        for g in ctx.research_gaps
    )
    model_lines = "\n".join(
        f"  - {m.name} ({m.tagline})\n"
        f"    Thành phần: {', '.join(m.key_components[:10])}\n"
        f"    Datasets: {m.target_datasets} | Metrics: {m.evaluation_metrics}\n"
        f"    Tóm tắt: {m.architecture_overview[:420]}"
        for m in ctx.proposed_models
    )
    paper_lines = "\n".join(
        f"  - [{p.read_status}] {p.title} ({p.venue or p.year or ''}) [{p.pillar}]"
        for p in ctx.existing_papers
    )
    return (
        f"=== ĐỀ TÀI LUẬN VĂN THẠC SĨ ĐANG THỰC HIỆN ===\n"
        f"Tiếng Việt: {ctx.topic_title_vi}\n"
        f"Tiếng Anh: {ctx.topic_title_en}\n"
        f"Mô tả: {ctx.topic_description}\n"
        f"Từ khóa: {', '.join(ctx.keywords)}\n\n"
        f"=== 4 RESEARCH GAPS CẦN GIẢI QUYẾT ===\n{gap_lines}\n\n"
        f"=== MÔ HÌNH ĐỀ XUẤT HIỆN TẠI ===\n{model_lines}\n\n"
        f"=== TỦ BÀI BÁO CŨ ĐÃ CÓ SẴN TRONG MINDA ({len(ctx.existing_papers)} BÀI — KHÔNG GỢI Ý LẠI) ===\n"
        f"{paper_lines}\n"
    )
