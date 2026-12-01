"""Team 2: Autonomous Research Panel & MINDA Thesis Paper Hunter."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from tqdm.auto import tqdm

from .config import DAILY_RESEARCH_TOPICS, OUTPUT_DIR, Settings, load_settings
from .llm_client import GeminiClient
from .minda_context import (
    MindaThesisContext,
    extract_arxiv_id,
    format_thesis_context_prompt,
    is_duplicate_paper,
    load_minda_thesis_context,
    normalize_url,
)
from .schemas import (
    CitedPaper,
    CitedPaperOut,
    ExpertOpinion,
    PanelSynthesisOut,
    PaperShortlistBatch,
    RawCandidate,
    ResearchReport,
    ThesisSearchPlan,
)
from .sources import fetch_arxiv_papers, fetch_github_hot_repos, fetch_openalex_papers, utc_now_iso
from .store import deterministic_id, get_store

_VN_TZ = timezone(timedelta(hours=7))

_CURATED_THESIS_ANGLES: tuple[dict[str, str], ...] = (
    {
        "angle_name": "Temporal & Video Concept Bottleneck Models",
        "target_gap": "Gap (1) & Gap (2)",
        "arxiv_query": 'all:("concept bottleneck" AND (video OR temporal OR clip OR "vision-language"))',
        "openalex_query": "temporal concept bottleneck model video vision language",
    },
    {
        "angle_name": "Evidential & Dirichlet Multimodal Fusion",
        "target_gap": "Gap (4) & Gap (1)",
        "arxiv_query": 'all:((evidential OR dirichlet) AND (multimodal OR video OR "vision-language") AND (uncertainty OR fusion))',
        "openalex_query": "evidential deep learning multimodal fusion uncertainty dirichlet",
    },
    {
        "angle_name": "VLM Ordinal Regression, Label Ambiguity & Calibration",
        "target_gap": "Gap (4) & Gap (3)",
        "arxiv_query": 'all:((CLIP OR "vision-language" OR VLM) AND (ordinal OR calibration OR "label ambiguity" OR conformal))',
        "openalex_query": "vision language model ordinal regression label ambiguity calibration",
    },
    {
        "angle_name": "Video Engagement & Affective Prompt/Adapter Tuning",
        "target_gap": "Gap (1) & Gap (3)",
        "arxiv_query": 'all:((engagement OR affect OR expression) AND video AND (CLIP OR "vision-language" OR prompt OR adapter))',
        "openalex_query": "student engagement recognition vision language video temporal prompt adapter",
    },
    {
        "angle_name": "Reliable Frame Gating & Test-Time Concept Adaptation",
        "target_gap": "Gap (2) & Gap (3)",
        "arxiv_query": 'all:(("concept bottleneck" OR "vision-language") AND (reliability OR noisy OR gating OR "test-time"))',
        "openalex_query": "concept bottleneck noisy frames reliability gating test-time adaptation",
    },
    {
        "angle_name": "Selective Prediction & Long-Tail Multimodal Reliability",
        "target_gap": "Gap (4)",
        "arxiv_query": 'all:(("selective prediction" OR "out-of-distribution" OR "long-tail") AND (multimodal OR "vision-language") AND uncertainty)',
        "openalex_query": "selective prediction multimodal vision language uncertainty calibration",
    },
)


def vn_today_str() -> str:
    """Return current date in Vietnam timezone (UTC+7) as YYYY-MM-DD."""
    return datetime.now(_VN_TZ).strftime("%Y-%m-%d")


def select_daily_topic(recent_topics: list[str], day_index: int | None = None) -> dict[str, str]:
    """Select today's research topic without repeating recent topics."""
    recent_lower = {t.strip().lower() for t in recent_topics}
    for candidate in DAILY_RESEARCH_TOPICS:
        if candidate["topic"].strip().lower() not in recent_lower:
            return candidate
    idx = (day_index if day_index is not None else datetime.now(timezone.utc).timetuple().tm_yday) % len(
        DAILY_RESEARCH_TOPICS
    )
    return DAILY_RESEARCH_TOPICS[idx]


def build_verified_citations(
    cited_out: list[CitedPaperOut],
    ref_map: dict[str, RawCandidate],
    allowed_code_urls: set[str] | None = None,
) -> list[CitedPaper]:
    """Map LLM-selected ref IDs strictly back to real fetched papers (prevents hallucinated URLs)."""
    verified: list[CitedPaper] = []
    seen_urls: set[str] = set()
    norm_allowed_code = {u.strip().rstrip("/").lower(): u.strip().rstrip("/") for u in (allowed_code_urls or set()) if u}

    for c in cited_out:
        src = ref_map.get(c.ref_id)
        if not src or src.url in seen_urls:
            continue
        seen_urls.add(src.url)

        cand_code = str(src.metrics.get("code_url") or "").strip().rstrip("/")
        if cand_code:
            norm_allowed_code[cand_code.lower()] = cand_code

        proposed_code = (c.code_url or "").strip().rstrip("/")
        safe_code = norm_allowed_code.get(proposed_code.lower(), cand_code)

        verified.append(
            CitedPaper(
                title=src.title,
                venue_year=src.metrics_text or src.source,
                url=src.url,
                key_contribution=c.key_contribution.strip(),
                cool_technology=c.cool_technology.strip(),
                thesis_fit=c.thesis_fit.strip(),
                novelty_score=int(c.novelty_score or 0),
                gpu_feasibility=c.gpu_feasibility.strip(),
                code_url=safe_code,
                gap_tags=[g.strip() for g in c.gap_tags[:4] if g.strip()],
            )
        )

    if not verified:
        for src in list(ref_map.values())[:3]:
            verified.append(
                CitedPaper(
                    title=src.title,
                    venue_year=src.metrics_text or src.source,
                    url=src.url,
                    key_contribution=src.summary[:160] if src.summary else "Tài liệu nền tảng liên quan trực tiếp.",
                    code_url=str(src.metrics.get("code_url") or ""),
                )
            )
    else:
        verified.sort(key=lambda cp: cp.novelty_score, reverse=True)
    return verified


def gather_research_corpus(
    topic: str,
    arxiv_query: str = "",
    openalex_query: str = "",
    github_token: str = "",
) -> tuple[dict[str, RawCandidate], list[RawCandidate]]:
    """Fetch real papers (arXiv + OpenAlex) and reference repos (GitHub) for a single topic."""
    aq = arxiv_query or f"all:({topic})"
    oq = openalex_query or topic
    steps = [
        ("arXiv API", lambda: fetch_arxiv_papers(aq, max_results=8, id_prefix="ARX")),
        ("OpenAlex API", lambda: fetch_openalex_papers(oq, from_year=2024, per_page=8, id_prefix="OAX")),
        (
            "GitHub Repos",
            lambda: fetch_github_hot_repos(
                days=365, limit=6, github_token=github_token, topic_query=topic, recent_created_only=False
            ),
        ),
    ]

    papers: list[RawCandidate] = []
    repos: list[RawCandidate] = []
    for name, fn in tqdm(steps, desc="Đội 2: Tìm kiếm paper & công nghệ", unit="nguồn"):
        items = fn()
        print(f"  + {name}: {len(items)} kết quả")
        for it in items:
            if it.kind == "paper":
                papers.append(it)
            else:
                repos.append(it)

    ref_map: dict[str, RawCandidate] = {}
    seen_titles: set[str] = set()
    for p in papers:
        norm_t = p.title.strip().lower()
        if norm_t in seen_titles:
            continue
        seen_titles.add(norm_t)
        pid = f"P{len(ref_map) + 1:02d}"
        ref_map[pid] = p.model_copy(update={"candidate_id": pid})

    reindexed_repos: list[RawCandidate] = []
    for idx, r in enumerate(repos, 1):
        reindexed_repos.append(r.model_copy(update={"candidate_id": f"R{idx:02d}"}))

    return ref_map, reindexed_repos


def build_thesis_search_queries(
    ctx: MindaThesisContext | None,
    llm: GeminiClient | None = None,
    rotation_seed: int = 0,
) -> list[dict[str, str]]:
    """Build multi-angle arXiv + OpenAlex search plan anchored to the live MINDA thesis."""
    rotated = list(_CURATED_THESIS_ANGLES)
    if rotation_seed:
        shift = rotation_seed % len(rotated)
        rotated = rotated[shift:] + rotated[:shift]

    if ctx is None or llm is None:
        return rotated[:5]

    try:
        prompt = (
            f"{format_thesis_context_prompt(ctx)}\n"
            "Hãy sinh đúng 3 truy vấn tìm kiếm MỚI sắc bén (tiếng Anh) nhắm thẳng vào những hướng công nghệ "
            "đột phá từ 2024-2026 chưa có trong tủ bài báo cũ (ví dụ: temporal concept bottleneck, frame reliability gating, "
            "evidential Dirichlet multimodal fusion, ordinal calibration cho VLM, test-time concept adaptation).\n"
            "Yêu cầu:\n"
            "- `arxiv_query`: cú pháp arXiv hợp lệ ngắn gọn, dùng `all:(...)`, KHÔNG quá dài hay quá hẹp.\n"
            "- `openalex_query`: 4-7 từ khóa tiếng Anh rõ ràng."
        )
        plan = llm.generate_structured(
            system_prompt=(
                "Bạn là Chuyên gia tìm kiếm tài liệu AI/CV/VLM. Tạo các truy vấn arXiv và OpenAlex có tỷ lệ trúng bài báo hay cao, "
                "tránh trùng hoàn toàn với các bài báo cũ của tác giả."
            ),
            user_prompt=prompt,
            response_schema=ThesisSearchPlan,
            model=llm.lite_model,
        )
        combined: list[dict[str, str]] = []
        seen_oa: set[str] = set()
        for q in plan.queries:
            oq = q.openalex_query.strip()
            aq = q.arxiv_query.strip()
            if not oq or not aq or oq.lower() in seen_oa:
                continue
            seen_oa.add(oq.lower())
            combined.append(
                {
                    "angle_name": q.angle_name.strip() or "AI-Generated Thesis Angle",
                    "target_gap": q.target_gap.strip(),
                    "arxiv_query": aq,
                    "openalex_query": oq,
                }
            )
        for c in rotated:
            if len(combined) >= 6:
                break
            if c["openalex_query"].lower() not in seen_oa:
                seen_oa.add(c["openalex_query"].lower())
                combined.append(dict(c))
        if len(combined) >= 3:
            return combined[:6]
    except Exception as exc:
        print(f"[warn] Fallback sang bộ truy vấn luận văn chuẩn ({exc})")

    return rotated[:5]


def gather_thesis_candidates(
    queries: list[dict[str, str]],
    ctx: MindaThesisContext | None,
    prev_urls: set[str] | None = None,
    prev_titles: list[str] | None = None,
    github_token: str = "",
) -> tuple[dict[str, RawCandidate], list[RawCandidate], set[str], dict[str, int]]:
    """Search broadly, strictly exclude existing MINDA & prior papers, and collect verified code URLs."""
    existing_papers = ctx.existing_papers if ctx else ()
    raw_papers: list[RawCandidate] = []

    for idx, q in enumerate(tqdm(queries, desc="Thesis Hunter: Quét arXiv & OpenAlex", unit="góc")):
        aq = q["arxiv_query"]
        oq = q["openalex_query"]
        arx_rel = fetch_arxiv_papers(aq, max_results=7, id_prefix=f"A{idx+1}R", sort_by="relevance")
        time.sleep(0.35)
        arx_new = fetch_arxiv_papers(aq, max_results=5, id_prefix=f"A{idx+1}N", sort_by="submittedDate")
        oax_cited = fetch_openalex_papers(oq, from_year=2024, per_page=6, id_prefix=f"O{idx+1}C", sort="cited_by_count:desc")
        raw_papers.extend(arx_rel)
        raw_papers.extend(arx_new)
        raw_papers.extend(oax_cited)
        if idx < 2:
            oax_recent = fetch_openalex_papers(oq, from_year=2025, per_page=5, id_prefix=f"O{idx+1}R", sort="relevance_score:desc")
            raw_papers.extend(oax_recent)

    repos = fetch_github_hot_repos(
        days=365,
        limit=8,
        github_token=github_token,
        topic_query="concept bottleneck evidential vision language video engagement",
        recent_created_only=False,
    )
    allowed_code_urls: set[str] = {r.url.strip().rstrip("/") for r in repos if r.url}

    ref_map: dict[str, RawCandidate] = {}
    seen_keys: set[str] = set()
    excluded_existing = 0

    for p in raw_papers:
        norm_u = normalize_url(p.url)
        arx_id = extract_arxiv_id(f"{p.url} {p.title}")
        dedup_key = f"arx:{arx_id}" if arx_id else (norm_u or p.title.strip().lower())
        if not dedup_key or dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        if is_duplicate_paper(
            title=p.title,
            url=p.url,
            existing_papers=existing_papers,
            already_recommended_urls=prev_urls,
            already_recommended_titles=prev_titles or [],
        ):
            excluded_existing += 1
            continue

        code_u = str(p.metrics.get("code_url") or "").strip().rstrip("/")
        if code_u:
            allowed_code_urls.add(code_u)

        pid = f"P{len(ref_map) + 1:02d}"
        ref_map[pid] = p.model_copy(update={"candidate_id": pid})
        if len(ref_map) >= 55:
            break

    reindexed_repos: list[RawCandidate] = []
    for idx, r in enumerate(repos, 1):
        reindexed_repos.append(r.model_copy(update={"candidate_id": f"R{idx:02d}"}))

    stats = {
        "candidates_scanned": len(raw_papers),
        "excluded_existing_count": excluded_existing,
        "unique_fresh_count": len(ref_map),
    }
    print(
        f"[Thesis Hunter] Quét {stats['candidates_scanned']} ứng viên -> loại {excluded_existing} bài trùng/đã có "
        f"-> giữ {len(ref_map)} bài MỚI sạch để chắt lọc."
    )
    return ref_map, reindexed_repos, allowed_code_urls, stats


def _format_corpus(ref_map: dict[str, RawCandidate], repos: list[RawCandidate]) -> str:
    paper_lines = [
        f"[{pid}] {p.title} | {p.metrics_text}\nURL: {p.url}\n"
        + (f"Code: {p.metrics.get('code_url')}\n" if p.metrics.get("code_url") else "")
        + f"Abstract: {p.summary}"
        for pid, p in ref_map.items()
    ]
    repo_lines = [
        f"[{r.candidate_id}] {r.title} ({r.metrics_text}) | {r.url} | {r.summary}"
        for r in repos
    ]
    return (
        "=== DANH SÁCH PAPER MỚI ĐÃ LỌC TRÙNG (CHỈ ĐƯỢC TRÍCH DẪN TỪ ĐÂY) ===\n"
        + ("\n\n".join(paper_lines) if paper_lines else "Không có kết quả paper trực tiếp.")
        + "\n\n=== REPO / CÔNG NGHỆ LIÊN QUAN ===\n"
        + ("\n".join(repo_lines) if repo_lines else "Chưa tìm thấy repo mới nổi khớp chính xác.")
    )


def _format_compact_candidates(ref_map: dict[str, RawCandidate]) -> str:
    lines: list[str] = []
    for pid, p in ref_map.items():
        lines.append(f"[{pid}] {p.title} ({p.metrics_text}) :: {p.summary[:340]}")
    return "\n".join(lines)


def _select_top_candidates_via_scout(
    llm: GeminiClient,
    ctx: MindaThesisContext | None,
    ref_map: dict[str, RawCandidate],
    keep_count: int = 12,
) -> dict[str, RawCandidate]:
    """Stage 1 ruthless filtering from ~40-55 fresh papers down to top 10-12 gems."""
    if len(ref_map) <= keep_count:
        return ref_map

    context_block = format_thesis_context_prompt(ctx) if ctx else "Chủ đề: Multimodal VLM Concept Bottleneck + Uncertainty cho Engagement Prediction."
    scout_prompt = (
        f"{context_block}\n"
        f"=== ỨNG VIÊN BÀI BÁO MỚI ({len(ref_map)} BÀI) ===\n"
        f"{_format_compact_candidates(ref_map)}"
    )
    batch = llm.generate_structured(
        system_prompt=(
            "Bạn là PaperScout cực kỳ khắt khe. Nhiệm vụ của bạn là CHẮT LỌC từ danh sách bài báo mới chỉ giữ lại "
            f"{keep_count} ref_id XUẤT SẮC NHẤT — tức những bài mang CÔNG NGHỆ HAY HO, ĐỘT PHÁ (kiến trúc VLM/CBM theo thời gian, "
            "cơ chế gating theo độ tin cậy frame, Evidential/Dirichlet fusion, hiệu chuẩn ordinal calibration, test-time adaptation) "
            "giúp nâng cấp trực tiếp mô hình của học viên so với các bài cũ.\n"
            "LOẠI THẲNG TAY bài survey chung chung, bài không liên quan thị giác/video/bất định, hoặc lặp lại ý tưởng cũ. "
            "KHÔNG tự bịa ref_id ngoài danh sách."
        ),
        user_prompt=scout_prompt,
        response_schema=PaperShortlistBatch,
        model=llm.default_model,
    )
    shortlisted: dict[str, RawCandidate] = {}
    for pick in batch.picks:
        if pick.ref_id in ref_map and pick.ref_id not in shortlisted:
            shortlisted[pick.ref_id] = ref_map[pick.ref_id]
        if len(shortlisted) >= keep_count:
            break

    if len(shortlisted) < 6:
        for pid, cand in ref_map.items():
            if pid not in shortlisted:
                shortlisted[pid] = cand
            if len(shortlisted) >= keep_count:
                break
    return shortlisted


def run_thesis_hunter(
    store: Any = None,
    dry_run: bool = False,
    fetch_only: bool = False,
    max_papers: int = 6,
    output_preview_path: Path | None = None,
) -> ResearchReport:
    """Run MINDA-aware multi-angle search and curate only the Top 5-6 best papers with transferable tech."""
    settings = load_settings()
    active_store = store if (store is not None or (not dry_run and not fetch_only)) else None
    if active_store is None and not dry_run and not fetch_only:
        active_store = get_store(settings)

    ctx = load_minda_thesis_context(settings)
    prev_urls: set[str] = set()
    prev_titles: list[str] = []
    if active_store is not None and hasattr(active_store, "list_previously_cited_papers"):
        prev_urls, prev_titles = active_store.list_previously_cited_papers(limit_reports=10)

    llm: GeminiClient | None = None
    if not fetch_only:
        llm = GeminiClient(
            api_key=settings.gemini_api_key,
            default_model=settings.gemini_model,
            lite_model=settings.gemini_lite_model,
            api_keys=settings.gemini_api_keys,
            fallback_models=settings.gemini_fallback_models,
        )

    day_seed = datetime.now(_VN_TZ).timetuple().tm_yday
    queries = build_thesis_search_queries(ctx, llm=llm, rotation_seed=day_seed)
    ref_map, repos, allowed_code_urls, stats = gather_thesis_candidates(
        queries=queries,
        ctx=ctx,
        prev_urls=prev_urls,
        prev_titles=prev_titles,
        github_token=settings.github_token,
    )

    now_iso = utc_now_iso()
    topic_label = (
        f"Săn & Chắt lọc bài báo hay nhất cho Luận văn: {ctx.topic_title_vi}"
        if ctx and ctx.topic_title_vi
        else DAILY_RESEARCH_TOPICS[0]["topic"]
    )
    focus_label = (
        f"Đã đối chiếu {len(ctx.existing_papers)} bài cũ & {len(ctx.research_gaps)} Research Gaps từ MINDA /research"
        if ctx
        else "Chế độ tự động đa góc độ luận văn"
    )
    report_id = deterministic_id(f"thesis|{now_iso[:16]}|{stats['unique_fresh_count']}")

    if fetch_only or not ref_map:
        report = ResearchReport(
            reportId=report_id,
            topic=topic_label,
            focus=focus_label,
            depth="deep",
            executive_summary=(
                f"Đã quét {stats['candidates_scanned']} bài báo, loại {stats['excluded_existing_count']} bài trùng "
                f"với tủ tài liệu cũ và giữ lại {stats['unique_fresh_count']} bài mới (--fetch-only)."
            ),
            professor_analysis="Chế độ kiểm thử nguồn dữ liệu (--fetch-only), chưa gọi Hội đồng chuyên gia.",
            engineer_analysis=f"Số repo tham khảo tìm được: {len(repos)}.",
            reviewer_critique="Chưa phân tích do đang chạy --fetch-only.",
            synthesis_actions=["Chạy lại không có --fetch-only để Hội đồng chắt lọc Top bài báo hay nhất."],
            cited_papers=build_verified_citations([], ref_map, allowed_code_urls),
            tags=["Thesis-Hunter", "fetch-only"],
            requestId=None,
            createdAt=now_iso,
            mode="thesis",
            excluded_existing_count=stats["excluded_existing_count"],
            candidates_scanned=stats["candidates_scanned"],
        )
        _write_preview(report, output_preview_path)
        return report

    assert llm is not None
    print(f"Thesis Hunter [1/4]: PaperScout đang chắt lọc {len(ref_map)} bài mới xuống Top 12 bài tiềm năng...")
    shortlist_map = _select_top_candidates_via_scout(llm, ctx, ref_map, keep_count=12)

    corpus_text = _format_corpus(shortlist_map, repos)
    thesis_block = format_thesis_context_prompt(ctx) if ctx else f"Chủ đề: {topic_label}"
    user_context = f"{thesis_block}\n\n{corpus_text}"

    print("Thesis Hunter [2/4]: Giáo sư & Kỹ sư trưởng đang đánh giá công nghệ hay & độ khớp mô hình VLM-CBM + DS Fusion...")
    expert_specs = [
        (
            "Bạn là Giáo sư đầu ngành về Computer Vision, Concept Bottleneck Models (CBM) và Uncertainty Estimation. "
            "Đã đọc qua tủ bài báo cũ của học viên, hãy đánh giá XEM NHỮNG BÀI MỚI NÀO trong P01..Pn thật sự có Ý TƯỞNG / CƠ CHẾ MỚI "
            "giải quyết 4 Research Gaps (thiếu thông tin thời gian, phụ thuộc khuôn mặt, prompt generalization, bất định & ordinal loss) "
            "mà các bài cũ chưa làm được. LUẬT CỨNG: Chỉ dùng P01..Pn được cung cấp, tiếng Việt học thuật rõ ràng.",
            user_context,
        ),
        (
            "Bạn là Staff AI Engineer chuyên tối ưu VLM/Video trên Kaggle T4/P100 (16GB VRAM). "
            "Hãy soi kỹ từng bài trong P01..Pn: bài nào có KỸ THUẬT / KIẾN TRÚC / HÀM LOSS hay ho có thể trích riêng một module/loss "
            "để gắn vào pipeline VLM-CBM + DS Fusion? Đánh giá rõ mức VRAM, tốc độ và code GitHub (nếu có) bằng tiếng Việt thực chiến.",
            user_context,
        ),
    ]

    opinions: list[ExpertOpinion] = []
    for sys_prompt, body in tqdm(expert_specs, desc="Thesis Hunter: Đánh giá chuyên sâu", unit="vai"):
        opinions.append(
            llm.generate_structured(
                system_prompt=sys_prompt,
                user_prompt=body,
                response_schema=ExpertOpinion,
                model=settings.gemini_model,
            )
        )

    print("Thesis Hunter [3/4]: Phản biện (Critical Reviewer) đang loại bài thổi phồng & bẫy thực nghiệm...")
    critique = llm.generate_structured(
        system_prompt=(
            "Bạn là Reviewer khó tính CVPR/NeurIPS. Sau khi đọc nhận định của Giáo sư và Kỹ sư trưởng, hãy chỉ thẳng "
            "trong số các bài P01..Pn bài nào CHỈ ĐÁNG BỎ QUA (thổi phồng số liệu, ngốn quá 24GB VRAM, trùng ý tưởng cũ của EngageCLIP/LaBo/MoTIF) "
            "và bài nào THỰC SỰ XỨNG ĐÁNG giữ lại vào Top 5-6 hay nhất. Trả lời tiếng Việt sắc bén."
        ),
        user_prompt=(
            f"{user_context}\n\n"
            f"=== GIÁO SƯ ===\n{opinions[0].deep_analysis}\n\n"
            f"=== KỸ SƯ TRƯỞNG ===\n{opinions[1].deep_analysis}"
        ),
        response_schema=ExpertOpinion,
        model=settings.gemini_model,
    )
    opinions.append(critique)

    print(f"Thesis Hunter [4/4]: Chủ tọa đang chốt đúng Top {max_papers} bài báo HAY NHẤT & công nghệ đắt giá nhất...")
    synth = llm.generate_structured(
        system_prompt=(
            f"Bạn là Chủ tọa Hội đồng Chắt lọc Luận văn AI. Hãy chốt ĐÚNG {max_papers} bài báo XUẤT SẮC NHẤT từ danh sách ref_id hợp lệ.\n"
            "Mỗi mục trong `cited_papers` BẮT BUỘC điền đầy đủ:\n"
            "- `ref_id`: mã Pxx hợp lệ trong danh sách.\n"
            "- `novelty_score`: điểm 7-10 phản ánh độ hay & giá trị công nghệ.\n"
            "- `cool_technology`: mô tả cụ thể CÔNG NGHỆ / CƠ CHẾ / HÀM LOSS hay ho nhất của bài này bằng tiếng Việt dễ hiểu.\n"
            "- `thesis_fit`: liên hệ rõ giải quyết Gap nào & nâng cấp trực tiếp phần nào trong `VLM-CBM + DS Fusion`.\n"
            "- `gpu_feasibility`: đánh giá chạy trên Kaggle T4/P100 16GB.\n"
            "- `gap_tags`: 1-3 nhãn ngắn như `Gap (1)`, `Gap (2)`, `Gap (3)`, `Gap (4)`.\n"
            "- `code_url`: chỉ điền link GitHub nếu có thật trong dữ liệu cung cấp, không thì để rỗng.\n"
            "- `key_contribution`: 1 câu tóm tắt đóng góp cốt lõi.\n"
            "KHÔNG chọn bài nhạt hoặc trùng với tủ bài cũ của học viên."
        ),
        user_prompt=(
            f"{thesis_block}\n\n"
            f"1) GIÁO SƯ:\n{opinions[0].model_dump_json(indent=2)}\n\n"
            f"2) KỸ SƯ TRƯỞNG:\n{opinions[1].model_dump_json(indent=2)}\n\n"
            f"3) PHẢN BIỆN:\n{opinions[2].model_dump_json(indent=2)}\n\n"
            f"Repo liên quan: {[r.url for r in repos]}\n"
            f"Danh sách ID hợp lệ: {list(shortlist_map.keys())}"
        ),
        response_schema=PanelSynthesisOut,
        model=settings.gemini_model,
    )

    verified_top = build_verified_citations(synth.cited_papers, shortlist_map, allowed_code_urls)[:max_papers]
    report = ResearchReport(
        reportId=report_id,
        topic=topic_label,
        focus=focus_label,
        depth="deep",
        executive_summary=synth.executive_summary.strip(),
        professor_analysis=synth.professor_analysis.strip(),
        engineer_analysis=synth.engineer_analysis.strip(),
        reviewer_critique=synth.reviewer_critique.strip(),
        synthesis_actions=synth.synthesis_actions[:5],
        cited_papers=verified_top,
        tags=(synth.tags or ["Thesis-Hunter", "VLM-CBM", "Uncertainty"])[:6],
        requestId=None,
        createdAt=now_iso,
        mode="thesis",
        excluded_existing_count=stats["excluded_existing_count"],
        candidates_scanned=stats["candidates_scanned"],
    )

    preview_path = _write_preview(report, output_preview_path)
    if active_store and not dry_run and not fetch_only:
        rid = active_store.save_research_report(report)
        active_store.update_system_meta(
            "research_status",
            {
                "lastRunAt": utc_now_iso(),
                "lastDailyDateVN": vn_today_str(),
                "lastTopic": report.topic,
                "lastReportId": rid,
                "syncedPaperCount": len(ctx.existing_papers) if ctx else 0,
                "candidatesScanned": stats["candidates_scanned"],
                "excludedExistingCount": stats["excluded_existing_count"],
            },
        )
        print(f"Đã lưu báo cáo Thesis Hunter ({settings.storage_backend}): {rid} ({len(verified_top)} bài chắt lọc)")
    else:
        print(f"Đã lưu báo cáo preview tại {preview_path}")
    return report


def run_panel_for_topic(
    topic: str,
    focus: str = "",
    depth: Literal["quick", "deep"] = "deep",
    arxiv_query: str = "",
    openalex_query: str = "",
    request_id: str | None = None,
    dry_run: bool = False,
    fetch_only: bool = False,
) -> ResearchReport:
    """Run the 4-expert research panel for a given topic and return a structured report."""
    settings = load_settings()
    ref_map, repos = gather_research_corpus(
        topic=topic,
        arxiv_query=arxiv_query,
        openalex_query=openalex_query,
        github_token=settings.github_token,
    )
    allowed_code = {r.url.strip().rstrip("/") for r in repos if r.url}
    now_iso = utc_now_iso()
    report_id = deterministic_id(f"{topic}|{request_id or now_iso[:10]}")

    if fetch_only:
        return ResearchReport(
            reportId=report_id,
            topic=topic,
            focus=focus or "AI / Computer Vision / Multimodal-VLM & Agentic AI",
            depth=depth,
            executive_summary=f"Đã tìm thấy {len(ref_map)} bài báo từ arXiv/OpenAlex và {len(repos)} repo tham khảo (--fetch-only).",
            professor_analysis="Chế độ kiểm thử nguồn dữ liệu (--fetch-only), chưa gọi Gemini API.",
            engineer_analysis=f"Số repo liên quan tìm được: {len(repos)}.",
            reviewer_critique="Cần cấu hình GEMINI_API_KEY để Hội đồng phản biện phân tích chi tiết.",
            synthesis_actions=["Cấu hình GEMINI_API_KEY và chạy lại không có --fetch-only."],
            cited_papers=build_verified_citations([], ref_map, allowed_code),
            tags=["fetch-only", "AI", "VLM"],
            requestId=request_id,
            createdAt=now_iso,
        )

    llm = GeminiClient(
        api_key=settings.gemini_api_key,
        default_model=settings.gemini_model,
        lite_model=settings.gemini_lite_model,
        api_keys=settings.gemini_api_keys,
        fallback_models=settings.gemini_fallback_models,
    )
    corpus_text = _format_corpus(ref_map, repos)
    user_context = (
        f"Chủ đề nghiên cứu: {topic}\n"
        f"Trọng tâm mong muốn: {focus or 'AI, Computer Vision, Multimodal-VLM, Concept Bottleneck, Uncertainty, Agentic AI'}\n"
        f"Mức độ: {depth}\n\n{corpus_text}"
    )

    expert_specs = [
        (
            "Giáo sư đầu ngành (Lead Professor)",
            "Bạn là Giáo sư đầu ngành về Computer Vision, Multimodal VLM và Machine Learning đáng tin cậy. "
            "Hãy phân tích sâu các xu hướng lý thuyết mới nhất, xác định lỗ hổng nghiên cứu (Research Gaps) và "
            "gợi ý hướng phát triển ý tưởng mới dựa CHẶT CHẼ trên các paper P01..Pn được cung cấp. "
            "LUẬT CỨNG: Không bịa tên bài báo hay tác giả ngoài danh sách P01..Pn. Trả lời bằng tiếng Việt học thuật rõ ràng.",
            user_context,
        ),
        (
            "Kỹ sư trưởng AI (Staff AI Engineer)",
            "Bạn là Staff AI Engineer chuyên triển khai mô hình VLM/Video/Agentic trên GPU thực tế (Kaggle T4/P100 16GB hoặc single GPU). "
            "Hãy đánh giá kiến trúc khả thi, thư viện/công nghệ mới nổi, chi phí VRAM/thời gian train và cách tích hợp nhanh các repo/paper đã tìm thấy. "
            "Trả lời bằng tiếng Việt thực chiến, súc tích.",
            user_context,
        ),
    ]

    opinions: list[ExpertOpinion] = []
    for _, sys_prompt, prompt_body in tqdm(expert_specs, desc="Đội 2: Hội đồng chuyên gia phân tích", unit="vai"):
        op = llm.generate_structured(
            system_prompt=sys_prompt,
            user_prompt=prompt_body,
            response_schema=ExpertOpinion,
            model=settings.gemini_model,
        )
        opinions.append(op)

    print("Đội 2 [3/4]: Phản biện (Critical Reviewer) đang soi điểm yếu & rủi ro...")
    reviewer_prompt = (
        f"{user_context}\n\n"
        f"=== NHẬN ĐỊNH CỦA GIÁO SƯ ===\n{opinions[0].deep_analysis}\nĐiểm chính: {opinions[0].key_points}\n\n"
        f"=== NHẬN ĐỊNH CỦA KỸ SƯ TRƯỞNG ===\n{opinions[1].deep_analysis}\nĐiểm chính: {opinions[1].key_points}"
    )
    critique = llm.generate_structured(
        system_prompt=(
            "Bạn là Reviewer khó tính của hội nghị CVPR/NeurIPS. Sau khi đọc nhận định của Giáo sư và Kỹ sư trưởng, "
            "hãy chỉ thẳng các điểm yếu, giả định ngầm, bẫy thực nghiệm (rò rỉ dữ liệu, mất cân bằng lớp, thiếu ECE/Macro-F1/QWK, chi phí ẩn) "
            "và điều gì KHÔNG nên vội tin từ các paper trên. Trả lời tiếng Việt sắc bén."
        ),
        user_prompt=reviewer_prompt,
        response_schema=ExpertOpinion,
        model=settings.gemini_model,
    )
    opinions.append(critique)

    print("Đội 2 [4/4]: Chủ tọa đang tổng hợp báo cáo hoàn chỉnh...")
    synthesis_input = (
        f"Chủ đề: {topic}\nTrọng tâm: {focus}\n\n"
        f"1) GIÁO SƯ:\n{opinions[0].model_dump_json(indent=2)}\n\n"
        f"2) KỸ SƯ TRƯỞNG:\n{opinions[1].model_dump_json(indent=2)}\n\n"
        f"3) PHẢN BIỆN:\n{opinions[2].model_dump_json(indent=2)}\n\n"
        f"Danh sách ID paper hợp lệ: {list(ref_map.keys())}"
    )
    synth = llm.generate_structured(
        system_prompt=(
            "Bạn là Chủ tọa Hội đồng Nghiên cứu AI. Tổng hợp ý kiến từ Giáo sư, Kỹ sư trưởng và Phản biện thành "
            "báo cáo hoàn chỉnh bằng tiếng Việt dễ đọc trên điện thoại. "
            "Ở mục cited_papers, CHỈ chọn các ref_id thực sự tồn tại (ví dụ P01, P02...) và điền cool_technology, thesis_fit, novelty_score (7-10), gpu_feasibility. "
            "Mục synthesis_actions đưa ra 3-5 bước hành động cụ thể tuần này."
        ),
        user_prompt=synthesis_input,
        response_schema=PanelSynthesisOut,
        model=settings.gemini_model,
    )

    return ResearchReport(
        reportId=report_id,
        topic=topic,
        focus=focus or "AI / Computer Vision / Multimodal-VLM & Agentic AI",
        depth=depth,
        executive_summary=synth.executive_summary.strip(),
        professor_analysis=synth.professor_analysis.strip(),
        engineer_analysis=synth.engineer_analysis.strip(),
        reviewer_critique=synth.reviewer_critique.strip(),
        synthesis_actions=synth.synthesis_actions[:5],
        cited_papers=build_verified_citations(synth.cited_papers, ref_map, allowed_code),
        tags=synth.tags[:6],
        requestId=request_id,
        createdAt=now_iso,
        mode="topic" if request_id is None else "request",
        candidates_scanned=len(ref_map),
    )


def _write_preview(report: ResearchReport, preview_path: Path | None = None) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = preview_path or (OUTPUT_DIR / "research_preview.json")
    target.write_text(json.dumps(report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def run_daily_research(
    store: Any = None,
    dry_run: bool = False,
    fetch_only: bool = False,
    output_preview_path: Path | None = None,
) -> ResearchReport:
    """Run MINDA-aware thesis hunt when MINDA thesis context is available; else fallback to daily topic."""
    settings = load_settings()
    ctx = load_minda_thesis_context(settings)
    if ctx is not None:
        return run_thesis_hunter(
            store=store,
            dry_run=dry_run,
            fetch_only=fetch_only,
            output_preview_path=output_preview_path,
        )

    active_store = store if (store is not None or (not dry_run and not fetch_only)) else None
    if active_store is None and not dry_run and not fetch_only:
        active_store = get_store(settings)

    recent = active_store.list_recent_report_topics(limit=10) if active_store else []
    picked = select_daily_topic(recent)
    print(f"Chủ đề tự động hôm nay: {picked['topic']}")
    report = run_panel_for_topic(
        topic=picked["topic"],
        focus=picked["focus"],
        depth="deep",
        arxiv_query=picked["arxiv_query"],
        openalex_query=picked["openalex_query"],
        dry_run=dry_run,
        fetch_only=fetch_only,
    )
    preview_path = _write_preview(report, output_preview_path)
    if active_store and not dry_run and not fetch_only:
        rid = active_store.save_research_report(report)
        active_store.update_system_meta(
            "research_status",
            {
                "lastRunAt": utc_now_iso(),
                "lastDailyDateVN": vn_today_str(),
                "lastTopic": picked["topic"],
                "lastReportId": rid,
            },
        )
        print(f"Đã lưu báo cáo hằng ngày ({settings.storage_backend}): {rid}")
    else:
        print(f"Đã lưu báo cáo preview tại {preview_path}")
    return report


def process_pending_requests(store: Any = None, limit: int = 3) -> int:
    """Process queued mobile/web research requests in FIFO order."""
    settings = load_settings()
    active_store = store if store is not None else get_store(settings)
    pending = active_store.fetch_pending_requests(limit=limit)
    if not pending:
        print("Không có yêu cầu research nào đang chờ xử lý.")
        return 0

    processed = 0
    for req in tqdm(pending, desc="Đội 2: Xử lý yêu cầu từ người dùng", unit="yêu cầu"):
        req_id = req["id"]
        topic = str(req.get("topic") or "").strip()
        focus = str(req.get("focus") or "").strip()
        depth: Literal["quick", "deep"] = "quick" if req.get("depth") == "quick" else "deep"
        try:
            active_store.update_request_status(req_id, "running")
            report = run_panel_for_topic(topic=topic, focus=focus, depth=depth, request_id=req_id)
            rid = active_store.save_research_report(report)
            active_store.update_request_status(req_id, "completed", report_id=rid)
            active_store.update_system_meta("research_status", {"lastRunAt": utc_now_iso(), "lastReportId": rid})
            print(f"Hoàn tất yêu cầu {req_id} -> report {rid}")
        except Exception as exc:
            active_store.update_request_status(req_id, "failed", error=str(exc))
            print(f"[error] Yêu cầu {req_id} thất bại: {exc}")
        processed += 1
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Đội 2: Autonomous Research Panel & Thesis Paper Hunter")
    parser.add_argument("--mode", choices=["thesis", "daily", "requests", "topic"], default="thesis")
    parser.add_argument("--topic", type=str, default="", help="Chủ đề tùy chọn khi chạy thủ công")
    parser.add_argument("--focus", type=str, default="", help="Trọng tâm nghiên cứu bổ sung")
    parser.add_argument("--depth", choices=["quick", "deep"], default="deep")
    parser.add_argument("--dry-run", action="store_true", help="Không ghi DB, chỉ lưu JSON preview local")
    parser.add_argument("--fetch-only", action="store_true", help="Chỉ kiểm tra gọi API arXiv/OpenAlex/GitHub")
    args = parser.parse_args()

    settings = load_settings()
    active_store: Any = None
    if not args.dry_run and not args.fetch_only:
        active_store = get_store(settings)

    if args.topic.strip() or args.mode == "topic":
        topic = args.topic.strip() or DAILY_RESEARCH_TOPICS[0]["topic"]
        report = run_panel_for_topic(
            topic=topic,
            focus=args.focus,
            depth=args.depth,
            dry_run=args.dry_run,
            fetch_only=args.fetch_only,
        )
        preview_path = _write_preview(report)
        if active_store:
            rid = active_store.save_research_report(report)
            active_store.update_system_meta("research_status", {"lastRunAt": utc_now_iso(), "lastReportId": rid})
            print(f"Đã lưu báo cáo ({settings.storage_backend}): {rid}")
        else:
            print(f"Đã lưu báo cáo preview tại {preview_path}")
        return

    if args.mode == "thesis":
        run_thesis_hunter(store=active_store, dry_run=args.dry_run, fetch_only=args.fetch_only)
        return

    if args.mode == "daily":
        run_daily_research(store=active_store, dry_run=args.dry_run, fetch_only=args.fetch_only)
        return

    if args.dry_run or args.fetch_only:
        print("[dry-run] Chế độ requests cần DB thật; bỏ qua polling.")
        return

    process_pending_requests(store=active_store, limit=3)


if __name__ == "__main__":
    main()
