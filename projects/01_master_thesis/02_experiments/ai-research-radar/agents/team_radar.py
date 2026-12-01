"""Team 1: Daily Tech & Repo Radar (NewsScout -> RepoHunter -> ChiefEditor)."""

from __future__ import annotations

import argparse
import json
from typing import Any, Iterable

from tqdm.auto import tqdm

from .config import OUTPUT_DIR, load_settings
from .llm_client import GeminiClient
from .schemas import EditorialBatch, RadarItem, RawCandidate, ScoutSelectionBatch
from .sources import (
    fetch_arxiv_papers,
    fetch_github_hot_repos,
    fetch_hf_daily_papers,
    fetch_hf_trending_models,
    fetch_hn_ai_stories,
    utc_now_iso,
)
from .store import deterministic_id, get_store


def deduplicate_candidates(candidates: Iterable[RawCandidate]) -> tuple[list[RawCandidate], dict[str, RawCandidate]]:
    """Deduplicate raw candidates by URL and assign crisp C01..Cnn IDs."""
    seen_urls: set[str] = set()
    normalized: list[RawCandidate] = []
    by_id: dict[str, RawCandidate] = {}

    for cand in candidates:
        norm_url = cand.url.strip().rstrip("/")
        if not norm_url or norm_url in seen_urls:
            continue
        seen_urls.add(norm_url)
        cid = f"C{len(normalized) + 1:02d}"
        reindexed = cand.model_copy(update={"candidate_id": cid, "url": norm_url})
        normalized.append(reindexed)
        by_id[cid] = reindexed

    return normalized, by_id


def merge_radar_candidates(
    editorial: EditorialBatch,
    candidate_map: dict[str, RawCandidate],
    created_at: str,
    limit: int = 12,
) -> list[RadarItem]:
    """Merge edited Vietnamese copy strictly with verified live API candidate URLs & metadata."""
    merged: list[RadarItem] = []
    seen_ids: set[str] = set()

    for draft in editorial.items:
        cand = candidate_map.get(draft.candidate_id)
        if not cand:
            continue
        doc_id = deterministic_id(cand.url)
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        merged.append(
            RadarItem(
                itemId=doc_id,
                title=draft.title_vi.strip() or cand.title,
                summary_vi=draft.summary_vi.strip(),
                why_it_matters=draft.why_it_matters.strip(),
                category=cand.kind,
                tags=[t.strip() for t in draft.tags[:5] if t.strip()],
                relevance_score=draft.relevance_score,
                source=cand.source,
                url=cand.url,
                metrics_text=cand.metrics_text,
                publishedAt=cand.published_at or created_at,
                createdAt=created_at,
            )
        )
        if len(merged) >= limit:
            break

    return merged


def _format_candidates_for_prompt(candidates: list[RawCandidate]) -> str:
    lines: list[str] = []
    for c in candidates:
        lines.append(
            f"[{c.candidate_id}] ({c.kind} | {c.source} | {c.metrics_text}) {c.title}\n"
            f"Summary: {c.summary or 'N/A'}"
        )
    return "\n\n".join(lines)


def collect_radar_candidates(github_token: str = "") -> tuple[list[RawCandidate], dict[str, RawCandidate]]:
    """Fetch all live public sources for Team 1 with progress bar."""
    steps = [
        ("Hacker News", lambda: fetch_hn_ai_stories(limit=15)),
        ("HF Daily Papers", lambda: fetch_hf_daily_papers(limit=12)),
        ("HF Trending Models", lambda: fetch_hf_trending_models(limit=8)),
        ("GitHub Hot Repos", lambda: fetch_github_hot_repos(days=14, limit=14, github_token=github_token)),
        ("arXiv Fresh (CV/CL/AI)", lambda: fetch_arxiv_papers("cat:cs.CV OR cat:cs.CL OR cat:cs.AI", max_results=10)),
    ]
    raw_pool: list[RawCandidate] = []
    for name, fn in tqdm(steps, desc="Đội 1: Thu thập nguồn tin & repo", unit="nguồn"):
        fetched = fn()
        print(f"  + {name}: {len(fetched)} mục")
        raw_pool.extend(fetched)

    return deduplicate_candidates(raw_pool)


def run_team_radar(
    dry_run: bool = False,
    fetch_only: bool = False,
    limit: int = 12,
    store: Any = None,
) -> list[RadarItem]:
    """Run Team 1 pipeline end-to-end."""
    settings = load_settings()
    candidates, by_id = collect_radar_candidates(github_token=settings.github_token)
    now_iso = utc_now_iso()

    if not candidates:
        print("[warn] Không thu thập được mục nào từ các nguồn công khai.")
        return []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    preview_path = OUTPUT_DIR / "radar_preview.json"

    if fetch_only:
        preview_items = [
            RadarItem(
                itemId=deterministic_id(c.url),
                title=c.title,
                summary_vi=c.summary or f"Mục mới từ {c.source}.",
                why_it_matters="Dữ liệu thô kiểm thử (--fetch-only).",
                category=c.kind,
                tags=[c.source, c.kind],
                relevance_score=7,
                source=c.source,
                url=c.url,
                metrics_text=c.metrics_text,
                publishedAt=c.published_at or now_iso,
                createdAt=now_iso,
            )
            for c in candidates[:limit]
        ]
        preview_path.write_text(
            json.dumps([x.model_dump() for x in preview_items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[fetch-only] Đã lưu {len(preview_items)} mục mẫu tại {preview_path}")
        return preview_items

    llm = GeminiClient(
        api_key=settings.gemini_api_key,
        default_model=settings.gemini_model,
        lite_model=settings.gemini_lite_model,
        api_keys=settings.gemini_api_keys,
        fallback_models=settings.gemini_fallback_models,
    )

    news_paper_cands = [c for c in candidates if c.kind in ("news", "paper")]
    repo_cands = [c for c in candidates if c.kind == "repo"]

    # Stage 1: NewsScout & RepoHunter
    print("Đội 1 [1/3]: NewsScout đang lọc tin tức & paper nổi bật...")
    news_picks = llm.generate_structured(
        system_prompt=(
            "Bạn là NewsScout thuộc đội biên tập AI/CV/VLM/Agentic AI. "
            "Chỉ chọn tối đa 8 candidate_id thực sự quan trọng với nghiên cứu sinh & kỹ sư AI "
            "(ưu tiên Vision-Language Models, Multimodal Video, Uncertainty, Agentic AI, model/framework mới). "
            "KHÔNG tự bịa candidate_id không có trong danh sách."
        ),
        user_prompt=_format_candidates_for_prompt(news_paper_cands[:30]),
        response_schema=ScoutSelectionBatch,
        model=settings.gemini_lite_model,
    )

    print("Đội 1 [2/3]: RepoHunter đang đánh giá repo & model hot...")
    repo_picks = llm.generate_structured(
        system_prompt=(
            "Bạn là RepoHunter chuyên săn mã nguồn AI/Computer Vision/VLM/Agentic trên GitHub & HuggingFace. "
            "Chọn tối đa 7 candidate_id đáng thử nghiệm nhất (có giá trị kỹ thuật thật, không phải repo rác/awesome-list). "
            "KHÔNG tự bịa candidate_id."
        ),
        user_prompt=_format_candidates_for_prompt(repo_cands[:25]),
        response_schema=ScoutSelectionBatch,
        model=settings.gemini_lite_model,
    )

    # Combine shortlisted candidates for ChiefEditor
    picked_ids: list[str] = []
    angle_map: dict[str, str] = {}
    for p in [*news_picks.picks, *repo_picks.picks]:
        if p.candidate_id in by_id and p.candidate_id not in angle_map:
            picked_ids.append(p.candidate_id)
            angle_map[p.candidate_id] = f"(Score {p.relevance_score}/10) {p.angle}"

    shortlist = [by_id[cid] for cid in picked_ids] if picked_ids else candidates[: min(limit, len(candidates))]
    shortlist_prompt = "\n\n".join(
        f"[{c.candidate_id}] ({c.kind} | {c.source} | {c.metrics_text})\n"
        f"Title: {c.title}\nScout Note: {angle_map.get(c.candidate_id, '')}\nSummary: {c.summary}"
        for c in shortlist
    )

    print("Đội 1 [3/3]: ChiefEditor đang biên tập bản tin tiếng Việt cho điện thoại...")
    edited = llm.generate_structured(
        system_prompt=(
            "Bạn là ChiefEditor biên tập bản tin AI đọc trên điện thoại cho học viên Cao học ngành AI/CV. "
            "Với mỗi candidate_id chọn lọc (tối đa "
            f"{limit} mục, giữ cân bằng cả tin tức, repo hot và paper): "
            "1) Viết title_vi súc tích (có thể giữ thuật ngữ tiếng Anh chuẩn + ý chính tiếng Việt). "
            "2) Viết summary_vi đúng 2-3 câu rõ ý, dễ đọc trên màn hình nhỏ. "
            "3) Viết why_it_matters 1 câu thực tế (ứng dụng được gì cho nghiên cứu hoặc kỹ thuật). "
            "4) Trả tags ngắn gọn (2-4 tag). Tuyệt đối chỉ dùng candidate_id đã cung cấp."
        ),
        user_prompt=shortlist_prompt,
        response_schema=EditorialBatch,
        model=settings.gemini_model,
    )

    final_items = merge_radar_candidates(edited, by_id, created_at=now_iso, limit=limit)
    preview_path.write_text(
        json.dumps([x.model_dump() for x in final_items], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Đội 1 hoàn tất: {len(final_items)} mục -> {preview_path}")

    if not dry_run:
        active_store = store if store is not None else get_store(settings)
        saved = active_store.upsert_radar_items(final_items)
        active_store.update_system_meta(
            "radar_status",
            {
                "lastRunAt": now_iso,
                "lastItemCount": saved,
                "totalFetched": len(candidates),
                "model": settings.gemini_model,
            },
        )
        print(f"Đã đồng bộ {saved} mục lên {settings.storage_backend}.")

    return final_items


def main() -> None:
    parser = argparse.ArgumentParser(description="Đội 1: Daily Tech & Repo Radar")
    parser.add_argument("--dry-run", action="store_true", help="Chạy đủ agent LLM nhưng chỉ lưu file local, không ghi DB")
    parser.add_argument("--fetch-only", action="store_true", help="Chỉ thu thập API công khai và lưu preview để kiểm thử kết nối")
    parser.add_argument("--limit", type=int, default=12, help="Số lượng mục tối đa mỗi lần cập nhật")
    args = parser.parse_args()
    run_team_radar(dry_run=args.dry_run, fetch_only=args.fetch_only, limit=args.limit)


if __name__ == "__main__":
    main()
