"""Live public source fetchers (HackerNews, HuggingFace, GitHub, arXiv, OpenAlex)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import httpx
from tqdm.auto import tqdm

from .config import RADAR_KEYWORDS, USER_AGENT
from .schemas import RawCandidate

_KEYWORD_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in RADAR_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def clean_text(text: str, max_chars: int = 500) -> str:
    """Normalize whitespace and bound text length cleanly."""
    normalized = " ".join((text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def _matches_ai_domain(text: str) -> bool:
    """Return True if text matches AI/CV/VLM/Agentic keywords."""
    return bool(_KEYWORD_PATTERN.search(text or ""))


def _make_client(timeout: float = 20.0, headers: dict[str, str] | None = None) -> httpx.Client:
    merged_headers = {"User-Agent": USER_AGENT}
    if headers:
        merged_headers.update(headers)
    return httpx.Client(timeout=timeout, follow_redirects=True, headers=merged_headers)


def decode_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct readable abstract text from OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return ""
    pos_to_word: dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            pos_to_word[pos] = word
    if not pos_to_word:
        return ""
    max_pos = max(pos_to_word)
    words = [pos_to_word.get(i, "") for i in range(max_pos + 1)]
    return clean_text(" ".join(w for w in words if w), max_chars=700)


_GITHUB_URL_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", re.IGNORECASE)
_ARXIV_ABS_IN_URL_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)


def extract_github_url(text: str) -> str:
    """Extract first clean GitHub repository URL mentioned in an abstract or summary."""
    match = _GITHUB_URL_RE.search(text or "")
    if not match:
        return ""
    url = match.group(0).rstrip(".,);:]'\"")
    if url.lower().endswith(".git"):
        url = url[:-4]
    return url


def _prefer_oa_or_arxiv_url(work: dict[str, Any]) -> str:
    """Choose best direct open-access/arXiv URL for an OpenAlex work, avoiding paywalls when possible."""
    candidates: list[str] = []
    best_oa = work.get("best_oa_location") or {}
    if isinstance(best_oa, dict):
        for k in ("landing_page_url", "pdf_url"):
            if best_oa.get(k):
                candidates.append(str(best_oa[k]).strip())
    oa_info = work.get("open_access") or {}
    if isinstance(oa_info, dict) and oa_info.get("oa_url"):
        candidates.append(str(oa_info["oa_url"]).strip())
    for loc in work.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        for k in ("landing_page_url", "pdf_url"):
            if loc.get(k):
                candidates.append(str(loc[k]).strip())

    for url in candidates:
        arx = _ARXIV_ABS_IN_URL_RE.search(url)
        if arx:
            return f"https://arxiv.org/abs/{arx.group(1)}"

    for url in candidates:
        if url.startswith("http"):
            return url

    fallback = str(work.get("doi") or work.get("id") or "").strip()
    return fallback if fallback.startswith("http") else ""


def parse_arxiv_xml(xml_text: str) -> list[dict[str, Any]]:
    """Parse arXiv Atom XML response into clean paper dicts."""
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    papers: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        title = clean_text(entry.findtext("atom:title", default="", namespaces=ns), max_chars=260)
        abstract = clean_text(entry.findtext("atom:summary", default="", namespaces=ns), max_chars=950)
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        entry_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        url = entry_id
        for link in entry.findall("atom:link", ns):
            if link.attrib.get("rel") == "alternate" and link.attrib.get("href"):
                url = link.attrib["href"]
                break
        if url.startswith("http://arxiv.org/"):
            url = url.replace("http://arxiv.org/", "https://arxiv.org/", 1)
        authors = [
            clean_text(a.findtext("atom:name", default="", namespaces=ns), max_chars=60)
            for a in entry.findall("atom:author", ns)
        ]
        if title and url:
            papers.append(
                {
                    "title": title,
                    "abstract": abstract,
                    "published_at": published or utc_now_iso(),
                    "url": url,
                    "authors": ", ".join(authors[:5]) + (" et al." if len(authors) > 5 else ""),
                }
            )
    return papers


def fetch_hn_ai_stories(limit: int = 16, scan_top: int = 45) -> list[RawCandidate]:
    """Fetch top Hacker News stories filtered for AI/CV/VLM/Agentic topics."""
    results: list[RawCandidate] = []
    try:
        with _make_client(timeout=15.0) as client:
            resp = client.get("https://hacker-news.firebaseio.com/v0/topstories.json")
            resp.raise_for_status()
            story_ids = resp.json()[:scan_top]

            for sid in tqdm(story_ids, desc="Đội 1: Quét Hacker News", leave=False):
                if len(results) >= limit:
                    break
                try:
                    item_resp = client.get(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json")
                    if item_resp.status_code != 200:
                        continue
                    item = item_resp.json() or {}
                    title = clean_text(item.get("title", ""), max_chars=220)
                    url = (item.get("url") or f"https://news.ycombinator.com/item?id={sid}").strip()
                    if not title or item.get("type") != "story":
                        continue
                    if not _matches_ai_domain(f"{title} {url}"):
                        continue
                    ts = item.get("time")
                    pub_iso = (
                        datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                        if isinstance(ts, (int, float))
                        else utc_now_iso()
                    )
                    score = int(item.get("score") or 0)
                    comments = int(item.get("descendants") or 0)
                    results.append(
                        RawCandidate(
                            candidate_id=f"HN{sid}",
                            source="Hacker News",
                            kind="news",
                            title=title,
                            url=url,
                            summary=clean_text(item.get("text", ""), max_chars=300),
                            authors_or_owner=str(item.get("by", "")),
                            published_at=pub_iso,
                            metrics={"points": score, "comments": comments},
                            metrics_text=f"▲ {score} pts • 💬 {comments}",
                        )
                    )
                except Exception:
                    continue
    except Exception as exc:
        print(f"[warn] fetch_hn_ai_stories failed: {exc}")
    return results


def fetch_hf_daily_papers(limit: int = 12) -> list[RawCandidate]:
    """Fetch Hugging Face Daily Papers via public API."""
    results: list[RawCandidate] = []
    try:
        with _make_client(timeout=20.0) as client:
            resp = client.get("https://huggingface.co/api/daily_papers")
            resp.raise_for_status()
            payload = resp.json() or []
            for idx, entry in enumerate(tqdm(payload[: limit * 2], desc="Đội 1: Quét HF Daily Papers", leave=False)):
                if len(results) >= limit:
                    break
                paper = entry.get("paper") if isinstance(entry.get("paper"), dict) else entry
                paper_id = str(paper.get("id") or "").strip()
                title = clean_text(paper.get("title") or entry.get("title") or "", max_chars=240)
                if not title or not paper_id:
                    continue
                summary = clean_text(paper.get("summary") or entry.get("summary") or "", max_chars=450)
                upvotes = int(paper.get("upvotes") or entry.get("upvotes") or 0)
                pub_at = str(entry.get("publishedAt") or paper.get("publishedAt") or utc_now_iso())
                results.append(
                    RawCandidate(
                        candidate_id=f"HFP{idx+1}",
                        source="Hugging Face Papers",
                        kind="paper",
                        title=title,
                        url=f"https://huggingface.co/papers/{paper_id}",
                        summary=summary,
                        published_at=pub_at,
                        metrics={"upvotes": upvotes, "arxiv_id": paper_id},
                        metrics_text=f"🔥 {upvotes} upvotes • arXiv:{paper_id}",
                    )
                )
    except Exception as exc:
        print(f"[warn] fetch_hf_daily_papers failed: {exc}")
    return results


def fetch_hf_trending_models(limit: int = 8) -> list[RawCandidate]:
    """Fetch trending models/repos from Hugging Face Hub."""
    results: list[RawCandidate] = []
    try:
        with _make_client(timeout=20.0) as client:
            resp = client.get(
                "https://huggingface.co/api/models",
                params={"sort": "trendingScore", "limit": limit * 2, "full": "false"},
            )
            resp.raise_for_status()
            models = resp.json() or []
            for idx, m in enumerate(tqdm(models, desc="Đội 1: Quét HF Trending Models", leave=False)):
                if len(results) >= limit:
                    break
                model_id = str(m.get("id") or "").strip()
                if not model_id:
                    continue
                tags = m.get("tags") or []
                pipeline_tag = str(m.get("pipeline_tag") or "")
                likes = int(m.get("likes") or 0)
                downloads = int(m.get("downloads") or 0)
                results.append(
                    RawCandidate(
                        candidate_id=f"HFM{idx+1}",
                        source="Hugging Face Hub",
                        kind="repo",
                        title=model_id,
                        url=f"https://huggingface.co/{model_id}",
                        summary=clean_text(f"Task: {pipeline_tag or 'multimodal/LLM'}. Tags: {', '.join(tags[:6])}", 300),
                        authors_or_owner=model_id.split("/")[0] if "/" in model_id else "",
                        published_at=str(m.get("createdAt") or utc_now_iso()),
                        metrics={"likes": likes, "downloads": downloads},
                        metrics_text=f"❤️ {likes} likes • ⬇ {downloads:,}",
                    )
                )
    except Exception as exc:
        print(f"[warn] fetch_hf_trending_models failed: {exc}")
    return results


_GITHUB_STOPWORDS = frozenset(
    {
        "a", "an", "and", "the", "for", "of", "in", "on", "with", "under", "via",
        "from", "to", "by", "or", "is", "are", "model", "models", "deep", "learning",
        "using", "based", "toward", "towards", "interpretable", "reliable", "cho",
        "nhung", "cac", "va", "voi", "tren",
    }
)


def simplify_github_topic_query(topic: str) -> str:
    """Convert a long natural-language research topic into a crisp GitHub search query."""
    tokens = [
        tok
        for tok in re.findall(r"[a-zA-Z0-9\-]+", (topic or "").lower())
        if len(tok) >= 2 and tok not in _GITHUB_STOPWORDS
    ]
    if not tokens:
        return "(vision-language OR multimodal OR agentic)"
    if len(tokens) <= 2:
        return " ".join(tokens)
    # Pair consecutive informative tokens into OR clauses so relevant repos aren't filtered out
    top = tokens[:6]
    clauses = []
    for i in range(0, min(len(top), 4), 2):
        chunk = " ".join(top[i : i + 2])
        clauses.append(chunk)
    return "(" + " OR ".join(clauses) + ")"


def fetch_github_hot_repos(
    days: int = 14,
    limit: int = 15,
    github_token: str = "",
    topic_query: str = "",
    recent_created_only: bool = True,
) -> list[RawCandidate]:
    """Fetch hot or reference AI/CV/VLM/Agent repositories from GitHub Search API."""
    results: list[RawCandidate] = []
    headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"

    since_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    if topic_query.strip():
        core_query = simplify_github_topic_query(topic_query)
    else:
        core_query = "(vision-language OR multimodal OR agentic OR computer-vision OR concept-bottleneck OR llm)"

    if recent_created_only:
        query_str = f"{core_query} created:>={since_date} stars:>=15"
    else:
        query_str = f"{core_query} stars:>=20"

    try:
        with _make_client(timeout=20.0, headers=headers) as client:
            resp = client.get(
                "https://api.github.com/search/repositories",
                params={"q": query_str, "sort": "stars", "order": "desc", "per_page": limit},
            )
            if resp.status_code == 403:
                print("[warn] GitHub Search API rate limited (consider setting GITHUB_TOKEN)")
                return results
            resp.raise_for_status()
            items = (resp.json() or {}).get("items", [])

            # Fallback if strict recent created query returns too few hits
            if len(items) < 5 and recent_created_only:
                pushed_since = (datetime.now(timezone.utc) - timedelta(days=3)).strftime("%Y-%m-%d")
                fallback_q = f"{core_query} pushed:>={pushed_since} stars:>=80"
                resp2 = client.get(
                    "https://api.github.com/search/repositories",
                    params={"q": fallback_q, "sort": "stars", "order": "desc", "per_page": limit},
                )
                if resp2.status_code == 200:
                    seen_ids = {it.get("id") for it in items}
                    for it in (resp2.json() or {}).get("items", []):
                        if it.get("id") not in seen_ids:
                            items.append(it)

            for idx, repo in enumerate(tqdm(items[:limit], desc="Quét GitHub Hot Repos", leave=False)):
                full_name = str(repo.get("full_name") or "").strip()
                html_url = str(repo.get("html_url") or "").strip()
                if not full_name or not html_url:
                    continue
                stars = int(repo.get("stargazers_count") or 0)
                lang = str(repo.get("language") or "Code")
                topics = repo.get("topics") or []
                desc = clean_text(repo.get("description") or "", max_chars=350)
                summary = f"{desc} [Topics: {', '.join(topics[:5])}]" if topics else desc
                results.append(
                    RawCandidate(
                        candidate_id=f"GH{idx+1}",
                        source="GitHub",
                        kind="repo",
                        title=full_name,
                        url=html_url,
                        summary=clean_text(summary, max_chars=400),
                        authors_or_owner=str((repo.get("owner") or {}).get("login", "")),
                        published_at=str(repo.get("pushed_at") or repo.get("created_at") or utc_now_iso()),
                        metrics={"stars": stars, "language": lang},
                        metrics_text=f"⭐ {stars:,} • {lang}",
                    )
                )
    except Exception as exc:
        print(f"[warn] fetch_github_hot_repos failed: {exc}")
    return results


def fetch_arxiv_papers(
    query: str = "cat:cs.CV OR cat:cs.CL OR cat:cs.AI",
    max_results: int = 12,
    id_prefix: str = "ARX",
    sort_by: str = "submittedDate",
) -> list[RawCandidate]:
    """Fetch arXiv papers matching `query` via Atom XML API."""
    results: list[RawCandidate] = []
    safe_sort = sort_by if sort_by in ("submittedDate", "relevance", "lastUpdatedDate") else "submittedDate"
    try:
        url = (
            "https://export.arxiv.org/api/query"
            f"?search_query={quote_plus(query)}&sortBy={safe_sort}&sortOrder=descending&max_results={max_results}"
        )
        with _make_client(timeout=25.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            parsed = parse_arxiv_xml(resp.text)
            for idx, p in enumerate(tqdm(parsed, desc="Quét arXiv API", leave=False)):
                code_url = extract_github_url(p["abstract"])
                metrics_txt = f"arXiv • {p['published_at'][:10]}"
                if code_url:
                    metrics_txt += " • 💻 Code"
                results.append(
                    RawCandidate(
                        candidate_id=f"{id_prefix}{idx+1:02d}",
                        source="arXiv",
                        kind="paper",
                        title=p["title"],
                        url=p["url"],
                        summary=p["abstract"],
                        authors_or_owner=p["authors"],
                        published_at=p["published_at"],
                        metrics={"authors": p["authors"], "code_url": code_url},
                        metrics_text=metrics_txt,
                    )
                )
    except Exception as exc:
        print(f"[warn] fetch_arxiv_papers failed: {exc}")
    return results


def fetch_openalex_papers(
    query: str,
    from_year: int = 2024,
    per_page: int = 10,
    id_prefix: str = "OAX",
    sort: str = "cited_by_count:desc",
) -> list[RawCandidate]:
    """Fetch impactful scholarly works from OpenAlex API with decoded abstracts and OA URLs."""
    results: list[RawCandidate] = []
    try:
        with _make_client(timeout=20.0) as client:
            resp = client.get(
                "https://api.openalex.org/works",
                params={
                    "search": query,
                    "filter": f"from_publication_date:{from_year}-01-01",
                    "sort": sort,
                    "per-page": per_page,
                },
            )
            resp.raise_for_status()
            works = (resp.json() or {}).get("results", [])
            for idx, w in enumerate(tqdm(works, desc="Quét OpenAlex API", leave=False)):
                title = clean_text(w.get("title") or "", max_chars=260)
                if not title:
                    continue
                url = _prefer_oa_or_arxiv_url(w)
                if not url:
                    continue
                year = w.get("publication_year") or from_year
                cited = int(w.get("cited_by_count") or 0)
                loc = w.get("primary_location") or {}
                src = (loc.get("source") or {}).get("display_name") or "Preprint/Venue"
                abstract = decode_openalex_abstract(w.get("abstract_inverted_index"))
                code_url = extract_github_url(abstract)
                metrics_txt = f"{src} ({year}) • 📚 {cited} cites"
                if code_url:
                    metrics_txt += " • 💻 Code"
                results.append(
                    RawCandidate(
                        candidate_id=f"{id_prefix}{idx+1:02d}",
                        source=f"{src} ({year})",
                        kind="paper",
                        title=title,
                        url=url,
                        summary=abstract,
                        published_at=str(w.get("publication_date") or f"{year}-01-01T00:00:00Z"),
                        metrics={"cited_by": cited, "year": year, "venue": src, "code_url": code_url},
                        metrics_text=metrics_txt,
                    )
                )
    except Exception as exc:
        print(f"[warn] fetch_openalex_papers failed: {exc}")
    return results
