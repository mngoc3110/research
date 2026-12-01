"""Configuration and curated focus topics for AI Research Radar."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import dotenv_values, load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # pragma: no cover - python-dotenv optional in bare test env
    dotenv_values = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
USER_AGENT = "AIResearchRadar/1.0 (+https://github.com/studenthcmhm/ai-research-radar)"

RADAR_KEYWORDS: tuple[str, ...] = (
    "ai",
    "llm",
    "vlm",
    "vision-language",
    "multimodal",
    "computer vision",
    "diffusion",
    "transformer",
    "agent",
    "agentic",
    "rag",
    "mcp",
    "concept bottleneck",
    "uncertainty",
    "evidential",
    "ordinal",
    "engagement",
    "video understanding",
    "fine-tuning",
    "lora",
    "pytorch",
    "gemini",
    "openai",
    "anthropic",
    "claude",
    "deep learning",
    "reasoning",
    "reinforcement learning",
    "benchmark",
    "open-source",
    "hugging face",
)

DAILY_RESEARCH_TOPICS: tuple[dict[str, str], ...] = (
    {
        "topic": "Vision-Language Concept Bottleneck Models for Interpretable Video Understanding",
        "focus": "Khái niệm thị giác-ngôn ngữ theo chuỗi thời gian, giảm phụ thuộc LLM và xử lý khung hình nhiễu",
        "arxiv_query": "all:(concept bottleneck AND (vision-language OR video OR uncertainty))",
        "openalex_query": "concept bottleneck model vision language video uncertainty",
    },
    {
        "topic": "Evidential Deep Learning & Uncertainty-Aware Multimodal Fusion under Noisy Inputs",
        "focus": "Ước lượng độ bất định Dirichlet/Evidential, Dempster-Shafer fusion và xử lý thiếu/mờ tín hiệu",
        "arxiv_query": "all:((evidential OR dirichlet) AND multimodal AND (uncertainty OR fusion))",
        "openalex_query": "evidential deep learning multimodal fusion uncertainty reliability",
    },
    {
        "topic": "Label Ambiguity & Ordinal Classification in Affective Computing and Engagement Recognition",
        "focus": "Nhãn chủ quan bất định, cấu trúc thứ tự tuyến tính (ordinal) và mất cân bằng lớp",
        "arxiv_query": "all:((engagement OR facial expression) AND (ordinal OR label ambiguity OR uncertainty))",
        "openalex_query": "student engagement affective computing ordinal uncertainty label ambiguity",
    },
    {
        "topic": "Parameter-Efficient Video-Language Prompting & Dynamic Frame Reliability Weighting",
        "focus": "Thích ứng CLIP/VLM cho video ít tham số (Adapter/LoRA/Prompt) thay thế AvgPool bằng trọng số tin cậy",
        "arxiv_query": "all:((CLIP OR vision-language) AND video AND (adapter OR prompt OR temporal))",
        "openalex_query": "parameter efficient video vision language model temporal weighting",
    },
    {
        "topic": "Autonomous Multi-Agent Research Architectures, Tool Use, and Verification",
        "focus": "Kiến trúc đa agent tự hành, phản biện chéo, giảm ảo giác trích dẫn và điều phối tác vụ dài",
        "arxiv_query": "all:((multi-agent OR agentic) AND (research OR reasoning OR verification))",
        "openalex_query": "autonomous multi-agent LLM research workflow verification",
    },
    {
        "topic": "Calibrated Confidence & Out-of-Distribution Generalization in Multimodal Transformers",
        "focus": "Hiệu chuẩn độ tự tin (ECE, AvU, conformal prediction) và tổng quát hóa sang đối tượng mới",
        "arxiv_query": "all:((calibration OR conformal) AND (vision-language OR multimodal))",
        "openalex_query": "confidence calibration vision language multimodal out-of-distribution",
    },
)


def _key_sort_order(env_var: str) -> tuple[int, str]:
    if env_var == "GEMINI_API_KEY":
        return (0, env_var)
    if env_var.startswith("GEMINI_API_KEY_"):
        suffix = env_var[len("GEMINI_API_KEY_") :]
        if suffix.isdigit():
            return (int(suffix), env_var)
    return (999, env_var)


def _parse_env_file(path: Path) -> dict[str, str]:
    """Read key=value pairs from an env file without mutating os.environ."""
    if not path.is_file():
        return {}
    if dotenv_values is not None:
        raw = dotenv_values(path)
        return {str(k): str(v) for k, v in raw.items() if k and v is not None}
    parsed: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        parsed[k.strip()] = v.strip().strip("\"'")
    return parsed


def _is_valid_key(value: str) -> bool:
    cleaned = (value or "").strip()
    return bool(cleaned) and not cleaned.startswith("your_")


def _collect_gemini_api_keys(gemini_env_file: str) -> tuple[str, ...]:
    """Collect Gemini API keys from process env and optional external env file in priority order."""
    ordered_keys: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        cleaned = (val or "").strip().strip("\"'")
        if _is_valid_key(cleaned) and cleaned not in seen:
            seen.add(cleaned)
            ordered_keys.append(cleaned)

    def _collect_from_mapping(mapping: dict[str, str]) -> None:
        _add(mapping.get("GEMINI_API_KEY", ""))
        multi = mapping.get("GEMINI_API_KEYS", "")
        if multi:
            for part in multi.split(","):
                _add(part)
        numbered = [
            (k, v)
            for k, v in mapping.items()
            if k.startswith("GEMINI_API_KEY_") and v
        ]
        numbered.sort(key=lambda item: _key_sort_order(item[0]))
        for _, v in numbered:
            _add(v)

    _collect_from_mapping(dict(os.environ))
    if gemini_env_file:
        _collect_from_mapping(_parse_env_file(Path(gemini_env_file).expanduser()))

    return tuple(ordered_keys)


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from environment variables."""

    gemini_api_key: str
    gemini_model: str
    gemini_lite_model: str
    owner_email: str
    firebase_service_account_json: str
    google_application_credentials: str
    firestore_database_id: str
    github_token: str
    storage_backend: str = "sqlite"
    sqlite_db_path: str = ""
    gemini_api_keys: tuple[str, ...] = ()
    gemini_fallback_models: tuple[str, ...] = ("gemini-2.5-flash", "gemini-3-flash-preview")
    minda_auth_url: str = "http://127.0.0.1:8000/api/auth/me"
    radar_access_token: str = ""
    minda_db_env_file: str = ""


def load_settings() -> Settings:
    """Load runtime configuration from environment variables."""
    firebase_sa = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
    google_creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    sqlite_db_path = os.getenv("SQLITE_DB_PATH", "").strip()

    explicit_backend = os.getenv("STORAGE_BACKEND", "").strip().lower()
    if explicit_backend in ("sqlite", "firestore"):
        storage_backend = explicit_backend
    elif sqlite_db_path or not (firebase_sa or google_creds):
        storage_backend = "sqlite"
    else:
        storage_backend = "firestore"

    if not sqlite_db_path:
        sqlite_db_path = str(PROJECT_ROOT / "data" / "radar.db")

    gemini_env_file = os.getenv("GEMINI_ENV_FILE", "").strip()
    gemini_api_keys = _collect_gemini_api_keys(gemini_env_file)
    primary_key = gemini_api_keys[0] if gemini_api_keys else ""

    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-2.5-flash,gemini-3-flash-preview")
    fallback_models = tuple(
        m.strip() for m in raw_fallbacks.split(",") if m.strip()
    ) or ("gemini-2.5-flash", "gemini-3-flash-preview")

    return Settings(
        gemini_api_key=primary_key,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        gemini_lite_model=os.getenv("GEMINI_LITE_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        owner_email=os.getenv("OWNER_EMAIL", "darber3110@gmail.com").strip(),
        firebase_service_account_json=firebase_sa,
        google_application_credentials=google_creds,
        firestore_database_id=os.getenv("FIRESTORE_DATABASE_ID", "").strip(),
        github_token=os.getenv("GITHUB_TOKEN", "").strip(),
        storage_backend=storage_backend,
        sqlite_db_path=sqlite_db_path,
        gemini_api_keys=gemini_api_keys,
        gemini_fallback_models=fallback_models,
        minda_auth_url=os.getenv("MINDA_AUTH_URL", "http://127.0.0.1:8000/api/auth/me").strip(),
        radar_access_token=os.getenv("RADAR_ACCESS_TOKEN", "").strip(),
        minda_db_env_file=(os.getenv("MINDA_DB_ENV_FILE", "") or gemini_env_file).strip(),
    )
