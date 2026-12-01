"""Unit tests for AI Research Radar pipelines, schemas, SQLite store, Gemini key rotation, and FastAPI endpoints."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agents.config import Settings
from agents.firestore_store import deterministic_id
from agents.llm_client import GeminiClient, mask_key, reset_key_health_state
from agents.minda_context import ExistingPaper, is_duplicate_paper
from agents.schemas import (
    CitedPaper,
    CitedPaperOut,
    EditorialBatch,
    EditorialDraftItem,
    RadarItem,
    RawCandidate,
    ResearchReport,
)
from agents.sources import decode_openalex_abstract, parse_arxiv_xml, simplify_github_topic_query
from agents.sqlite_store import SQLiteStore
from agents.team_radar import deduplicate_candidates, merge_radar_candidates
from agents.team_research import build_verified_citations, select_daily_topic


class TestPipeline(unittest.TestCase):
    def test_deterministic_id_stable(self) -> None:
        id1 = deterministic_id("https://arxiv.org/abs/2605.03615")
        id2 = deterministic_id(" https://arxiv.org/abs/2605.03615 ")
        self.assertEqual(id1, id2)
        self.assertEqual(len(id1), 24)

    def test_parse_arxiv_xml(self) -> None:
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2601.12345v1</id>
            <published>2026-11-25T10:00:00Z</published>
            <title>Reliable   Concept Bottlenecks\n for Video</title>
            <summary>We propose an uncertainty-aware framework.</summary>
            <author><name>Alice Nguyen</name></author>
            <author><name>Bob Tran</name></author>
          </entry>
        </feed>"""
        parsed = parse_arxiv_xml(sample_xml)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "Reliable Concept Bottlenecks for Video")
        self.assertEqual(parsed[0]["url"], "https://arxiv.org/abs/2601.12345v1")
        self.assertIn("Alice Nguyen", parsed[0]["authors"])

    def test_decode_openalex_abstract(self) -> None:
        inv = {"Uncertainty": [0], "helps": [1], "multimodal": [2], "models.": [3]}
        self.assertEqual(decode_openalex_abstract(inv), "Uncertainty helps multimodal models.")
        self.assertEqual(decode_openalex_abstract(None), "")

    def test_merge_radar_prevents_hallucinated_urls(self) -> None:
        raw = [
            RawCandidate(
                candidate_id="X1",
                source="GitHub",
                kind="repo",
                title="user/vlm-cbm",
                url="https://github.com/user/vlm-cbm/",
                summary="Concept bottleneck toolkit",
                published_at="2026-11-26T00:00:00Z",
                metrics_text="⭐ 450 • Python",
            ),
            RawCandidate(
                candidate_id="X2",
                source="GitHub",
                kind="repo",
                title="user/vlm-cbm-dup",
                url="https://github.com/user/vlm-cbm",
                summary="Duplicate URL",
            ),
        ]
        deduped, by_id = deduplicate_candidates(raw)
        self.assertEqual(len(deduped), 1)
        batch = EditorialBatch(
            items=[
                EditorialDraftItem(
                    candidate_id="C01",
                    title_vi="Toolkit Concept Bottleneck mới",
                    summary_vi="Hỗ trợ huấn luyện VLM có nút cổ chai khái niệm.",
                    why_it_matters="Áp dụng nhanh cho luận văn.",
                    tags=["VLM", "CBM"],
                    relevance_score=9,
                ),
                EditorialDraftItem(
                    candidate_id="FAKE_99",
                    title_vi="Bài bịa đặt",
                    summary_vi="Không tồn tại",
                    why_it_matters="Phải bị loại",
                    tags=["fake"],
                    relevance_score=10,
                ),
            ]
        )
        merged = merge_radar_candidates(batch, by_id, created_at="2026-11-26T05:00:00Z")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].url, "https://github.com/user/vlm-cbm")

    def test_select_daily_topic_avoids_recent(self) -> None:
        picked1 = select_daily_topic([])
        picked2 = select_daily_topic([picked1["topic"]])
        self.assertNotEqual(picked1["topic"], picked2["topic"])

    def test_simplify_github_topic_query(self) -> None:
        q = simplify_github_topic_query("Vision-Language Concept Bottleneck Models for Interpretable Video Understanding")
        self.assertIn("vision-language concept", q)
        self.assertNotIn("interpretable", q)

    def test_build_verified_citations_filters_invalid_refs(self) -> None:
        ref_map = {
            "P01": RawCandidate(
                candidate_id="P01",
                source="arXiv",
                kind="paper",
                title="Real Paper Title",
                url="https://arxiv.org/abs/2601.00001",
                metrics_text="arXiv • 2026-01-01",
            )
        }
        verified = build_verified_citations(
            [
                CitedPaperOut(ref_id="P01", key_contribution="Đóng góp thật."),
                CitedPaperOut(ref_id="P99", key_contribution="Bịa đặt."),
            ],
            ref_map,
        )
        self.assertEqual(len(verified), 1)
        self.assertEqual(verified[0].url, "https://arxiv.org/abs/2601.00001")

    def test_minda_dedup_and_enriched_citations(self) -> None:
        existing = [
            ExistingPaper(
                id=4,
                title="Prompting multimodal vision-language models for automated student engagement prediction (EngageCLIP)",
                venue="EAAI 2026",
                source_url="",
            ),
            ExistingPaper(
                id=5,
                title="PriorNet: Prior-Guided Engagement Estimation from Face Video",
                venue="arXiv 2026 (2605.03615)",
                source_url="https://arxiv.org/abs/2605.03615",
            ),
            ExistingPaper(
                id=32,
                title="Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification (MoTIF)",
                venue="NeurIPS 2026",
            ),
        ]
        # Duplicate via arXiv ID
        self.assertTrue(
            is_duplicate_paper(
                "Some Reworded PriorNet Variant",
                "https://arxiv.org/pdf/2605.03615.pdf",
                existing_papers=existing,
            )
        )
        # Duplicate via acronym + overlapping title
        self.assertTrue(
            is_duplicate_paper(
                "MoTIF: Concepts in Motion Temporal Concept Bottleneck Model for Video Classification",
                "https://openreview.net/forum?id=xyz",
                existing_papers=existing,
            )
        )
        # Duplicate against previously cited recommendations
        self.assertTrue(
            is_duplicate_paper(
                "Brand New Title",
                "https://arxiv.org/abs/2603.99999",
                existing_papers=existing,
                already_recommended_urls={"https://arxiv.org/abs/2603.99999"},
            )
        )
        # Genuinely new paper is NOT filtered out
        self.assertFalse(
            is_duplicate_paper(
                "Reliable Frame-Weighted Evidential Adapters for Video Understanding",
                "https://arxiv.org/abs/2608.11111",
                existing_papers=existing,
            )
        )

        ref_map = {
            "P01": RawCandidate(
                candidate_id="P01",
                source="arXiv",
                kind="paper",
                title="Lower Score Paper",
                url="https://arxiv.org/abs/2608.00001",
                metrics={"code_url": "https://github.com/org/low"},
                metrics_text="arXiv • 2026-08-01",
            ),
            "P02": RawCandidate(
                candidate_id="P02",
                source="arXiv",
                kind="paper",
                title="Top Cool Tech Paper",
                url="https://arxiv.org/abs/2608.00002",
                metrics={"code_url": "https://github.com/org/top"},
                metrics_text="arXiv • 2026-08-02",
            ),
        }
        verified = build_verified_citations(
            [
                CitedPaperOut(
                    ref_id="P01",
                    key_contribution="Cơ chế phụ.",
                    cool_technology="Loss A",
                    thesis_fit="Gap (1)",
                    novelty_score=7,
                    gpu_feasibility="12GB",
                    code_url="https://github.com/fake/hallucinated",
                    gap_tags=["Gap (1)"],
                ),
                CitedPaperOut(
                    ref_id="P02",
                    key_contribution="Cơ chế chính.",
                    cool_technology="Temporal Frame Gating + Dirichlet Head",
                    thesis_fit="Nâng cấp Gap (1) và Gap (4)",
                    novelty_score=10,
                    gpu_feasibility="8GB T4",
                    code_url="https://github.com/org/top",
                    gap_tags=["Gap (1)", "Gap (4)"],
                ),
            ],
            ref_map,
            allowed_code_urls={"https://github.com/org/top"},
        )
        self.assertEqual(len(verified), 2)
        # Sorted descending by novelty_score
        self.assertEqual(verified[0].title, "Top Cool Tech Paper")
        self.assertEqual(verified[0].novelty_score, 10)
        self.assertEqual(verified[0].code_url, "https://github.com/org/top")
        # Rejects hallucinated code URL while keeping verified candidate code_url
        self.assertEqual(verified[1].code_url, "https://github.com/org/low")

    def test_sqlite_store_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteStore(Path(tmpdir) / "radar.db")
            try:
                item = RadarItem(
                    itemId="abc123",
                    title="Demo Paper Title",
                    summary_vi="Tóm tắt tiếng Việt.",
                    why_it_matters="Ứng dụng thử nghiệm.",
                    category="paper",
                    tags=["VLM", "CBM"],
                    relevance_score=9,
                    source="arXiv",
                    url="https://arxiv.org/abs/2601.00001",
                    metrics_text="arXiv",
                    publishedAt="2026-11-26T01:00:00Z",
                    createdAt="2026-11-26T01:05:00Z",
                )
                self.assertEqual(store.upsert_radar_items([item]), 1)
                listed_items = store.list_radar_items()
                self.assertEqual(len(listed_items), 1)
                self.assertEqual(listed_items[0]["itemId"], "abc123")
                self.assertEqual(listed_items[0]["tags"], ["VLM", "CBM"])

                report = ResearchReport(
                    reportId="rep001",
                    topic="Evidential VLM Engagement",
                    focus="Calibration",
                    depth="deep",
                    executive_summary="Tóm tắt điều hành",
                    professor_analysis="Phân tích giáo sư",
                    engineer_analysis="Phân tích kỹ sư",
                    reviewer_critique="Phản biện",
                    synthesis_actions=["Bước 1", "Bước 2"],
                    cited_papers=[
                        CitedPaper(
                            title="Paper 1",
                            venue_year="arXiv 2026",
                            url="https://arxiv.org/abs/2601.00001",
                            key_contribution="Contribution",
                        )
                    ],
                    tags=["CBM"],
                    requestId=None,
                    createdAt="2026-11-26T02:00:00Z",
                )
                self.assertEqual(store.save_research_report(report), "rep001")
                self.assertEqual(store.list_recent_report_topics(), ["Evidential VLM Engagement"])
                self.assertEqual(len(store.list_reports()), 1)
                prev_u, prev_t = store.list_previously_cited_papers()
                self.assertEqual(prev_u, {"https://arxiv.org/abs/2601.00001"})
                self.assertEqual(prev_t, ["Paper 1"])

                req = store.create_request("New topic test", "GPU T4", "quick", "teacher@minda.io.vn")
                self.assertEqual(len(store.fetch_pending_requests()), 1)
                store.update_request_status(req["id"], "running")
                self.assertEqual(len(store.fetch_pending_requests()), 0)
                self.assertFalse(store.delete_request(req["id"]))
                self.assertEqual(store.recover_stuck_requests(), 1)
                self.assertEqual(len(store.fetch_pending_requests()), 1)
                self.assertTrue(store.delete_request(req["id"]))

                self.assertTrue(store.toggle_bookmark("radar", "abc123", "Demo", "https://arxiv.org/abs/2601.00001"))
                self.assertEqual(store.list_bookmarks(), ["radar_abc123"])
                self.assertFalse(store.toggle_bookmark("radar", "abc123", "Demo", "https://arxiv.org/abs/2601.00001"))
                self.assertEqual(store.list_bookmarks(), [])

                store.update_system_meta("radar_status", {"lastRunAt": "2026-11-26T03:00:00Z"})
                store.update_system_meta("radar_status", {"lastItemCount": 12})
                meta = store.get_system_meta("radar_status")
                self.assertEqual(meta["lastRunAt"], "2026-11-26T03:00:00Z")
                self.assertEqual(meta["lastItemCount"], 12)
            finally:
                store.close()

    def test_gemini_client_quarantine_rotation_and_model_fallback(self) -> None:
        reset_key_health_state()
        calls: list[tuple[str, str]] = []
        bad_key = "AIzaBadLeakedKey_1234567890"
        good_key = "AIzaGoodWorkingKey_9876543210"

        def fake_factory(api_key: str):
            class _Models:
                def generate_content(self, model: str, contents: str, config: object):
                    calls.append((api_key, model))
                    if api_key == bad_key:
                        raise RuntimeError(f"HTTP 403 PERMISSION_DENIED leaked {bad_key}")
                    if model == "gemini-missing-model":
                        raise RuntimeError("HTTP 404 NOT_FOUND: model is not found for api version")
                    return SimpleNamespace(
                        parsed=CitedPaperOut(ref_id="P01", key_contribution="Valid after rotation"),
                        text="",
                    )

            return SimpleNamespace(models=_Models())

        client = GeminiClient(
            default_model="gemini-missing-model",
            api_keys=[bad_key, good_key],
            fallback_models=("gemini-2.5-flash",),
            client_factory=fake_factory,
        )

        res1 = client.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_schema=CitedPaperOut,
        )
        self.assertEqual(res1.ref_id, "P01")
        before = len(calls)
        res2 = client.generate_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_schema=CitedPaperOut,
            model="gemini-2.5-flash",
        )
        self.assertEqual(res2.key_contribution, "Valid after rotation")
        new_keys_used = {k for k, _ in calls[before:]}
        self.assertEqual(new_keys_used, {good_key})

        masked = mask_key(good_key)
        self.assertNotIn("WorkingKey", masked)

    def test_fastapi_server_routes(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from server.app import _AuthVerifier, create_app
        except ImportError:
            self.skipTest("fastapi not installed in current test environment")

        old_sched = os.environ.get("SCHEDULER_ENABLED")
        os.environ["SCHEDULER_ENABLED"] = "0"
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = Path(tmpdir) / "api_test.db"
                store = SQLiteStore(db_path)
                settings = Settings(
                    gemini_api_key="",
                    gemini_model="gemini-2.5-flash",
                    gemini_lite_model="gemini-2.5-flash",
                    owner_email="darber3110@gmail.com",
                    firebase_service_account_json="",
                    google_application_credentials="",
                    firestore_database_id="",
                    github_token="",
                    storage_backend="sqlite",
                    sqlite_db_path=str(db_path),
                    radar_access_token="unit-test-token",
                )
                verifier = _AuthVerifier(settings)
                self.assertTrue(verifier._is_authorized_user({"email": "darber3110@gmail.com", "role": "teacher", "is_active": True}))
                self.assertTrue(verifier._is_authorized_user({"email": "DARBER3110@GMAIL.COM", "role": "student", "is_active": True}))
                self.assertFalse(verifier._is_authorized_user({"email": "other-teacher@minda.io.vn", "role": "admin", "is_active": True}))
                self.assertFalse(verifier._is_authorized_user({"email": "darber3110@gmail.com", "role": "teacher", "is_active": False}))
                self.assertFalse(verifier._is_authorized_user({"email": "", "role": "admin", "is_active": True}))

                app = create_app(settings_override=settings, store_override=store)
                with TestClient(app) as client:
                    # Public health check
                    h = client.get("/api/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.json()["status"], "ok")

                    # Private routes reject missing auth
                    self.assertEqual(client.get("/api/bootstrap").status_code, 401)
                    me_anon = client.get("/api/auth/me")
                    self.assertEqual(me_anon.status_code, 200)
                    self.assertFalse(me_anon.json()["authenticated"])

                    # Authorized routes succeed with valid bearer token
                    headers = {"Authorization": "Bearer unit-test-token"}
                    me_ok = client.get("/api/auth/me", headers=headers)
                    self.assertTrue(me_ok.json()["authorized"])

                    boot = client.get("/api/bootstrap", headers=headers)
                    self.assertEqual(boot.status_code, 200)
                    self.assertIn("radarItems", boot.json())

                    bm = client.post(
                        "/api/bookmarks/toggle",
                        headers=headers,
                        json={"itemType": "radar", "itemId": "x1", "title": "Test", "url": "https://arxiv.org/"},
                    )
                    self.assertEqual(bm.status_code, 200)
                    self.assertTrue(bm.json()["saved"])
                    self.assertEqual(bm.json()["bookmarks"], ["radar_x1"])
                store.close()
        finally:
            if old_sched is None:
                os.environ.pop("SCHEDULER_ENABLED", None)
            else:
                os.environ["SCHEDULER_ENABLED"] = old_sched


if __name__ == "__main__":
    unittest.main()
