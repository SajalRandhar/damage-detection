from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

from .config import hydrate_openai_call_cost


class CaseRepository:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS cases (
                  id TEXT PRIMARY KEY, reference TEXT NOT NULL, incident_json TEXT NOT NULL,
                  image_paths_json TEXT NOT NULL, status TEXT NOT NULL, analysis_json TEXT,
                  error TEXT, progress_json TEXT, workflow TEXT NOT NULL DEFAULT 'manual',
                  claim_context_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS cases_created_at ON cases(created_at DESC);
            """)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(cases)")}
            if "progress_json" not in columns:
                connection.execute("ALTER TABLE cases ADD COLUMN progress_json TEXT")
            if "workflow" not in columns:
                connection.execute("ALTER TABLE cases ADD COLUMN workflow TEXT NOT NULL DEFAULT 'manual'")
            if "claim_context_json" not in columns:
                connection.execute("ALTER TABLE cases ADD COLUMN claim_context_json TEXT")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def create(
        self,
        case_id: str,
        reference: str,
        incident: dict,
        image_paths: list[str],
        progress: dict,
        *,
        workflow: str = "manual",
        claim_context: dict | None = None,
    ) -> dict:
        now = self._now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO cases (id, reference, incident_json, image_paths_json, status, analysis_json, error, progress_json, workflow, claim_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, 'queued', NULL, NULL, ?, ?, ?, ?, ?)",
                (case_id, reference, json.dumps(incident), json.dumps(image_paths), json.dumps(progress), workflow, json.dumps(claim_context) if claim_context is not None else None, now, now),
            )
        return self.get(case_id)

    def update(self, case_id: str, *, status: str, analysis: dict | None = None, error: str | None = None, progress: dict | None = None) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE cases SET status=?, analysis_json=COALESCE(?, analysis_json), error=?, progress_json=COALESCE(?, progress_json), updated_at=? WHERE id=?",
                (status, json.dumps(analysis) if analysis is not None else None, error, json.dumps(progress) if progress is not None else None, self._now(), case_id),
            )

    def get(self, case_id: str) -> dict:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone()
        if row is None:
            raise KeyError(case_id)
        return self._decode(row)

    def mark_interrupted_runs(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE cases SET status='failed', error=?, updated_at=? WHERE status IN ('queued', 'running')",
                ("Run interrupted by an API restart. Submit the case again.", self._now()),
            )

    def list(self, limit: int = 50) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM cases ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self._decode(row) for row in rows]

    def metrics(self) -> dict:
        with self._connect() as connection:
            total = connection.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
            completed = connection.execute("SELECT COUNT(*) FROM cases WHERE status='completed'").fetchone()[0]
            rows = connection.execute("SELECT analysis_json FROM cases WHERE status='completed' AND analysis_json IS NOT NULL").fetchall()
        analyses = [json.loads(row[0]) for row in rows]
        review = [item.get("detector_verdict", {"needs_human_review": True})["needs_human_review"] for item in analyses]
        latencies = [item["detector"]["latency_ms"] for item in analyses]
        checker = [item.get("checker", {}) for item in analyses]
        routed = [item for item in checker if item.get("route", {}).get("routed")]
        completed_checker = [item for item in routed if item.get("status") == "completed" and item.get("verdict")]
        agreements = [item["verdict"]["detector_llm_agreement"] for item in completed_checker]
        openai_calls = [hydrate_openai_call_cost(call) for item in checker for call in item.get("openai_calls", [])]
        known_costs = [call["estimated_cost_usd"] for call in openai_calls if call.get("estimated_cost_usd") is not None]
        return {
            "cases_total": total,
            "completed_cases": completed,
            "human_review_rate": sum(review) / len(review) if review else None,
            "average_latency_ms": sum(latencies) / len(latencies) if latencies else None,
            "checker_routed_cases": len(routed),
            "checker_completed_cases": len(completed_checker),
            "checker_agreement_rate": agreements.count("agree") / len(agreements) if agreements else None,
            "checker_disagreement_rate": agreements.count("disagree") / len(agreements) if agreements else None,
            "checker_abstention_rate": agreements.count("not_verifiable") / len(agreements) if agreements else None,
            "openai_calls": len(openai_calls),
            "openai_estimated_cost_usd": round(sum(known_costs), 8) if known_costs else None,
        }

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict:
        result = dict(row)
        result["incident"] = json.loads(result.pop("incident_json"))
        result["image_paths"] = json.loads(result.pop("image_paths_json"))
        result["analysis"] = json.loads(result.pop("analysis_json")) if result.get("analysis_json") else None
        result["progress"] = json.loads(result.pop("progress_json")) if result.get("progress_json") else None
        result["claim_context"] = json.loads(result.pop("claim_context_json")) if result.get("claim_context_json") else None
        result.pop("analysis_json", None)
        result.pop("claim_context_json", None)
        return result
