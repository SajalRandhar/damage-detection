from __future__ import annotations

import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from review_platform.backend.config import Settings, standard_pricing_for
from review_platform.backend.schemas import DetectorResult, IncidentDetails, VisionAssessment
from review_platform.backend.services import CheckerRoutingPolicy, OpenAIVisionCollator, apply_class_thresholds, suppress_duplicate_detections


class SelectiveCheckerPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.settings = Settings(
            data_dir=root / "data", checkpoint_path=root / "weights.pt", benchmark_dir=root / "benchmark",
            checker_random_control_rate=0.0, checker_route_all=False, checker_near_threshold_band=0.015, checker_low_margin=0.08,
        )
        self.policy = CheckerRoutingPolicy(self.settings)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def detector(self, scores: dict[str, float]) -> DetectorResult:
        return DetectorResult(model="frozen.pt", threshold=.04, detections=[], presence_scores=scores, latency_ms=1)

    def test_regular_case_is_not_routed_to_checker(self) -> None:
        route = self.policy.route(case_id="stable", incident=IncidentDetails(reference="A1", description="Minor collision."), detector=self.detector({"bumper_front": .92}))
        self.assertFalse(route.routed)
        self.assertEqual(route.mode, "not_routed")

    def test_near_threshold_and_known_clean_alert_are_routed(self) -> None:
        route = self.policy.route(case_id="clean", incident=IncidentDetails(reference="A2", description="Clean vehicle verification.", is_known_clean=True), detector=self.detector({"bumper_front": .045}))
        self.assertTrue(route.routed)
        self.assertIn("near_threshold", route.reason_codes)
        self.assertIn("known_clean_alert", route.reason_codes)

    def test_route_all_policy_sends_stable_cases_to_checker(self) -> None:
        settings = Settings(
            data_dir=self.settings.data_dir, checkpoint_path=self.settings.checkpoint_path, benchmark_dir=self.settings.benchmark_dir,
            checker_random_control_rate=0.0, checker_route_all=True,
        )
        route = CheckerRoutingPolicy(settings).route(case_id="stable", incident=IncidentDetails(reference="A4", description="Routine collision."), detector=self.detector({"bumper_front": .92}))
        self.assertTrue(route.routed)
        self.assertEqual(route.reason_codes, ["always_check"])

    def test_unconfigured_openai_does_not_create_a_detector_override(self) -> None:
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            vision, verdict, calls, status = OpenAIVisionCollator(self.settings).assess(IncidentDetails(reference="A3", description="Review."), [], self.detector({"bumper_front": .2}))
            self.assertIsNone(vision)
            self.assertIsNone(verdict)
            self.assertEqual(calls, [])
            self.assertEqual(status, "not_configured")
        finally:
            if old is not None:
                os.environ["OPENAI_API_KEY"] = old

    def test_overlapping_same_part_candidates_are_deduplicated(self) -> None:
        detections = [
            {"label": "bumper_front", "confidence": .9, "box": [0, 0, 100, 100]},
            {"label": "bumper_front", "confidence": .4, "box": [10, 10, 100, 100]},
            {"label": "headlamp_rh", "confidence": .5, "box": [10, 10, 100, 100]},
            {"label": "bumper_front", "confidence": .3, "box": [200, 200, 300, 300]},
        ]
        kept = suppress_duplicate_detections(detections, overlap_threshold=.35)
        self.assertEqual([item["label"] for item in kept], ["bumper_front", "headlamp_rh"])
        self.assertEqual(kept[0]["confidence"], .9)

    def test_call_cost_uses_response_usage_and_configured_rates(self) -> None:
        priced = Settings(
            data_dir=self.settings.data_dir, checkpoint_path=self.settings.checkpoint_path, benchmark_dir=self.settings.benchmark_dir,
            openai_input_usd_per_million_tokens=2, openai_cached_input_usd_per_million_tokens=1,
            openai_output_usd_per_million_tokens=4,
        )
        response = SimpleNamespace(
            id="resp_test", model="test-model",
            usage=SimpleNamespace(
                input_tokens=120, output_tokens=30, total_tokens=150,
                input_tokens_details=SimpleNamespace(cached_tokens=20),
                output_tokens_details=SimpleNamespace(reasoning_tokens=10),
            ),
        )
        call = OpenAIVisionCollator(priced)._call_record("vision_assessment", response, .012)
        self.assertEqual(call.total_tokens, 150)
        self.assertEqual(call.cached_input_tokens, 20)
        self.assertEqual(call.reasoning_tokens, 10)
        self.assertTrue(call.pricing_configured)
        self.assertEqual(call.estimated_cost_usd, .00034)

    def test_standard_sol_pricing_is_available_for_alias_and_resolved_model(self) -> None:
        self.assertEqual(standard_pricing_for("gpt-5.6"), (5.0, .5, 30.0))
        self.assertEqual(standard_pricing_for("gpt-5.6-sol"), (5.0, .5, 30.0))

    def test_recommended_threshold_is_applied_per_class(self) -> None:
        detections = [
            {"class_id": 1, "label": "bumper_grille", "confidence": .02, "box": [0, 0, 10, 10]},
            {"class_id": 14, "label": "rear_door_lh", "confidence": .04, "box": [0, 0, 10, 10]},
            {"class_id": 99, "label": "unknown", "confidence": .04, "box": [0, 0, 10, 10]},
        ]
        accepted = apply_class_thresholds(detections, {"bumper_grille": .01, "rear_door_lh": .05}, .04)
        self.assertEqual([item["label"] for item in accepted], ["bumper_grille", "unknown"])
        self.assertEqual([item["threshold"] for item in accepted], [.01, .04])

    def test_legacy_finding_confidence_is_relabelled_as_evidence_confidence(self) -> None:
        assessment = VisionAssessment.model_validate({
            "findings": [{"area": "headlamp", "observation": "Trim is displaced.", "confidence": .96}],
            "image_quality": "usable", "limitations": [], "incident_alignment": "consistent",
            "severity": {"level": "minor", "confidence": .8, "rationale": "Localized visible displacement.", "needs_human_review": True},
        })
        self.assertEqual(assessment.findings[0].evidence_confidence, .96)
        self.assertIsNone(assessment.findings[0].severity)
        schema = OpenAIVisionCollator._vision_schema()
        finding_schema = schema["properties"]["findings"]["items"]
        self.assertIn("evidence_confidence", finding_schema["required"])
        self.assertIn("severity", finding_schema["required"])
        self.assertIn("part", finding_schema["required"])
        self.assertIn("damage_types", finding_schema["required"])
        self.assertIn("possible_false_positives", schema["required"])
        self.assertIn("high_confidence_missed_damages", schema["required"])
        missed_confidence = schema["properties"]["high_confidence_missed_damages"]["items"]["properties"]["confidence"]
        self.assertEqual(missed_confidence["minimum"], .8)
