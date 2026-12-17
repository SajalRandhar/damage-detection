import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from review_platform.backend.config import Settings
from review_platform.backend.handover_app import create_app
from review_platform.backend.handover_contract import DetectorEvidence, ImageReference
from review_platform.backend.handover_pipeline import ManifestPipeline
from review_platform.backend.schemas import Detection


class HandoverTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pipeline = ManifestPipeline(Settings(), self.root / "local-model")
        self.client = TestClient(create_app(pipeline=self.pipeline, data_dir=self.root))
        self.addCleanup(self.client.close)
        image = io.BytesIO()
        Image.new("RGB", (80, 60)).save(image, format="JPEG")
        self.image = image.getvalue()
        self.incident = json.dumps({"reference": "CLM-10042", "description": "The vehicle struck a wall."})

    def submit(self, mode, *, image=None):
        return self.client.post("/api/v1/cases", files=[
            *(('analysis_mode', (None, value)) for value in ([mode] if isinstance(mode, str) else mode)),
            ('incident', (None, self.incident)),
            ('images', ('front.jpg', self.image if image is None else image, 'image/jpeg')),
            ('images', ('front-left.jpg', self.image, 'image/jpeg')),
        ])

    def process(self, mode, evidence, llm_outputs, *, configured=True):
        with (
            patch.object(self.pipeline, "detect", return_value=evidence),
            patch.dict("os.environ", {"OPENAI_API_KEY": "test" if configured else ""}),
            patch("review_platform.backend.handover_pipeline.OpenAI") as openai,
        ):
            create = openai.return_value.__enter__.return_value.responses.create
            create.side_effect = [SimpleNamespace(output_text=json.dumps(item)) for item in llm_outputs]
            queued = self.submit(mode)
            self.assertEqual(queued.status_code, 202, queued.text)
            self.assertEqual(queued.json()["status"], "queued")
            finished = self.client.get(queued.headers["Location"])
            self.assertEqual(finished.status_code, 200, finished.text)
            self.assertEqual(finished.json()["analysis_mode"], mode)
            self.assertEqual(finished.json()["status"], "completed")
            self.assertEqual([image["image_id"] for image in finished.json()["images"]], ["photo-01", "photo-02"])
            return finished.json()["damage_manifest"], create.call_args_list

    def test_detector_only_makes_one_call_and_annotates_existing_parts(self):
        evidence = {"bumper_front": [DetectorEvidence(image_id="photo-02", score=.9, bbox_xyxy=(10, 10, 40, 40))]}
        manifest, calls = self.process("detector_only", evidence, [{"parts": [{
            "part_id": "bumper_front", "damage_types": ["crack"], "visible_severity": "moderate",
            "assessment_note": "Front bumper has a crack.",
        }]}])
        self.assertEqual(len(calls), 1)
        self.assertIsNone(manifest["claim_review"])
        self.assertEqual([(p["part_id"], p["assessment_status"]) for p in manifest["parts"]], [("bumper_front", "annotated")])
        content = calls[0].kwargs["input"][0]["content"]
        self.assertEqual(sum(item["type"] == "input_image" for item in content), 1)

    def test_checker_preserves_all_detector_evidence_and_adds_checker_only_parts(self):
        evidence = {part: [DetectorEvidence(image_id="photo-01", score=.8, bbox_xyxy=(10, 10, 60, 50))]
                    for part in ("bumper_front", "fender_front_lh", "hood")}
        severity = {"level": "moderate", "confidence": .9, "rationale": "Localized crack", "needs_human_review": False}
        findings = [{"part": part, "area": part, "side": "unknown", "damage_types": ["crack"],
                     "observation": "Visible crack", "evidence_confidence": .9, "severity": severity}
                    for part in ("bumper_front", "bumper_grille")]
        manifest, calls = self.process("checker_included", evidence, [
            {"findings": findings, "severity": severity, "image_quality": "usable", "limitations": [],
             "incident_alignment": "consistent", "possible_false_positives": [
                 {"part": "fender_front_lh", "confidence": .9, "rationale": "Reflection"}],
             "high_confidence_missed_damages": []},
            {"detector_checker_agreement": "partial", "summary": "The checker agrees on bumper damage."},
        ])
        self.assertEqual(len(calls), 2)
        self.assertEqual({part["part_id"]: part["assessment_status"] for part in manifest["parts"]}, {
            "bumper_front": "detector_and_checker", "bumper_grille": "checker_only",
            "fender_front_lh": "possible_false_positive", "hood": "detector_only",
        })
        self.assertEqual(manifest["claim_review"]["detector_checker_agreement"], "partial")

    def test_detector_only_skips_empty_detection_and_has_missing_key_fallback(self):
        manifest, calls = self.process("detector_only", {}, [], configured=False)
        self.assertEqual(manifest, {"llm_status": "skipped_no_detections", "claim_review": None, "parts": []})
        self.assertEqual(calls, [])
        evidence = {"hood": [DetectorEvidence(image_id="photo-01", score=.5, bbox_xyxy=(0, 0, 10, 10))]}
        manifest, calls = self.process("detector_only", evidence, [], configured=False)
        self.assertEqual(manifest["llm_status"], "not_configured")
        self.assertEqual(manifest["parts"][0]["assessment_status"], "assessment_unavailable")
        self.assertEqual(calls, [])

    def test_invalid_inputs_are_rejected(self):
        self.assertEqual(self.submit(["detector_only", "checker_included"]).status_code, 422)
        self.assertEqual(self.submit("unsupported").status_code, 422)
        self.assertEqual(self.submit("detector_only", image=b"invalid image").status_code, 415)

    def test_crop_coordinates_are_translated_to_the_source_photo(self):
        with (
            patch.object(self.pipeline.cropper, "crop", return_value=SimpleNamespace(crop_box=[10, 15, 45, 45])),
            patch.object(self.pipeline.detector, "analyze", return_value=SimpleNamespace(detections=[
                Detection(class_id=0, label="bumper_front", confidence=.9, box=[5, 6, 40, 35]),
            ])),
        ):
            evidence = self.pipeline.detect([self.root / "image.jpg"], [ImageReference(image_id="photo-01", filename="image.jpg")])
        self.assertEqual(evidence["bumper_front"][0].bbox_xyxy, (15, 21, 45, 45))
