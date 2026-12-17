from __future__ import annotations

import base64
import json
import logging
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import TypeVar

from openai import OpenAI
from PIL import Image
from pydantic import BaseModel

from .config import Settings
from .gdino import GroundingDinoCropper
from .handover_contract import (
    AnalysisMode, Annotations, ClaimReview, DamageManifest, DetectorEvidence,
    ImageReference, IncidentInput, ManifestPart, ReviewSummary,
)
from .schemas import VisionAssessment
from .services import CANONICAL_PARTS, FrozenDetector, OpenAIVisionCollator


logger = logging.getLogger(__name__)
Model = TypeVar("Model", bound=BaseModel)


class ManifestPipeline:
    def __init__(self, settings: Settings, gdino_path: Path) -> None:
        self.settings = settings
        self.cropper = GroundingDinoCropper(settings, local_path=gdino_path)
        self.detector = FrozenDetector(settings)
        self.inference_lock = Lock()

    def detect(self, paths: list[Path], images: list[ImageReference]) -> dict[str, list[DetectorEvidence]]:
        evidence: dict[str, list[DetectorEvidence]] = defaultdict(list)
        # Both adapters own a shared model instance, including its lazy initialization.
        with self.inference_lock:
            for source, image in zip(paths, images, strict=True):
                crop_path = source.parent / "crops" / f"{image.image_id}.jpg"
                roi = self.cropper.crop(source, crop_path)
                xmin, ymin, xmax, ymax = roi.crop_box
                for detection in self.detector.analyze(crop_path).detections:
                    x1, y1, x2, y2 = detection.box
                    box = (
                        round(min(xmax, max(xmin, x1 + xmin)), 2),
                        round(min(ymax, max(ymin, y1 + ymin)), 2),
                        round(min(xmax, max(xmin, x2 + xmin)), 2),
                        round(min(ymax, max(ymin, y2 + ymin)), 2),
                    )
                    evidence[detection.label].append(DetectorEvidence(image_id=image.image_id, score=detection.confidence, bbox_xyxy=box))
        return dict(evidence)

    def run(
        self, mode: AnalysisMode, incident: IncidentInput, paths: list[Path], images: list[ImageReference],
    ) -> DamageManifest:
        evidence = self.detect(paths, images)
        if mode == "detector_only" and not evidence:
            return DamageManifest(llm_status="skipped_no_detections", parts=[])
        if not OpenAIVisionCollator(self.settings).configured:
            return self.unavailable(evidence, "not_configured")

        try:
            # A mode specifies the number of model requests. Disable implicit SDK retries.
            with OpenAI(timeout=120, max_retries=0) as client:
                if mode == "detector_only":
                    return self.annotate(client, evidence, paths, images)
                return self.review(client, evidence, incident, paths, images)
        except Exception as error:
            logger.warning("Manifest assessment failed (%s)", type(error).__name__)
            return self.unavailable(evidence, "failed")

    @staticmethod
    def unavailable(evidence, status) -> DamageManifest:
        return DamageManifest(llm_status=status, parts=[
            ManifestPart(part_id=part, assessment_status="assessment_unavailable", detector_evidence=boxes)
            for part, boxes in sorted(evidence.items())
        ])

    def annotate(self, client, evidence, paths, images) -> DamageManifest:
        selected = {box.image_id for boxes in evidence.values() for box in boxes}
        content = self.photo_content(paths, images, selected)
        prompt = (
            "Annotate every supplied YOLO part ID exactly once using only its referenced images and boxes. "
            "Keep the detector's part list fixed. Do not independently review the claim, propose other parts, "
            "or flag false positives. Describe visible damage only. Use null for unclear damage types and "
            "indeterminate for unclear severity. Keep notes short.\n"
            f"Detector evidence: {self.evidence_json(evidence)}"
        )
        schema = Annotations.model_json_schema()
        schema["$defs"]["Annotation"]["properties"]["part_id"] = {"type": "string", "enum": sorted(evidence)}
        result = self.request(client, "damage_annotations", Annotations, prompt, content, schema=schema)
        by_part = {item.part_id: item for item in result.parts}
        if len(by_part) != len(result.parts) or by_part.keys() != evidence.keys():
            raise ValueError("Annotations must cover each detector part exactly once")
        return DamageManifest(llm_status="completed", parts=[
            ManifestPart(
                part_id=part, assessment_status="annotated", detector_evidence=boxes,
                damage_types=by_part[part].damage_types, visible_severity=by_part[part].visible_severity,
                assessment_note=by_part[part].assessment_note,
            )
            for part, boxes in sorted(evidence.items())
        ])

    def review(self, client, evidence, incident, paths, images) -> DamageManifest:
        prompt = (
            "Review all photographs for visible damage, including parts YOLO did not detect. "
            "Use one finding per affected part and use 'other' for a part outside the taxonomy. "
            "Assess damage types, visible severity by part and overall, image quality, and incident alignment. "
            "Only flag possible false positives among supplied detector parts and missed damage among absent parts. "
            "Include a finding with damage details for each missed-damage flag. "
            "The incident report is context. Base findings on the photos, and abstain when evidence is insufficient. "
            "Use concise, factual observations about visible damage.\n"
            f"Canonical part IDs: {', '.join(CANONICAL_PARTS)}\n"
            f"Incident: {incident.model_dump_json()}\nDetector evidence: {self.evidence_json(evidence)}"
        )
        vision = self.request(
            client, "damage_vision_assessment", VisionAssessment, prompt,
            self.photo_content(paths, images), schema=OpenAIVisionCollator._vision_schema(),
        )
        prompt = (
            "Summarize the agreement between YOLO and the visual review in concise factual language. "
            "Distinguish possible false positives, checker-only findings and detector-only candidates. "
            "Return an evidence summary and agreement rating only.\n"
            f"Detector evidence: {self.evidence_json(evidence)}\nVisual review: {vision.model_dump_json()}"
        )
        review = self.request(client, "damage_evidence_summary", ReviewSummary, prompt)
        findings = {item.part: item for item in vision.findings if item.part}
        flags = {item.part: item for item in vision.possible_false_positives if item.part in evidence}
        misses = {item.part: item for item in vision.high_confidence_missed_damages if item.part not in evidence}
        parts = []
        for part in sorted(evidence.keys() | findings.keys() | misses.keys()):
            boxes = evidence.get(part, [])
            finding = findings.get(part)
            if part in flags:
                parts.append(ManifestPart(part_id=part, assessment_status="possible_false_positive", detector_evidence=boxes, assessment_note=flags[part].rationale))
            elif finding:
                parts.append(ManifestPart(
                    part_id=part, assessment_status="detector_and_checker" if boxes else "checker_only",
                    detector_evidence=boxes, damage_types=finding.damage_types,
                    visible_severity=finding.severity.level if finding.severity else None,
                    assessment_note=finding.observation,
                ))
            elif part in misses:
                parts.append(ManifestPart(part_id=part, assessment_status="checker_only", detector_evidence=[], assessment_note=misses[part].rationale))
            else:
                parts.append(ManifestPart(part_id=part, assessment_status="detector_only", detector_evidence=boxes))
        return DamageManifest(llm_status="completed", claim_review=ClaimReview(
            overall_visible_severity=vision.severity.level, **review.model_dump(),
        ), parts=parts)

    @staticmethod
    def evidence_json(evidence: dict[str, list[DetectorEvidence]]) -> str:
        return json.dumps({part: [box.model_dump(mode="json") for box in boxes] for part, boxes in evidence.items()})

    @staticmethod
    def photo_content(paths, images, selected=None) -> list[dict]:
        content = []
        for path, image in zip(paths, images, strict=True):
            if selected is not None and image.image_id not in selected:
                continue
            with Image.open(path) as opened:
                photo = opened.convert("RGB")
            width, height = photo.size
            photo.thumbnail((2048, 2048))
            with BytesIO() as buffer:
                photo.save(buffer, format="JPEG", quality=88)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.extend([
                {"type": "input_text", "text": f"Image {image.image_id}. Detector boxes use the original {width}x{height} pixel grid. This preview is {photo.width}x{photo.height}."},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}", "detail": "high"},
            ])
        return content

    def request(self, client, name: str, output: type[Model], prompt: str, content=(), *, schema=None) -> Model:
        response = client.responses.create(
            model=self.settings.openai_model,
            store=False,
            input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}, *content]}],
            text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema or output.model_json_schema()}},
        )
        return output.model_validate_json(response.output_text)
