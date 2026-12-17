from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import Settings, hydrate_openai_call_cost
from .schemas import CheckerRoute, CollatorVerdict, DetectorResult, IncidentDetails, OpenAICall, VisionAssessment


ROUTE_REASON_CODES = {"always_check", "near_threshold", "low_margin", "known_clean_alert", "rare_class", "left_right_disagreement", "random_control"}
CANONICAL_PARTS = [
    "bumper_front", "bumper_grille", "bumper_rear", "dicky_tailgate", "door_glass",
    "fender_front_lh", "fender_front_rh", "front_door_lh", "front_door_rh",
    "headlamp_lh", "headlamp_rh", "hood", "outer_panel_lh", "outer_panel_rh",
    "rear_door_lh", "rear_door_rh", "roof", "side_body_panel_lh", "side_body_panel_rh",
    "side_mirror_lh", "side_mirror_rh", "tail_lamp_lh", "tail_lamp_rh",
    "windshield_front", "windshield_rear", "other",
]


def box_iou(first: list[float], second: list[float]) -> float:
    """Intersection over union for xyxy coordinates."""
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    if not intersection:
        return 0.0
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def suppress_duplicate_detections(detections: list[dict[str, Any]], overlap_threshold: float) -> list[dict[str, Any]]:
    """Keep one representative box per vehicle part class.

    The taxonomy describes a part's presence, not object instances. Lower-scored
    same-label proposals are duplicate evidence even when one is an oversized box
    whose IoU with the focused proposal is small.
    """
    del overlap_threshold  # Retained in the signature for configuration compatibility.
    kept_by_label: dict[str, dict[str, Any]] = {}
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        kept_by_label.setdefault(str(detection["label"]), detection)
    return list(kept_by_label.values())


def apply_class_thresholds(detections: list[dict[str, Any]], thresholds: dict[str, float], default_threshold: float) -> list[dict[str, Any]]:
    """Filter raw candidates using the benchmark recommendation for each class."""
    accepted: list[dict[str, Any]] = []
    for detection in detections:
        threshold = thresholds.get(str(detection["label"]), default_threshold)
        if float(detection["confidence"]) >= threshold:
            accepted.append({**detection, "threshold": threshold})
    return accepted


class FrozenDetector:
    """Lazy, read-only adapter around the benchmark checkpoint."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: YOLO | None = None
        self._class_thresholds: dict[str, float] | None = None

    def _load(self) -> YOLO:
        if self._model is None:
            if not self.settings.checkpoint_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {self.settings.checkpoint_path}")
            self._model = YOLO(str(self.settings.checkpoint_path))
        return self._model

    def analyze(self, image_path: Path) -> DetectorResult:
        started = time.perf_counter()
        class_thresholds = self._recommended_thresholds()
        inference_floor = min(class_thresholds.values(), default=self.settings.detector_confidence)
        result = self._load()(str(image_path), conf=inference_floor, verbose=False)[0]
        names = result.names
        detections = []
        presence: dict[str, float] = {}
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = str(names[class_id])
                confidence = float(box.conf.item())
                coordinates = [round(float(value), 2) for value in box.xyxy[0].tolist()]
                detections.append({"class_id": class_id, "label": label, "confidence": confidence, "box": coordinates})
        detections = apply_class_thresholds(detections, class_thresholds, self.settings.detector_confidence)
        detections = suppress_duplicate_detections(detections, self.settings.detector_duplicate_iou)
        for detection in detections:
            presence[detection["label"]] = max(presence.get(detection["label"], 0.0), detection["confidence"])
        return DetectorResult(
            model=self.settings.checkpoint_path.name,
            threshold=inference_floor,
            detections=detections,
            presence_scores=presence,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            class_thresholds=class_thresholds,
            threshold_policy="recommended_per_class" if class_thresholds else "global",
        )

    def _recommended_thresholds(self) -> dict[str, float]:
        if self._class_thresholds is None:
            self._class_thresholds = {}
            path = self.settings.benchmark_dir / "recommended_class_thresholds.csv"
            if path.is_file():
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        threshold = float(row["recommended_threshold"])
                        if 0 <= threshold <= 1:
                            self._class_thresholds[str(row["class"])] = threshold
        return self._class_thresholds


class CheckerRoutingPolicy:
    """Routes only uncertainty-bearing cases plus a deterministic random control."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._rare_labels: set[str] | None = None

    def route(self, *, case_id: str, incident: IncidentDetails, detector: DetectorResult) -> CheckerRoute:
        reasons: list[str] = ["always_check"] if self.settings.checker_route_all else []
        scores = sorted(detector.presence_scores.items(), key=lambda item: item[1], reverse=True)
        if any(abs(score - detector.class_thresholds.get(label, detector.threshold)) <= self.settings.checker_near_threshold_band for label, score in scores):
            reasons.append("near_threshold")
        if len(scores) >= 2 and scores[0][1] - scores[1][1] <= self.settings.checker_low_margin:
            reasons.append("low_margin")
        if incident.is_known_clean and scores:
            reasons.append("known_clean_alert")
        if any(label in self._rare_classes() for label, _ in scores):
            reasons.append("rare_class")
        if self._has_left_right_pair({label for label, _ in scores}):
            reasons.append("left_right_disagreement")
        if self._in_random_control(case_id):
            reasons.append("random_control")
        typed = [reason for reason in reasons if reason in ROUTE_REASON_CODES]
        return CheckerRoute(mode="shadow" if typed else "not_routed", routed=bool(typed), reason_codes=typed)

    def _rare_classes(self) -> set[str]:
        if self._rare_labels is None:
            path = self.settings.benchmark_dir / "per_class_presence_ap.csv"
            self._rare_labels = set()
            if path.is_file():
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        if int(row.get("positive_images") or 0) <= self.settings.checker_rare_class_support:
                            self._rare_labels.add(str(row["class"]))
        return self._rare_labels

    def _in_random_control(self, case_id: str) -> bool:
        bucket = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return bucket < self.settings.checker_random_control_rate

    @staticmethod
    def _has_left_right_pair(labels: set[str]) -> bool:
        bases = {label.removesuffix("_lh") for label in labels if label.endswith("_lh")}
        return any(f"{base}_rh" in labels for base in bases)


class OpenAIVisionCollator:
    """Server-side OpenAI vision and constrained collator output. Never exposes the API key."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def configured(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def assess(self, incident: IncidentDetails, image_paths: list[Path], detector: DetectorResult) -> tuple[VisionAssessment | None, CollatorVerdict | None, list[OpenAICall], str]:
        if not self.configured:
            return None, None, [], "not_configured"
        calls: list[OpenAICall] = []
        try:
            from openai import OpenAI
            client = OpenAI()
            content: list[dict[str, Any]] = [{"type": "input_text", "text": self._vision_prompt(incident, detector)}]
            for path in image_paths:
                mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                content.append({"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "high"})
            vision_response = self._create_response(client, "vision_assessment", input=[{"role": "user", "content": content}], text={"format": {"type": "json_schema", "name": "damage_vision_assessment", "strict": True, "schema": self._vision_schema()}}, calls=calls)
            vision = VisionAssessment.model_validate(json.loads(vision_response.output_text))
            collator_response = self._create_response(client, "evidence_collation", input=self._collator_prompt(incident, detector, vision), text={"format": {"type": "json_schema", "name": "damage_collator_verdict", "strict": True, "schema": self._collator_schema()}}, calls=calls)
            verdict = CollatorVerdict.model_validate(json.loads(collator_response.output_text))
            return vision, verdict, calls, "completed"
        except Exception:
            # A vision failure must never silently convert into an automatic decision.
            return None, None, calls, "failed"

    def _create_response(self, client: Any, operation: str, *, calls: list[OpenAICall], **request: Any) -> Any:
        started = time.perf_counter()
        try:
            response = client.responses.create(model=self.settings.openai_model, **request)
        except Exception:
            rates, pricing_source = self.settings.openai_pricing(self.settings.openai_model)
            calls.append(OpenAICall(operation=operation, model=self.settings.openai_model, status="failed", latency_ms=round((time.perf_counter() - started) * 1000, 1), input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_tokens=0, total_tokens=0, estimated_cost_usd=None, pricing_configured=rates is not None, pricing_source=pricing_source))
            raise
        calls.append(self._call_record(operation, response, time.perf_counter() - started))
        return response

    def _call_record(self, operation: str, response: Any, elapsed_seconds: float) -> OpenAICall:
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", input_tokens + output_tokens) or 0)
        input_details = getattr(usage, "input_tokens_details", None)
        output_details = getattr(usage, "output_tokens_details", None)
        cached_tokens = int(getattr(input_details, "cached_tokens", 0) or 0)
        reasoning_tokens = int(getattr(output_details, "reasoning_tokens", 0) or 0)
        call = {"operation": operation, "model": str(getattr(response, "model", self.settings.openai_model)), "status": "completed", "response_id": getattr(response, "id", None), "latency_ms": round(elapsed_seconds * 1000, 1), "input_tokens": input_tokens, "cached_input_tokens": cached_tokens, "output_tokens": output_tokens, "reasoning_tokens": reasoning_tokens, "total_tokens": total_tokens, "estimated_cost_usd": None, "pricing_configured": False}
        return OpenAICall.model_validate(hydrate_openai_call_cost(call, self.settings))

    @staticmethod
    def _vision_prompt(incident: IncidentDetails, detector: DetectorResult) -> str:
        return f"""You are an independent automotive claim-image reviewer. Review every supplied photograph together as one complete claim. Examine only what is visibly supported in the photographs. Return exactly one finding per visibly affected physical vehicle part across the complete claim; do not split one part into duplicate findings for separate photographs, trim, edges, or subregions. Use a canonical part identifier from this list: {", ".join(CANONICAL_PARTS)}. Use other only when none applies. Record side and one or more structured damage_types. Each finding must include a separate visible-severity assessment for that part. Severity means visible extent only, never repair scope, parts pricing, hidden damage, fault, or a claim decision. Use indeterminate whenever image evidence cannot support a level. evidence_confidence means how strongly the photographs support the written observation; it is not damage severity, detector confidence, or probability that the claim is valid.

Compare the frozen YOLO predictions with all photographs. In possible_false_positives, list only YOLO-predicted canonical parts that the photographs likely do not support. In high_confidence_missed_damages, list only visibly damaged canonical parts absent from the YOLO predictions, and only when confidence is at least 0.80. Do not infer hidden damage. The incident report is supporting context, never visual proof, and must not create a finding that is not visible.

Incident report: {incident.model_dump_json()}
Frozen YOLO claim-level predictions: {detector.model_dump_json()}

Return exactly the required JSON. Keep each observation factual and concise."""

    @staticmethod
    def _collator_prompt(incident: IncidentDetails, detector: DetectorResult, vision: VisionAssessment) -> list[dict[str, Any]]:
        return [{"role": "user", "content": f"""You are the final conservative evidence collator. Use the incident report, frozen detector evidence and complete-claim visual assessment below, including its possible false-positive and high-confidence missed-damage checks. Do not invent evidence, estimate repair cost, or assign fault. An automatic acceptance is allowed only when all sources are mutually consistent with high confidence. Any disagreement, limited image quality, low confidence, possible false positive, missed damage, or uncertainty must route to human review or insufficient evidence.

Incident: {incident.model_dump_json()}
Detector: {detector.model_dump_json()}
Independent vision: {vision.model_dump_json()}

Return exactly the required JSON."""}]

    @staticmethod
    def _vision_schema() -> dict[str, Any]:
        severity = {"type": "object", "properties": {"level": {"type": "string", "enum": ["none_visible", "minor", "moderate", "severe", "indeterminate"]}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "rationale": {"type": "string"}, "needs_human_review": {"type": "boolean"}}, "required": ["level", "confidence", "rationale", "needs_human_review"], "additionalProperties": False}
        finding = {"type": "object", "properties": {"part": {"type": "string", "enum": CANONICAL_PARTS}, "area": {"type": "string"}, "side": {"type": "string", "enum": ["left", "right", "center", "unknown"]}, "damage_types": {"type": "array", "items": {"type": "string", "enum": ["dent", "scratch", "crack", "broken", "missing", "displaced", "deformed", "other"]}}, "observation": {"type": "string"}, "evidence_confidence": {"type": "number", "minimum": 0, "maximum": 1, "description": "Confidence that the photographs visibly support this observation; not severity or detector confidence."}, "severity": severity}, "required": ["part", "area", "side", "damage_types", "observation", "evidence_confidence", "severity"], "additionalProperties": False}
        flag = {"type": "object", "properties": {"part": {"type": "string", "enum": CANONICAL_PARTS}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "rationale": {"type": "string"}}, "required": ["part", "confidence", "rationale"], "additionalProperties": False}
        missed = {"type": "object", "properties": {"part": {"type": "string", "enum": CANONICAL_PARTS}, "confidence": {"type": "number", "minimum": 0.8, "maximum": 1}, "rationale": {"type": "string"}}, "required": ["part", "confidence", "rationale"], "additionalProperties": False}
        vision = {"type": "object", "properties": {"findings": {"type": "array", "items": finding}, "image_quality": {"type": "string", "enum": ["usable", "limited", "unusable"]}, "limitations": {"type": "array", "items": {"type": "string"}}, "incident_alignment": {"type": "string", "enum": ["consistent", "partially_consistent", "not_verifiable"]}, "severity": severity, "possible_false_positives": {"type": "array", "items": flag}, "high_confidence_missed_damages": {"type": "array", "items": missed}}, "required": ["findings", "image_quality", "limitations", "incident_alignment", "severity", "possible_false_positives", "high_confidence_missed_damages"], "additionalProperties": False}
        return vision

    @staticmethod
    def _collator_schema() -> dict[str, Any]:
        return {"type": "object", "properties": {"decision": {"type": "string", "enum": ["auto_accept", "human_review", "insufficient_evidence"]}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "detector_llm_agreement": {"type": "string", "enum": ["agree", "partial", "disagree", "not_verifiable"]}, "rationale": {"type": "string"}, "reasons": {"type": "array", "items": {"type": "string"}}, "needs_human_review": {"type": "boolean"}}, "required": ["decision", "confidence", "detector_llm_agreement", "rationale", "reasons", "needs_human_review"], "additionalProperties": False}
