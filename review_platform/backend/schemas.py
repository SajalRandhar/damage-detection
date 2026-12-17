from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AliasChoices, BaseModel, Field


class IncidentDetails(BaseModel):
    reference: str = Field(min_length=2, max_length=100)
    description: str = Field(min_length=5, max_length=4000)
    incident_type: str = Field(default="collision", max_length=80)
    occurred_at: datetime | None = None
    reported_damage_areas: list[str] = Field(default_factory=list, max_length=25)
    is_known_clean: bool = False


class Detection(BaseModel):
    class_id: int
    label: str
    confidence: float = Field(ge=0, le=1)
    box: list[float] = Field(min_length=4, max_length=4)
    threshold: float | None = Field(default=None, ge=0, le=1)
    source_image_index: int | None = Field(default=None, ge=0)


class DetectorResult(BaseModel):
    model: str
    threshold: float
    detections: list[Detection]
    presence_scores: dict[str, float]
    latency_ms: float
    class_thresholds: dict[str, float] = Field(default_factory=dict)
    threshold_policy: Literal["global", "recommended_per_class"] = "global"


class GroundingDinoResult(BaseModel):
    model: str
    prompt: str
    box_threshold: float = Field(ge=0, le=1)
    text_threshold: float = Field(ge=0, le=1)
    crop_box: list[float] = Field(min_length=4, max_length=4)
    score: float | None = Field(default=None, ge=0, le=1)
    detection_count: int = Field(ge=0)
    crop_source: Literal["gdino_largest_area_car", "full_image_fallback"]
    latency_ms: float


class ImageAnalysis(BaseModel):
    image_index: int
    filename: str
    url: str
    width: int | None = None
    height: int | None = None
    original_url: str | None = None
    cropped_url: str | None = None
    gdino: GroundingDinoResult | None = None
    detector: DetectorResult


class ProgressEvent(BaseModel):
    stage: str
    status: Literal["completed", "running", "skipped", "failed"]
    message: str
    updated_at: datetime


class AnalysisProgress(BaseModel):
    stage: Literal["queued", "preparing_images", "vehicle_localization", "detector_inference", "routing_checker", "vision_assessment", "collating", "completed", "failed"]
    percent: int = Field(ge=0, le=100)
    message: str
    updated_at: datetime
    history: list[ProgressEvent] = Field(default_factory=list)


class VisionFinding(BaseModel):
    part: str | None = None
    area: str
    side: Literal["left", "right", "center", "unknown"] | None = None
    damage_types: list[Literal["dent", "scratch", "crack", "broken", "missing", "displaced", "deformed", "other"]] = Field(default_factory=list)
    observation: str
    evidence_confidence: float = Field(ge=0, le=1, validation_alias=AliasChoices("evidence_confidence", "confidence"))
    severity: DamageSeverity | None = None


class DamageSeverity(BaseModel):
    """Visible severity only; this is not a repair estimate or hidden-damage finding."""

    level: Literal["none_visible", "minor", "moderate", "severe", "indeterminate"]
    confidence: float = Field(ge=0, le=1)
    rationale: str
    needs_human_review: bool


class VisionAssessment(BaseModel):
    findings: list[VisionFinding]
    image_quality: Literal["usable", "limited", "unusable"]
    limitations: list[str]
    incident_alignment: Literal["consistent", "partially_consistent", "not_verifiable"]
    severity: DamageSeverity
    possible_false_positives: list[CheckerDamageFlag] = Field(default_factory=list)
    high_confidence_missed_damages: list[CheckerDamageFlag] = Field(default_factory=list)


class CheckerDamageFlag(BaseModel):
    part: str
    confidence: float = Field(ge=0, le=1)
    rationale: str


class CollatorVerdict(BaseModel):
    decision: Literal["auto_accept", "human_review", "insufficient_evidence"]
    confidence: float = Field(ge=0, le=1)
    detector_llm_agreement: Literal["agree", "partial", "disagree", "not_verifiable"]
    rationale: str
    reasons: list[str]
    needs_human_review: bool


class DetectorVerdict(BaseModel):
    decision: Literal["detector_flagged", "no_detector_evidence"]
    confidence: float = Field(ge=0, le=1)
    rationale: str
    needs_human_review: bool


class CheckerRoute(BaseModel):
    mode: Literal["shadow", "not_routed"]
    routed: bool
    reason_codes: list[Literal["always_check", "near_threshold", "low_margin", "known_clean_alert", "rare_class", "left_right_disagreement", "random_control"]]


class OpenAICall(BaseModel):
    operation: Literal["vision_assessment", "evidence_collation"]
    endpoint: Literal["/v1/responses"] = "/v1/responses"
    model: str
    status: Literal["completed", "failed"]
    response_id: str | None = None
    latency_ms: float
    input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    pricing_configured: bool
    pricing_source: Literal["environment_override", "standard_model_rate", "unavailable"] = "unavailable"


class CheckerResult(BaseModel):
    route: CheckerRoute
    status: Literal["not_routed", "not_configured", "completed", "failed"]
    vision: VisionAssessment | None = None
    verdict: CollatorVerdict | None = None
    openai_calls: list[OpenAICall] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    detector: DetectorResult
    detector_verdict: DetectorVerdict
    checker: CheckerResult
    per_image: list[ImageAnalysis] = Field(default_factory=list)


class ClaimImage(BaseModel):
    source_url: str
    ground_truth_damages: list[str]
    raw_ground_truth_damages: list[str]


class ClaimContext(BaseModel):
    claim_id: str
    work_order_id: str | None = None
    survey_job_id: str | None = None
    ground_truth_damage_count: int = Field(ge=1, le=5)
    ground_truth_damages: list[str]
    unmapped_ground_truth_damages: list[str] = Field(default_factory=list)
    images: list[ClaimImage]


class ClaimSummary(BaseModel):
    claim_id: str
    incident_description: str
    incident_type: str
    ground_truth_damage_count: int
    image_count: int
    ground_truth_damages: list[str]


class ClaimDetail(ClaimSummary):
    work_order_id: str | None = None
    survey_job_id: str | None = None
    unmapped_ground_truth_damages: list[str] = Field(default_factory=list)
    images: list[ClaimImage]


class CaseSummary(BaseModel):
    id: str
    reference: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: datetime
    updated_at: datetime
    decision: str | None = None
    image_count: int
    progress: AnalysisProgress
    workflow: Literal["manual", "claim"] = "manual"


class CaseDetail(CaseSummary):
    incident: IncidentDetails
    analysis: AnalysisResult | None = None
    error: str | None = None
    image_urls: list[str] = Field(default_factory=list)
    claim_context: ClaimContext | None = None


class PlatformMetrics(BaseModel):
    cases_total: int
    completed_cases: int
    human_review_rate: float | None
    average_latency_ms: float | None
    checker_routed_cases: int
    checker_completed_cases: int
    checker_agreement_rate: float | None
    checker_disagreement_rate: float | None
    checker_abstention_rate: float | None
    openai_calls: int
    openai_estimated_cost_usd: float | None
    benchmark: dict
