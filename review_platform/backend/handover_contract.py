from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


AnalysisMode = Literal["detector_only", "checker_included"]
DamageType = Literal["dent", "scratch", "crack", "broken", "missing", "displaced", "deformed", "other"]
VisibleSeverity = Literal["none_visible", "minor", "moderate", "severe", "indeterminate"]
Agreement = Literal["agree", "partial", "disagree", "not_verifiable"]
AssessmentStatus = Literal[
    "annotated", "detector_and_checker", "detector_only", "possible_false_positive",
    "checker_only", "assessment_unavailable",
]
LLMStatus = Literal["completed", "skipped_no_detections", "not_configured", "failed"]


class IncidentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reference: str = Field(min_length=2, max_length=100)
    description: str = Field(min_length=5, max_length=4000)
    incident_type: str = Field(default="collision", max_length=80)
    occurred_at: AwareDatetime | None = None
    reported_damage_areas: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=25)


class ImageReference(BaseModel):
    image_id: str
    filename: str


class DetectorEvidence(BaseModel):
    image_id: str
    score: float = Field(ge=0, le=1)
    bbox_xyxy: tuple[float, float, float, float]


class ManifestPart(BaseModel):
    part_id: str
    assessment_status: AssessmentStatus
    detector_evidence: list[DetectorEvidence]
    damage_types: list[DamageType] | None = None
    visible_severity: VisibleSeverity | None = None
    assessment_note: str | None = None


class ClaimReview(BaseModel):
    overall_visible_severity: VisibleSeverity
    detector_checker_agreement: Agreement
    summary: str


class DamageManifest(BaseModel):
    llm_status: LLMStatus
    claim_review: ClaimReview | None = None
    parts: list[ManifestPart]


class RunReference(BaseModel):
    run_id: UUID
    claim_id: str
    analysis_mode: AnalysisMode


class QueuedRun(RunReference):
    status: Literal["queued"] = "queued"


class RunningRun(RunReference):
    status: Literal["running"] = "running"


class FailedRun(RunReference):
    status: Literal["failed"] = "failed"
    error: str


class CompletedRun(RunReference):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["completed"] = "completed"
    images: list[ImageReference]
    damage_manifest: DamageManifest


RunResult = Annotated[QueuedRun | RunningRun | FailedRun | CompletedRun, Field(discriminator="status")]


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part_id: str
    damage_types: list[DamageType] | None
    visible_severity: VisibleSeverity
    assessment_note: str


class Annotations(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parts: list[Annotation]


class ReviewSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detector_checker_agreement: Agreement
    summary: str
