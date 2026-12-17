from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / "review_platform" / ".env")


def optional_float(name: str) -> float | None:
    value = os.getenv(name)
    return float(value) if value not in {None, ""} else None


# Standard processing rates in USD per million tokens. These defaults are
# versioned in source so every estimate has a visible, reviewable basis.
STANDARD_OPENAI_PRICING: dict[str, tuple[float, float, float]] = {
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
}


def standard_pricing_for(model: str) -> tuple[float, float, float] | None:
    normalized = "gpt-5.6-sol" if model == "gpt-5.6" else model
    for model_id, rates in STANDARD_OPENAI_PRICING.items():
        if normalized == model_id or normalized.startswith(f"{model_id}-"):
            return rates
    return None


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("REVIEW_PLATFORM_DATA_DIR", PROJECT_ROOT / ".review-platform"))
    raw_data_dir: Path = Path(os.getenv("REVIEW_PLATFORM_RAW_DATA_DIR", PROJECT_ROOT / "raw"))
    checkpoint_path: Path = Path(os.getenv("DAMAGE_MODEL_PATH", PROJECT_ROOT / "runs/damage_yolo_20260726_1750/weights/best.pt"))
    benchmark_dir: Path = Path(os.getenv("DAMAGE_BENCHMARK_DIR", PROJECT_ROOT / "runs/damage_yolo_20260726_1750/class_presence_evaluation"))
    detector_confidence: float = float(os.getenv("DAMAGE_DETECTOR_CONFIDENCE", "0.04"))
    detector_duplicate_iou: float = float(os.getenv("DAMAGE_DETECTOR_DUPLICATE_IOU", "0.25"))
    openai_model: str = os.getenv("OPENAI_VISION_MODEL", "gpt-5.6-sol")
    # Optional overrides for non-standard processing or future model rates.
    openai_input_usd_per_million_tokens: float | None = optional_float("OPENAI_INPUT_USD_PER_MILLION_TOKENS")
    openai_cached_input_usd_per_million_tokens: float | None = optional_float("OPENAI_CACHED_INPUT_USD_PER_MILLION_TOKENS")
    openai_output_usd_per_million_tokens: float | None = optional_float("OPENAI_OUTPUT_USD_PER_MILLION_TOKENS")
    max_upload_mb: int = int(os.getenv("REVIEW_PLATFORM_MAX_UPLOAD_MB", "20"))
    checker_random_control_rate: float = float(os.getenv("CHECKER_RANDOM_CONTROL_RATE", "0.05"))
    checker_route_all: bool = os.getenv("CHECKER_ROUTE_ALL", "1").strip().lower() in {"1", "true", "yes", "on"}
    checker_near_threshold_band: float = float(os.getenv("CHECKER_NEAR_THRESHOLD_BAND", "0.015"))
    checker_low_margin: float = float(os.getenv("CHECKER_LOW_MARGIN", "0.08"))
    checker_rare_class_support: int = int(os.getenv("CHECKER_RARE_CLASS_SUPPORT", "300"))
    gdino_model_id: str = os.getenv("GDINO_MODEL_ID", "IDEA-Research/grounding-dino-base")
    gdino_prompt: str = os.getenv("GDINO_PROMPT", "car.")
    gdino_box_threshold: float = float(os.getenv("GDINO_BOX_THRESHOLD", "0.35"))
    gdino_text_threshold: float = float(os.getenv("GDINO_TEXT_THRESHOLD", "0.25"))

    def openai_pricing(self, model: str | None = None) -> tuple[tuple[float, float, float] | None, str]:
        overrides = (
            self.openai_input_usd_per_million_tokens,
            self.openai_cached_input_usd_per_million_tokens,
            self.openai_output_usd_per_million_tokens,
        )
        if all(rate is not None for rate in overrides):
            return (float(overrides[0]), float(overrides[1]), float(overrides[2])), "environment_override"
        rates = standard_pricing_for(model or self.openai_model)
        return (rates, "standard_model_rate") if rates else (None, "unavailable")

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "review_platform.sqlite3"


settings = Settings()


def hydrate_openai_call_cost(call: dict, configured_settings: Settings = settings) -> dict:
    if call.get("estimated_cost_usd") is not None:
        return call
    rates, source = configured_settings.openai_pricing(str(call.get("model") or configured_settings.openai_model))
    call["pricing_configured"] = rates is not None
    call["pricing_source"] = source
    if rates is None or call.get("status") != "completed":
        return call
    input_rate, cached_rate, output_rate = rates
    input_tokens = int(call.get("input_tokens") or 0)
    cached_tokens = int(call.get("cached_input_tokens") or 0)
    output_tokens = int(call.get("output_tokens") or 0)
    call["estimated_cost_usd"] = round(
        (max(0, input_tokens - cached_tokens) * input_rate + cached_tokens * cached_rate + output_tokens * output_rate) / 1_000_000,
        8,
    )
    return call
