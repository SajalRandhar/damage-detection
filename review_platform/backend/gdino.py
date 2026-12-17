from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PIL import Image

from .config import Settings
from .schemas import GroundingDinoResult


def largest_box_index(boxes: Any) -> int | None:
    if len(boxes) == 0:
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return int(areas.argmax().item())


class GroundingDinoCropper:
    """Lazy Grounding DINO primary-vehicle cropper for claim-mode evidence."""

    def __init__(self, settings: Settings, *, local_path: Path | None = None) -> None:
        self.settings = settings
        self.local_path = local_path
        self._processor: Any = None
        self._model: Any = None
        self._device: str | None = None

    def _load(self) -> tuple[Any, Any, str]:
        if self._model is None:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
            source = str(self.local_path) if self.local_path else self.settings.gdino_model_id
            options = {"local_files_only": True} if self.local_path else {}
            processor = AutoProcessor.from_pretrained(source, **options)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(source, **options).to(device).eval()
            self._processor, self._model = processor, model
            self._device = device
        return self._processor, self._model, str(self._device)

    def crop(self, source: Path, target: Path) -> GroundingDinoResult:
        import torch

        processor, model, device = self._load()
        started = time.perf_counter()
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        inputs = processor(images=image, text=self.settings.gdino_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        kwargs = {
            "threshold": self.settings.gdino_box_threshold,
            "text_threshold": self.settings.gdino_text_threshold,
            "target_sizes": [(height, width)],
        }
        try:
            detections = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, **kwargs)[0]
        except TypeError:
            kwargs["box_threshold"] = kwargs.pop("threshold")
            detections = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, **kwargs)[0]
        boxes = detections["boxes"].detach().cpu()
        index = largest_box_index(boxes)
        score: float | None = None
        if index is None:
            crop_box = (0, 0, width, height)
            source_name = "full_image_fallback"
        else:
            raw = [float(value) for value in boxes[index].tolist()]
            left = max(0, min(width - 1, int(raw[0])))
            top = max(0, min(height - 1, int(raw[1])))
            right = max(left + 1, min(width, int(raw[2] + 0.999)))
            bottom = max(top + 1, min(height, int(raw[3] + 0.999)))
            crop_box = (left, top, right, bottom)
            source_name = "gdino_largest_area_car"
            scores = detections["scores"].detach().cpu()
            score = round(float(scores[index]), 4)
        target.parent.mkdir(parents=True, exist_ok=True)
        cropped = image.crop(crop_box)
        cropped.save(target, format="JPEG", quality=95)
        return GroundingDinoResult(
            model=self.settings.gdino_model_id,
            prompt=self.settings.gdino_prompt,
            box_threshold=self.settings.gdino_box_threshold,
            text_threshold=self.settings.gdino_text_threshold,
            crop_box=[float(value) for value in crop_box],
            score=score,
            detection_count=len(boxes),
            crop_source=source_name,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
