from __future__ import annotations

import logging
import os
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image, JpegImagePlugin, PngImagePlugin, WebPImagePlugin
from pydantic import ValidationError

from .config import PROJECT_ROOT, settings
from .handover_contract import (
    AnalysisMode, CompletedRun, FailedRun, ImageReference, IncidentInput,
    QueuedRun, RunResult, RunningRun,
)
from .handover_pipeline import ManifestPipeline
from .repository import CaseRepository


logger = logging.getLogger(__name__)
ARTIFACTS = PROJECT_ROOT / "handover_models"
DINO_FILES = (
    "config.json", "model.safetensors", "preprocessor_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)


async def validate_scalar_fields(request: Request) -> None:
    form = await request.form()
    if len(form.getlist("analysis_mode")) != 1 or len(form.getlist("incident")) != 1:
        raise HTTPException(422, "Send exactly one analysis_mode and one incident field.")


def save_image(upload: UploadFile, folder: Path, image_id: str, max_bytes: int) -> tuple[Path, ImageReference]:
    pending = folder / f"{image_id}.upload"
    size = 0
    with pending.open("wb") as destination:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(413, "An image exceeds the upload size limit.")
            destination.write(chunk)

    try:
        # Use Pillow's explicit decoders. Ultralytics patches Image.open to try
        # installing an optional HEIF decoder after an unrecognized upload.
        with pending.open("rb") as source:
            header = source.read(12)
            source.seek(0)
            if header.startswith(b"\xff\xd8\xff"):
                decoder, mime, suffix = JpegImagePlugin.JpegImageFile, "image/jpeg", ".jpg"
            elif header.startswith(b"\x89PNG\r\n\x1a\n"):
                decoder, mime, suffix = PngImagePlugin.PngImageFile, "image/png", ".png"
            elif header[:4] == b"RIFF" and header[8:12] == b"WEBP":
                decoder, mime, suffix = WebPImagePlugin.WebPImageFile, "image/webp", ".webp"
            else:
                raise ValueError("Unsupported image signature")
            with decoder(source) as image:
                if image.width * image.height > 40_000_000 or getattr(image, "is_animated", False):
                    raise HTTPException(422, "Images must be still photographs with at most 40 megapixels.")
                image.load()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(415, "Images must be readable JPEG, PNG or WebP files.") from error
    if upload.content_type not in {mime, "application/octet-stream", None}:
        raise HTTPException(415, "Image content does not match the supplied media type.")

    path = pending.with_suffix(suffix)
    pending.replace(path)
    filename = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    return path, ImageReference(image_id=image_id, filename=filename or path.name)


def create_app(*, pipeline: ManifestPipeline | None = None, data_dir: Path | None = None) -> FastAPI:
    configured = replace(
        settings,
        data_dir=data_dir or Path(os.getenv("HANDOVER_DATA_DIR", PROJECT_ROOT / ".damage-api")),
        checkpoint_path=Path(os.getenv("DAMAGE_MODEL_PATH", ARTIFACTS / "yolo" / "best.pt")),
        benchmark_dir=Path(os.getenv("DAMAGE_BENCHMARK_DIR", ARTIFACTS / "yolo")),
    )
    dino_path = Path(os.getenv("GDINO_LOCAL_PATH", ARTIFACTS / "grounding-dino"))
    pipeline = pipeline if pipeline is not None else ManifestPipeline(configured, dino_path)
    repository = CaseRepository(configured.data_dir / "runs.sqlite3")
    repository.mark_interrupted_runs()
    api = FastAPI(title="Damage Manifest API", version="1.0.0")

    def run_case(run_id: UUID, mode: AnalysisMode, incident: IncidentInput, paths, images) -> None:
        repository.update(str(run_id), status="running")
        try:
            manifest = pipeline.run(mode, incident, paths, images)
            result = CompletedRun(
                run_id=run_id, claim_id=incident.reference, analysis_mode=mode, images=images, damage_manifest=manifest,
            )
            repository.update(str(run_id), status="completed", analysis=result.model_dump(mode="json"))
        except Exception:
            logger.exception("Local damage analysis failed for run %s", run_id)
            repository.update(str(run_id), status="failed", error="Local damage analysis failed.")

    @api.get("/health")
    def health(response: Response) -> dict:
        yolo = configured.checkpoint_path.is_file()
        dino = all((dino_path / name).is_file() for name in DINO_FILES)
        if not (yolo and dino):
            response.status_code = 503
        return {
            "status": "ok" if yolo and dino else "unavailable",
            "yolo_available": yolo, "grounding_dino_available": dino,
            "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        }

    @api.post("/api/v1/cases", status_code=202, response_model=QueuedRun, dependencies=[Depends(validate_scalar_fields)])
    def create_case(
        response: Response,
        background_tasks: BackgroundTasks,
        analysis_mode: Annotated[AnalysisMode, Form()],
        incident: Annotated[str, Form(description="JSON-encoded incident object")],
        images: Annotated[list[UploadFile], File(description="1–8 JPEG, PNG or WebP files")],
    ) -> QueuedRun:
        try:
            details = IncidentInput.model_validate_json(incident)
        except ValidationError as error:
            raise HTTPException(422, error.errors(include_url=False, include_input=False, include_context=False)) from error
        if not 1 <= len(images) <= 8:
            raise HTTPException(422, "Upload between 1 and 8 photographs.")

        run_id = uuid4()
        folder = configured.uploads_dir / str(run_id)
        folder.mkdir(parents=True)
        try:
            assets = [save_image(upload, folder, f"photo-{index:02}", configured.max_upload_mb * 1024**2)
                      for index, upload in enumerate(images, start=1)]
            paths, image_refs = map(list, zip(*assets))
            repository.create(str(run_id), details.reference, details.model_dump(mode="json"),
                              [str(path.relative_to(configured.uploads_dir)) for path in paths], {}, workflow=analysis_mode)
        except Exception:
            shutil.rmtree(folder)
            raise
        background_tasks.add_task(run_case, run_id, analysis_mode, details, paths, image_refs)
        response.headers["Location"] = f"/api/v1/cases/{run_id}"
        return QueuedRun(run_id=run_id, claim_id=details.reference, analysis_mode=analysis_mode)

    @api.get("/api/v1/cases/{run_id}", response_model=RunResult)
    def get_case(run_id: UUID) -> RunResult:
        try:
            row = repository.get(str(run_id))
        except KeyError as error:
            raise HTTPException(404, "Run not found.") from error
        if row["status"] == "completed":
            return CompletedRun.model_validate(row["analysis"])
        identity = {"run_id": run_id, "claim_id": row["reference"], "analysis_mode": row["workflow"]}
        if row["status"] == "failed":
            return FailedRun(**identity, error=row["error"])
        if row["status"] == "running":
            return RunningRun(**identity)
        return QueuedRun(**identity)

    return api
