# Damage Manifest API

The API accepts photos for one claim, runs Grounding DINO and YOLO locally, and returns a claim-level damage manifest. Grounding DINO locates the primary vehicle in each photo. It uses the full photo when it finds no vehicle. YOLO detects candidate parts in each resulting image. Inference runs one photo at a time and the manifest groups the evidence by part.

## Launch

Obtain the model bundle from the project owner and place `best.pt` under `handover_models/yolo/` and the pinned Grounding DINO model and processor snapshot under `handover_models/grounding-dino/`. The repository includes the detector's per-class thresholds and the model checksums. Check the complete directory with `(cd handover_models && shasum -a 256 -c SHA256SUMS)`. The models load from disk when first used. The backend obtains `OPENAI_API_KEY` from the deployment's secret manager or process environment. Both modes use the configured `OPENAI_VISION_MODEL` for their LLM operations.

Run from the bundle root with Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r review_platform/requirements-handover.txt
HF_HUB_OFFLINE=1 .venv/bin/python -m uvicorn \
  review_platform.backend.handover_app:create_app --factory --host 127.0.0.1 --port 8000
```

The CPU container recipe copies both models into the image from the verified local model directory. Export the backend key into the shell through the deployment's secret mechanism before running the container:

```bash
docker build -f Dockerfile.handover -t damage-manifest-api:1.0.0 .
docker run --rm -p 127.0.0.1:8000:8000 --env OPENAI_API_KEY \
  -v damage-manifest-data:/data damage-manifest-api:1.0.0
```

`GET /health` checks for the model artifacts and reports whether the key is configured. `GET /docs` exposes the OpenAPI contract. Deploy one API process per data directory. It stores uploads, crops, and results under `HANDOVER_DATA_DIR` (default `.damage-api`, `/data` in the container). A process restart marks interrupted runs `failed`. Keep the API on a private interface or behind engineering's authenticated gateway. Set an ingress upload limit appropriate for the request sizes below. LLM calls send image evidence, and in Checker Included mode the incident details, to OpenAI. The pipeline ends at the manifest.

## Submit a claim

`POST /api/v1/cases` accepts `multipart/form-data`:

- `analysis_mode` is required exactly once. Use `detector_only` or `checker_included`.
- `incident` is required exactly once as a JSON string. `reference` is the claim ID (2–100 characters) and `description` is the incident narrative (5–4,000 characters). Optional fields are `incident_type`, `occurred_at` (ISO 8601 with timezone), and `reported_damage_areas` (an array of strings).
- Repeat `images` for each file. Send 1–8 still JPEG, PNG, or WebP photos of the same vehicle, each up to 20 MiB by default and up to 40 megapixels. The order of uploads determines the photo IDs.

```bash
curl http://127.0.0.1:8000/api/v1/cases \
  -F 'analysis_mode=detector_only' \
  -F 'incident={"reference":"CLM-10042","description":"The vehicle hit a low wall at the front."}' \
  -F 'images=@front.jpg;type=image/jpeg' \
  -F 'images=@front-left.jpg;type=image/jpeg'
```

The API returns `202` with `run_id`, `claim_id`, `analysis_mode`, and `status: "queued"`. Poll the URL in `Location` (`GET /api/v1/cases/{run_id}`) until `status` is `completed` or `failed`. A local-model failure returns `status: "failed"` and an `error` field. A completed response has the following shape:

```json
{
  "run_id": "8b4d1725-bb13-4130-bb05-60f72d161ef1",
  "claim_id": "CLM-10042",
  "analysis_mode": "detector_only",
  "schema_version": "1.0",
  "status": "completed",
  "images": [{"image_id": "photo-01", "filename": "front.jpg"}],
  "damage_manifest": {
    "llm_status": "completed",
    "claim_review": null,
    "parts": [{
      "part_id": "bumper_front",
      "assessment_status": "annotated",
      "detector_evidence": [{"image_id": "photo-01", "score": 0.81, "bbox_xyxy": [120, 340, 480, 520]}],
      "damage_types": ["crack"],
      "visible_severity": "moderate",
      "assessment_note": "A crack is visible on the front bumper."
    }]
  }
}
```

**Detector Only** uses one LLM call to add details to the YOLO part list. When YOLO detects no parts, the API skips the call and returns `parts: []` and `llm_status: "skipped_no_detections"`.

**Checker Included** uses one visual review call and one evidence-summary call. It runs even with an empty YOLO part list. `claim_review` contains `overall_visible_severity`, `detector_checker_agreement` (`agree`, `partial`, `disagree`, or `not_verifiable`), and `summary`. Part statuses are `detector_and_checker`, `detector_only`, `possible_false_positive`, and `checker_only`. Every YOLO candidate remains in the manifest, and checker-only findings have an empty `detector_evidence` list.

In either mode, `bbox_xyxy` is `[left, top, right, bottom]` in the original photo's pixel grid. `null` severity means no rating was assigned. `indeterminate` means the visible evidence could not support a rating. If the LLM key is missing or assessment fails, the run can still complete with `llm_status: "not_configured"` or `"failed"`, and YOLO candidates carry `assessment_status: "assessment_unavailable"`.
