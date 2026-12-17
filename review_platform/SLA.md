# Damage Manifest API · Engineering SLA proposal

**Status:** Draft for engineering sign-off. The targets below are starting points for a pilot and require load testing in the deployment environment. Coverage hours, support contacts, and the approved traffic envelope are open.

## Service scope

The API accepts one claim with 1–8 photos and returns a versioned damage manifest. YOLO and Grounding DINO run locally. **Detector Only** uses one OpenAI call to annotate YOLO-detected parts when there are detections. **Checker Included** uses two OpenAI calls to review all claim photos and summarizes agreement while retaining every YOLO detection. The service boundary ends at the manifest, before auxiliary parts, Part Master, work orders, or adjudication. [API contract and deployment guide](API_GUIDE.md)

## Proposed pilot service levels

- **API availability of 99.5% monthly during agreed coverage hours.** Measure successful one-minute checks of readiness, submission, and result retrieval at the ingress. Report scheduled maintenance separately. Track the LLM completion rate independently so a successful HTTP response cannot hide missing assessments.
- **At least 99% of accepted runs return a manifest within 5 minutes.** Measure from `202 Accepted` to a retrievable `completed` response. Count interrupted, failed, and overdue runs as misses. Apply the target to valid requests within the agreed capacity envelope.
- **Proposed p95 turnaround of 2 minutes for Detector Only and 4 minutes for Checker Included.** Benchmark with 1–8 photos on the deployment host, including queue time and a cold start. Report latency by mode. Report degraded manifests and legitimate `skipped_no_detections` runs separately from successful LLM assessments.
- **Incident response during agreed coverage hours.** Acknowledge service-wide submission or retrieval outages within 30 minutes. Acknowledge sustained LLM degradation or repeated run failures within 2 hours. Update affected teams hourly on service-wide outages until recovery. Confirm these targets against on-call coverage before sign-off.

## Failure behavior and ownership

- **Local inference or process failure.** The run reports `failed` if local inference fails. A restart marks interrupted runs as failed. Engineering owns ingress, model deployment, storage, monitoring, and recovery. Before resubmitting, the caller checks the original `run_id` and submits again only after the run reaches a terminal failure.
- **OpenAI unavailable or unconfigured.** The API returns a completed manifest with preserved YOLO evidence and `llm_status: "failed"` or `"not_configured"`. Damage attributes that could not be assessed remain `null`. Engineering owns the backend secret and outbound connectivity. Escalate provider errors after checking those dependencies.
- **Output quality or regressions.** The damage-model owner investigates part labels, severity, thresholds, and schema regressions with engineering. Include the `run_id`, mode, and deployed version in the escalation. Assess prediction quality against a labelled validation set separately from operational SLA metrics.

## Acceptance before sign-off

Agree on owners, coverage hours, supported request rate and concurrency, and alerts for failed runs, queue delay, and LLM degradation. Verify the intended deployment and measure both modes under the agreed load. A local two-photo test completed in both modes. Container verification is pending after a registry certificate error.
