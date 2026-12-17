# Damage Manifest API

Submit claim photos as multipart uploads and retrieve a JSON damage manifest. Grounding DINO and YOLO run locally. The backend uses `OPENAI_API_KEY` for annotation or checker calls.

- [Engineering integration and deployment guide](review_platform/API_GUIDE.md)
- [Proposed engineering SLA](review_platform/SLA.md)

Obtain the versioned model bundle from the project owner. Place the files under `models/` and verify them with `(cd models && shasum -a 256 -c SHA256SUMS)`. The repository includes the checksum manifest and YOLO thresholds.
