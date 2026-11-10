# AeroGuard AI Service

This repository documents the planned private Python FastAPI and YOLO11 inference service for AeroGuard. It will analyze approved post-flight drone or RunCam imagery for potential mosquito breeding-risk environments. The ASP.NET Core backend will consume inference results for authorized PHI review and evidence-based reporting.

The product scope is mosquito breeding-risk detection. Human verification determines the review outcome. The service boundaries and results follow the approved Master Prompt v0.8 and API contracts. This repository is at the documentation stage.

- [Inference plan](docs/inference.md)
- [Model metadata](docs/model-metadata.md)
- [Evaluation plan](docs/evaluation.md)
- [API contract coordination](docs/api-contracts.md)

Keep datasets, private field imagery, training runs, credentials, and model weights out of Git. Store approved artifacts through the separately authorized artifact policy.
