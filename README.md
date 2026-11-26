
# AeroGuard AI Service

**AeroGuard Phase 2 | AI/ML Module**

Post-flight drone video analysis for potential mosquito breeding-risk detection using YOLO11, Python and FastAPI.

> Project Status: Experimental Implementation
>
> Deployment Status: Team Leader Approval Pending

---

## 1. Project Overview

AeroGuard is an AI-assisted mosquito breeding-risk detection system designed to analyze approved post-flight drone imagery and video footage.

The AI service identifies potential breeding-risk environments, generates annotated video evidence and exports structured detection results for authorized human review.

The ASP.NET Core backend is intended to consume AI inference results for PHI review, evidence management and reporting.

AI predictions indicate potential mosquito breeding risks. They do not confirm mosquito larvae or actual mosquito breeding activity.

Human verification is mandatory.

The approved Master Prompt v0.8 and existing API contracts remain the governing project requirements.

---

## 2. Current Implementation

| Feature | Status |
|---|---|
| YOLO11n direct-video inference | Implemented |
| AVI video processing | Tested |
| MP4 video processing | Tested |
| Annotated H.264 video generation | Tested |
| Detection CSV export | Tested |
| JSON inference reports | Tested |
| Experimental FastAPI service | Implemented |
| Bearer authentication | Tested |
| Corrupted video rejection | Tested |
| Concurrent request protection | Tested |
| Failed-job artifact protection | Tested |
| Video frame-count verification | Tested |
| SHA256 integrity verification | Tested |
| Dataset structural audit | Completed |
| Model performance evaluation | Provisional |
| Confidence threshold evaluation | Completed |
| Native drone footage validation | Pending |
| Independent annotation QA | Pending |
| Backend integration | Pending verification |
| GPS synchronization | Separate module |
| Official deployment | Approval pending |

---

## 3. System Architecture

```mermaid
flowchart TD
    A[Post-flight Video] --> B[Input Validation]
    B --> C[Experimental FastAPI Service]
    C --> D[YOLO11n Exp05 Model]
    D --> E[Detection Results]
    D --> F[Annotated Video]
    E --> G[CSV and JSON Reports]
    F --> H[H.264 Video Verification]
    G --> I[Protected Result Downloads]
    H --> I
    I -. Proposed Integration .-> J[ASP.NET Core Backend]
    J -.-> K[Authorized PHI Review]
```

The service uses direct-video YOLO inference without a separate custom frame-extraction stage.

Internal video decoding is handled by the inference pipeline.

GPS processing, timestamp synchronization and geographical mapping are outside the current experimental video-service implementation.

---

## 4. Detection Classes

| Class ID | Class Name |
|---:|---|
| 0 | Artificial Container |
| 1 | Breeding Place |
| 2 | Drain-Inlet |
| 3 | Tire |

Classification policies requiring further approval include:

- Coconut shells
- Natural water-holding objects
- Standing water boundaries
- Overlapping detection categories
- Partially visible objects
- Minimum visible object requirements

---

## 5. Experimental Model Configuration

| Parameter | Value |
|---|---|
| Architecture | YOLO11n |
| Model version | Personal Exp05 |
| Checkpoint | best.pt |
| Image size | 512 |
| Experimental video confidence | 0.25 |
| NMS IoU | 0.70 |
| Maximum detections | 300 |
| Inference device | CPU |
| Deployment status | Not approved |

### Checkpoint SHA256

```text
d9502908fd0eb73a61286692666dc04293c5802fbe9ed864485938d380ede390
```

The model checkpoint must be transferred using the Team Leader's authorized private artifact-transfer process.

Model weights must not be committed to Git.

---

## 6. Development Environment

The following environment was verified during development and evaluation.

| Component | Version |
|---|---|
| Operating system | Windows 64-bit |
| Python | 3.10.11 |
| PyTorch | 2.14.1+cpu |
| TorchVision | 0.29.1+cpu |
| Ultralytics | 8.4.183 |
| FastAPI | 0.162.5 |
| Uvicorn | 0.54.0 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.9 |
| Pillow | 12.3.0 |
| OpenCV | 5.0.0.93 |
| ImageIO FFmpeg | 0.8.1 |
| Faster COCO Eval | 1.8.1 |
| ImageHash | 4.3.2 |
| SciPy | 1.15.3 |

### Environment Verification

- CUDA available: False
- CUDA build: None
- CPU inference: Verified
- Existing dependency compatibility: PASS
- pip check: No broken requirements found

A GPU is not required for the tested experimental inference workflow.

The dependency specification is based on observed installed package versions.

Fresh installation compatibility remains unverified.

See [Installation and Execution Guide](docs/setup.md).

---

## 7. Installation

Clone the repository using an authorized GitHub account.

```powershell
git clone https://github.com/AeroGuardTIC/aeroguard-ai-service.git
cd aeroguard-ai-service
# After the handover PR is merged:
git checkout main
```

Create an isolated Python environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install CPU-specific PyTorch dependencies.

```powershell
python -m pip install torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install remaining dependencies.

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

These are proposed reproduction instructions based on the verified development environment.

Fresh installation and package availability have not been independently verified.

Ensure the virtual environment is excluded from Git.

---

## 8. Direct Video Inference

Run from the repository root.

```powershell
python scripts/video_smoke_test.py --input "PATH_TO_VIDEO" --model "PATH_TO_BEST_PT" --output-root artifacts
```

Optional argument:

```text
--expected-frames
```

Supported experimental inputs:

- AVI
- MP4

Replace placeholder paths with actual authorized local file paths.

### Verify Annotated Video Output

```powershell
python scripts/verify_video_output.py --source "PATH_TO_VIDEO" --run-dir "PATH_TO_INFERENCE_RUN" --expected-frames FRAME_COUNT
```

Replace FRAME_COUNT with the verified source video frame count.

The verification process checks output properties, frame counts and file integrity.

Manual visual playback verification is also required.

---

## 9. Experimental FastAPI Service

### Environment Configuration

Configure the authorized model checkpoint.

```powershell
$env:AEROGUARD_EXP05_MODEL_PATH = "PATH_TO_BEST_PT"
```

Generate a temporary local API credential.

```powershell
$bytes = New-Object byte[] 32

$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()

$rng.GetBytes($bytes)

$rng.Dispose()

$env:AEROGUARD_VIDEO_API_KEY = [Convert]::ToBase64String($bytes)
```

Keep the API credential private.

### Start Server

```powershell
python -m uvicorn scripts.app_video_experimental:app --host 127.0.0.1 --port 8011 --workers 1
```

### Swagger Documentation

```text
http://127.0.0.1:8011/docs
```

### Health Endpoint

```text
http://127.0.0.1:8011/experimental/health
```

### Verified Experimental API Routes

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/experimental/health` | Service health |
| POST | `/experimental/v1/video/infer` | Video inference |
| GET | `/experimental/v1/video/jobs/{job_id}/files/{kind}` | Protected artifact download |

The inference endpoint accepts multipart uploads using the field name `video`.

Protected requests require Bearer authentication.

The service is intended for controlled local experimentation using one worker.

The experimental video routes do not replace the approved image inference API contract.

---

## 10. Generated Outputs

Successful experimental video jobs generate artifacts including:

- Annotated H.264 MP4 video
- Detection CSV
- JSON inference report
- Video validation report
- Job completion marker

The completion marker is used to prevent incomplete or failed jobs from exposing downloadable results.

Generated artifacts must remain outside Git.

Detection counts represent frame-level bounding boxes, not unique physical objects or confirmed mosquito breeding sites.

---

## 11. Technical Verification

### Experimental FastAPI v0.2.0

| Test | AVI | MP4 |
|---|---:|---:|
| Processed frames | 341 | 341 |
| Frame-level detection boxes | 447 | 607 |
| API processing time | 21.30 s | 18.80 s |
| Selected integration tests | 6/6 PASS | 6/6 PASS |
| Output codec | H.264 | H.264 |
| Download integrity | PASS | PASS |

Both AVI and MP4 samples were derived from the same source footage.

They do not represent independent native drone field samples.

### Robustness Verification

| Test | Result |
|---|---|
| Selected robustness checks | 8/8 PASS |
| Corrupted video rejection | HTTP 422 |
| Failed-job artifact protection | HTTP 404 |
| Concurrent request rejection | HTTP 429 |
| Service health response | HTTP 200 |

Basic negative tests passed on an earlier implementation version.

Latest full negative-test regression verification remains pending.

These results demonstrate experimental technical feasibility on the tested samples.

They do not establish production readiness or real-world detection accuracy.

---

## 12. Dataset Overview

### Exp05 Dataset Distribution

| Split | Images | Ground-Truth Boxes |
|---|---:|---:|
| Training | 4672 | 8170 |
| Validation | 448 | 761 |
| Test | 223 | 381 |
| Total | 5343 | 9312 |

Total empty-label images: 1001.

Empty-label images are not automatically considered verified negative samples.

### Dataset Integrity

The completed structural audit identified:

- No detected structural issues
- No detected invalid annotation entries
- No detected unreadable images
- No detected orphan labels
- No current cross-split exact image hash matches
- No exact image hash matches between the checked Exp03/Exp04 training and validation sets and the Exp05 test set

Near-duplicate audit evidence review remains pending.

Full historical training exposure and scene-level dataset independence have not been established.

Independent annotation QA remains pending.

---

## 13. Provisional Model Evaluation

The experimental Exp05 checkpoint was evaluated using 223 test images containing 381 existing ground-truth annotations.

### Overall Test-Set Performance

| Metric | Result |
|---|---:|
| Precision | 72.47% |
| Recall | 82.94% |
| mAP50 | 84.51% |
| mAP50-95 | 58.52% |

### Class-wise Test Performance

| Class | GT Boxes | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Artificial Container | 211 | 89.86% | 71.43% | 85.41% | 61.15% |
| Breeding Place | 3 | 19.65% | 100.00% | 75.30% | 50.95% |
| Drain-Inlet | 59 | 97.61% | 84.75% | 92.84% | 59.72% |
| Tire | 108 | 82.76% | 75.57% | 84.47% | 62.24% |

Breeding Place has only three test ground-truth annotations.

Its measured recall is therefore insufficient evidence of reliable real-world performance.

All reported model metrics remain provisional pending independent annotation review and evaluation.

---

## 14. Detection Error Analysis

Fixed operating-point evaluation was performed using:

- Confidence threshold: 0.25
- Matching IoU: 0.50
- NMS IoU: 0.70
- Test images: 223
- Ground-truth boxes: 381

| Class | TP | FP | FN |
|---|---:|---:|---:|
| Artificial Container | 175 | 72 | 36 |
| Breeding Place | 3 | 20 | 0 |
| Drain-Inlet | 53 | 6 | 6 |
| Tire | 97 | 64 | 11 |
| Total | 328 | 162 | 53 |

These fixed operating-point results use a separate matching procedure from the Ultralytics summary metrics.

FP and FN classifications are relative to existing annotations and require human confirmation.

### Preliminary Visual Review

| Item | Count |
|---|---:|
| Error images identified | 91 |
| Breeding Place images screened | 17 |
| Breeding Place FP events documented | 20 |
| Remaining error images | 74 |

Observed improvement areas:

- Vegetation and concrete background confusion
- Missing annotation candidates
- Cross-class duplicate predictions
- Container and Breeding Place class confusion
- Coconut shell classification ambiguity
- Bounding-box localization

Human approval of the visual review remains pending.

---

## 15. Confidence Threshold Evaluation

The confidence threshold comparison used the validation split only.

- Validation images: 448
- Ground-truth annotations: 761
- Empty-label images: 80
- Thresholds evaluated: 10
- Evaluation method: Post-NMS confidence filtering

### Candidate Comparison

| Confidence | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| 0.25 | 69.47% | 80.42% | 74.54% | 269 | 149 |
| 0.40 | 79.59% | 76.35% | 77.93% | 149 | 180 |
| 0.50 | 84.86% | 72.93% | 78.45% | 99 | 206 |

Best observed overall F1 threshold: 0.50.

### Class-wise Best Observed F1

| Class | Confidence | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Artificial Container | 0.50 | 85.19% | 71.62% | 77.82% |
| Breeding Place | 0.50 | 65.71% | 41.82% | 51.11% |
| Drain-Inlet | 0.40 | 86.13% | 86.76% | 86.45% |
| Tire | 0.50 | 85.71% | 80.36% | 82.95% |

Higher confidence thresholds reduce false positive candidates but increase missed annotations.

### Proposed Recommendations

- Retain the current experimental threshold of 0.25.
- Consider 0.40 as a screening trade-off candidate.
- Consider 0.50 as a higher-precision candidate.
- Prioritize Breeding Place class improvement.
- Validate combined class-specific thresholds before adoption.

Threshold candidates are not approved deployment settings.

The test split was not used for threshold selection.

No model retraining or checkpoint modification was performed during this threshold evaluation.

---

## 16. Model Improvement Roadmap

The following improvements are proposed for future evaluation.

1. Approve consistent class definitions.
2. Complete independent annotation QA.
3. Resolve coconut shell classification policy.
4. Correct independently verified annotation errors.
5. Collect representative hard-negative samples.
6. Improve Breeding Place class diversity.
7. Complete scene-level dataset leakage checks.
8. Evaluate native drone footage.
9. Establish approved model acceptance criteria.
10. Prepare a new versioned training candidate.

The existing test set has been used for diagnostic review and must not be moved into training.

A fresh independent test set should be established for future model acceptance evaluation.

Proposed Exp06 training requires explicit Team Leader authorization.

Exp05 must be preserved as the experimental baseline.

---

## 17. Repository Structure

```text
aeroguard-ai-service/
|
|-- .github/
|   `-- pull_request_template.md
|
|-- docs/
|   |-- api-contracts.md
|   |-- evaluation.md
|   |-- inference.md
|   |-- model-metadata.md
|   `-- setup.md
|
|-- scripts/
|   |-- app_video_experimental.py
|   |-- video_smoke_test.py
|   |-- verify_video_output.py
|   |-- test_video_api.py
|   |-- test_video_api_negative.py
|   `-- test_video_api_robustness.py
|
|-- .gitignore
|-- CONTRIBUTING.md
|-- README.md
`-- requirements.txt
```

### Local Evaluation Scripts Pending Repository Review

- scripts/audit_exp05_dataset.py
- scripts/audit_exp05_near_duplicates.py
- scripts/evaluate_exp05_test.py
- scripts/prepare_exp05_visual_qa.py
- scripts/analyze_exp05_detection_errors.py
- scripts/prepare_exp05_error_review.py
- scripts/evaluate_exp05_thresholds.py
- scripts/generate_exp05_performance_report.py

These evaluation scripts require source review before their final commit.

Generated evidence is maintained separately under the ignored artifacts directory.

---

## 18. API Testing

### Basic Integration Test

With the experimental service running:

```powershell
python scripts/test_video_api.py --input "PATH_TO_VIDEO" --expected-frames FRAME_COUNT
```

Use the same configured API credential in the server and test process.

### Additional Test Scripts

- scripts/test_video_api_negative.py
- scripts/test_video_api_robustness.py

Some test fixtures currently depend on local files or existing job identifiers.

Further portability and regression testing remain pending.

---

## 19. Evidence Integrity

The generated model performance report package includes:

- Overall precision, recall and F1 graph
- FP and FN comparison graph
- Class-wise F1 graph
- Threshold comparison CSV
- Class threshold candidate CSV
- Model performance report
- SHA256 evidence manifest

Step 12I verification:

- Output file hashes matched: 6/6
- Output file sizes matched: 6/6

This verifies consistency between the generated report files and their manifest.

It does not constitute model accuracy or deployment approval.

---

## 20. Known Limitations

- Independent annotation QA remains incomplete.
- Breeding Place test coverage is insufficient.
- Coconut shell classification policy remains unresolved.
- Remaining visual error review is pending.
- Native drone-camera footage has not been validated.
- Background false positives require improvement.
- Full historical dataset independence remains unverified.
- Latest manual output playback confirmation is pending.
- Fresh environment installation remains unverified.
- Production security and multi-worker operation remain unverified.
- Storage retention and cleanup require further review.
- Backend integration requires separate end-to-end verification.
- GPS synchronization is handled by a separate module.
- Official deployment has not been approved.

The experimental service must not be represented as a fully validated production system.

---

## 21. Documentation

- [Installation and Execution Guide](docs/setup.md)
- [Inference Plan](docs/inference.md)
- [Model Metadata](docs/model-metadata.md)
- [Evaluation Plan](docs/evaluation.md)
- [API Contract Coordination](docs/api-contracts.md)
- [Contribution Guidelines](CONTRIBUTING.md)

Existing approved API contract documentation remains unchanged.

---

## 22. Security and Artifact Policy

Do not commit:

- Model checkpoints
- Model weights
- Training datasets
- Validation datasets
- Test datasets
- Private field imagery
- Recorded drone footage
- Generated inference artifacts
- Environment files
- Virtual environments
- API credentials
- Access tokens
- Sensitive geographical information

Authorized artifacts must be transferred through the separately approved artifact policy.

---

## 23. Contributors and Governance

**Project:** AeroGuard Phase 2

**Module:** AI/ML - YOLO Inference, Video Processing, FastAPI and Model Evaluation

**Implementation and Evaluation Contributor:** Kayal - AI/ML Team

**Video Implementation Branch:** feature/direct-video-yolo

**Handover Branch:** docs/exp05-evaluation-handover

**Video Implementation Pull Request:** #2 - Merged (de739eb)

The evaluation handover changes require a separate pull request and independent review before merging.

The Team Leader is responsible for final review and approval of model changes, API contract changes, integration decisions and deployment.

No unapproved model replacement, retraining, threshold change or deployment is permitted.

---

**AeroGuard Phase 2**

AI-Assisted Mosquito Breeding-Risk Detection

**Experimental Implementation | Human Verification Required**
