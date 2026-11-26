# AeroGuard AI Service - Setup Guide

## 1. Development Environment

- Windows 64-bit

- Python 3.10.11

- PyTorch 2.14.1+cpu

- TorchVision 0.29.1+cpu

- Ultralytics 8.4.183

- CPU inference

Existing environment dependency check: PASS.

Fresh installation verification: PENDING.

## 2. Clone Repository

```powershell

git clone https://github.com/AeroGuardTIC/aeroguard-ai-service.git

cd aeroguard-ai-service

# After the handover PR is merged:
git checkout main

```

## 3. Create Virtual Environment

```powershell

python -m venv .venv

.\.venv\Scripts\Activate.ps1

```

Ensure .venv is excluded from Git.

## 4. Install Dependencies

```powershell

python -m pip install torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu

python -m pip install -r requirements.txt

python -m pip check

```

Fresh installation and package availability remain

unverified.

## 5. Model Checkpoint

Obtain the Exp05 best.pt checkpoint through the

Team Leader's authorized private channel.

Expected SHA256:

d9502908fd0eb73a61286692666dc04293c5802fbe9ed864485938d380ede390

Verify the checkpoint:

```powershell

Get-FileHash "PATH_TO_BEST_PT" -Algorithm SHA256

```

Do not commit model weights.

## 6. Environment Variables

```powershell

$env:AEROGUARD_EXP05_MODEL_PATH = "PATH_TO_BEST_PT"

$bytes = New-Object byte[] 32

$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()

$rng.GetBytes($bytes)

$rng.Dispose()

$env:AEROGUARD_VIDEO_API_KEY = [Convert]::ToBase64String($bytes)

```

Keep the API credential private.

## 7. Start FastAPI

```powershell

python -m uvicorn scripts.app_video_experimental:app --host 127.0.0.1 --port 8011 --workers 1

```

Health endpoint:

http://127.0.0.1:8011/experimental/health

Swagger documentation:

http://127.0.0.1:8011/docs

## 8. Experimental API Routes

| Method | Route |

|---|---|

| GET | /experimental/health |

| POST | /experimental/v1/video/infer |

| GET | /experimental/v1/video/jobs/{job_id}/files/{kind} |

Upload field: video

Protected requests require Bearer authentication.

## 9. Direct Video Inference

```powershell

python scripts/video_smoke_test.py --input "PATH_TO_VIDEO" --model "PATH_TO_BEST_PT" --output-root artifacts

```

Optional argument: --expected-frames

## 10. Video Output Verification

```powershell

python scripts/verify_video_output.py --source "PATH_TO_VIDEO" --run-dir "PATH_TO_RUN" --expected-frames FRAME_COUNT

```

## 11. API Integration Testing

```powershell

python scripts/test_video_api.py --input "PATH_TO_VIDEO" --expected-frames FRAME_COUNT

```

Use the same API credential for the server and

test process.

## 12. Restrictions

- Experimental use only.

- Official API contracts remain unchanged.

- Model deployment approval is pending.

- Independent annotation QA is pending.

- Native drone footage verification is pending.

- Confidence threshold remains unchanged.

- Never commit credentials, datasets or weights.

AI detections represent potential mosquito

breeding-risk environments.

Human verification is required.
