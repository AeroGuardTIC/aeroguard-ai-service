# Exp10 portable Windows setup and integration

Status: locally verified staging candidate. Production activation is not authorized.
Approval reference: AG-TL-KAYAL-EXP10-FINAL-20261210-01.

This is the Exp10 image-inference setup supplement. The existing docs/setup.md describes the older Exp05 experimental video API and is retained for that purpose. DH12 experimental video processing remains under separate PR #5 review.

## Verified baseline

- AI source commit: ea870ce250eb5cc41cbd8237e3f2173b3486cd0a
- Python: 3.10.11, Windows 64-bit, CPU
- pip: 25.3
- torch: 2.14.1+cpu; torchvision: 0.29.1+cpu
- Ultralytics: 8.4.183
- Checkpoint SHA-256: 099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817
- API source SHA-256: 26144c4a7bcfc5a2bda00e35837fabfb1d7587e7f2ee56625a8037c4dbd9bc64
- Profile SHA-256: 8f030337a93c183a2bfa9ef0cfb8c050534fad4ec8d863c24c36a23b114cae9a
- Class-map SHA-256: b7443b823eed259ac2d9cdebe327fb63bd1601a599b092d99669c079c482887b

Obtain the checkpoint through the Team Leader's authorized private channel. Never commit weights, credentials, private logs, backups or restricted media.

## Installation (PowerShell)

Use a fresh directory and Python 3.10.11. The commands below are a proposed destination-PC procedure based on the verified local recovery; the exact PowerShell sequence has not been executed on a second PC. Stop on any error.

```powershell
git clone https://github.com/AeroGuardTIC/aeroguard-ai-service.git
if ($LASTEXITCODE -ne 0) { throw "Clone failed" }
Set-Location aeroguard-ai-service
git checkout --detach ea870ce250eb5cc41cbd8237e3f2173b3486cd0a
if ($LASTEXITCODE -ne 0) { throw "Checkout failed" }
py -3.10 --version
py -3.10 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -c "import sys; assert sys.version_info[:3] == (3,10,11)"
if ($LASTEXITCODE -ne 0) { throw "Python version mismatch" }
```

The original pip 23.0.1 rejected typing-extensions wheel metadata. A normal pip upgrade also failed to find pip 25.3. Direct download of the official pip wheel with SHA-256 verification succeeded. Use the following recovery approach:

```powershell
$release = Invoke-RestMethod 'https://pypi.org/pypi/pip/25.3/json'
$wheel = @($release.urls | Where-Object { $_.filename -eq 'pip-25.3-py3-none-any.whl' -and -not $_.yanked })
$expected = '9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd'
if ($wheel.Count -ne 1 -or $wheel[0].digests.sha256 -ne $expected) { throw "Wheel metadata mismatch" }
$uri = [uri]$wheel[0].url
if ($uri.Scheme -ne 'https' -or $uri.Host -ne 'files.pythonhosted.org') { throw "Unexpected wheel host" }
$wheelPath = Join-Path (Get-Location) $wheel[0].filename
if (Test-Path $wheelPath) { throw "Wheel path already exists" }
Invoke-WebRequest -Uri $uri -OutFile $wheelPath
if ((Get-FileHash $wheelPath -Algorithm SHA256).Hash.ToLower() -ne $expected) { throw "Wheel integrity failure" }
& $py -m pip install --no-index --no-deps $wheelPath
if ($LASTEXITCODE -ne 0) { throw "pip installation failed" }
& $py -m pip --version
& $py -m pip install --only-binary=:all: torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "CPU installation failed" }
& $py -m pip install --only-binary=:all: -r requirements.txt --index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw "Requirements installation failed" }
& $py -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency conflict" }
```

A requirements installation timed out locally; resuming the same requirements file reused 15 installed pins and installed the remaining FastAPI, Ultralytics and Matplotlib packages. All 18 pins and pip check passed. No dependency pin was changed. Do not disable TLS or dependency checks. Do not commit the downloaded wheel or venv.

## Integration contract

Set these in the new AI service process only. The model path and secret must be provisioned locally through authorized mechanisms.

| Environment variable | Value |
| --- | --- |
| AEROGUARD_MODEL_PATH | Absolute path to authorized Exp10 best.pt |
| AEROGUARD_EXPECTED_SHA256 | Checkpoint SHA-256 above |
| AEROGUARD_MODEL_NAME | aeroguard-exp10 |
| AEROGUARD_MODEL_VERSION | exp10-uniform_060_candidate-8f030337 |
| AEROGUARD_PROFILE | uniform_060_candidate |
| AEROGUARD_PROFILE_PATH | Absolute path to configs/exp10_uniform060.json |
| AEROGUARD_API_KEY | Fresh private key shared only with the authorized Backend process |
| YOLO_AUTOINSTALL | false |

Verify model, API and profile hashes before startup. Choose an unused, approved loopback port; 8049 is an example for a new isolated installation, not permission to reuse a reserved port. Start from the repository root:

```powershell
& $py -m uvicorn scripts.app_contract_v1:app --host 127.0.0.1 --port 8049 --workers 1
```

Backend process configuration:
- AIINFERENCE__FASTAPI__BASEURL = http://127.0.0.1:8049 (adjust to the approved port)
- AIINFERENCE__FASTAPI__APIKEY = the matching private key

GET /health must return HTTP 200 and modelReady=true. GET /v1/model requires Bearer authorization; verify checkpoint, class map, profile and version. POST /v1/infer requires Bearer authorization and multipart image plus UUID requestId. Coordinate frame: STORED_PIXEL_XYXY. Detections are potential breeding-risk environments requiring human review.

Class IDs: 0 Artificial Container; 1 Breeding Place; 2 Drain-Inlet; 3 Tire. Input 512, initial confidence 0.001, NMS 0.50, max detections 100; uniform final threshold 0.60. Do not change the profile without approval.

## Local evidence (reported execution, hashes retained privately)

| Step | Result | Evidence SHA-256 |
| --- | --- | --- |
| 33 | 6 files verified | 3b554d517aa7bc601e781863220025e487e355f3970e88fdddda515c8f3e5197 |
| 33B | 23/23 runtime checks; HTTP 200; 18 detections on one 512x512 test image; first inference 5371 ms | eee407ebecc885a907c026306ab0f43bd2a205816b98f1ddcd7451c4a7580795 |
| 33C4 | 9/9; 18 pinned packages, pip check and actual CPU model load | 3c1fdb56004543b4868dd26af46f58da4077eb3d4f75378e061fcea76ee848df |

33B used the existing Python environment; 33C4 used an isolated newly installed venv and verified model loading, not a repeat HTTP inference. Existing services and model preserved. Earlier failed attempts are retained in controlled storage. This is not proof of installation on a different physical PC, integrated system acceptance, fully locked transitive dependencies, or genuine field accuracy.

## Handover to system integration

Thikal should use the AI contract above in the central deployment workflow, provision an isolated database and compatible approved Frontend/Backend versions, and verify the whole system on the destination PC. Do not assume current main tips form a tested compatible release. Coordinate secure checkpoint transfer, DH12 PR #5 review, D8/DH12 import, human review persistence, D34 review-priority threshold, SuperAdmin authentication, genuine footage authorization and final Team Leader approval. No REAL/E2E modification or production activation is authorized by this document.
