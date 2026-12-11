# Exp10 Isolated STAGING Deployment

**Status:** Configuration handover for isolated STAGING validation only.  
**Model:** `aeroguard-exp10` / `exp10-dh12-experimental`  
**Checkpoint SHA-256:** `099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817`  
**Profile:** `uniform_060_candidate`  
**Production approval:** Not granted.

## 1. Scope and safety

This configuration is for a private, isolated STAGING instance. It is not a REAL, E2E, production, or release configuration. Do not point it at protected databases or operational services. Do not replace the operational model.

The checkpoint must be provisioned through the approved private artifact-transfer process. Model weights and API credentials must remain outside Git.

## 2. Required files

- API entry point: `scripts/app_contract_v1.py`
- Exp10 profile: `configs/exp10_uniform060.json`
- Private checkpoint: local `best.pt`, not stored in this repository
- Environment template: `scripts/.env.example`

The API loads `.env` from the `scripts` directory. From the repository root, create the private local file:

```powershell
Copy-Item scripts/.env.example scripts/.env
notepad scripts/.env
```

Set `AEROGUARD_MODEL_PATH` to the absolute path of the privately provisioned Exp10 checkpoint. Set `AEROGUARD_API_KEY` to a newly generated random secret of at least 32 bytes. Keep that secret in the approved local secret store and provide the same secret to the isolated Backend STAGING configuration only.

A key can be generated locally with:

```powershell
$bytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($bytes)
$rng.Dispose()
[Convert]::ToBase64String($bytes)
```

Paste the generated value into the local `scripts/.env` file. Do not paste it into chat, GitHub, logs, screenshots, or handover evidence.

## 3. Required Exp10 identity

| Setting | Required value |
|---|---|
| `AEROGUARD_MODEL_NAME` | `aeroguard-exp10` |
| `AEROGUARD_MODEL_VERSION` | `exp10-dh12-experimental` |
| `AEROGUARD_EXPECTED_SHA256` | `099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817` |
| `AEROGUARD_PROFILE_PATH` | `configs/exp10_uniform060.json` |
| `AEROGUARD_PROFILE` | `uniform_060_candidate` |
| `device` | `cpu` |
| `input_size` | `512` |

Both profile variables must be set together. The API verifies the checkpoint SHA-256 and the exact four-class order before making the model ready. It also verifies that the profile checkpoint hash and class list match the loaded model.

The selected profile has per-class thresholds of `0.60` and profile NMS `0.50`. The API's initial inference floor is `0.001`; this is not the final per-class acceptance threshold.

**D34 separation:** the Backend `AiInference:ReviewConfidenceThreshold` is a separate review-priority/test setting. Do not change it or treat it as the model's class threshold. The existing `0.25` synthetic/demo value is not an operational approval.

## 4. Start the isolated image inference API

Run from the repository root in the verified Python 3.10.11 environment:

```powershell
python -m uvicorn scripts.app_contract_v1:app --host 127.0.0.1 --port 8011 --workers 1
```

Use one worker. The service uses a process-local inference lock and loads one CPU model instance. Binding to `127.0.0.1` is the safe same-PC default. Do not expose the service on a public interface. A separate-PC connection requires an explicitly approved private-network bind, firewall rule, and reachable BaseUrl.

## 5. Preflight checks

In another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8011/health
```

Expected health response: `status=ready`, `modelReady=True`.

Then query model identity using the same private key:

```powershell
$headers = @{ Authorization = "Bearer $env:AEROGUARD_API_KEY" }
Invoke-RestMethod -Uri http://127.0.0.1:8011/v1/model -Headers $headers
```

Verify all of the following before connecting Backend STAGING:

- name and version match the Exp10 identity above;
- checkpoint SHA-256 matches exactly;
- class map contains IDs 0–3 in the approved order;
- profile name is `uniform_060_candidate`;
- all four profile thresholds are `0.60`;
- profile SHA-256 is recorded in the test evidence;
- health returns ready.

Do not record the API key in evidence.

## 6. Backend handoff

For the isolated Backend STAGING instance, Thikal must configure:

- `AiInference:Mode=FastApi`;
- `AiInference:BaseUrl=http://127.0.0.1:8011` when Backend and AI run on the same PC;
- the same API key in the Backend's private secret configuration;
- `AiInference:ExpectedCheckpointSha256=099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817`.

The AI module path is `scripts.app_contract_v1:app`, not `app_contract_v1:app` at repository root. Backend configuration and actual queue-to-inference integration remain Thikal's responsibility and require separate evidence. Do not edit REAL/E2E settings.

## 7. Acceptance boundary

This configuration does not prove full-system integration. The following remain separate acceptance items:

- Backend queue-to-FastAPI request and response;
- UUID request ID, dimensions, class IDs/names, confidence and pixel XYXY box mapping;
- detection and AnalysisAttempt persistence and reload;
- Dashboard and Human Review save/reload;
- corrected-class, missed-risk and dispute/audit flows;
- reporting consistency;
- authenticated SuperAdmin/security checks;
- genuine drone-video inference and visual QA.

No genuine drone-recorded video has been supplied as of this handover. Genuine-footage validation is therefore **BLOCKED**, not PASS. Synthetic/test-image results must remain labelled as such.

AI detections indicate potential mosquito breeding-risk environments; they do not independently confirm mosquito breeding. Human verification remains required.
