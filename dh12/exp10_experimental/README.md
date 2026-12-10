# Exp10 DH12 Experimental Pipeline

## Status

Isolated synthetic fresh-processing smoke test passed.
Backend package reader compatibility passed 21/21 checks.

This module is experimental supporting evidence.
It does not confirm unique objects or mosquito breeding sites.

## Model

- Architecture: YOLO11n
- Checkpoint: Exp10
- SHA-256:
  099f0888865a713681763e62e75f413419fe9544bf77231355d2c5a88e0a3817

## Video operating point

- Image size: 512
- Detection confidence: 0.25
- NMS IoU: 0.70
- Maximum detections: 300
- Device: CPU
- Tracker: ByteTrack
- Event gap tolerance: 5 frames
- Package schema: 0.1-experimental

The DH12 video operating point is distinct from the
Exp10 image API uniform 0.60 candidate profile.

## Execution

Use a trusted checkpoint and authorized original video.
Create a new empty private job directory.

From this module directory:

```bash
python aeroguard_dh11c04_pipeline.py --workspace JOB_DIR --scripts-dir . --video INPUT_VIDEO --model EXP10_CHECKPOINT --stage-timeout 180
```

Use the existing verified Python environment with PyTorch,
Ultralytics, NumPy, OpenCV, PyYAML, lap and imageio-ffmpeg.
FFmpeg decoding and H.264 encoding support are required.

Verified runtime: Python 3.10.11, Ultralytics 8.4.183,
PyTorch 2.14.1+cpu.

No dependency installation or clean-machine deployment
acceptance is claimed by this handover.

Input must satisfy the existing CFR, timestamp and
video dimension validation rules.

Run under a restricted worker with process-tree containment,
total timeout, resource limits and cancellation handling.
The CLI stage timeout alone does not guarantee descendant cleanup.

## Pipeline

1. C01: YOLO inference and ByteTrack association.
2. C02: Temporal candidate event processing.
3. C03: Highlight media and evidence packaging.
4. C04: Orchestration and integrity verification.

Require exit code zero, successful stage reports, matching
source/model hashes and verified package membership.

## Limitations

The Exp10 smoke test used a synthetic 20-frame clip and
returned zero detections and zero events.

Genuine authorized drone footage, non-empty tracking,
physical duplicate identity, tracking accuracy, visual
evidence review and browser seeking remain unverified.

Backend reader compatibility does not establish endpoint
import, dashboard integration or database persistence.

Do not activate this module in production without the
required independent review and Team Leader approval.
