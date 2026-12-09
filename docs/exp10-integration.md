# AeroGuard Exp10 Integration Candidate

Status: Candidate - approval and integration tests pending.

## Model

- Architecture: YOLO11n
- Experiment: Exp10
- Active profile: uniform_060_candidate
- Input size: 512
- Initial confidence: 0.001
- Confidence thresholds: 0.60 for all four classes
- Model-side NMS IoU: 0.50
- Additional class-wise NMS: skipped
- Max detections: 100
- API inference device: CPU

## Class order

0. Artificial Container
1. Breeding Place
2. Drain-Inlet
3. Tire

## Historical evaluation

221 validation images and 416 annotations.

- Precision: 89.73%
- Recall: 56.73%
- F1 score: 69.51%
- True positives: 236
- False positives: 27
- False negatives: 180
- Breeding Place recall: 23.76%

## Actual drone footage evaluation

- Sampled frames: 328
- Detections: 54
- Oversized Breeding Place detections: 35

These are prediction counts, not verified breeding sites.
Open-water false detections remain a known limitation.
Vehicle-specific improvement has not been established.
Independent validation and human review remain pending.

## Artifact and deployment policy

Keep weights, private imagery, datasets and credentials
outside Git. Preserve the existing Exp05 baseline.
Production activation requires Team Leader approval.