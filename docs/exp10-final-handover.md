# AeroGuard Phase 2 - Final AI Candidate Handover

Date: 2026-12-10
Owner: Kayal, AI/ML Team
Authorization: AG-TL-KAYAL-EXP10-FINAL-20261210-01

Status: Candidate technical handover prepared.
Independent review and final release approval remain pending.

## Model recommendation

Retain Exp10 as the current isolated staging candidate.
Preserve Exp05 as a verified fallback.
Preserve Exp09 as a comparison candidate.

This recommendation does not establish Exp10 as the
universally best model or authorize production activation.

All three evaluated checkpoints use YOLO11n.

## Common evaluation

Frozen test subset: 223 images, 381 ground-truth objects,
53 negative images.

Exact image overlap checks passed for the audited datasets.
Near-duplicate lineage and independent aerial validation
remain unresolved.

| Model | mAP50 | mAP50-95 |
|---|---:|---:|
| Exp05 | 84.5057% | 58.5161% |
| Exp09 | 90.2434% | 65.1775% |
| Exp10 | 84.1062% | 58.2748% |

Common fixed-confidence evaluation at 0.60, NMS 0.70:

| Model | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Exp05 | 270 | 45 | 111 | 85.71% | 70.87% | 77.59% |
| Exp09 | 265 | 49 | 116 | 84.39% | 69.55% | 76.26% |
| Exp10 | 265 | 44 | 116 | 85.76% | 69.55% | 76.81% |

Exp05 achieved the highest fixed-threshold F1 and recall.
Exp09 achieved the highest mAP in this comparison.
Exp10 remains the existing staging integration candidate.

## D34 actual filtering evaluation

Offline evaluation using reconstructed Exp10 runtime settings:
input 512, initial confidence floor 0.001, NMS 0.50,
maximum detections 100, final uniform threshold 0.60.

| Metric | Low-floor | Filtered |
|---|---:|---:|
| TP | 356 | 265 |
| FP | 3048 | 43 |
| FN | 25 | 116 |
| Precision | 10.46% | 86.04% |
| Recall | 93.44% | 69.55% |
| F1 | 18.81% | 76.92% |

False-positive reduction: 98.59%.
True-positive retention: 74.44%.
True positives lost: 91.

These are test-subset results, not a field accuracy guarantee.
The low-floor results are post-NMS predictions.
The backend independent review-priority threshold remains pending.

Breeding Place precision was 20% at the selected profile,
with only three ground-truth objects in the test set.

## FastAPI and rollback

- Existing Exp10 candidate API already merged through PR #4.
- Exp05 fallback API verification: 17/17.
- Isolated configuration switching: Exp10 -> Exp05 -> Exp10.
- Three stages and 15 inference requests passed.
- Initial and restored Exp10 metadata and tested outputs matched.
- No operational model replacement or production activation.

This was an isolated TestClient-based rehearsal,
not a live service restart or production rollback test.

## DH12

- Historical package integrity: 75/75 checks.
- Backend validator regression: 19/19 tests.
- Exp10 synthetic fresh pipeline: PASS.
- Exp10 backend reader compatibility: 21/21.
- Synthetic input: 20 frames.
- Detections and highlight events: zero.
- Five verified DH12 source/configuration files prepared.

Genuine footage processing, non-empty tracking and D8
integration acceptance remain pending.

## Database recovery

- Migration 15 current-state FULL COPY_ONLY backup verified.
- Actual isolated restore and DBCC CHECKDB passed.
- All 15 migration entries and scoped aggregate counts matched.
- Temporary rehearsal database cleanup: 12/12.
- Verified backup and historical evidence retained.

Full row-level equality and external media recovery
were not established by the rehearsal.

## Security

- Database-name guard regression: 6/6.
- Historical scoped log screening passed.
- Incremental screening: 883381 new bytes, zero detected
  credential patterns or exact current API key matches.
- SuperAdmin database-state checks: 7/7.
- All 10 observed sessions and 12 refresh tokens revoked.

Current credential authentication remains unresolved.
Historical token replay rejection was not tested.
No additional password recovery was performed.

Scoped screening is not proof that no historical leak exists.

## Outstanding integration and governance

1. Obtain specific original drone footage authorization;
   verify genuine non-empty DH12 processing and field evidence.
2. Verify Human Review, Corrected Class, Missed Risk and
   Dispute persistence. The audited review tables were empty.
3. Verify the independent configurable D34 review-priority threshold.
4. Resolve current SuperAdmin authentication and security acceptance.
5. Obtain D8/DH12 scope acceptance and verify backend API import
   and dashboard integration.
6. Complete independent review, Team Leader model selection
   and final release acceptance.

SMTP recovery integration and independent rights-cleared
aerial validation also remain unverified.

## Evidence custody

Raw test evidence, model checkpoints, databases, backups,
private media and restricted datasets remain in controlled
local storage. They are not included in this Git delivery.

See exp10-final-evidence.json for sanitized evidence hashes.

Production activation is not authorized by this handover.
