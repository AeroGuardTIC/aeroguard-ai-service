# AeroGuard AI Service

**AeroGuard Phase 2 · Mosquito Breeding-Risk Detection · Post-Flight AI/ML**

> **Project status:** Experimental inference demonstrated locally. Repository implementation and end-to-end integration are in progress. No model accuracy or production-readiness approval is implied.

## Overview

AeroGuard AI Service is the AI/ML component of the AeroGuard Phase 2 mosquito surveillance project. It supports reviewing **potential mosquito breeding-risk environments** in post-flight imagery. Predictions are candidates for **human public-health review**, not confirmation of mosquito larvae or breeding.

The operational goal is to record footage using the planned drone/RunCam setup, transfer the video to a local PC, run YOLO inference, and retain an annotated video plus machine-readable evidence. The ASP.NET Core backend remains responsible for authorization, review, and reporting.

## Planned local video workflow

```text
Drone / RunCam + DVR
         |
         v
Original AVI / MP4 video (preserved)
         |
         v
Local PC: YOLO11n video-source inference
         |
         +----> Annotated output video
         |
         +----> Detection metadata / report
         |
         v
Human verification and authorized reporting
```

**Implementation choice (proposed direct-video path):** Pass the AVI/MP4 file directly to the Ultralytics YOLO video-source interface. Our application will **not implement a separate OpenCV frame-splitting/export pipeline** or persist each frame as an intermediate image. YOLO and its underlying libraries still decode and process video frames internally. Any required output codec normalization should be handled separately and verified.

This path is a proposed implementation direction pending the applicable Team Leader integration approval; it does **not** silently replace the existing backend API contract.

## Current delivery status

| Area | Evidence / status |
| --- | --- |
| Experimental model | YOLO11n Exp05 checkpoint has been verified and used locally; **not the final approved model** |
| Image inference API | FastAPI V1 was implemented and locally tested outside this repository; source migration to this repository is **pending** |
| Video inference | Experimental AVI/MP4 processing demonstrated locally; direct-video runner in this repository is **not yet implemented** |
| Annotated output | H.264 MP4 generated and manual playback verified in local testing |
| Model accuracy | Precision, recall, and mAP on independent ground truth **pending** |
| Real DVR footage | RunCam + Mini DVR capture and validation **pending hardware availability** |
| Official backend integration | ASP.NET Core adapter and end-to-end verification **pending** |

### Experimental checkpoint

The locally verified **Exp05** class map is:

| ID | Label |
| --- | --- |
| 0 | Artificial Container |
| 1 | Breeding Place |
| 2 | Drain-Inlet |
| 3 | Tire |

Checkpoint SHA-256: `d9502908fd0eb73a61286692666dc04293c5802fbe9ed864485938d380ede390`

Model weights are **not committed to GitHub**. Checkpoint selection, distribution, and changes require the appropriate approvals. These object labels indicate candidates for follow-up, not clinical or entomological confirmation.

### Local feasibility evidence (23 November 2026)

A converted **640 × 480 MJPEG AVI** sample was processed using the experimental Exp05 checkpoint on CPU:

| Measure | Observed value |
| --- | ---: |
| Input frames processed | 341 / 341 |
| Source frame rate | 60 FPS |
| Effective offline processing rate | 28.72 FPS |
| Processing time, excluding output encoding | 11.87 s |
| Mean per-frame inference time | 33.21 ms |
| Frame-level detection boxes | 447 |
| Annotated H.264 output | 341 / 341 frames decoded; manual playback PASS |

The AVI was converted from pre-existing MP4 footage, **not recorded with the final RunCam/DVR hardware**. Detection counts include repeated predictions across frames. Visual review flagged a likely vegetation/soil false positive at frame 0340 and an uncertain region at frame 0227. **These results show technical feasibility, not validated detection accuracy.** The tested script used explicit frame handling; the planned direct-video implementation must be independently tested before claiming equivalent results.

## Integration contract boundaries

The previously agreed experimental **image inference** contract remains separate from the planned direct-video CLI workflow:

| Route | Purpose |
| --- | --- |
| `POST /v1/infer` | Authenticated multipart JPEG/PNG + UUID `requestId` |
| `GET /v1/model` | Authenticated checkpoint and class-map metadata |
| `GET /health` | Model/service readiness |

The image response uses `STORED_PIXEL_XYXY` coordinates, retains YOLO confidence scores after a low model-side floor and NMS, and leaves application thresholding to the backend. Do **not** assume a video-upload API exists; any new HTTP route requires contract review with the Software Team.

## Repository roadmap

1. **Documentation baseline:** Align README, inference design, reproducibility notes, and approved decision references.
2. **Direct-video runner:** Implement an isolated AVI/MP4-to-YOLO entry point with verified source checksums, model metadata, annotated output, and structured reports. No application-level OpenCV frame export.
3. **Tests and reproducibility:** Add contract tests, controlled sample tests, dependency lock/report, error paths, and documentation.
4. **FastAPI migration:** Import and review the existing locally tested image API without breaking the agreed V1 contract.
5. **Validation:** Run real RunCam/DVR footage, verify playback, obtain ground-truth metrics, and coordinate backend integration before release.

Future commands and modules will be documented **after** they are implemented and tested in this repository. The documentation-only baseline is not currently a runnable service.

## Documentation

- [Inference design](docs/inference.md)
- [Model metadata and release evidence](docs/model-metadata.md)
- [Evaluation and confidence analysis](docs/evaluation.md)
- [Backend API contract coordination](docs/api-contracts.md)
- [Contribution and review process](CONTRIBUTING.md)

## Security and data governance

- Never commit `.env`, API secrets, production credentials, private field imagery, annotation datasets, model weights, or full training runs.
- Keep original video files unchanged; generate derived artifacts in separately designated, ignored output locations.
- Share checkpoints only through an Abi-approved private channel; verify SHA-256 after transfer.
- Label experimental predictions clearly. Require human verification and explicit approval before production use.
- Make changes on a focused branch, submit a pull request, and obtain independent review before merging into `main`.

## Maintainers and coordination

**AI/ML:** Kayal and the AI/ML Team · **Backend integration:** Thikal / Software Team · **Model and scope approval:** Abi / Team Leader, with Sarvathan for model evaluation.

**Repository:** https://github.com/AeroGuardTIC/aeroguard-ai-service
