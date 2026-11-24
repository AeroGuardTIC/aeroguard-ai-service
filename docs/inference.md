# Video inference design

**AeroGuard Phase 2 · AI/ML · Proposed direct-video implementation**  
**Status:** DESIGN DRAFT — repository implementation and integrated acceptance tests pending  
**Owners:** Kayal (AI/ML), Sarvathan (model evaluation); coordinate with Thikal (backend); decision authority: Abi (Team Leader)

> The existing `POST /v1/infer` image contract is preserved. This document describes a proposed **local-PC video workflow**, not an approved replacement API or a claim that executable video code is already available in this repository.

## 1. Purpose and scope

Run the selected, explicitly approved YOLO checkpoint against **post-flight AVI or MP4 footage**, retaining the original video and creating an annotated video and machine-readable inference record for human verification of *potential mosquito breeding-risk environments*.

**In scope:** local-file validation, model and class-map verification, direct-video inference through Ultralytics, metadata/report creation, output playback checks, repeatable experiments.

**Out of scope:** onboard/live AI, automatic confirmation of mosquito breeding, agriculture/paddy detection, a new video HTTP endpoint, GPS interpolation without source evidence, retraining, or changing an approved checkpoint.

## 2. Proposed processing path

```text
RunCam + Mini DVR / other approved post-flight source
                       |
                       v
             Original AVI or MP4
         (immutable, hash recorded)
                       |
                       v
       Local PC / direct YOLO video input
      YOLO.predict(source=<video path>, ...)
                       |
            +----------+----------+
            |                     |
            v                     v
    Annotated video      Detection results per
    (codec verified)     frame + model metadata
            |                     |
            +----------+----------+
                       |
                       v
          Human inspection / QA evidence
          (backend integration separately approved)
```

### What “no OpenCV frame splitting” means

- Application code **must not implement `cv2.VideoCapture` frame-by-frame extraction or export individual PNG/JPEG frames as an intermediate pipeline**.
- Supply the video file path **directly** to Ultralytics video-source inference, e.g. the proposed call `model.predict(source=str(video_path), stream=True, ...)`. Its video decoder still handles frames **internally**; video inference never avoids frame decoding.
- The Python/OpenCV dependency may still be present through Ultralytics. The restriction concerns our **application-level data pipeline**, not the internal dependencies of YOLO.
- A proposed implementation may consume the streamed `Results` objects to build a per-frame report. It must not save temporary extracted input frames.
- Prefer library-native annotated-video saving, followed by an **independent codec/playback validation**. An FFmpeg conversion step is acceptable *only when needed for H.264 compatibility*, without rewriting the source recording.

### Decision boundary

This proposed runner does **not** silently change the previously agreed backend image-inference contract or upload/transport ownership. The Software Team and Abi must approve any operational change to how the ASP.NET Core backend submits video or obtains results.

## 3. Experimental model baseline

The locally tested **YOLO11n Exp05** checkpoint is an *experimental* implementation reference, not a final approved model.

| Field | Experimental value |
| --- | --- |
| Model | `aeroguard-exp05-personal` |
| Version | `exp05-test` |
| Checkpoint SHA-256 | `d9502908fd0eb73a61286692666dc04293c5802fbe9ed864485938d380ede390` |
| Detection labels | `0 Artificial Container`, `1 Breeding Place`, `2 Drain-Inlet`, `3 Tire` |
| Current test device | CPU |
| Evaluated experimental video settings | `imgsz=512`, `conf=0.25`, `iou=0.70`, `max_det=300` |

Verify checkpoint hash and the loaded model's ordered class map **before** inference. Never load an unknown checkpoint or silently remap a class ID. Different models require their own explicitly versioned metadata, evaluation, and approval.

The confidence threshold is a **candidate filtering choice**, not an accuracy measure. Ultralytics also performs NMS. Human review determines whether a predicted object is a meaningful potential risk.

## 4. CLI interface design — not yet implemented

Proposed local command semantics (illustrative; **do not run until a CLI exists**):

```text
python -m aeroguard_ai.video_inference \
    --input <absolute-video-path> \
    --model <approved-local-checkpoint> \
    --output-dir <new-output-directory> \
    --device cpu \
    --imgsz 512 --conf 0.25 --iou 0.70
```

The implementation should validate:

1. Input exists, is readable, is a regular local file, has an allowed AVI/MP4 extension, and is within deployment limits.
2. The input's actual codec/stream can be decoded; extension alone is insufficient.
3. Checkpoint exists, SHA-256 and class-map metadata match configured expectations.
4. Source video frame dimensions, nominal FPS, timestamp policy, and any available codec details are recorded without guessing absent values.
5. Output directory is newly created. Existing evidence is **never overwritten**.
6. Processing completion is measured: expected/decoded/processed frames, dropped/failed frames, failures and output-video integrity.
7. The original video and checkpoint hashes remain unchanged.

**Input conventions:** Local file path; no internet video fetch, no endpoint exposing raw footage, and no new live drone stream.

**Missing/corrupt input:** Fail with a clear error message and a nonzero exit status; never report PASS after partial processing.

## 5. Output artifacts (proposed)

Each run receives a new run ID and a separate, ignored local evidence directory:

```text
artifacts/<run-id>/                     # local only, gitignored
├── annotated_video.mp4                # target H.264; verify output codec
├── detections.csv                     # per-frame detections
├── run_report.json                    # provenance, model, settings, timings
├── output_validation.json             # integrity and playback/decode checks
└── qa/                                # manually selected evidence, if approved
```

Suggested detection CSV columns:

`frame_index, timestamp_seconds, class_id, class_name, confidence, xMin, yMin, xMax, yMax`

- **Coordinate convention:** top-left origin, pixel XYXY on the *stored video frame*, not on a resized YOLO tensor. Validate finite coordinates and `0 <= xMin < xMax <= width`, `0 <= yMin < yMax <= height`.
- **Ordering:** frame index increasing, then deterministic per-frame detection order (e.g. descending confidence with documented ties).
- **Timestamps:** derive from verified source timestamps where available; disclose when using nominal `frame_index / fps` approximations. Never fabricate GPS or capture time.
- **Counts:** frame-level boxes are **not** unique physical objects, breeding sites, or confirmed mosquito activity.
- **Empty results:** successful frame with zero detections is valid.
- **Report:** source SHA-256, source format/codec, dimensions, FPS, frame counts, model/checkpoint/class-map identifiers, inference settings, timing method, hardware/device, output file hashes, QA status, errors.
- **Privacy:** do not commit raw videos, private images, model checkpoints, secrets, or sensitive geolocation artifacts.

## 6. Output video and frame accounting

- Preserve source dimensions and frame order; never stretch to a different aspect ratio without explicitly recording that transformation.
- Annotated output must display class name and confidence legibly, including at image edges.
- Target H.264 MP4 for portable playback, but **do not assume** Ultralytics output codec; inspect actual video after saving and transcode only when needed.
- Verify all frames sequentially decode, compare source/output frame count and FPS, and check at least the start/middle/end visually.
- Record the distinction between **inference FPS**, **decode + inference throughput**, and **full workflow throughput including encoding and report writing**. Do not mix these numbers.

## 7. Existing evidence — not a test of this new runner

The previously executed **Step 191B/191C** used an application-managed, OpenCV-based frame loop. It successfully processed a **converted** 640 × 480 MJPEG AVI (341 frames at 60 FPS), observing:

| Measurement | Observed result |
| --- | ---: |
| Frames processed | 341 / 341 |
| CPU effective throughput (decode + inference, excluding output encoding) | 28.72 FPS |
| Processing time | 11.87 seconds |
| Mean inference time | 33.21 ms/frame |
| Frame-level prediction boxes | 447 |
| Annotated H.264 MP4 | 341 / 341 frames decoded; manual playback PASS |

Human screenshot review flagged a **likely vegetation/soil false positive at frame 0340** and an **uncertain large breeding-risk region at frame 0227**. Precision/recall/mAP remain unverified.

**Important:** This AVI was converted from existing MP4 footage — **not** recorded by the proposed RunCam/Mini DVR hardware. Direct-video YOLO performance must be benchmarked **again** once the new implementation exists. Do not transfer the numbers above to the new implementation without testing.

## 8. Compatibility with existing FastAPI V1

The locally tested image service has a separate experimental contract:

| Endpoint | Contract |
| --- | --- |
| `POST /v1/infer` | Bearer-authenticated multipart JPEG/PNG + UUID `requestId` |
| `GET /v1/model` | Authenticated loaded-model metadata |
| `GET /health` | Model readiness |

Image responses use `STORED_PIXEL_XYXY` and retained YOLO confidence scores; backend application thresholds are managed separately. **No video-upload endpoint is defined by this design.** Any new endpoint, backend extraction responsibility, or changed input schema requires coordinated contract approval.

## 9. Verification and acceptance plan

| Test | Expected evidence | Status |
| --- | --- | --- |
| Unit test: input path / format validation | invalid/missing file errors and clean exits | PENDING |
| Unit test: model hash / class-map guard | mismatch refused before inference | PENDING |
| Direct-video smoke test on safe local MP4 | annotated output + report; no saved intermediate input frames | PENDING |
| Direct-video test on converted AVI | full frame accounting, codec, runtime and coordinates | PENDING |
| Negative tests: empty/corrupted/unsupported video | error report, no false PASS | PENDING |
| H.264 MP4 playback check | independent full sequential decoding + manual visual QA | PENDING |
| Ground-truth evaluation | precision, recall, mAP and threshold study with Sarvathan | PENDING |
| Real RunCam/DVR recording | ground recording, source file hash, codec verification and benchmark | PENDING |
| ASP.NET integration | approved input/output contract tests with Thikal | PENDING |

A test passes **only with saved evidence**. No new training or checkpoint replacement is authorized by this design.

## 10. Ownership, approvals and next steps

- **Kayal / AI/ML:** implement direct-video runner on a focused branch; record results, source hashes, and limitations.
- **Sarvathan / AI/ML:** prepare independently annotated ground truth and confidence/precision/recall/mAP evaluation.
- **Thikal / Software:** coordinate integration boundaries while preserving the current image API.
- **Hardware Team:** verify RunCam/DVR voltage, wiring and recording compatibility before controlled ground capture.
- **Abi / Team Leader:** approve material workflow/contract changes and any model training, checkpoint replacement or production use.

**Next code task:** implement and locally verify the direct-video runner **without app-level OpenCV frame export**, on a separate PR after this documentation review.
