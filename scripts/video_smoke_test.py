
# AeroGuard Phase 2
# Direct Video YOLO Inference - Experimental Exp05
# No application-level OpenCV frame extraction

import argparse
import csv
import hashlib
import json
import time
import uuid
from pathlib import Path
from collections import Counter

from ultralytics import YOLO
import ultralytics


EXPECTED_MODEL_SHA = (
    "d9502908fd0eb73a61286692666dc04"
    "293c5802fbe9ed864485938d380ede390"
)

EXPECTED_CLASSES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    parser = argparse.ArgumentParser(
        description="AeroGuard Experimental Direct Video YOLO"
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input AVI or MP4 video"
    )

    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Experimental Exp05 checkpoint"
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts")
    )

    parser.add_argument(
        "--expected-frames",
        type=int,
        default=None
    )

    args = parser.parse_args()

    video = args.input.expanduser().resolve()
    weights = args.model.expanduser().resolve()
    output_root = args.output_root.resolve()

    if not video.is_file():
        parser.error("Input video not found")

    if video.suffix.lower() not in (".avi", ".mp4"):
        parser.error("Only AVI and MP4 are supported")

    if not weights.is_file():
        parser.error("Model checkpoint not found")

    if args.expected_frames is not None:
        if args.expected_frames <= 0:
            parser.error("Expected frames must be positive")

    source_sha = sha256_file(video)
    model_sha = sha256_file(weights)

    if model_sha != EXPECTED_MODEL_SHA:
        raise RuntimeError(
            "Exp05 model SHA256 mismatch"
        )

    model = YOLO(str(weights))

    classes = [
        str(model.names[i])
        for i in range(len(model.names))
    ]

    if classes != EXPECTED_CLASSES:
        raise RuntimeError(
            "Unexpected model class mapping"
        )

    run_name = "video_" + uuid.uuid4().hex[:8]

    output = output_root / run_name

    # Unique run ID means old evidence is not overwritten.
    if output.exists():
        raise RuntimeError("Output folder already exists")

    output.mkdir(parents=True, exist_ok=False)

    detection_csv = output / "detections.csv"

    counts = Counter()

    frame_count = 0
    detection_count = 0
    frames_with_detections = 0

    print("=" * 60)
    print("AEROGUARD DIRECT VIDEO YOLO")
    print("=" * 60)
    print("Model: Experimental Exp05")
    print("Video:", video.name)
    print("Device: CPU")
    print("Output:", output)
    print("Ultralytics:", ultralytics.__version__)

    start = time.perf_counter()

    with detection_csv.open(
        "x",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "frame_index",
            "class_id",
            "class_name",
            "confidence",
            "xMin",
            "yMin",
            "xMax",
            "yMax"
        ])

        # Direct video-source inference.
        # YOLO internally decodes frames.
        results = model.predict(
            source=str(video),
            stream=True,
            save=True,
            save_frames=False,
            project=str(output_root),
            name=run_name,
            exist_ok=True,
            imgsz=512,
            conf=0.25,
            iou=0.70,
            max_det=300,
            vid_stride=1,
            device="cpu",
            verbose=False
        )

        for result in results:

            frame_boxes = 0

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls.item())

                    if class_id not in range(
                        len(EXPECTED_CLASSES)
                    ):
                        raise RuntimeError(
                            "Unexpected class ID"
                        )

                    confidence = float(
                        box.conf.item()
                    )

                    x1, y1, x2, y2 = (
                        box.xyxy[0].tolist()
                    )

                    writer.writerow([
                        frame_count,
                        class_id,
                        EXPECTED_CLASSES[class_id],
                        confidence,
                        x1,
                        y1,
                        x2,
                        y2
                    ])

                    counts[
                        EXPECTED_CLASSES[class_id]
                    ] += 1

                    detection_count += 1
                    frame_boxes += 1

            if frame_boxes > 0:
                frames_with_detections += 1

            frame_count += 1

            if frame_count % 50 == 0:
                print(
                    f"Processed {frame_count} frames"
                )

    seconds = time.perf_counter() - start

    if frame_count == 0:
        raise RuntimeError(
            "No frames processed"
        )

    if args.expected_frames is not None:
        if frame_count != args.expected_frames:
            raise RuntimeError(
                f"Frame mismatch: {frame_count}/"
                f"{args.expected_frames}"
            )

    if sha256_file(video) != source_sha:
        raise RuntimeError(
            "Original video changed"
        )

    if sha256_file(weights) != model_sha:
        raise RuntimeError(
            "Checkpoint changed"
        )

    annotated_videos = [
        path
        for path in output.iterdir()
        if path.is_file()
        and path.suffix.lower() in (
            ".avi", ".mp4", ".mkv"
        )
    ]

    if not annotated_videos:
        raise RuntimeError(
            "Annotated output video missing"
        )

    report = {
        "project": "AeroGuard Phase 2",
        "workflow": "Direct Video YOLO",
        "status": "TECHNICAL_SMOKE_TEST_PASS",
        "model": "Experimental Exp05",
        "model_sha256": model_sha,
        "source_video_sha256": source_sha,
        "ultralytics_version": ultralytics.__version__,
        "device": "cpu",
        "imgsz": 512,
        "conf": 0.25,
        "iou": 0.70,
        "frames_processed": frame_count,
        "frames_with_detections":
            frames_with_detections,
        "frame_level_detections":
            detection_count,
        "class_counts": {
            name: counts[name]
            for name in EXPECTED_CLASSES
        },
        "processing_seconds_including_saving":
            seconds,
        "effective_fps_including_saving":
            frame_count / seconds,
        "annotated_videos": [
            path.name
            for path in annotated_videos
        ],
        "output_codec": "PENDING_VERIFICATION",
        "manual_playback": "PENDING",
        "model_accuracy": "NOT_VALIDATED",
        "original_video_modified": False,
        "model_modified": False
    }

    report_file = output / "report.json"

    report_file.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nDIRECT VIDEO TEST PASS")
    print("Frames:", frame_count)
    print("Detections:", detection_count)
    print("Processing seconds:", round(seconds, 2))
    print("Effective FPS:", round(
        frame_count / seconds, 2
    ))
    print("Annotated videos:", annotated_videos)
    print("Detection CSV:", detection_csv)
    print("Report:", report_file)
    print("Playback verification: PENDING")


if __name__ == "__main__":
    main()
