
# AeroGuard Phase 2
# Portable annotated-video verification
# No application-level OpenCV frame extraction

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def video_info(path):
    result = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-i",
            str(path)
        ],
        capture_output=True,
        text=True
    )

    lines = [
        line for line in result.stderr.splitlines()
        if "Stream #" in line and "Video:" in line
    ]

    if not lines:
        raise RuntimeError(
            f"No readable video stream: {path}"
        )

    line = lines[0]

    codec = re.search(
        r"Video:\s*([a-zA-Z0-9_]+)", line
    )

    size = re.search(
        r"(?<!\d)(\d{2,5})x(\d{2,5})(?!\d)",
        line
    )

    fps = re.search(
        r"(\d+(?:\.\d+)?) fps\b", line
    )

    if not codec or not size or not fps:
        raise RuntimeError(
            f"Video metadata unavailable: {path}"
        )

    return {
        "codec": codec.group(1).lower(),
        "width": int(size.group(1)),
        "height": int(size.group(2)),
        "fps": float(fps.group(1))
    }


def decode_count(path):
    result = subprocess.run(
        [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-xerror",
            "-i", str(path),
            "-map", "0:v:0",
            "-an",
            "-fps_mode", "passthrough",
            "-nostats",
            "-progress", "pipe:1",
            "-f", "null",
            "-"
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Video decoding failed: "
            + result.stderr[-1000:]
        )

    frames = re.findall(
        r"(?m)^frame=(\d+)\s*$",
        result.stdout
    )

    if not frames:
        raise RuntimeError(
            "Decoded frame count unavailable"
        )

    return int(frames[-1])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path
    )

    parser.add_argument(
        "--expected-frames",
        required=True,
        type=int
    )

    args = parser.parse_args()

    source = args.source.resolve()
    run_dir = args.run_dir.resolve()

    annotated_avi = run_dir / source.name

    output_mp4 = (
        run_dir / "Annotated_H264.mp4"
    )

    report_path = (
        run_dir / "video_validation.json"
    )

    inference_report = (
        run_dir / "report.json"
    )

    for path in [
        source,
        annotated_avi,
        inference_report
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    if args.expected_frames <= 0:
        parser.error("Expected frames must be positive")

    if output_mp4.exists() or report_path.exists():
        raise RuntimeError(
            "Existing outputs must not be overwritten"
        )

    previous = json.loads(
        inference_report.read_text(
            encoding="utf-8"
        )
    )

    source_hash = sha256(source)
    annotated_hash = sha256(annotated_avi)

    if source_hash != previous["source_video_sha256"]:
        raise RuntimeError(
            "Source video SHA256 mismatch"
        )

    if previous["frames_processed"] != args.expected_frames:
        raise RuntimeError(
            "Inference report frame count mismatch"
        )

    print("AEROGUARD VIDEO OUTPUT VERIFICATION")
    print("=" * 60)

    source_info = video_info(source)
    annotated_info = video_info(annotated_avi)

    source_frames = decode_count(source)
    annotated_frames = decode_count(annotated_avi)

    if source_frames != args.expected_frames:
        raise RuntimeError(
            "Source frame count mismatch"
        )

    if annotated_frames != args.expected_frames:
        raise RuntimeError(
            "Annotated AVI frame count mismatch"
        )

    if (
        source_info["width"] != annotated_info["width"]
        or source_info["height"] != annotated_info["height"]
        or abs(
            source_info["fps"] - annotated_info["fps"]
        ) > 0.1
    ):
        raise RuntimeError(
            "Annotated AVI dimensions/FPS mismatch"
        )

    print("Source codec:", source_info["codec"])
    print("Annotated codec:", annotated_info["codec"])
    print("Frames:", annotated_frames)

    print("\nConverting to H264 MP4...")

    subprocess.run(
        [
            FFMPEG,
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-n",
            "-i", str(annotated_avi),
            "-map", "0:v:0",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_mp4)
        ],
        check=True
    )

    mp4_info = video_info(output_mp4)
    mp4_frames = decode_count(output_mp4)

    if mp4_info["codec"] != "h264":
        raise RuntimeError("Output codec is not H264")

    if mp4_frames != args.expected_frames:
        raise RuntimeError("MP4 frame count mismatch")

    if (
        mp4_info["width"] != source_info["width"]
        or mp4_info["height"] != source_info["height"]
        or abs(mp4_info["fps"] - source_info["fps"]) > 0.1
    ):
        raise RuntimeError(
            "MP4 resolution/FPS mismatch"
        )

    if sha256(source) != source_hash:
        raise RuntimeError("Source video changed")

    if sha256(annotated_avi) != annotated_hash:
        raise RuntimeError("Annotated AVI changed")

    report = {
        "project": "AeroGuard Phase 2",
        "model": "Experimental Exp05",
        "status": "DECODE_VERIFIED_PLAYBACK_PENDING",
        "source_sha256": source_hash,
        "annotated_avi_sha256": annotated_hash,
        "h264_mp4_sha256": sha256(output_mp4),
        "source": source_info,
        "annotated_avi": annotated_info,
        "h264_mp4": mp4_info,
        "source_frames": source_frames,
        "annotated_frames": annotated_frames,
        "h264_frames": mp4_frames,
        "manual_playback": "PENDING",
        "model_accuracy": "NOT_VERIFIED",
        "original_modified": False,
        "model_modified": False
    }

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nSTEP 8B TECHNICAL PASS")
    print("Frames:", mp4_frames)
    print("Output codec:", mp4_info["codec"])
    print("Output resolution:",
          mp4_info["width"], "x", mp4_info["height"])
    print("Output:", output_mp4)
    print("Validation JSON:", report_path)
    print("Manual playback: PENDING")


if __name__ == "__main__":
    main()
