
# ============================================================
# AEROGUARD PHASE 2
# Portable AVI / MP4 Output Verification
# Experimental YOLO11n Exp05
# No application-level OpenCV frame extraction
# ============================================================

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg


FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


# ------------------------------------------------------------
# 1. SHA256 VERIFICATION
# ------------------------------------------------------------

def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ------------------------------------------------------------
# 2. VIDEO METADATA
# ------------------------------------------------------------

def video_info(path):

    result = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-i", str(path)
        ],
        capture_output=True,
        text=True
    )

    lines = [
        line
        for line in result.stderr.splitlines()
        if "Stream #" in line
        and "Video:" in line
    ]

    if not lines:
        raise RuntimeError(
            f"No readable video stream: {path}"
        )

    line = lines[0]

    codec = re.search(
        r"Video:\s*([a-zA-Z0-9_]+)",
        line
    )

    size = re.search(
        r"(?<!\d)(\d{2,5})x(\d{2,5})(?!\d)",
        line
    )

    fps = re.search(
        r"(\d+(?:\.\d+)?) fps\b",
        line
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


# ------------------------------------------------------------
# 3. COMPLETE VIDEO DECODING
# ------------------------------------------------------------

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
        r"(?m)^frame=\s*(\d+)\s*$",
        result.stdout
    )

    if not frames:
        raise RuntimeError(
            "Decoded frame count unavailable"
        )

    return int(frames[-1])


# ------------------------------------------------------------
# 4. DIMENSION AND FPS COMPARISON
# ------------------------------------------------------------

def verify_dimensions_and_fps(
    reference,
    candidate,
    label
):

    if (
        reference["width"] != candidate["width"]
        or reference["height"] != candidate["height"]
    ):

        raise RuntimeError(
            f"{label} resolution mismatch"
        )

    if abs(
        reference["fps"] - candidate["fps"]
    ) > 0.1:

        raise RuntimeError(
            f"{label} FPS mismatch"
        )


# ------------------------------------------------------------
# 5. MAIN PROGRAM
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "AeroGuard AVI/MP4 "
            "annotated video verification"
        )
    )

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

    if args.expected_frames <= 0:

        parser.error(
            "Expected frames must be positive"
        )

    source = args.source.resolve()

    run_dir = args.run_dir.resolve()

    output_mp4 = (
        run_dir / "Annotated_H264.mp4"
    )

    report_path = (
        run_dir / "video_validation.json"
    )

    inference_report = (
        run_dir / "report.json"
    )

    if not source.is_file():
        raise FileNotFoundError(
            "Source video missing"
        )

    if not run_dir.is_dir():
        raise FileNotFoundError(
            "Inference output folder missing"
        )

    if not inference_report.is_file():
        raise FileNotFoundError(
            "Inference report missing"
        )

    if output_mp4.exists():

        raise RuntimeError(
            "Output MP4 already exists. "
            "Existing evidence will not be overwritten."
        )

    if report_path.exists():

        raise RuntimeError(
            "Validation report already exists"
        )

    # --------------------------------------------------------
    # 6. READ ACTUAL YOLO OUTPUT FILENAME
    # --------------------------------------------------------

    previous = json.loads(
        inference_report.read_text(
            encoding="utf-8"
        )
    )

    output_names = previous.get(
        "annotated_videos",
        []
    )

    if (
        not isinstance(output_names, list)
        or len(output_names) != 1
    ):

        raise RuntimeError(
            "Expected exactly one annotated video"
        )

    output_name = output_names[0]

    if (
        not isinstance(output_name, str)
        or Path(output_name).name != output_name
    ):

        raise RuntimeError(
            "Invalid annotated output filename"
        )

    annotated_video = (
        run_dir / output_name
    ).resolve()

    if annotated_video.parent != run_dir:

        raise RuntimeError(
            "Invalid annotated output path"
        )

    if annotated_video == source:

        raise RuntimeError(
            "Annotated output cannot be source video"
        )

    if annotated_video == output_mp4:

        raise RuntimeError(
            "Input and final output paths overlap"
        )

    if not annotated_video.is_file():

        raise FileNotFoundError(
            f"Annotated video missing: {annotated_video}"
        )

    if annotated_video.suffix.lower() not in (
        ".avi",
        ".mp4",
        ".mkv"
    ):

        raise RuntimeError(
            "Unsupported annotated output format"
        )

    # --------------------------------------------------------
    # 7. SOURCE AND OUTPUT INTEGRITY
    # --------------------------------------------------------

    source_hash = sha256(source)

    annotated_hash = sha256(
        annotated_video
    )

    if source_hash != previous[
        "source_video_sha256"
    ]:

        raise RuntimeError(
            "Source video SHA256 mismatch"
        )

    if previous[
        "frames_processed"
    ] != args.expected_frames:

        raise RuntimeError(
            "Inference report frame count mismatch"
        )

    print("=" * 65)
    print("AEROGUARD VIDEO OUTPUT VERIFICATION")
    print("=" * 65)

    print("Source:", source.name)

    print(
        "Actual YOLO output:",
        annotated_video.name
    )

    print("Source SHA256: VERIFIED")

    # --------------------------------------------------------
    # 8. VERIFY VIDEO METADATA AND FRAME COUNTS
    # --------------------------------------------------------

    source_info = video_info(source)

    annotated_info = video_info(
        annotated_video
    )

    source_frames = decode_count(source)

    annotated_frames = decode_count(
        annotated_video
    )

    if source_frames != args.expected_frames:

        raise RuntimeError(
            f"Source frame count mismatch: "
            f"{source_frames}/{args.expected_frames}"
        )

    if annotated_frames != args.expected_frames:

        raise RuntimeError(
            f"Annotated frame count mismatch: "
            f"{annotated_frames}/{args.expected_frames}"
        )

    verify_dimensions_and_fps(
        source_info,
        annotated_info,
        "Annotated video"
    )

    print("Source codec:", source_info["codec"])

    print(
        "Annotated codec:",
        annotated_info["codec"]
    )

    print("Source frames:", source_frames)

    print(
        "Annotated frames:",
        annotated_frames
    )

    print(
        "Source resolution:",
        source_info["width"],
        "x",
        source_info["height"]
    )

    print("Source FPS:", source_info["fps"])

    # --------------------------------------------------------
    # 9. GENERATE H264 MP4
    # --------------------------------------------------------

    print("\nConverting to H264 MP4...")

    command = [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-xerror",
        "-n",
        "-i", str(annotated_video),
        "-map", "0:v:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-fps_mode", "passthrough",
        "-movflags", "+faststart",
        str(output_mp4)
    ]

    subprocess.run(
        command,
        check=True
    )

    if not output_mp4.is_file():

        raise RuntimeError(
            "Final MP4 was not generated"
        )

    # --------------------------------------------------------
    # 10. FINAL MP4 VERIFICATION
    # --------------------------------------------------------

    mp4_info = video_info(output_mp4)

    mp4_frames = decode_count(output_mp4)

    if mp4_info["codec"] != "h264":

        raise RuntimeError(
            "Final output codec is not H264"
        )

    if mp4_frames != args.expected_frames:

        raise RuntimeError(
            f"Final MP4 frame mismatch: "
            f"{mp4_frames}/{args.expected_frames}"
        )

    verify_dimensions_and_fps(
        source_info,
        mp4_info,
        "Final MP4"
    )

    if sha256(source) != source_hash:

        raise RuntimeError(
            "Original source video changed"
        )

    if sha256(
        annotated_video
    ) != annotated_hash:

        raise RuntimeError(
            "Annotated video changed"
        )

    # --------------------------------------------------------
    # 11. SAVE VALIDATION JSON
    # --------------------------------------------------------

    report = {

        "project": "AeroGuard Phase 2",

        "model": "Experimental Exp05",

        "status":
            "DECODE_VERIFIED_PLAYBACK_PENDING",

        "source_filename": source.name,

        "annotated_filename":
            annotated_video.name,

        "source_sha256": source_hash,

        "annotated_video_sha256":
            annotated_hash,

        "h264_mp4_sha256":
            sha256(output_mp4),

        "source": source_info,

        "annotated_video":
            annotated_info,

        "h264_mp4": mp4_info,

        "source_frames": source_frames,

        "annotated_frames":
            annotated_frames,

        "h264_frames": mp4_frames,

        "audio_retained": False,

        "manual_playback": "PENDING",

        "model_accuracy": "NOT_VERIFIED",

        "original_modified": False
    }

    with report_path.open(
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2
        )

    # --------------------------------------------------------
    # 12. FINAL RESULT
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("VIDEO VERIFICATION PASS")

    print("=" * 65)

    print("Source frames:", source_frames)

    print(
        "Annotated frames:",
        annotated_frames
    )

    print("Final MP4 frames:", mp4_frames)

    print("Output codec:", mp4_info["codec"])

    print(
        "Output resolution:",
        mp4_info["width"],
        "x",
        mp4_info["height"]
    )

    print("Output FPS:", mp4_info["fps"])

    print("Output:", output_mp4)

    print("Validation JSON:", report_path)

    print("Original video: UNCHANGED")

    print("Annotated input: UNCHANGED")

    print("Manual playback: PENDING")

    print("Model accuracy: NOT VERIFIED")

    print("\nSTEP 10E VIDEO VERIFICATION PASS")


if __name__ == "__main__":
    main()
