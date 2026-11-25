
# ============================================================
# AEROGUARD PHASE 2
# Experimental FastAPI Video Inference Service v0.2.0
# Direct AVI/MP4 YOLO Inference
# Corrupted Video Validation + Completed Job Protection
# Existing Image API Unchanged
# ============================================================

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Depends,
    HTTPException
)

from fastapi.responses import FileResponse

from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from pathlib import Path
from uuid import uuid4

import os
import sys
import json
import secrets
import subprocess
import threading
import re

import imageio_ffmpeg


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = ROOT / "scripts"

JOBS = ROOT / "artifacts" / "video_api"

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

MAX_UPLOAD = 100 * 1024 * 1024

LOCK = threading.Lock()

BEARER = HTTPBearer(auto_error=False)

FILES = {
    "video": "Annotated_H264.mp4",
    "detections": "detections.csv",
    "report": "report.json",
    "validation": "video_validation.json"
}


app = FastAPI(
    title="AeroGuard Experimental Video API",
    version="0.2.0",
    description=(
        "Local experimental AVI/MP4 inference. "
        "Exp05 model accuracy is not validated."
    )
)


# ------------------------------------------------------------
# 2. AUTHENTICATION
# ------------------------------------------------------------

def authenticate(
    credentials: HTTPAuthorizationCredentials = Depends(BEARER)
):

    expected = os.getenv(
        "AEROGUARD_VIDEO_API_KEY", ""
    )

    if not expected:

        raise HTTPException(
            status_code=503,
            detail="API credential not configured"
        )

    if (
        credentials is None
        or not secrets.compare_digest(
            credentials.credentials,
            expected
        )
    ):

        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={
                "WWW-Authenticate": "Bearer"
            }
        )


# ------------------------------------------------------------
# 3. MODEL CONFIGURATION
# ------------------------------------------------------------

def model_path():

    raw = os.getenv(
        "AEROGUARD_EXP05_MODEL_PATH", ""
    )

    if not raw:

        raise HTTPException(
            status_code=503,
            detail="Experimental model not configured"
        )

    path = Path(raw).resolve()

    if not path.is_file():

        raise HTTPException(
            status_code=503,
            detail="Experimental model unavailable"
        )

    return path


# ------------------------------------------------------------
# 4. RUN EXISTING PYTHON SCRIPTS
# ------------------------------------------------------------

def run_script(args):

    result = subprocess.run(
        [sys.executable, *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=900,
        check=False
    )

    if result.returncode != 0:

        raise RuntimeError(
            (result.stderr or result.stdout)[-2000:]
        )

    return result.stdout


# ------------------------------------------------------------
# 5. VIDEO CONTAINER VALIDATION
# ------------------------------------------------------------

def validate_container(path, suffix):

    with path.open("rb") as f:
        header = f.read(32)

    if suffix == ".avi":

        valid = (
            header[:4] == b"RIFF"
            and header[8:12] == b"AVI "
        )

    else:

        valid = (
            header[4:8] == b"ftyp"
        )

    if not valid:

        raise HTTPException(
            status_code=415,
            detail="Invalid video container"
        )


# ------------------------------------------------------------
# 6. FULL INPUT VIDEO VALIDATION
# ------------------------------------------------------------

def validate_video(path):

    try:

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
                "-progress", "pipe:1",
                "-nostats",
                "-f", "null",
                "-"
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False
        )

    except subprocess.TimeoutExpired:

        raise HTTPException(
            status_code=422,
            detail="Video validation time limit exceeded"
        )

    if result.returncode != 0:

        raise HTTPException(
            status_code=422,
            detail="Corrupted or unreadable video"
        )

    matches = re.findall(
        r"(?m)^frame=\s*(\d+)\s*$",
        result.stdout
    )

    if not matches:

        raise HTTPException(
            status_code=422,
            detail="Video frame count unavailable"
        )

    frame_count = int(matches[-1])

    if frame_count <= 0:

        raise HTTPException(
            status_code=422,
            detail="Video contains no readable frames"
        )

    return frame_count


# ------------------------------------------------------------
# 7. HEALTH ENDPOINT
# ------------------------------------------------------------

@app.get("/experimental/health")
def health():

    return {
        "service": "AeroGuard Experimental Video API",
        "version": "0.2.0",
        "status": "running",
        "model": "Exp05 - Experimental",
        "accuracy_validated": False
    }


# ------------------------------------------------------------
# 8. REAL VIDEO INFERENCE
# ------------------------------------------------------------

@app.post("/experimental/v1/video/infer")
def infer_video(
    video: UploadFile = File(...),
    _: None = Depends(authenticate)
):

    if not LOCK.acquire(blocking=False):

        raise HTTPException(
            status_code=429,
            detail="Another video job is running"
        )

    job_root = None

    try:

        suffix = Path(
            video.filename or ""
        ).suffix.lower()

        if suffix not in (".avi", ".mp4"):

            raise HTTPException(
                status_code=415,
                detail="Only AVI and MP4 supported"
            )

        weights = model_path()

        job_id = uuid4().hex

        job_root = JOBS / job_id

        job_root.mkdir(
            parents=True,
            exist_ok=False
        )

        input_video = job_root / (
            "upload" + suffix
        )

        total = 0

        # Save uploaded file with size enforcement.
        with input_video.open("xb") as output:

            while True:

                chunk = video.file.read(
                    1024 * 1024
                )

                if not chunk:
                    break

                total += len(chunk)

                if total > MAX_UPLOAD:

                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 100 MiB"
                    )

                output.write(chunk)

        if total == 0:

            raise HTTPException(
                status_code=400,
                detail="Empty video"
            )

        # Reject invalid and corrupted videos
        # before YOLO inference.
        validate_container(
            input_video,
            suffix
        )

        expected_frames = validate_video(
            input_video
        )

        output_root = job_root / "results"

        # Direct-video YOLO inference.
        run_script([
            str(SCRIPTS / "video_smoke_test.py"),
            "--input", str(input_video),
            "--model", str(weights),
            "--output-root", str(output_root),
            "--expected-frames", str(expected_frames)
        ])

        runs = [
            p for p in output_root.iterdir()
            if p.is_dir()
        ]

        if len(runs) != 1:

            raise RuntimeError(
                "Expected exactly one inference result"
            )

        run_dir = runs[0]

        inference_report = json.loads(
            (run_dir / "report.json").read_text(
                encoding="utf-8"
            )
        )

        if (
            inference_report["frames_processed"]
            != expected_frames
        ):

            raise RuntimeError(
                "Inference frame count mismatch"
            )

        # H.264 conversion and output verification.
        run_script([
            str(SCRIPTS / "verify_video_output.py"),
            "--source", str(input_video),
            "--run-dir", str(run_dir),
            "--expected-frames", str(expected_frames)
        ])

        validation = json.loads(
            (run_dir / "video_validation.json").read_text(
                encoding="utf-8"
            )
        )

        if validation["h264_frames"] != expected_frames:

            raise RuntimeError(
                "Output frame count mismatch"
            )

        if validation["h264_mp4"]["codec"] != "h264":

            raise RuntimeError(
                "Unexpected output video codec"
            )

        # Verify every required output exists.
        for filename in FILES.values():

            path = run_dir / filename

            if (
                not path.is_file()
                or path.stat().st_size == 0
            ):

                raise RuntimeError(
                    "Required output file missing"
                )

        # Completion marker is written ONLY after
        # inference and output verification succeed.
        completion = {
            "job_id": job_id,
            "status": "COMPLETED_EXPERIMENTAL",
            "run_directory": run_dir.name,
            "frames_processed": expected_frames,
            "model_accuracy_validated": False
        }

        temporary_marker = (
            job_root / "completed.tmp"
        )

        with temporary_marker.open(
            "x",
            encoding="utf-8"
        ) as f:

            json.dump(
                completion,
                f,
                indent=2
            )

        temporary_marker.rename(
            job_root / "completed.json"
        )

        return {
            "jobId": job_id,
            "status": "COMPLETED_EXPERIMENTAL",
            "model": "YOLO11n Exp05",
            "modelAccuracyValidated": False,

            "framesProcessed":
                expected_frames,

            "frameLevelDetections":
                inference_report[
                    "frame_level_detections"
                ],

            "download": {
                kind: (
                    f"/experimental/v1/video/jobs/"
                    f"{job_id}/files/{kind}"
                )
                for kind in FILES
            }
        }

    except HTTPException:

        raise

    except subprocess.TimeoutExpired:

        if job_root is not None:

            (job_root / "failure.txt").write_text(
                "Processing time limit exceeded",
                encoding="utf-8"
            )

        raise HTTPException(
            status_code=504,
            detail="Video processing timed out"
        )

    except Exception as exc:

        if job_root is not None:

            (job_root / "failure.txt").write_text(
                str(exc),
                encoding="utf-8"
            )

        raise HTTPException(
            status_code=500,
            detail=(
                "Video processing failed; "
                "inspect local logs"
            )
        )

    finally:

        try:
            video.file.close()
        finally:
            LOCK.release()


# ------------------------------------------------------------
# 9. PROTECTED RESULT DOWNLOAD
# ------------------------------------------------------------

@app.get(
    "/experimental/v1/video/jobs/{job_id}/files/{kind}"
)
def download_file(
    job_id: str,
    kind: str,
    _: None = Depends(authenticate)
):

    if not re.fullmatch(
        r"[0-9a-f]{32}", job_id
    ):

        raise HTTPException(
            status_code=404,
            detail="Job not found"
        )

    if kind not in FILES:

        raise HTTPException(
            status_code=404,
            detail="Unknown file type"
        )

    job_root = JOBS / job_id

    marker = job_root / "completed.json"

    # IMPORTANT BUG FIX:
    # Failed or incomplete jobs cannot expose files.
    if not marker.is_file():

        raise HTTPException(
            status_code=404,
            detail="Completed result unavailable"
        )

    try:

        completion = json.loads(
            marker.read_text(
                encoding="utf-8"
            )
        )

        if (
            completion["job_id"] != job_id
            or completion["status"]
            != "COMPLETED_EXPERIMENTAL"
        ):

            raise ValueError(
                "Invalid completion marker"
            )

        run_name = completion[
            "run_directory"
        ]

        if not re.fullmatch(
            r"video_[0-9a-f]{8}",
            run_name
        ):

            raise ValueError(
                "Invalid run directory"
            )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ):

        raise HTTPException(
            status_code=404,
            detail="Completed result unavailable"
        )

    result_root = (
        job_root / "results"
    ).resolve()

    run_dir = (
        result_root / run_name
    ).resolve()

    if run_dir.parent != result_root:

        raise HTTPException(
            status_code=404,
            detail="Invalid result directory"
        )

    path = (
        run_dir / FILES[kind]
    ).resolve()

    if (
        path.parent != run_dir
        or not path.is_file()
        or path.stat().st_size == 0
    ):

        raise HTTPException(
            status_code=404,
            detail="File unavailable"
        )

    return FileResponse(
        path,
        filename=FILES[kind]
    )
