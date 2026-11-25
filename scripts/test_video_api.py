
# ============================================================
# AEROGUARD PHASE 2 - STEP 10C
# REAL FASTAPI VIDEO INFERENCE INTEGRATION TEST
# Experimental Exp05 - No model modification
# ============================================================

from pathlib import Path
from uuid import uuid4
import argparse
import requests
import os
import json
import csv
import hashlib
import time

BASE_URL = "http://127.0.0.1:8011"

HEALTH = BASE_URL + "/experimental/health"

INFER = BASE_URL + "/experimental/v1/video/infer"

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, type=Path)
parser.add_argument("--expected-frames", required=True, type=int)
args = parser.parse_args()

VIDEO = args.input.resolve()

API_KEY = os.getenv("AEROGUARD_VIDEO_API_KEY")

assert API_KEY, "API key missing in PowerShell session"
assert VIDEO.is_file(), "Input video missing"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}"
}

OUT = Path("artifacts") / (
    "api_test_" + uuid4().hex[:8]
)

OUT.mkdir(parents=True, exist_ok=False)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


print("AEROGUARD STEP 10C - REAL VIDEO API TEST")
print("=" * 65)

source_hash = sha256(VIDEO)

# ------------------------------------------------------------
# TEST 1 - HEALTH CHECK
# ------------------------------------------------------------

response = requests.get(
    HEALTH,
    timeout=15
)

assert response.status_code == 200

print("TEST 1 - Health endpoint: PASS")
print(response.json())


# ------------------------------------------------------------
# TEST 2 - UNAUTHORIZED REQUEST
# ------------------------------------------------------------

with VIDEO.open("rb") as f:

    response = requests.post(
        INFER,
        files={
            "video": (
                VIDEO.name,
                f,
                "video/x-msvideo"
            )
        },
        timeout=30
    )

assert response.status_code == 401, (
    f"Expected 401, got {response.status_code}"
)

print("\nTEST 2 - Unauthorized request: PASS")


# ------------------------------------------------------------
# TEST 3 - REAL AUTHENTICATED VIDEO UPLOAD
# ------------------------------------------------------------

print("\nTEST 3 - Starting real video inference")
print("Input:", VIDEO.name)

start = time.perf_counter()

mime = (
    "video/x-msvideo"
    if VIDEO.suffix.lower() == ".avi"
    else "video/mp4"
)

with VIDEO.open("rb") as f:

    response = requests.post(
        INFER,
        headers=HEADERS,
        files={
            "video": (
                VIDEO.name,
                f,
                mime
            )
        },
        timeout=1900
    )

api_seconds = time.perf_counter() - start

print("HTTP status:", response.status_code)

if response.status_code != 200:
    print(response.text)
    raise RuntimeError("Video inference API failed")

result = response.json()

assert result["status"] == "COMPLETED_EXPERIMENTAL"

assert result["framesProcessed"] == args.expected_frames

assert result["modelAccuracyValidated"] is False

print("Authenticated video upload: PASS")
print("Job ID:", result["jobId"])
print("Frames processed:", result["framesProcessed"])
print("Detection boxes:", result["frameLevelDetections"])
print("API processing seconds:", round(api_seconds, 2))

(OUT / "api_response.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)


# ------------------------------------------------------------
# TEST 4 - DOWNLOAD ALL RESULT FILES
# ------------------------------------------------------------

print("\nTEST 4 - Downloading result files")

FILES = {
    "video": "Annotated_H264.mp4",
    "detections": "detections.csv",
    "report": "report.json",
    "validation": "video_validation.json"
}

for kind, filename in FILES.items():

    route = result["download"][kind]

    expected_route = (
        "/experimental/v1/video/jobs/"
        + result["jobId"]
        + "/files/"
        + kind
    )

    assert route == expected_route

    destination = OUT / filename

    with requests.get(
        BASE_URL + route,
        headers=HEADERS,
        timeout=120,
        stream=True
    ) as response:

        assert response.status_code == 200

        with destination.open("xb") as f:

            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    f.write(chunk)

    assert destination.stat().st_size > 0

    print(
        filename,
        ": DOWNLOAD PASS",
        destination.stat().st_size,
        "bytes"
    )


# ------------------------------------------------------------
# TEST 5 - VERIFY REPORT AND DETECTION CSV
# ------------------------------------------------------------

report = json.loads(
    (OUT / "report.json").read_text(
        encoding="utf-8"
    )
)

validation = json.loads(
    (OUT / "video_validation.json").read_text(
        encoding="utf-8"
    )
)

with (OUT / "detections.csv").open(
    "r",
    encoding="utf-8-sig",
    newline=""
) as f:

    rows = list(csv.DictReader(f))

assert len(rows) == result["frameLevelDetections"]

assert report["frames_processed"] == args.expected_frames

assert report["source_video_sha256"] == source_hash

assert validation["source_sha256"] == source_hash

assert validation["h264_frames"] == args.expected_frames

assert validation["h264_mp4"]["codec"] == "h264"

assert sha256(
    OUT / "Annotated_H264.mp4"
) == validation["h264_mp4_sha256"]

assert sha256(VIDEO) == source_hash

print("\nTEST 5 - Evidence consistency: PASS")
print("CSV rows:", len(rows))
print("Verified MP4 frames:", validation["h264_frames"])
print("Output codec: H264")
print("Downloaded video SHA256: VERIFIED")
print("Original input SHA256: UNCHANGED")


# ------------------------------------------------------------
# TEST 6 - PROTECTED DOWNLOAD
# ------------------------------------------------------------

response = requests.get(
    BASE_URL + result["download"]["video"],
    timeout=15
)

assert response.status_code == 401

print("\nTEST 6 - Protected download: PASS")


# ------------------------------------------------------------
# FINAL TEST REPORT
# ------------------------------------------------------------

summary = {
    "status": "SIX_TESTS_PASS",
    "tests_passed": 6,
    "job_id": result["jobId"],
    "model": result["model"],
    "frames_processed": result["framesProcessed"],
    "frame_level_detections": len(rows),
    "api_processing_seconds": api_seconds,
    "download_integrity": "PASS",
    "manual_playback": "PENDING",
    "model_accuracy": "NOT_VALIDATED",
    "source_modified": False
}

(OUT / "api_test_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("STEP 10C - FINAL RESULTS")
print("=" * 65)
print("API integration tests: 6/6 PASS")
print("Frames:", result["framesProcessed"])
print("Detections:", len(rows))
print("API total seconds:", round(api_seconds, 2))
print("Evidence folder:", OUT.resolve())
print("Manual playback: PENDING")
print("Model accuracy: NOT VALIDATED")
print("\nSTEP 10C REAL VIDEO API TEST PASS")
