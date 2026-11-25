
# ============================================================
# AEROGUARD PHASE 2 - STEP 10F
# EXPERIMENTAL VIDEO API ROBUSTNESS TEST
# Local service only - No model modification
# ============================================================

import os
import json
import time
import argparse
import requests

from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:8011"

INFER = BASE + "/experimental/v1/video/infer"

KEY = os.getenv("AEROGUARD_VIDEO_API_KEY")

assert KEY, "API key missing"

HEADERS = {
    "Authorization": f"Bearer {KEY}"
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--input",
    required=True,
    type=Path
)

args = parser.parse_args()

VIDEO = args.input.resolve()

assert VIDEO.is_file(), "Test video missing"

JOBS = Path("artifacts/video_api")

OUT = Path("artifacts") / (
    "api_robustness_" + uuid4().hex[:8]
)

OUT.mkdir(parents=True, exist_ok=False)

results = []


def job_ids():

    if not JOBS.exists():
        return set()

    return {
        p.name
        for p in JOBS.iterdir()
        if p.is_dir()
    }


def record(name, passed, actual):

    result = {
        "test": name,
        "status": (
            "PASS" if passed else "REVIEW_REQUIRED"
        ),
        "actual": actual
    }

    results.append(result)

    print(
        name,
        ":",
        result["status"],
        "|",
        actual
    )


print("=" * 65)
print("AEROGUARD STEP 10F - API ROBUSTNESS")
print("=" * 65)

# ------------------------------------------------------------
# TEST 1 - Corrupted AVI with valid-looking header
# ------------------------------------------------------------

before = job_ids()

corrupt_avi = (
    b"RIFF"
    + b"\x04\x00\x00\x00"
    + b"AVI "
    + b"\x00" * 64
)

response = requests.post(
    INFER,
    headers=HEADERS,
    files={
        "video": (
            "corrupted.avi",
            corrupt_avi,
            "video/x-msvideo"
        )
    },
    timeout=1900
)

record(
    "01 Corrupted video rejected",
    response.status_code in (400, 415, 422, 500),
    response.status_code
)

print(
    "Note: HTTP 500 indicates a validation "
    "or error-classification improvement is needed."
)

# ------------------------------------------------------------
# TEST 2 - Failed-job artifact protection
# ------------------------------------------------------------

failed_jobs = job_ids() - before

print("\nNew failed jobs:", len(failed_jobs))

if not failed_jobs:

    results.append({
        "test": "02 Failed job artifact protection",
        "status": "NOT_APPLICABLE",
        "actual": "No persisted job directory"
    })

else:

    for job_id in sorted(failed_jobs):

        for kind in (
            "video",
            "detections",
            "report",
            "validation"
        ):

            route = (
                BASE
                + "/experimental/v1/video/jobs/"
                + job_id
                + "/files/"
                + kind
            )

            with requests.get(
                route,
                headers=HEADERS,
                timeout=30,
                stream=True
            ) as response:

                record(
                    f"02 Failed job {kind} protection",
                    response.status_code == 404,
                    response.status_code
                )

# ------------------------------------------------------------
# TEST 3 - Concurrent request handling
# ------------------------------------------------------------

def valid_upload():

    mime = (
        "video/x-msvideo"
        if VIDEO.suffix.lower() == ".avi"
        else "video/mp4"
    )

    with VIDEO.open("rb") as file:

        return requests.post(
            INFER,
            headers=HEADERS,
            files={
                "video": (
                    VIDEO.name,
                    file,
                    mime
                )
            },
            timeout=1900
        )


before = job_ids()

print("\nStarting controlled concurrency test...")

with ThreadPoolExecutor(max_workers=1) as pool:

    future = pool.submit(valid_upload)

    deadline = time.monotonic() + 30

    active_job_detected = False

    while time.monotonic() < deadline:

        if future.done():
            break

        if job_ids() - before:
            active_job_detected = True
            break

        time.sleep(0.1)

    if active_job_detected:

        second = requests.post(
            INFER,
            headers=HEADERS,
            files={
                "video": (
                    "second_request.avi",
                    corrupt_avi,
                    "video/x-msvideo"
                )
            },
            timeout=1900
        )

        record(
            "03 Concurrent request rejected",
            second.status_code == 429,
            second.status_code
        )

    else:

        results.append({
            "test": "03 Concurrent request rejected",
            "status": "INCONCLUSIVE",
            "actual": "Active job not observed"
        })

    first = future.result()

    first_ok = False

    if first.status_code == 200:

        payload = first.json()

        first_ok = (
            payload.get("status")
            == "COMPLETED_EXPERIMENTAL"
            and payload.get("framesProcessed") == 341
        )

    record(
        "04 First video job completed",
        first_ok,
        first.status_code
    )

# ------------------------------------------------------------
# TEST 4 - Service recovery
# ------------------------------------------------------------

health = requests.get(
    BASE + "/experimental/health",
    timeout=30
)

record(
    "05 Service healthy after tests",
    health.status_code == 200,
    health.status_code
)

# ------------------------------------------------------------
# FINAL REPORT
# ------------------------------------------------------------

passed = sum(
    r["status"] == "PASS"
    for r in results
)

review = sum(
    r["status"] == "REVIEW_REQUIRED"
    for r in results
)

other = len(results) - passed - review

report = {
    "project": "AeroGuard Phase 2",
    "step": "10F",
    "model": "Experimental Exp05",
    "tests": results,
    "passed": passed,
    "review_required": review,
    "inconclusive_or_not_applicable": other,
    "accuracy": "NOT_VALIDATED",
    "remaining_tests": [
        "Upload size boundary",
        "Request body size enforcement",
        "Timeout handling",
        "Storage cleanup and retention",
        "Multi-worker concurrency"
    ]
}

REPORT = OUT / "robustness_report.json"

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("STEP 10F FINAL RESULTS")
print("=" * 65)

print("Total checks:", len(results))
print("Passed:", passed)
print("Review required:", review)
print("Other:", other)

print("Evidence:", REPORT.resolve())

print("Model accuracy: NOT VALIDATED")

if review:

    print("\nSTEP 10F FIX REQUIRED")

elif other:

    print("\nSTEP 10F PARTIAL VERIFICATION")

else:

    print("\nSTEP 10F SELECTED CHECKS PASS")
