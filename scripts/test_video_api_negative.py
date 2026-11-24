
# ============================================================
# AEROGUARD PHASE 2 - STEP 10D
# EXPERIMENTAL VIDEO API NEGATIVE TESTS
# No model training or modification
# ============================================================

import os
import json
import requests
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

BASE = "http://127.0.0.1:8011"

INFER = BASE + "/experimental/v1/video/infer"

KEY = os.getenv("AEROGUARD_VIDEO_API_KEY")

assert KEY, "API key missing in PowerShell session"

HEADERS = {
    "Authorization": f"Bearer {KEY}"
}

OUT = Path("artifacts") / (
    "api_negative_qa_" + uuid4().hex[:8]
)

OUT.mkdir(parents=True, exist_ok=False)

results = []

print("AEROGUARD STEP 10D - NEGATIVE API QA")
print("=" * 65)


def check(name, expected, request):

    try:
        response = request()

        actual = response.status_code

        passed = actual == expected

        result = {
            "test": name,
            "expected_status": expected,
            "actual_status": actual,
            "result": "PASS" if passed else "FAIL"
        }

    except requests.RequestException as exc:

        result = {
            "test": name,
            "expected_status": expected,
            "actual_status": None,
            "result": "ERROR",
            "error_type": type(exc).__name__
        }

    results.append(result)

    print(
        f"{name}: {result['result']} | "
        f"Expected {expected} | "
        f"Actual {result['actual_status']}"
    )


def upload(filename, content, mime, headers):

    return requests.post(
        INFER,
        headers=headers,
        files={
            "video": (
                filename,
                content,
                mime
            )
        },
        timeout=120
    )


# ------------------------------------------------------------
# TEST 1 - No authentication
# ------------------------------------------------------------

check(
    "01 Missing authentication",
    401,
    lambda: upload(
        "sample.avi",
        b"invalid test data",
        "video/x-msvideo",
        {}
    )
)


# ------------------------------------------------------------
# TEST 2 - Incorrect API key
# ------------------------------------------------------------

check(
    "02 Incorrect API key",
    401,
    lambda: upload(
        "sample.avi",
        b"invalid test data",
        "video/x-msvideo",
        {
            "Authorization":
                "Bearer deliberately-invalid-key"
        }
    )
)


# ------------------------------------------------------------
# TEST 3 - Unsupported extension
# ------------------------------------------------------------

check(
    "03 Unsupported file extension",
    415,
    lambda: upload(
        "sample.txt",
        b"not a video",
        "text/plain",
        HEADERS
    )
)


# ------------------------------------------------------------
# TEST 4 - Empty AVI
# ------------------------------------------------------------

check(
    "04 Empty AVI upload",
    400,
    lambda: upload(
        "empty.avi",
        b"",
        "video/x-msvideo",
        HEADERS
    )
)


# ------------------------------------------------------------
# TEST 5 - Invalid AVI signature
# ------------------------------------------------------------

check(
    "05 Invalid AVI container",
    415,
    lambda: upload(
        "fake.avi",
        b"This is not a real AVI video",
        "video/x-msvideo",
        HEADERS
    )
)


# ------------------------------------------------------------
# TEST 6 - Invalid MP4 signature
# ------------------------------------------------------------

check(
    "06 Invalid MP4 container",
    415,
    lambda: upload(
        "fake.mp4",
        b"This is not a real MP4 video",
        "video/mp4",
        HEADERS
    )
)


# ------------------------------------------------------------
# TEST 7 - Missing upload field
# ------------------------------------------------------------

check(
    "07 Missing video field",
    422,
    lambda: requests.post(
        INFER,
        headers=HEADERS,
        data={"unused": "test"},
        timeout=30
    )
)


# ------------------------------------------------------------
# TEST 8 - Unknown job ID
# ------------------------------------------------------------

unknown_job = uuid4().hex

check(
    "08 Unknown job ID",
    404,
    lambda: requests.get(
        BASE
        + "/experimental/v1/video/jobs/"
        + unknown_job
        + "/files/video",
        headers=HEADERS,
        timeout=30
    )
)


# ------------------------------------------------------------
# TEST 9 - Invalid job ID
# ------------------------------------------------------------

check(
    "09 Invalid job ID",
    404,
    lambda: requests.get(
        BASE
        + "/experimental/v1/video/jobs/"
        + "invalid-job/files/video",
        headers=HEADERS,
        timeout=30
    )
)


# ------------------------------------------------------------
# TEST 10 - Unsupported download type
# ------------------------------------------------------------

KNOWN_JOB = "840c855a099d401697226f9784a5bb3f"

check(
    "10 Unsupported download type",
    404,
    lambda: requests.get(
        BASE
        + "/experimental/v1/video/jobs/"
        + KNOWN_JOB
        + "/files/unknown",
        headers=HEADERS,
        timeout=30
    )
)


# ------------------------------------------------------------
# TEST 11 - Unauthorized report download
# ------------------------------------------------------------

check(
    "11 Unauthorized report download",
    401,
    lambda: requests.get(
        BASE
        + "/experimental/v1/video/jobs/"
        + KNOWN_JOB
        + "/files/report",
        timeout=30
    )
)


# ------------------------------------------------------------
# TEST 12 - Service remains healthy
# ------------------------------------------------------------

check(
    "12 Health after invalid requests",
    200,
    lambda: requests.get(
        BASE + "/experimental/health",
        timeout=30
    )
)


# ------------------------------------------------------------
# FINAL REPORT
# ------------------------------------------------------------

passed = sum(
    item["result"] == "PASS"
    for item in results
)

failed = len(results) - passed

report = {
    "project": "AeroGuard Phase 2",
    "step": "10D",
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "service": "Experimental Video API",
    "total_tests": len(results),
    "passed": passed,
    "failed_or_error": failed,
    "results": results,
    "model_accuracy": "NOT_VALIDATED",
    "remaining_tests": [
        "Valid MP4 inference",
        "Corrupt video with valid container signature",
        "Upload size limit",
        "Concurrent request handling",
        "Failed-job artifact access",
        "Storage cleanup and retention",
        "Timeout handling"
    ]
}

REPORT = OUT / "negative_api_qa.json"

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("STEP 10D - FINAL RESULTS")
print("=" * 65)

print("Total tests:", len(results))
print("Passed:", passed)
print("Failed or error:", failed)
print("Evidence:", REPORT.resolve())

if failed == 0:
    print("\nSTEP 10D BASIC NEGATIVE TESTS PASS")
else:
    print("\nSTEP 10D REVIEW REQUIRED")
    raise SystemExit(1)
