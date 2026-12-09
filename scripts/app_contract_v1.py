
from contextlib import asynccontextmanager
from pathlib import Path
from io import BytesIO
from threading import Lock
import hashlib
import hmac
import json
import logging
import math
import os
import time
import uuid

import cv2
import numpy as np

from PIL import Image

# Preserve the original Pillow header decoder.
_OPEN_IMAGE_HEADER = Image.open
if _OPEN_IMAGE_HEADER.__module__ != 'PIL.Image':
    raise RuntimeError('Pillow decoder already patched')
from dotenv import load_dotenv

from fastapi import (
    FastAPI, UploadFile, File, Form,
    Header, Depends, Request
)
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("aeroguard.inference")

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_DET = 300
IMGSZ = 512

# Very low model-side filtering.
# This is NOT absolutely unfiltered inference.
CONF_FLOOR = 0.001
NMS_IOU = 0.70

EXPECTED_CLASSES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

MODEL = None
MODEL_SHA = None
MODEL_INFO = None
LOAD_ERROR = None

# Exp09 staging: optional Kayal inference profile (profiles.json + profile
# name). Both unset = the unchanged Exp05 behaviour above.
PROFILE_PATH = os.getenv("AEROGUARD_PROFILE_PATH", "")
PROFILE_NAME = os.getenv("AEROGUARD_PROFILE", "")
PROFILE = None

INFERENCE_LOCK = Lock()


def load_profile(checkpoint_sha, names):
    raw = Path(PROFILE_PATH).read_bytes()
    config = json.loads(raw)

    if config["checkpoint_sha256"].lower() != checkpoint_sha.lower():
        raise RuntimeError("Profile belongs to another checkpoint")

    if config["classes"] != names:
        raise RuntimeError("Profile class map mismatch")

    if config.get("device", "cpu") != "cpu":
        raise RuntimeError("Profile device must be cpu")

    chosen = config["profiles"][PROFILE_NAME]
    thresholds = [float(t) for t in chosen["thresholds"]]

    if len(thresholds) != len(names) or not all(
        0 <= t <= 1 for t in thresholds
    ):
        raise RuntimeError("Profile thresholds invalid")

    return {
        "name": PROFILE_NAME,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "thresholds": thresholds,
        "classNms": float(chosen["nms"]),
        "inputSize": int(config["input_size"]),
        "initialConf": float(config["initial_conf"]),
        "initialNms": float(config["initial_nms"]),
        "maxDet": int(config["max_det"]),
        "rect": bool(config["rect"])
    }


def iou_xywh(a, b):
    # Same arithmetic as Kayal's reference_infer.iou.
    z = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(
        0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return z / (a[2] * a[3] + b[2] * b[3] - z) if z else 0.


def select_profile(raw):
    """Port of reference_infer.select for one image: score floor .01,
    greedy same-class NMS (skipped when nms == .5; a kept box joins its
    group before the threshold check), then per-class thresholds."""
    nms = PROFILE["classNms"]
    thresholds = PROFILE["thresholds"]
    groups = {}
    out = []

    for cid, confidence, box in sorted(raw, key=lambda item: -item[1]):
        if confidence < .01:
            continue

        x1, y1, x2, y2 = box
        xywh = (x1, y1, x2 - x1, y2 - y1)
        group = groups.setdefault(cid, [])

        if nms != .5 and any(iou_xywh(xywh, q) > nms for q in group):
            continue

        group.append(xywh)

        if confidence >= thresholds[cid]:
            out.append((cid, confidence, box))

    return out


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def fail(status, code, detail, request_id=None, headers=None):
    return JSONResponse(
        status_code=status,
        content={
            "code": code,
            "detail": detail,
            "requestId": request_id
        },
        headers=headers
    )


@asynccontextmanager
async def lifespan(app):
    global MODEL, MODEL_SHA, MODEL_INFO, LOAD_ERROR, PROFILE

    api_key = os.getenv("AEROGUARD_API_KEY", "")

    if len(api_key) < 24:
        raise RuntimeError(
            "AEROGUARD_API_KEY must be configured "
            "with a strong secret."
        )

    try:
        from ultralytics import YOLO

        path_string = os.getenv(
            "AEROGUARD_MODEL_PATH", ""
        )

        checkpoint = Path(path_string)

        if not path_string or not checkpoint.is_file():
            raise RuntimeError("Checkpoint not found")

        actual_sha = sha256_file(checkpoint)

        expected_sha = os.getenv(
            "AEROGUARD_EXPECTED_SHA256", ""
        ).lower()

        if not expected_sha:
            raise RuntimeError(
                "Expected checkpoint SHA256 required"
            )

        if actual_sha.lower() != expected_sha:
            raise RuntimeError(
                "Checkpoint SHA256 mismatch"
            )

        model = YOLO(str(checkpoint))

        names = [
            str(model.names[i])
            for i in range(len(model.names))
        ]

        # Experimental Exp05 class-policy guard.
        if names != EXPECTED_CLASSES:
            raise RuntimeError(
                "Checkpoint class map does not match "
                "approved experimental configuration"
            )

        class_map = [
            {
                "classId": index,
                "className": name
            }
            for index, name in enumerate(names)
        ]

        canonical = json.dumps(
            class_map,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False
        ).encode("utf-8")

        class_hash = hashlib.sha256(
            canonical
        ).hexdigest()

        MODEL_INFO = {
            "name": os.getenv(
                "AEROGUARD_MODEL_NAME",
                "aeroguard-exp05-personal"
            ),
            "version": os.getenv(
                "AEROGUARD_MODEL_VERSION",
                "exp05-test"
            ),
            "checkpointSha256": actual_sha,
            "classMapSha256": class_hash,
            "classMap": class_map,
            "inputSize": IMGSZ,
            "maxDetections": MAX_DET,
            "confidenceFloor": CONF_FLOOR,
            "nmsIou": NMS_IOU
        }

        if PROFILE_PATH or PROFILE_NAME:
            PROFILE = load_profile(actual_sha, names)
            MODEL_INFO.update({
                "inputSize": PROFILE["inputSize"],
                "maxDetections": PROFILE["maxDet"],
                "confidenceFloor": PROFILE["initialConf"],
                "nmsIou": PROFILE["initialNms"],
                "profile": {
                    "name": PROFILE["name"],
                    "profilesSha256": PROFILE["sha256"],
                    "classThresholds": PROFILE["thresholds"],
                    "classNms": PROFILE["classNms"],
                    "rect": PROFILE["rect"]
                }
            })

        MODEL_SHA = actual_sha
        MODEL = model
        LOAD_ERROR = None

        logger.info("AeroGuard model ready")

    except Exception:
        MODEL = None
        LOAD_ERROR = "MODEL_NOT_READY"
        logger.exception("Model startup verification failed")

    yield

    MODEL = None


app = FastAPI(
    title="AeroGuard FastAPI V1 Integration",
    version="0.1.0-test",
    lifespan=lifespan
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc):
    return fail(
        400,
        "INVALID_REQUEST",
        "Required multipart image or requestId missing "
        "or invalid."
    )


def verify_auth(
    authorization: str | None = Header(default=None)
):
    if not authorization or not authorization.startswith(
        "Bearer "
    ):
        return fail(
            401,
            "AUTH_REQUIRED",
            "Bearer token required"
        )

    supplied = authorization[7:].strip()

    expected = os.getenv(
        "AEROGUARD_API_KEY", ""
    )

    if not hmac.compare_digest(supplied, expected):
        return fail(
            403,
            "AUTH_INVALID",
            "Invalid service credential"
        )

    return None


@app.get("/health")
def health():
    if MODEL is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "modelReady": False
            }
        )

    return {
        "status": "ready",
        "modelReady": True
    }


@app.get("/v1/model")
def model_info(
    authorization: str | None = Header(default=None)
):
    auth_error = verify_auth(authorization)

    if auth_error:
        return auth_error

    if MODEL is None:
        return fail(
            503,
            "MODEL_NOT_READY",
            "Model unavailable"
        )

    return MODEL_INFO


@app.post("/v1/infer")
def infer(
    image: UploadFile = File(...),
    requestId: str = Form(...),
    authorization: str | None = Header(default=None)
):
    auth_error = verify_auth(authorization)

    if auth_error:
        return auth_error

    try:
        uuid.UUID(requestId)
    except (ValueError, AttributeError):
        return fail(
            400,
            "INVALID_REQUEST_ID",
            "requestId must be a UUID",
            requestId
        )

    if MODEL is None:
        return fail(
            503,
            "MODEL_NOT_READY",
            "Model unavailable",
            requestId,
            {"Retry-After": "5"}
        )

    if image.content_type not in (
        "image/jpeg", "image/png"
    ):
        return fail(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Only JPEG and PNG are supported",
            requestId
        )

    try:
        # Read at most MAX_BYTES + 1 to detect oversize.
        payload = image.file.read(MAX_BYTES + 1)

        if len(payload) > MAX_BYTES:
            return fail(
                413,
                "IMAGE_TOO_LARGE",
                "Image exceeds 12 MiB",
                requestId
            )

        if not payload:
            return fail(
                400,
                "IMAGE_UNREADABLE",
                "Image is empty",
                requestId
            )

        # PIL reads stored dimensions WITHOUT EXIF transpose.
        with _OPEN_IMAGE_HEADER(BytesIO(payload)) as header:
            stored_width, stored_height = header.size
            detected_format = header.format

        actual_mime = {
            "JPEG": "image/jpeg",
            "PNG": "image/png"
        }.get(detected_format)

        if actual_mime != image.content_type:
            return fail(
                415,
                "UNSUPPORTED_MEDIA_TYPE",
                "File format and content type mismatch",
                requestId
            )

        if (
            stored_width <= 0
            or stored_height <= 0
            or stored_width * stored_height > MAX_PIXELS
        ):
            return fail(
                413,
                "IMAGE_DIMENSIONS_EXCEEDED",
                "Image exceeds 16 million pixels",
                requestId
            )

        # Explicit no-EXIF-rotation decode.
        frame = cv2.imdecode(
            np.frombuffer(payload, dtype=np.uint8),
            cv2.IMREAD_COLOR
            | cv2.IMREAD_IGNORE_ORIENTATION
        )

        if frame is None:
            raise ValueError("OpenCV decode failed")

        height, width = frame.shape[:2]

        if (width, height) != (
            stored_width, stored_height
        ):
            return fail(
                500,
                "IMAGE_GEOMETRY_MISMATCH",
                "Decoded image dimensions differ",
                requestId
            )

    except (OSError, ValueError, SyntaxError):
        return fail(
            400,
            "IMAGE_UNREADABLE",
            "Image cannot be decoded",
            requestId
        )

    # One CPU inference at a time.
    if not INFERENCE_LOCK.acquire(blocking=False):
        return fail(
            429,
            "INFERENCE_BUSY",
            "Inference worker is busy",
            requestId,
            {"Retry-After": "2"}
        )

    try:
        start = time.perf_counter()

        if PROFILE:
            result = MODEL.predict(
                source=frame,
                imgsz=PROFILE["inputSize"],
                conf=PROFILE["initialConf"],
                iou=PROFILE["initialNms"],
                max_det=PROFILE["maxDet"],
                rect=PROFILE["rect"],
                device="cpu",
                save=False,
                verbose=False
            )[0]
        else:
            result = MODEL.predict(
                source=frame,
                imgsz=IMGSZ,
                conf=CONF_FLOOR,
                iou=NMS_IOU,
                max_det=MAX_DET,
                device="cpu",
                save=False,
                verbose=False
            )[0]

        inference_ms = round(
            (time.perf_counter() - start) * 1000
        )

        raw = []

        if result.boxes is not None:
            coordinates = (
                result.boxes.xyxy.cpu().tolist()
            )
            confidences = (
                result.boxes.conf.cpu().tolist()
            )
            class_ids = (
                result.boxes.cls.int().cpu().tolist()
            )

            for cid, confidence, box in zip(
                class_ids,
                confidences,
                coordinates
            ):
                x1, y1, x2, y2 = map(float, box)

                if PROFILE and all(
                    math.isfinite(v) for v in (x1, y1, x2, y2)
                ):
                    # Exp09 reference: clamp to the image, drop
                    # zero-area boxes instead of failing the image.
                    x1, x2 = (min(max(v, 0.0), width) for v in (x1, x2))
                    y1, y2 = (min(max(v, 0.0), height) for v in (y1, y2))

                    if x2 <= x1 or y2 <= y1:
                        continue

                valid = (
                    cid >= 0
                    and cid < len(EXPECTED_CLASSES)
                    and all(
                        math.isfinite(value)
                        for value in (
                            x1, y1, x2, y2, confidence
                        )
                    )
                    and 0 <= x1 < x2 <= width
                    and 0 <= y1 < y2 <= height
                    and 0 <= confidence <= 1
                )

                if not valid:
                    return fail(
                        500,
                        "MODEL_OUTPUT_INVALID",
                        "Invalid model bounding box",
                        requestId
                    )

                raw.append((
                    cid,
                    float(confidence),
                    (x1, y1, x2, y2)
                ))

        if PROFILE:
            raw = select_profile(raw)

        # Fixed, deterministic response ordering.
        raw.sort(
            key=lambda item: (
                -item[1],
                item[0],
                item[2][1],
                item[2][0]
            )
        )

        detections = []

        for index, (cid, confidence, box) in enumerate(raw):
            x1, y1, x2, y2 = box

            detections.append({
                "index": index,
                "classId": cid,
                "className": EXPECTED_CLASSES[cid],
                "confidence": confidence,
                "xMin": x1,
                "yMin": y1,
                "xMax": x2,
                "yMax": y2
            })

        return {
            "requestId": requestId,
            "model": {
                "name": MODEL_INFO["name"],
                "version": MODEL_INFO["version"],
                "checkpointSha256": MODEL_SHA,
                "classMapSha256":
                    MODEL_INFO["classMapSha256"]
            },
            "image": {
                "width": width,
                "height": height
            },
            "coordinateFrame": "STORED_PIXEL_XYXY",
            "detections": detections,
            "inferenceMs": inference_ms
        }

    except Exception:
        logger.exception("Inference failed")
        return fail(
            500,
            "INFERENCE_FAILED",
            "Model inference failed",
            requestId
        )

    finally:
        INFERENCE_LOCK.release()
