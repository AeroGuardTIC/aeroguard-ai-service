
import argparse
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter
from uuid import uuid4

from ultralytics import YOLO

CLASSES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

EXPECTED_HASH = (
    "d9502908fd0eb73a61286692666dc04293"
    "c5802fbe9ed864485938d380ede390"
)

CONF = 0.25
MATCH_IOU = 0.50

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--qa-register", required=True)
args = parser.parse_args()

root = Path(args.root)

dataset = (
    root
    / "Personal_Exp05_Training_Candidate_v2_REVIEW_ONLY"
    / "test"
)

checkpoint = (
    root
    / "Training_Results"
    / "Personal_Exp05_LabelCorrection_25ep_v1"
    / "weights"
    / "best.pt"
)

out = Path("artifacts") / (
    "exp05_error_analysis_" + uuid4().hex[:8]
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def manifest(folder):
    return {
        str(p.relative_to(folder)): sha256(p)
        for p in folder.rglob("*")
        if p.is_file()
    }

def iou(a, b):

    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    area_a = (
        max(0, a[2] - a[0])
        * max(0, a[3] - a[1])
    )

    area_b = (
        max(0, b[2] - b[0])
        * max(0, b[3] - b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


assert sha256(checkpoint) == EXPECTED_HASH

before = manifest(dataset)

with open(
    args.qa_register,
    encoding="utf-8-sig",
    newline=""
) as f:
    qa_rows = list(csv.DictReader(f))

qa_map = {
    Path(r["image"]).name: r
    for r in qa_rows
}

extensions = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

images = sorted(
    p for p in (dataset / "images").iterdir()
    if p.is_file()
    and p.suffix.lower() in extensions
)

assert len(images) == 223
assert len(qa_map) == 223
assert set(qa_map) == {p.name for p in images}

model = YOLO(str(checkpoint))

assert len(model.names) == 4
assert [model.names[i] for i in range(4)] == CLASSES

out.mkdir(parents=True, exist_ok=False)

totals = {
    i: Counter()
    for i in range(4)
}

events = []
image_summary = []

print("=" * 65)
print("AEROGUARD STEP 12F - DETECTION ERROR ANALYSIS")
print("=" * 65)
print("Confidence:", CONF)
print("Matching IoU:", MATCH_IOU)
print("Test images:", len(images))

for number, image in enumerate(images, 1):

    qa = qa_map[image.name]

    review_id = qa["review_id"]

    qa_status = qa.get(
        "ai_proposed_decision",
        "NOT_ASSESSED"
    )

    label = dataset / "labels" / (
        image.stem + ".txt"
    )

    # Ground truth normalized XYXY coordinates.

    ground_truth = []

    for line in label.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        cls = int(values[0])
        x, y, w, h = map(float, values[1:])

        ground_truth.append({
            "class_id": cls,
            "box": [
                x - w / 2,
                y - h / 2,
                x + w / 2,
                y + h / 2
            ]
        })

        totals[cls]["GT"] += 1

    result = model.predict(
        source=str(image),
        imgsz=512,
        conf=CONF,
        iou=0.70,
        max_det=300,
        device="cpu",
        save=False,
        verbose=False
    )[0]

    predictions = []

    if result.boxes is not None:

        for box, cls, confidence in zip(
            result.boxes.xyxyn.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
            result.boxes.conf.cpu().tolist()
        ):

            predictions.append({
                "class_id": int(cls),
                "box": box,
                "confidence": confidence
            })

    predictions.sort(
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched = set()

    counts = Counter()

    def record(event_type, cls, box, confidence, overlap):

        totals[cls][event_type] += 1
        counts[event_type] += 1

        events.append({
            "review_id": review_id,
            "image": image.name,
            "event": event_type,
            "class_id": cls,
            "class_name": CLASSES[cls],
            "confidence": confidence,
            "match_iou": overlap,
            "xMin": box[0],
            "yMin": box[1],
            "xMax": box[2],
            "yMax": box[3],
            "annotation_qa": qa_status,
            "human_verified": False
        })

    # Confidence-ordered, one-to-one, same-class matching.

    for pred in predictions:

        cls = pred["class_id"]

        candidates = [
            (iou(pred["box"], gt["box"]), index)
            for index, gt in enumerate(ground_truth)
            if index not in matched
            and gt["class_id"] == cls
        ]

        overlap, index = max(
            candidates,
            default=(0.0, -1)
        )

        if overlap >= MATCH_IOU:

            matched.add(index)

            record(
                "TP", cls, pred["box"],
                pred["confidence"], overlap
            )

        else:

            record(
                "FP", cls, pred["box"],
                pred["confidence"], overlap
            )

    for index, gt in enumerate(ground_truth):

        if index not in matched:

            record(
                "FN",
                gt["class_id"],
                gt["box"],
                None,
                None
            )

    image_summary.append({
        "review_id": review_id,
        "image": image.name,
        "ground_truth_boxes": len(ground_truth),
        "prediction_boxes": len(predictions),
        "TP": counts["TP"],
        "FP": counts["FP"],
        "FN": counts["FN"],
        "empty_label": not ground_truth,
        "annotation_qa": qa_status
    })

    if number % 25 == 0 or number == len(images):

        print("Processed:", number, "/", len(images))


# Verify all source files remain unchanged.

assert manifest(dataset) == before
assert sha256(checkpoint) == EXPECTED_HASH

assert sum(
    c["GT"] for c in totals.values()
) == 381

for c in totals.values():
    assert c["GT"] == c["TP"] + c["FN"]


def save_csv(path, rows):

    if not rows:
        return

    with path.open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(out / "detection_events.csv", events)

save_csv(out / "image_error_summary.csv", image_summary)

class_results = []

print("\n=== CLASS-WISE ERROR ANALYSIS ===")

for cls, counts in totals.items():

    tp = counts["TP"]
    fp = counts["FP"]
    fn = counts["FN"]

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    row = {
        "class_name": CLASSES[cls],
        "ground_truth": counts["GT"],
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall
    }

    class_results.append(row)

    print("\n", CLASSES[cls])
    print("Ground truth:", counts["GT"])
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)


total_tp = sum(c["TP"] for c in totals.values())
total_fp = sum(c["FP"] for c in totals.values())
total_fn = sum(c["FN"] for c in totals.values())

assert total_tp + total_fp == sum(
    r["prediction_boxes"] for r in image_summary
)

empty_images = [
    r for r in image_summary if r["empty_label"]
]

empty_with_predictions = sum(
    r["prediction_boxes"] > 0
    for r in empty_images
)

save_csv(out / "class_error_summary.csv", class_results)

report = {
    "status": "PROVISIONAL",
    "model_sha256": EXPECTED_HASH,
    "confidence_threshold": CONF,
    "matching_iou": MATCH_IOU,
    "nms_iou": 0.70,
    "test_images": len(images),
    "ground_truth_boxes": 381,
    "total_TP": total_tp,
    "total_FP": total_fp,
    "total_FN": total_fn,
    "micro_precision": (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else None
    ),
    "micro_recall": total_tp / (total_tp + total_fn),
    "empty_label_images": len(empty_images),
    "empty_label_images_with_predictions":
        empty_with_predictions,
    "class_results": class_results,
    "annotation_qa": "PENDING",
    "human_error_verification": "PENDING",
    "dataset_modified": False,
    "model_modified": False,
    "retraining": False
}

(out / "error_analysis_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("STEP 12F FINAL RESULTS")
print("=" * 65)

print("Images:", len(images))
print("Ground truth:", 381)
print("Total TP:", total_tp)
print("Total FP:", total_fp)
print("Total FN:", total_fn)

print("Empty labels:", len(empty_images))

print(
    "Empty-label images with predictions:",
    empty_with_predictions
)

print("Model unchanged: VERIFIED")
print("Dataset unchanged: VERIFIED")
print("Human error review: PENDING")
print("Evidence:", out.resolve())
print("STEP 12F PROVISIONAL ANALYSIS COMPLETE")
