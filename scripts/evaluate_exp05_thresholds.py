
import argparse
import csv
import json
import hashlib
import math

from pathlib import Path
from collections import Counter
from uuid import uuid4

from PIL import Image
from ultralytics import YOLO
import ultralytics
import torch


CLASSES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

THRESHOLDS = [
    0.10, 0.20, 0.25, 0.30, 0.40,
    0.50, 0.60, 0.70, 0.80, 0.90
]

EXPECTED_HASH = (
    "d9502908fd0eb73a61286692666dc04293"
    "c5802fbe9ed864485938d380ede390"
)

MATCH_IOU = 0.50
NMS_IOU = 0.70

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()

root = Path(args.root).resolve()

dataset = (
    root
    / "Personal_Exp05_Training_Candidate_v2_REVIEW_ONLY"
    / "valid"
)

checkpoint = (
    root
    / "Training_Results"
    / "Personal_Exp05_LabelCorrection_25ep_v1"
    / "weights"
    / "best.pt"
)

out = Path("artifacts") / (
    "exp05_threshold_eval_" + uuid4().hex[:8]
)


# --------------------------------------------------
# 1. SOURCE INTEGRITY
# --------------------------------------------------

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder):
    return {
        p.relative_to(folder).as_posix(): sha256(p)
        for p in folder.rglob("*")
        if p.is_file()
    }


assert sha256(checkpoint) == EXPECTED_HASH

before = manifest(dataset)

extensions = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

images = sorted(
    p for p in (dataset / "images").iterdir()
    if p.is_file()
    and p.suffix.lower() in extensions
)

assert len(images) == 448


# --------------------------------------------------
# 2. MATCHING FUNCTION
# --------------------------------------------------

def iou(a, b):

    intersection = (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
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


# --------------------------------------------------
# 3. READ VALIDATION ANNOTATIONS
# --------------------------------------------------

samples = []
gt_counts = Counter()

for image in images:

    with Image.open(image) as img:

        orientation = img.getexif().get(274, 1)

        if orientation != 1:
            raise RuntimeError(
                f"EXIF orientation review required: {image.name}"
            )

    label = (
        dataset / "labels" / (image.stem + ".txt")
    )

    ground_truth = []

    for line in label.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        assert len(values) == 5

        cls = int(values[0])
        x, y, w, h = map(float, values[1:])

        assert cls in range(4)
        assert all(
            math.isfinite(v) for v in (x, y, w, h)
        )
        assert w > 0 and h > 0

        box = [
            x - w / 2,
            y - h / 2,
            x + w / 2,
            y + h / 2
        ]

        assert all(
            -0.00001 <= v <= 1.00001 for v in box
        )

        ground_truth.append({
            "class_id": cls,
            "box": box
        })

        gt_counts[cls] += 1

    samples.append({
        "image": image,
        "ground_truth": ground_truth,
        "predictions": []
    })


assert dict(gt_counts) == {
    0: 458,
    1: 55,
    2: 136,
    3: 112
}

empty_count = sum(
    not s["ground_truth"] for s in samples
)

assert empty_count == 80

out.mkdir(parents=True, exist_ok=False)


# --------------------------------------------------
# 4. SINGLE INFERENCE PASS
# --------------------------------------------------

model = YOLO(str(checkpoint))

assert len(model.names) == 4
assert [model.names[i] for i in range(4)] == CLASSES

print("=" * 65)
print("AEROGUARD STEP 12G - THRESHOLD EVALUATION")
print("=" * 65)

print("Dataset: VALIDATION ONLY")
print("Images:", len(samples))
print("Ground truth:", sum(gt_counts.values()))
print("Empty labels:", empty_count)
print("Ultralytics:", ultralytics.__version__)
print("Torch:", torch.__version__)

prediction_rows = []

for number, sample in enumerate(samples, 1):

    result = model.predict(
        source=str(sample["image"]),
        imgsz=512,
        conf=0.10,
        iou=NMS_IOU,
        max_det=300,
        agnostic_nms=False,
        device="cpu",
        save=False,
        verbose=False
    )[0]

    if result.boxes is not None:

        for box, cls, conf in zip(
            result.boxes.xyxyn.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
            result.boxes.conf.cpu().tolist()
        ):

            pred = {
                "class_id": int(cls),
                "box": box,
                "confidence": float(conf)
            }

            sample["predictions"].append(pred)

            prediction_rows.append({
                "image": sample["image"].name,
                "class_id": int(cls),
                "class_name": CLASSES[int(cls)],
                "confidence": float(conf),
                "xMin": box[0],
                "yMin": box[1],
                "xMax": box[2],
                "yMax": box[3]
            })

    sample["predictions"].sort(
        key=lambda p: p["confidence"],
        reverse=True
    )

    if number % 50 == 0 or number == len(samples):
        print("Inference:", number, "/", len(samples))


# --------------------------------------------------
# 5. METRIC CALCULATION
# --------------------------------------------------

def metrics(tp, fp, fn):

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    denominator = 2 * tp + fp + fn

    f1 = (
        2 * tp / denominator
        if denominator else None
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def evaluate_threshold(threshold):

    totals = {
        cls: Counter()
        for cls in range(4)
    }

    empty_with_predictions = 0
    prediction_count = 0

    for sample in samples:

        gt = sample["ground_truth"]

        predictions = [
            p for p in sample["predictions"]
            if p["confidence"] >= threshold
        ]

        prediction_count += len(predictions)

        if not gt and predictions:
            empty_with_predictions += 1

        matched = set()

        for pred in predictions:

            cls = pred["class_id"]

            candidates = [
                (iou(pred["box"], target["box"]), index)
                for index, target in enumerate(gt)
                if index not in matched
                and target["class_id"] == cls
            ]

            overlap, index = max(
                candidates,
                default=(0.0, -1)
            )

            if overlap >= MATCH_IOU:
                matched.add(index)
                totals[cls]["TP"] += 1
            else:
                totals[cls]["FP"] += 1

        for index, target in enumerate(gt):

            if index not in matched:
                totals[target["class_id"]]["FN"] += 1

    class_rows = []

    for cls, counts in totals.items():

        tp = counts["TP"]
        fp = counts["FP"]
        fn = counts["FN"]

        assert tp + fn == gt_counts[cls]

        class_rows.append({
            "threshold": threshold,
            "class_id": cls,
            "class_name": CLASSES[cls],
            "ground_truth": gt_counts[cls],
            **metrics(tp, fp, fn)
        })

    tp = sum(c["TP"] for c in totals.values())
    fp = sum(c["FP"] for c in totals.values())
    fn = sum(c["FN"] for c in totals.values())

    assert tp + fp == prediction_count
    assert tp + fn == 761

    overall = {
        "threshold": threshold,
        "ground_truth": 761,
        "predictions": prediction_count,
        **metrics(tp, fp, fn),
        "empty_label_images_with_predictions":
            empty_with_predictions
    }

    return overall, class_rows


# --------------------------------------------------
# 6. THRESHOLD SWEEP
# --------------------------------------------------

overall_results = []
class_results = []

print("\n=== OVERALL THRESHOLD RESULTS ===")

print(
    f"{'CONF':>6} {'TP':>5} {'FP':>5} {'FN':>5}"
    f" {'P%':>8} {'R%':>8} {'F1%':>8} {'EMPTY+':>7}"
)


def percent(value):
    return (
        f"{value * 100:.2f}"
        if value is not None else "N/A"
    )


for threshold in THRESHOLDS:

    overall, class_rows = evaluate_threshold(threshold)

    overall_results.append(overall)
    class_results.extend(class_rows)

    print(
        f"{threshold:>6.2f}"
        f" {overall['TP']:>5}"
        f" {overall['FP']:>5}"
        f" {overall['FN']:>5}"
        f" {percent(overall['precision']):>8}"
        f" {percent(overall['recall']):>8}"
        f" {percent(overall['f1']):>8}"
        f" {overall['empty_label_images_with_predictions']:>7}"
    )


# --------------------------------------------------
# 7. BEST OBSERVED F1 CANDIDATES
# --------------------------------------------------

best_overall = max(
    overall_results,
    key=lambda r: r["f1"]
)

baseline = next(
    r for r in overall_results
    if r["threshold"] == 0.25
)

best_per_class = []

print("\n=== CLASS-WISE BEST OBSERVED F1 ===")

for cls in range(4):

    rows = [
        r for r in class_results
        if r["class_id"] == cls
    ]

    best = max(rows, key=lambda r: r["f1"])

    best_per_class.append(best)

    print(
        CLASSES[cls],
        "| Conf:", best["threshold"],
        "| Precision:", percent(best["precision"]),
        "| Recall:", percent(best["recall"]),
        "| F1:", percent(best["f1"])
    )


# --------------------------------------------------
# 8. SOURCE INTEGRITY VERIFICATION
# --------------------------------------------------

assert manifest(dataset) == before
assert sha256(checkpoint) == EXPECTED_HASH


# --------------------------------------------------
# 9. SAVE EVIDENCE
# --------------------------------------------------

def save_csv(path, rows, fields=None):

    if fields is None:
        fields = list(rows[0])

    with path.open(
        "x", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv(
    out / "overall_threshold_results.csv",
    overall_results
)

save_csv(
    out / "class_threshold_results.csv",
    class_results
)

save_csv(
    out / "validation_predictions.csv",
    prediction_rows,
    [
        "image", "class_id", "class_name",
        "confidence", "xMin", "yMin", "xMax", "yMax"
    ]
)

(out / "validation_source_manifest.json").write_text(
    json.dumps(before, indent=2),
    encoding="utf-8"
)

report = {
    "step": "12G",
    "status": "PROVISIONAL",
    "split": "validation",
    "validation_images": 448,
    "ground_truth_boxes": 761,
    "empty_label_images": 80,
    "model_sha256": EXPECTED_HASH,
    "ultralytics_version": ultralytics.__version__,
    "torch_version": torch.__version__,
    "device": "cpu",
    "image_size": 512,
    "max_det": 300,
    "matching_iou": MATCH_IOU,
    "nms_iou": NMS_IOU,
    "base_inference_confidence": 0.10,
    "thresholds": THRESHOLDS,
    "method": "Single-pass post-NMS confidence filtering",
    "baseline": baseline,
    "best_observed_overall_f1": best_overall,
    "best_observed_class_f1": best_per_class,
    "overall_results": overall_results,
    "annotation_qa": "PENDING",
    "deployment_threshold_approved": False,
    "test_split_used": False,
    "dataset_modified": False,
    "model_modified": False,
    "retraining": False
}

(out / "threshold_evaluation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("STEP 12G FINAL RESULTS")
print("=" * 65)

print("Validation images:", len(samples))
print("Ground truth:", sum(gt_counts.values()))
print("Thresholds evaluated:", len(THRESHOLDS))

print("\nCurrent threshold:", 0.25)
print("Current F1:", percent(baseline["f1"]))

print("\nBest observed overall threshold:",
      best_overall["threshold"])

print("Best observed overall F1:",
      percent(best_overall["f1"]))

print("\nTest dataset used: NO")
print("Model unchanged: VERIFIED")
print("Validation dataset unchanged: VERIFIED")
print("Retraining: NO")
print("Threshold approval: PENDING")
print("Evidence:", out.resolve())
print("STEP 12G PROVISIONAL EVALUATION COMPLETE")
