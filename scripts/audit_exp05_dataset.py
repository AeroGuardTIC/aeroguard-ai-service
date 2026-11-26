
# ============================================================
# AEROGUARD PHASE 2 - STEP 12C-B
# Exp05 Dataset Integrity and Exact Leakage Audit
# Read-only dataset inspection
# No retraining or dataset modification
# ============================================================

import argparse
import hashlib
import json
import math

from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
from uuid import uuid4

from PIL import Image


parser = argparse.ArgumentParser()

parser.add_argument(
    "--root",
    required=True,
    type=Path
)

args = parser.parse_args()

ROOT = args.root.resolve()

DATASET = ROOT / (
    "Personal_Exp05_Training_Candidate_v2_REVIEW_ONLY"
)

EARLIER_DATASETS = {
    "Exp03": ROOT / "Exp03_Training_Dataset_v1",
    "Exp04": ROOT / "Personal_Exp04_Dataset_v1_REVIEW_ONLY"
}

SPLITS = ["train", "valid", "test"]

CLASS_NAMES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

OUT = Path("artifacts") / (
    "exp05_dataset_audit_" + uuid4().hex[:8]
)

OUT.mkdir(parents=True, exist_ok=False)

assert DATASET.is_dir(), "Exp05 dataset missing"


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def image_files(folder):

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    return sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def relative(path):

    return str(path.relative_to(ROOT))


hash_index = {}

split_reports = {}

issues = []

empty_labels = []

manifest = []


print("=" * 65)
print("AEROGUARD EXP05 DATASET AUDIT")
print("=" * 65)


# ------------------------------------------------------------
# 1. CURRENT DATASET INTEGRITY
# ------------------------------------------------------------

for split in SPLITS:

    print(f"\nAuditing {split} dataset...")

    images_dir = DATASET / split / "images"

    labels_dir = DATASET / split / "labels"

    images = image_files(images_dir)

    labels = sorted(labels_dir.glob("*.txt"))

    image_stems = Counter(
        p.stem for p in images
    )

    label_stems = {
        p.stem for p in labels
    }

    index = defaultdict(list)

    class_counts = Counter()

    empty_count = 0

    invalid_rows = 0

    unreadable_images = 0

    for image in images:

        digest = sha256(image)

        index[digest].append(relative(image))

        try:

            with Image.open(image) as im:
                im.load()

        except Exception:

            unreadable_images += 1

            issues.append({
                "type": "unreadable_image",
                "split": split,
                "image": relative(image)
            })

        label = labels_dir / (
            image.stem + ".txt"
        )

        manifest.append({
            "split": split,
            "image": relative(image),
            "image_sha256": digest,
            "label_sha256": (
                sha256(label)
                if label.is_file()
                else None
            )
        })

        if not label.is_file():

            issues.append({
                "type": "missing_label",
                "split": split,
                "image": relative(image)
            })

            continue

        try:
            content = label.read_text(
                encoding="utf-8-sig"
            ).strip()

        except (OSError, UnicodeError):

            issues.append({
                "type": "unreadable_label",
                "split": split,
                "label": relative(label)
            })

            continue

        if not content:

            empty_count += 1

            empty_labels.append({
                "split": split,
                "image": relative(image),
                "label": relative(label),
                "review_status": "PENDING_NEGATIVE_QA"
            })

            continue

        for line_number, line in enumerate(
            content.splitlines(),
            start=1
        ):

            try:

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError("Expected 5 values")

                class_id = int(parts[0])

                x, y, w, h = map(
                    float, parts[1:]
                )

                if class_id not in range(4):
                    raise ValueError("Invalid class ID")

                if not all(
                    math.isfinite(v)
                    for v in (x, y, w, h)
                ):
                    raise ValueError("Non-finite coordinate")

                if not all(
                    0 <= v <= 1
                    for v in (x, y, w, h)
                ):
                    raise ValueError("Coordinate out of range")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid box size")

                tolerance = 0.0001

                if (
                    x - w / 2 < -tolerance
                    or y - h / 2 < -tolerance
                    or x + w / 2 > 1 + tolerance
                    or y + h / 2 > 1 + tolerance
                ):
                    raise ValueError("Box outside image")

                class_counts[class_id] += 1

            except ValueError as exc:

                invalid_rows += 1

                issues.append({
                    "type": "invalid_annotation",
                    "split": split,
                    "label": relative(label),
                    "line": line_number,
                    "reason": str(exc)
                })

    orphan_labels = sorted(
        label_stems - set(image_stems)
    )

    for stem in orphan_labels:

        issues.append({
            "type": "orphan_label",
            "split": split,
            "label_stem": stem
        })

    duplicate_stems = sorted(
        stem for stem, count
        in image_stems.items()
        if count > 1
    )

    for stem in duplicate_stems:

        issues.append({
            "type": "duplicate_image_stem",
            "split": split,
            "stem": stem
        })

    duplicates = [
        paths for paths in index.values()
        if len(paths) > 1
    ]

    hash_index[split] = index

    report = {
        "images": len(images),
        "labels": len(labels),
        "empty_labels": empty_count,
        "invalid_annotation_rows": invalid_rows,
        "unreadable_images": unreadable_images,
        "orphan_labels": len(orphan_labels),
        "duplicate_stems": duplicate_stems,
        "duplicate_image_groups": duplicates,
        "class_box_counts": {
            name: class_counts[i]
            for i, name in enumerate(CLASS_NAMES)
        }
    }

    split_reports[split] = report

    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Empty labels:", empty_count)
    print("Invalid rows:", invalid_rows)
    print("Unreadable images:", unreadable_images)
    print("Orphan labels:", len(orphan_labels))
    print("Duplicate image groups:", len(duplicates))

    print("Class distribution:")

    for name, count in report[
        "class_box_counts"
    ].items():

        print(" ", name, ":", count)


# ------------------------------------------------------------
# 2. CURRENT CROSS-SPLIT EXACT DUPLICATES
# ------------------------------------------------------------

print("\n=== CURRENT CROSS-SPLIT LEAKAGE ===")

overlaps = []

for first, second in combinations(SPLITS, 2):

    common = (
        set(hash_index[first])
        & set(hash_index[second])
    )

    print(
        f"{first} vs {second}:",
        len(common),
        "shared image hashes"
    )

    for digest in sorted(common):

        overlaps.append({
            "first_split": first,
            "second_split": second,
            "sha256": digest,
            "first_images": hash_index[first][digest],
            "second_images": hash_index[second][digest]
        })


# ------------------------------------------------------------
# 3. EARLIER DATASET EXPOSURE CHECK
# ------------------------------------------------------------

print("\n=== EARLIER DATASET EXPOSURE ===")

historical_overlaps = []

historical_checks = []

for experiment, dataset in EARLIER_DATASETS.items():

    for historical_split in ("train", "valid"):

        folder = (
            dataset / historical_split / "images"
        )

        if not folder.is_dir():

            print(
                experiment,
                historical_split,
                ": NOT AVAILABLE"
            )

            historical_checks.append({
                "experiment": experiment,
                "split": historical_split,
                "status": "NOT_AVAILABLE"
            })

            continue

        previous_index = defaultdict(list)

        previous_images = image_files(folder)

        for image in previous_images:

            previous_index[
                sha256(image)
            ].append(relative(image))

        common = (
            set(previous_index)
            & set(hash_index["test"])
        )

        print(
            f"{experiment} {historical_split} "
            f"vs Exp05 test:",
            len(common),
            "shared image hashes"
        )

        historical_checks.append({
            "experiment": experiment,
            "split": historical_split,
            "images_checked": len(previous_images),
            "shared_hashes": len(common),
            "status": "CHECKED"
        })

        for digest in sorted(common):

            historical_overlaps.append({
                "experiment": experiment,
                "historical_split": historical_split,
                "sha256": digest,
                "historical_images":
                    previous_index[digest],
                "exp05_test_images":
                    hash_index["test"][digest]
            })


# ------------------------------------------------------------
# 4. FINAL STATUS
# ------------------------------------------------------------

missing_history = any(
    item["status"] != "CHECKED"
    for item in historical_checks
)

within_split_duplicates = sum(
    len(item["duplicate_image_groups"])
    for item in split_reports.values()
)

review_required = bool(
    issues
    or overlaps
    or historical_overlaps
    or within_split_duplicates
    or missing_history
    or empty_labels
)

status = (
    "REVIEW_REQUIRED"
    if review_required
    else "SELECTED_CHECKS_PASS"
)

report = {
    "project": "AeroGuard Phase 2",
    "step": "12C-B",
    "dataset": str(DATASET),
    "status": status,
    "total_images": sum(
        item["images"]
        for item in split_reports.values()
    ),
    "class_names": CLASS_NAMES,
    "splits": split_reports,
    "structural_issues": issues,
    "empty_labels_pending_qa": empty_labels,
    "cross_split_exact_overlaps": overlaps,
    "historical_exposure_checks": historical_checks,
    "historical_exact_overlaps": historical_overlaps,
    "dataset_modified": False,
    "model_modified": False,
    "near_duplicate_audit": "PENDING",
    "source_scene_lineage": "PENDING",
    "independent_annotation_qa": "PENDING",
    "independent_evaluation_approved": False
}

report_path = OUT / "dataset_audit.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

(OUT / "dataset_manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)


print("\n" + "=" * 65)
print("STEP 12C-B FINAL RESULTS")
print("=" * 65)

print("Total images:", report["total_images"])

print("Structural issues:", len(issues))

print("Empty labels:", len(empty_labels))

print(
    "Within-split duplicate groups:",
    within_split_duplicates
)

print(
    "Cross-split shared hashes:",
    len(overlaps)
)

print(
    "Historical shared hashes:",
    len(historical_overlaps)
)

print("Historical folders missing:", missing_history)

print("Status:", status)

print("Dataset modified: NO")

print("Model modified: NO")

print("Near-duplicate audit: PENDING")

print("Independent annotation QA: PENDING")

print("Evidence:", report_path.resolve())
