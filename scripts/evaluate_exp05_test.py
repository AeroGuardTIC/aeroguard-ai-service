
# ============================================================
# AEROGUARD PHASE 2 - STEP 12D
# Exp05 Provisional Test-Set Evaluation
# No retraining, no original dataset modification
# ============================================================

import argparse
import hashlib
import json
import shutil
import time

from pathlib import Path
from uuid import uuid4

import yaml
import torch
import ultralytics

from ultralytics import YOLO


EXPECTED_HASH = (
    "d9502908fd0eb73a61286692666dc04293"
    "c5802fbe9ed864485938d380ede390"
)

CLASS_NAMES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def manifest(folder):

    return {
        str(p.relative_to(folder)): sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def main():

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

    MODEL = (
        ROOT
        / "Training_Results"
        / "Personal_Exp05_LabelCorrection_25ep_v1"
        / "weights"
        / "best.pt"
    )

    SOURCE_TEST = DATASET / "test"

    OUT = (
        Path("artifacts")
        / ("exp05_test_eval_" + uuid4().hex[:8])
    ).resolve()

    assert MODEL.is_file(), "Model missing"

    assert SOURCE_TEST.is_dir(), "Test dataset missing"

    print("=" * 65)
    print("AEROGUARD EXP05 TEST-SET EVALUATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. VERIFY CHECKPOINT
    # --------------------------------------------------------

    model_hash = sha256(MODEL)

    assert model_hash == EXPECTED_HASH, (
        "Exp05 checkpoint hash mismatch"
    )

    print("Checkpoint SHA256: VERIFIED")

    # --------------------------------------------------------
    # 2. VERIFY TEST DATASET
    # --------------------------------------------------------

    images = [
        p for p in (SOURCE_TEST / "images").iterdir()
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ]

    labels = list(
        (SOURCE_TEST / "labels").glob("*.txt")
    )

    assert len(images) == 223

    assert len(labels) == 223

    before = manifest(SOURCE_TEST)

    OUT.mkdir(parents=True, exist_ok=False)

    # --------------------------------------------------------
    # 3. CREATE ISOLATED EVALUATION COPY
    # --------------------------------------------------------

    COPY = OUT / "evaluation_dataset"

    shutil.copytree(
        SOURCE_TEST,
        COPY / "test"
    )

    assert manifest(COPY / "test") == before, (
        "Evaluation copy hash mismatch"
    )

    print("Test dataset copy: VERIFIED")

    # YOLO may create label cache files.
    # This ensures the original test folder is untouched.

    configuration = {
        "path": str(COPY),
        "train": str(DATASET / "train" / "images"),
        "val": str(DATASET / "valid" / "images"),
        "test": "test/images",
        "nc": 4,
        "names": CLASS_NAMES
    }

    yaml_path = COPY / "data.yaml"

    yaml_path.write_text(
        yaml.safe_dump(
            configuration,
            sort_keys=False
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 4. LOAD MODEL
    # --------------------------------------------------------

    model = YOLO(str(MODEL))

    actual_names = [
        model.names[i] for i in range(4)
    ]

    assert actual_names == CLASS_NAMES, (
        "Class mapping mismatch"
    )

    print("Class mapping: VERIFIED")

    print("Ultralytics:", ultralytics.__version__)

    print("Torch:", torch.__version__)

    print("Device: CPU")

    # --------------------------------------------------------
    # 5. RUN TEST-SET VALIDATION
    # --------------------------------------------------------

    print("\nStarting test-set evaluation...")

    start = time.perf_counter()

    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=512,
        batch=4,
        device="cpu",
        workers=0,
        conf=0.001,
        iou=0.70,
        max_det=300,
        plots=True,
        save_json=True,
        project=str(OUT),
        name="evaluation_results",
        exist_ok=False,
        verbose=True
    )

    elapsed = time.perf_counter() - start

    # --------------------------------------------------------
    # 6. OVERALL METRICS
    # --------------------------------------------------------

    overall = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map)
    }

    print("\n=== OVERALL TEST-SET METRICS ===")

    for name, value in overall.items():

        print(
            f"{name}: {value * 100:.2f}%"
        )

    # --------------------------------------------------------
    # 7. CLASS-WISE METRICS
    # --------------------------------------------------------

    class_results = []

    ground_truth_counts = {
        0: 0,
        1: 0,
        2: 0,
        3: 0
    }

    for label in labels:

        for line in label.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if line.strip():

                class_id = int(line.split()[0])

                ground_truth_counts[class_id] += 1

    assert sum(ground_truth_counts.values()) == 381

    print("\n=== CLASS-WISE RESULTS ===")

    for index, class_id in enumerate(
        metrics.box.ap_class_index
    ):

        class_id = int(class_id)

        precision, recall, map50, map95 = (
            metrics.box.class_result(index)
        )

        item = {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "ground_truth_boxes":
                ground_truth_counts[class_id],
            "precision": float(precision),
            "recall": float(recall),
            "mAP50": float(map50),
            "mAP50_95": float(map95)
        }

        class_results.append(item)

        print("\nClass:", item["class_name"])

        print(
            "Ground truth boxes:",
            item["ground_truth_boxes"]
        )

        print(
            f"Precision: {precision * 100:.2f}%"
        )

        print(
            f"Recall: {recall * 100:.2f}%"
        )

        print(
            f"mAP50: {map50 * 100:.2f}%"
        )

        print(
            f"mAP50-95: {map95 * 100:.2f}%"
        )

    # --------------------------------------------------------
    # 8. VERIFY ORIGINAL FILE INTEGRITY
    # --------------------------------------------------------

    assert sha256(MODEL) == model_hash, (
        "Model checkpoint changed"
    )

    assert manifest(SOURCE_TEST) == before, (
        "Original test dataset changed"
    )

    # --------------------------------------------------------
    # 9. SAVE EVALUATION EVIDENCE
    # --------------------------------------------------------

    report = {
        "project": "AeroGuard Phase 2",
        "step": "12D",
        "model": "Personal Exp05",
        "model_sha256": model_hash,
        "evaluation_status": "PROVISIONAL",
        "split": "test",
        "test_images": len(images),
        "ground_truth_boxes": 381,
        "overall_metrics": overall,
        "class_metrics": class_results,
        "ground_truth_counts": ground_truth_counts,
        "settings": {
            "imgsz": 512,
            "batch": 4,
            "device": "cpu",
            "confidence_floor": 0.001,
            "nms_iou": 0.70,
            "max_det": 300
        },
        "runtime": {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "evaluation_seconds": elapsed
        },
        "limitations": [
            "Independent annotation QA pending",
            "53 empty test labels require review",
            "Breeding Place has only 3 test boxes",
            "Training-time dataset snapshots not verified",
            "Source-scene lineage not fully verified",
            "Native drone footage validation pending"
        ],
        "model_modified": False,
        "source_test_dataset_modified": False,
        "retraining_performed": False,
        "official_model_approved": False
    }

    report_path = OUT / "test_evaluation_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)

    print("STEP 12D FINAL RESULTS")

    print("=" * 65)

    print("Test images:", len(images))

    print("Ground truth boxes: 381")

    print(
        "Evaluation seconds:",
        round(elapsed, 2)
    )

    print("Original checkpoint: UNCHANGED")

    print("Original test dataset: UNCHANGED")

    print("Retraining: NO")

    print("Evaluation status: PROVISIONAL")

    print("Evidence:", report_path)

    print("STEP 12D EVALUATION EXECUTION COMPLETE")


if __name__ == "__main__":

    main()
