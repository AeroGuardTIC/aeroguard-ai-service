
# ============================================================
# AEROGUARD PHASE 2 - STEP 12C-F
# Historical Exposure and Near-Duplicate Candidate Audit
# Read-only dataset inspection
# ============================================================

import csv
import json
import hashlib
import argparse
import numpy as np

from pathlib import Path
from collections import defaultdict
from uuid import uuid4

from PIL import Image, ImageOps


parser = argparse.ArgumentParser()
parser.add_argument(
    "--root", required=True, type=Path
)
args = parser.parse_args()

ROOT = args.root.resolve()

PERSONAL = ROOT / "Personal_Exp03_CoconutShell"

EXP05 = PERSONAL / (
    "Personal_Exp05_Training_Candidate_v2_REVIEW_ONLY"
)

OLD = ROOT / "Dataset3_V4_Experimental"

OUT = Path("artifacts") / (
    "exp05_near_duplicate_audit_" + uuid4().hex[:8]
)

OUT.mkdir(parents=True, exist_ok=False)

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}

PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 6

DATASETS = {
    "Exp01_Exp02": OLD,
    "Exp03": PERSONAL / "Exp03_Training_Dataset_v1",
    "Exp04": PERSONAL / "Personal_Exp04_Dataset_v1_REVIEW_ONLY",
    "Exp05": EXP05
}

SOURCES = {}

for name, dataset in DATASETS.items():

    for split in ("train", "valid"):

        SOURCES[f"{name}_{split}"] = (
            dataset / split / "images"
        )

QUARANTINE = OLD / "review_quarantine"

if QUARANTINE.is_dir():

    for folder in QUARANTINE.rglob("images"):

        name = str(
            folder.relative_to(QUARANTINE)
        ).replace("\\", "/")

        SOURCES[f"QUARANTINE/{name}"] = folder


# ------------------------------------------------------------
# HASH FUNCTIONS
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


def images_in(folder):

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )


# DCT matrix for perceptual hashing.

N = 32

positions = np.arange(N)
frequencies = np.arange(N).reshape(-1, 1)

DCT = np.cos(
    np.pi * (positions + 0.5)
    * frequencies / N
)

DCT[0, :] *= np.sqrt(1 / N)
DCT[1:, :] *= np.sqrt(2 / N)


def bits_to_int(bits):

    return int(
        "".join(
            "1" if b else "0"
            for b in bits
        ),
        2
    )


def visual_hashes(path):

    with Image.open(path) as im:

        gray = ImageOps.exif_transpose(im).convert("L")

        # pHash

        pixels = np.asarray(
            gray.resize(
                (32, 32),
                Image.Resampling.LANCZOS
            ),
            dtype=np.float64
        )

        transformed = DCT @ pixels @ DCT.T

        low = transformed[:8, :8].flatten()[1:]

        phash = bits_to_int(
            low > np.median(low)
        )

        # dHash

        small = np.asarray(
            gray.resize(
                (9, 8),
                Image.Resampling.LANCZOS
            )
        )

        dhash = bits_to_int(
            (small[:, 1:] > small[:, :-1]).flatten()
        )

    return phash, dhash


def distance(first, second):

    return (first ^ second).bit_count()


fingerprint_cache = {}
errors = []
missing_sources = []
source_counts = {}

reference_index = {}


def fingerprint(path):

    digest = sha256(path)

    if digest not in fingerprint_cache:

        try:

            fingerprint_cache[digest] = (
                visual_hashes(path)
            )

        except Exception as exc:

            errors.append({
                "image": str(path),
                "error": str(exc)
            })

            fingerprint_cache[digest] = None

    return digest, fingerprint_cache[digest]


# ------------------------------------------------------------
# BUILD HISTORICAL REFERENCE INDEX
# ------------------------------------------------------------

print("=" * 65)
print("AEROGUARD HISTORICAL LEAKAGE AUDIT")
print("=" * 65)

if not QUARANTINE.is_dir():
    missing_sources.append("QUARANTINE")

for source, folder in SOURCES.items():

    if not folder.is_dir():

        missing_sources.append(source)

        print(source, ": MISSING")

        continue

    files = images_in(folder)

    source_counts[source] = len(files)

    if not files:
        missing_sources.append(source)

    print("Indexing:", source, "| Images:", len(files))

    for path in files:

        digest, hashes = fingerprint(path)

        if digest not in reference_index:

            reference_index[digest] = {
                "hashes": hashes,
                "paths": defaultdict(list)
            }

        reference_index[digest]["paths"][source].append(
            str(path)
        )


# ------------------------------------------------------------
# LOAD EXP05 TEST SET
# ------------------------------------------------------------

test_dir = EXP05 / "test" / "images"

if not test_dir.is_dir():
    raise FileNotFoundError(test_dir)

test_images = images_in(test_dir)

if not test_images:
    raise RuntimeError("Exp05 test set is empty")

print("\nTest images:", len(test_images))

print(
    "Unique reference image hashes:",
    len(reference_index)
)

print("\nComparing exact and visual hashes...")


# ------------------------------------------------------------
# COMPARE TEST IMAGES
# ------------------------------------------------------------

candidates = []

active_exact = set()
active_near = set()

quarantine_exact = set()
quarantine_near = set()

source_matches = defaultdict(
    lambda: {
        "exact": set(),
        "near": set()
    }
)

test_fingerprints = []


for number, test_image in enumerate(
    test_images, start=1
):

    test_sha, test_hashes = fingerprint(test_image)

    test_fingerprints.append(
        (test_image, test_sha, test_hashes)
    )

    for reference_sha, reference in reference_index.items():

        exact = test_sha == reference_sha

        ref_hashes = reference["hashes"]

        p_distance = None
        d_distance = None

        if test_hashes is not None and ref_hashes is not None:

            p_distance = distance(
                test_hashes[0], ref_hashes[0]
            )

            d_distance = distance(
                test_hashes[1], ref_hashes[1]
            )

        near = (
            p_distance is not None
            and (
                p_distance <= PHASH_THRESHOLD
                or d_distance <= DHASH_THRESHOLD
            )
        )

        if not exact and not near:
            continue

        match_type = (
            "EXACT" if exact else "NEAR_CANDIDATE"
        )

        for source, paths in reference["paths"].items():

            is_quarantine = source.startswith(
                "QUARANTINE/"
            )

            source_matches[source][
                "exact" if exact else "near"
            ].add(str(test_image))

            if is_quarantine:

                target = (
                    quarantine_exact
                    if exact else quarantine_near
                )

            else:

                target = (
                    active_exact
                    if exact else active_near
                )

            target.add(str(test_image))

            for path in paths:

                candidates.append({
                    "test_image": str(test_image),
                    "reference_image": path,
                    "source": source,
                    "match_type": match_type,
                    "phash_distance": p_distance,
                    "dhash_distance": d_distance,
                    "review_status": "PENDING_HUMAN_QA"
                })

    if number % 25 == 0 or number == len(test_images):

        print(
            "Compared:",
            number,
            "/",
            len(test_images)
        )


# ------------------------------------------------------------
# INTERNAL TEST-SET SIMILARITY
# ------------------------------------------------------------

internal_test_candidates = 0

for i, (first, first_sha, first_hashes) in enumerate(
    test_fingerprints
):

    for second, second_sha, second_hashes in (
        test_fingerprints[i + 1:]
    ):

        exact = first_sha == second_sha

        p_distance = None
        d_distance = None

        if first_hashes is not None and second_hashes is not None:

            p_distance = distance(
                first_hashes[0], second_hashes[0]
            )

            d_distance = distance(
                first_hashes[1], second_hashes[1]
            )

        if exact or (
            p_distance is not None
            and (
                p_distance <= PHASH_THRESHOLD
                or d_distance <= DHASH_THRESHOLD
            )
        ):

            internal_test_candidates += 1

            candidates.append({
                "test_image": str(first),
                "reference_image": str(second),
                "source": "INTERNAL_TEST",
                "match_type": (
                    "EXACT" if exact else "NEAR_CANDIDATE"
                ),
                "phash_distance": p_distance,
                "dhash_distance": d_distance,
                "review_status": "PENDING_HUMAN_QA"
            })


# ------------------------------------------------------------
# SAVE REVIEW REGISTER
# ------------------------------------------------------------

csv_path = OUT / "duplicate_candidates.csv"

fields = [
    "test_image",
    "reference_image",
    "source",
    "match_type",
    "phash_distance",
    "dhash_distance",
    "review_status"
]

with csv_path.open(
    "x", encoding="utf-8-sig", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(candidates)


# ------------------------------------------------------------
# SOURCE-WISE RESULTS
# ------------------------------------------------------------

source_summary = {}

print("\n=== SOURCE-WISE RESULTS ===")

for source in SOURCES:

    matches = source_matches[source]

    source_summary[source] = {
        "images_indexed": source_counts.get(source, 0),
        "test_images_with_exact_matches": len(matches["exact"]),
        "test_images_with_near_candidates": len(matches["near"])
    }

    print(
        source,
        "| Exact:",
        len(matches["exact"]),
        "| Near candidates:",
        len(matches["near"])
    )


# ------------------------------------------------------------
# FINAL REPORT
# ------------------------------------------------------------

report = {
    "project": "AeroGuard Phase 2",
    "step": "12C-F",
    "test_images": len(test_images),
    "unique_reference_hashes": len(reference_index),
    "source_summary": source_summary,
    "active_exact_test_images": len(active_exact),
    "active_near_candidate_test_images": len(active_near),
    "quarantine_exact_test_images": len(quarantine_exact),
    "quarantine_near_candidate_test_images": len(quarantine_near),
    "internal_test_candidate_pairs": internal_test_candidates,
    "candidate_rows": len(candidates),
    "phash_threshold": PHASH_THRESHOLD,
    "dhash_threshold": DHASH_THRESHOLD,
    "missing_sources": missing_sources,
    "image_errors": errors,
    "dataset_modified": False,
    "model_modified": False,
    "human_review": "PENDING",
    "training_time_snapshot_verification": "PENDING",
    "source_scene_lineage": "PENDING",
    "independent_evaluation_approved": False
}

report_path = OUT / "near_duplicate_audit.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("STEP 12C-F FINAL RESULTS")
print("=" * 65)

print("Test images:", len(test_images))

print("Active exact matches:", len(active_exact))

print("Active near-match candidates:", len(active_near))

print("Quarantine exact matches:", len(quarantine_exact))

print("Quarantine near candidates:", len(quarantine_near))

print("Internal test candidate pairs:", internal_test_candidates)

print("Total candidate rows:", len(candidates))

print("Missing sources:", len(missing_sources))

print("Image errors:", len(errors))

print("Dataset modified: NO")

print("Model modified: NO")

print("Human review: PENDING")

print("CSV:", csv_path.resolve())

print("Report:", report_path.resolve())

if missing_sources or errors:

    print("\nAUDIT INCOMPLETE - REVIEW REQUIRED")

elif candidates:

    print("\nAUDIT COMPLETE - CANDIDATE REVIEW REQUIRED")

else:

    print("\nNO MATCHES FOUND BY SELECTED HASH CHECKS")
