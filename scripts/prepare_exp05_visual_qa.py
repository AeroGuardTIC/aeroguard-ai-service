
import argparse
import csv
import json

from pathlib import Path
from collections import Counter
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont


parser = argparse.ArgumentParser()

parser.add_argument(
    "--root",
    required=True,
    type=Path
)

args = parser.parse_args()

DATASET = (
    args.root.resolve()
    / "Personal_Exp05_Training_Candidate_v2_REVIEW_ONLY"
    / "test"
)

OUT = Path("artifacts") / (
    "exp05_visual_qa_" + uuid4().hex[:8]
)

OUT.mkdir(parents=True, exist_ok=False)

CLASSES = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

COLORS = [
    "#00FF66",
    "#FF3333",
    "#00CCFF",
    "#FFCC00"
]

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

try:
    FONT = ImageFont.truetype("arial.ttf", 18)
    SMALL = ImageFont.truetype("arial.ttf", 14)

except OSError:
    FONT = ImageFont.load_default()
    SMALL = ImageFont.load_default()


# ------------------------------------------------------------
# 1. READ TEST ANNOTATIONS
# ------------------------------------------------------------

records = []

for path in sorted(
    (DATASET / "images").iterdir()
):

    if path.suffix.lower() not in EXTENSIONS:
        continue

    label = (
        DATASET / "labels"
        / (path.stem + ".txt")
    )

    boxes = []

    for line in label.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = line.split()

        boxes.append((
            int(values[0]),
            *map(float, values[1:])
        ))

    ids = {box[0] for box in boxes}

    if 1 in ids:
        priority = "P1_BREEDING_PLACE"

    elif not boxes:
        priority = "P2_EMPTY_LABEL"

    else:
        priority = "P3_OTHER_POSITIVE"

    records.append({
        "image": path,
        "label": label,
        "boxes": boxes,
        "priority": priority
    })


records.sort(
    key=lambda r: (
        r["priority"],
        r["image"].name
    )
)

assert len(records) == 223

counts = Counter(
    r["priority"] for r in records
)

assert counts["P1_BREEDING_PLACE"] == 3
assert counts["P2_EMPTY_LABEL"] == 53
assert counts["P3_OTHER_POSITIVE"] == 167

for index, record in enumerate(
    records, start=1
):
    record["review_id"] = f"QA{index:03d}"


# ------------------------------------------------------------
# 2. GENERATE ANNOTATION OVERLAYS
# ------------------------------------------------------------

def create_pair(record):

    with Image.open(record["image"]) as source:
        original = source.convert("RGB")

    original.thumbnail(
        (460, 310),
        Image.Resampling.LANCZOS
    )

    annotated = original.copy()

    draw = ImageDraw.Draw(annotated)

    width, height = annotated.size

    for class_id, x, y, w, h in record["boxes"]:

        x1 = max(0, (x - w / 2) * width)
        y1 = max(0, (y - h / 2) * height)

        x2 = min(width - 1, (x + w / 2) * width)
        y2 = min(height - 1, (y + h / 2) * height)

        color = COLORS[class_id]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 16)),
            str(class_id),
            font=SMALL,
            fill=color,
            stroke_width=2,
            stroke_fill="black"
        )

    return original, annotated


# ------------------------------------------------------------
# 3. CREATE REVIEW SHEETS
# ------------------------------------------------------------

register = []

PER_PAGE = 4

for priority in sorted(counts):

    group = [
        r for r in records
        if r["priority"] == priority
    ]

    folder = OUT / priority

    folder.mkdir()

    for start in range(
        0, len(group), PER_PAGE
    ):

        batch = group[
            start:start + PER_PAGE
        ]

        page = Image.new(
            "RGB",
            (1000, 1620),
            "#151515"
        )

        draw = ImageDraw.Draw(page)

        page_no = start // PER_PAGE + 1

        filename = f"Review_{page_no:03d}.jpg"

        draw.text(
            (20, 12),
            f"Exp05 - {priority} - Page {page_no}",
            font=FONT,
            fill="white"
        )

        for index, record in enumerate(batch):

            top = 60 + index * 380

            original, annotated = create_pair(
                record
            )

            review_id = record["review_id"]

            box_count = len(record["boxes"])

            draw.text(
                (20, top),
                f"{review_id} | Existing boxes: {box_count}",
                font=FONT,
                fill="white"
            )

            draw.text(
                (20, top + 26),
                "ORIGINAL",
                font=SMALL,
                fill="white"
            )

            draw.text(
                (520, top + 26),
                "GROUND TRUTH",
                font=SMALL,
                fill="white"
            )

            page.paste(
                original,
                (20, top + 48)
            )

            page.paste(
                annotated,
                (520, top + 48)
            )

            register.append({
                "review_id": review_id,
                "priority": priority,
                "image": str(record["image"]),
                "label": str(record["label"]),
                "box_count": box_count,
                "review_sheet": str(
                    Path(priority) / filename
                ),
                "decision": "PENDING",
                "reviewer": "",
                "notes": ""
            })

        page.save(
            folder / filename,
            quality=95
        )

    print(
        priority,
        "| Images:",
        len(group)
    )


# ------------------------------------------------------------
# 4. SAVE MANUAL QA REGISTER
# ------------------------------------------------------------

with (OUT / "manual_qa_register.csv").open(
    "x",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "review_id",
            "priority",
            "image",
            "label",
            "box_count",
            "review_sheet",
            "decision",
            "reviewer",
            "notes"
        ]
    )

    writer.writeheader()
    writer.writerows(register)


report = {
    "project": "AeroGuard Phase 2",
    "step": "12E",
    "total_images": len(records),
    "priority_counts": dict(counts),
    "review_status": "PENDING",
    "model_predictions_displayed": False,
    "source_annotations_modified": False
}

(OUT / "qa_preparation_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("STEP 12E VISUAL QA PACKAGE READY")
print("=" * 65)

print("Total images:", len(records))

print("Priority 1:", counts["P1_BREEDING_PLACE"])

print("Priority 2:", counts["P2_EMPTY_LABEL"])

print("Priority 3:", counts["P3_OTHER_POSITIVE"])

print("Manual review: PENDING")

print("Evidence folder:", OUT.resolve())
