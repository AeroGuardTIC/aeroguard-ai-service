
import argparse
import csv
import json

from pathlib import Path
from collections import defaultdict
from uuid import uuid4

from PIL import Image, ImageDraw, ImageFont


parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--analysis-dir", required=True)
args = parser.parse_args()

images_dir = (
    Path(args.root)
    / "Personal_Exp05_Training_Candidate_v2_REVIEW_ONLY"
    / "test"
    / "images"
)

analysis = Path(args.analysis_dir)

out = analysis / (
    "visual_review_" + uuid4().hex[:8]
)

out.mkdir(parents=True, exist_ok=False)

colors = {
    "TP": "#00DD66",
    "FP": "#FF3333",
    "FN": "#FFAA00"
}

short_names = {
    0: "Container",
    1: "Breeding Place",
    2: "Drain-Inlet",
    3: "Tire"
}

try:
    font = ImageFont.truetype("arial.ttf", 18)
    small = ImageFont.truetype("arial.ttf", 14)
except OSError:
    font = ImageFont.load_default()
    small = font


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


events = read_csv(
    analysis / "detection_events.csv"
)

summaries = read_csv(
    analysis / "image_error_summary.csv"
)

assert len(summaries) == 223

assert sum(
    e["event"] == "TP" for e in events
) == 328

assert sum(
    e["event"] == "FP" for e in events
) == 162

assert sum(
    e["event"] == "FN" for e in events
) == 53


groups = defaultdict(list)

for event in events:
    groups[event["image"]].append(event)


register = []
priority_counts = defaultdict(int)


for row in summaries:

    filename = row["image"]
    review_id = row["review_id"]

    assert Path(filename).name == filename

    fp = int(row["FP"])
    fn = int(row["FN"])
    tp = int(row["TP"])

    if fp == 0 and fn == 0:
        continue

    image_events = groups[filename]

    breeding_fp = any(
        e["event"] == "FP"
        and int(e["class_id"]) == 1
        for e in image_events
    )

    empty_label = (
        row["empty_label"].lower() == "true"
    )

    if breeding_fp:
        priority = "P1_BREEDING_PLACE_FP"
    elif empty_label and fp > 0:
        priority = "P2_EMPTY_LABEL_FP"
    elif fn > 0:
        priority = "P3_MISSED_DETECTIONS"
    else:
        priority = "P4_OTHER_FP"

    folder = out / priority
    folder.mkdir(exist_ok=True)

    with Image.open(images_dir / filename) as source:

        orientation = source.getexif().get(274, 1)
        original = source.convert("RGB")

    original.thumbnail(
        (700, 700),
        Image.Resampling.LANCZOS
    )

    annotated = original.copy()

    draw = ImageDraw.Draw(annotated)

    width, height = annotated.size

    for event in image_events:

        event_type = event["event"]
        cls = int(event["class_id"])

        x1 = max(
            0, min(width - 1,
                   float(event["xMin"]) * width)
        )

        y1 = max(
            0, min(height - 1,
                   float(event["yMin"]) * height)
        )

        x2 = max(
            0, min(width - 1,
                   float(event["xMax"]) * width)
        )

        y2 = max(
            0, min(height - 1,
                   float(event["yMax"]) * height)
        )

        color = colors[event_type]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=3
        )

        caption = (
            event_type + " " + short_names[cls]
        )

        if event["confidence"]:
            caption += (
                f" {float(event['confidence']):.2f}"
            )

        draw.text(
            (x1, max(0, y1 - 18)),
            caption,
            font=small,
            fill=color,
            stroke_width=2,
            stroke_fill="black"
        )

    page = Image.new(
        "RGB",
        (width * 2 + 60, height + 160),
        "#151515"
    )

    page_draw = ImageDraw.Draw(page)

    page_draw.text(
        (20, 12),
        f"{review_id} | TP={tp} FP={fp} FN={fn}",
        font=font,
        fill="white"
    )

    page_draw.text(
        (20, 40),
        "Annotation QA: " + row["annotation_qa"],
        font=small,
        fill="white"
    )

    page_draw.text(
        (20, 72),
        "ORIGINAL",
        font=small,
        fill="white"
    )

    page_draw.text(
        (width + 40, 72),
        "DETECTION ERROR CANDIDATES",
        font=small,
        fill="white"
    )

    page.paste(original, (20, 95))

    page.paste(
        annotated, (width + 40, 95)
    )

    page_draw.text(
        (20, height + 110),
        "Green: TP | Red: FP | Orange: FN",
        font=small,
        fill="white"
    )

    if orientation != 1:

        page_draw.text(
            (20, height + 132),
            "WARNING: EXIF orientation needs verification",
            font=small,
            fill="#FFAA00"
        )

    output_image = folder / (
        review_id + "_ErrorReview.jpg"
    )

    page.save(output_image, quality=95)

    priority_counts[priority] += 1

    register.append({
        "review_id": review_id,
        "image": filename,
        "priority": priority,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "breeding_place_fp": breeding_fp,
        "empty_label": empty_label,
        "annotation_qa": row["annotation_qa"],
        "exif_orientation": orientation,
        "review_sheet": str(
            output_image.relative_to(out)
        ),
        "human_decision": "PENDING",
        "reviewer": "",
        "notes": ""
    })


assert register, "No error review records generated"

with (out / "error_review_register.csv").open(
    "x", encoding="utf-8-sig", newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(register[0])
    )

    writer.writeheader()
    writer.writerows(register)


report = {
    "step": "12F-C",
    "status": "REVIEW_PACKAGE_READY",
    "images_with_errors": len(register),
    "priority_counts": dict(priority_counts),
    "human_review": "PENDING",
    "inference_rerun": False,
    "retraining": False,
    "source_dataset_modified": False
}

(out / "visual_review_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("STEP 12F-C VISUAL ERROR REVIEW")
print("=" * 65)

for priority, count in sorted(
    priority_counts.items()
):
    print(priority, ":", count)

print("Images with errors:", len(register))
print("Model inference rerun: NO")
print("Dataset modified: NO")
print("Human review: PENDING")
print("Evidence:", out.resolve())
print("STEP 12F-C PACKAGE READY")
