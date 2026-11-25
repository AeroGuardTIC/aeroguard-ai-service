
import argparse
import hashlib
import json

from pathlib import Path
from uuid import uuid4

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser()
parser.add_argument("--evaluation-dir", required=True)
args = parser.parse_args()

source = Path(args.evaluation_dir).resolve()

overall_file = source / "overall_threshold_results.csv"
class_file = source / "class_threshold_results.csv"
report_file = source / "threshold_evaluation_report.json"

files = [overall_file, class_file, report_file]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


before = {str(p): sha256(p) for p in files}

overall = pd.read_csv(overall_file)
classes = pd.read_csv(class_file)

metadata = json.loads(
    report_file.read_text(encoding="utf-8")
)

assert metadata["split"] == "validation"
assert metadata["validation_images"] == 448
assert metadata["ground_truth_boxes"] == 761
assert metadata["test_split_used"] is False

assert metadata["model_sha256"] == (
    "d9502908fd0eb73a61286692666dc04293"
    "c5802fbe9ed864485938d380ede390"
)

assert len(overall) == 10
assert len(classes) == 40
assert (overall["TP"] + overall["FN"] == 761).all()

assert not overall["threshold"].duplicated().any()

assert not classes.duplicated(
    ["threshold", "class_id"]
).any()

out = Path("artifacts") / (
    "exp05_performance_report_" + uuid4().hex[:8]
)

out.mkdir(parents=True, exist_ok=False)

overall = overall.sort_values("threshold")

names = [
    "Artificial Container",
    "Breeding Place",
    "Drain-Inlet",
    "Tire"
]

assert set(classes["class_name"]) == set(names)

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False
})


# --------------------------------------------------
# 1. OVERALL PRECISION / RECALL / F1 GRAPH
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for column, label in [
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1 Score")
]:
    ax.plot(
        overall["threshold"],
        overall[column] * 100,
        marker="o",
        linewidth=2,
        label=label
    )

ax.axvline(
    0.25,
    linestyle="--",
    alpha=0.7,
    label="Current experimental threshold"
)

ax.set_title("AeroGuard Exp05 - Threshold Evaluation")
ax.set_xlabel("Confidence Threshold")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
ax.set_xticks(overall["threshold"])
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    out / "01_Precision_Recall_F1.png",
    dpi=200
)

plt.close(fig)


# --------------------------------------------------
# 2. FALSE POSITIVE / FALSE NEGATIVE GRAPH
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for column, label in [
    ("FP", "False Positive Candidates"),
    ("FN", "False Negative Candidates")
]:
    ax.plot(
        overall["threshold"],
        overall[column],
        marker="o",
        linewidth=2,
        label=label
    )

ax.set_title("Exp05 - Detection Error Trade-off")
ax.set_xlabel("Confidence Threshold")
ax.set_ylabel("Bounding Box Count")
ax.set_xticks(overall["threshold"])
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    out / "02_FP_FN_Comparison.png",
    dpi=200
)

plt.close(fig)


# --------------------------------------------------
# 3. CLASS-WISE F1 GRAPH
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

best_classes = []

for name in names:

    data = classes[
        classes["class_name"] == name
    ].sort_values("threshold")

    assert len(data) == 10

    ax.plot(
        data["threshold"],
        data["f1"] * 100,
        marker="o",
        linewidth=2,
        label=name
    )

    best_classes.append(
        data.loc[data["f1"].idxmax()].to_dict()
    )

ax.set_title("Exp05 - Class-wise F1 Scores")
ax.set_xlabel("Confidence Threshold")
ax.set_ylabel("F1 Score (%)")
ax.set_ylim(0, 105)
ax.set_xticks(overall["threshold"])
ax.grid(alpha=0.2)
ax.legend()

fig.tight_layout()

fig.savefig(
    out / "03_Class_Wise_F1.png",
    dpi=200
)

plt.close(fig)


# --------------------------------------------------
# 4. THRESHOLD CANDIDATE COMPARISON
# --------------------------------------------------

comparison = overall[
    overall["threshold"].isin([0.25, 0.40, 0.50])
].copy()

assert len(comparison) == 3

comparison.to_csv(
    out / "04_Threshold_Comparison.csv",
    index=False
)

pd.DataFrame(best_classes).to_csv(
    out / "05_Class_Threshold_Candidates.csv",
    index=False
)

best = overall.loc[overall["f1"].idxmax()]


def pct(value):
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.2f}%"


# --------------------------------------------------
# 5. GENERATE MARKDOWN REPORT
# --------------------------------------------------

lines = [
    "# AeroGuard Phase 2",
    "## Exp05 Model Performance Report",
    "",
    "**Prepared by:** Kayal - AI/ML Team",
    "",
    "**Status:** PROVISIONAL - Team Leader Review Required",
    "",
    "## 1. Evaluation Configuration",
    "",
    "- Model: Personal Exp05 YOLO11n",
    "- Dataset: Validation split only",
    "- Validation images: 448",
    "- Existing ground-truth boxes: 761",
    "- Empty-label images: 80",
    "- Image size: 512",
    "- Matching IoU: 0.50",
    "- NMS IoU: 0.70",
    "- Device: CPU",
    "- Model SHA256: " + metadata["model_sha256"],
    "- Threshold evaluation method: Post-NMS filtering",
    "",
    "## 2. Overall Threshold Results",
    "",
    "| Threshold | TP | FP | FN | Precision | Recall | F1 |",
    "|---:|---:|---:|---:|---:|---:|---:|"
]

for _, row in comparison.iterrows():

    lines.append(
        f"| {row['threshold']:.2f} "
        f"| {int(row['TP'])} "
        f"| {int(row['FP'])} "
        f"| {int(row['FN'])} "
        f"| {pct(row['precision'])} "
        f"| {pct(row['recall'])} "
        f"| {pct(row['f1'])} |"
    )

lines.extend([
    "",
    f"Best observed overall F1 threshold: "
    f"{best['threshold']:.2f}",
    "",
    f"Best observed F1: {pct(best['f1'])}",
    "",
    "![Threshold performance](01_Precision_Recall_F1.png)",
    "",
    "![Error comparison](02_FP_FN_Comparison.png)",
    "",
    "## 3. Class-wise Candidates",
    "",
    "| Class | Threshold | Precision | Recall | F1 |",
    "|---|---:|---:|---:|---:|"
])

for row in best_classes:

    lines.append(
        f"| {row['class_name']} "
        f"| {row['threshold']:.2f} "
        f"| {pct(row['precision'])} "
        f"| {pct(row['recall'])} "
        f"| {pct(row['f1'])} |"
    )

lines.extend([
    "",
    "![Class-wise F1](03_Class_Wise_F1.png)",
    "",
    "## 4. Proposed Threshold Recommendation",
    "",
    "- Retain current experimental threshold 0.25.",
    "- Consider 0.40 as a screening comparison candidate.",
    "- Consider 0.50 as a higher-precision candidate.",
    "- Do not change deployment settings without approval.",
    "- Class-specific thresholds require combined pipeline testing.",
    "",
    "## 5. Model Improvement Priorities",
    "",
    "- Clarify Breeding Place class boundaries.",
    "- Review missing and inconsistent annotations.",
    "- Resolve coconut shell classification policy.",
    "- Address vegetation and concrete background confusion.",
    "- Review overlapping cross-class predictions.",
    "- Collect representative authorized drone footage.",
    "- Use source-grouped independent evaluation data.",
    "",
    "## 6. Limitations",
    "",
    "- Validation annotations are not independently approved.",
    "- Validation data was used during model development.",
    "- Results are not independent field performance estimates.",
    "- Exact-hash checks do not rule out scene-level leakage.",
    "- Post-NMS filtering may differ from separate inference runs.",
    "- FP and FN counts depend on existing annotations.",
    "- Breeding-risk predictions do not confirm mosquito larvae.",
    "- Native drone-camera performance remains unverified.",
    "",
    "## 7. Approval Status",
    "",
    "- Threshold change: PENDING",
    "- Class policy: PENDING",
    "- Independent annotation QA: PENDING",
    "- Official deployment: NOT APPROVED",
    "- Retraining: NOT PERFORMED",
    "",
    "Source evaluation folder: " + source.name,
    ""
])

(out / "06_Exp05_Model_Performance_Report.md").write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# --------------------------------------------------
# 6. VERIFY EVIDENCE FILES UNCHANGED
# --------------------------------------------------

after = {str(p): sha256(p) for p in files}

assert before == after

outputs = {
    p.name: {
        "bytes": p.stat().st_size,
        "sha256": sha256(p)
    }
    for p in sorted(out.iterdir())
    if p.is_file()
}

manifest = {
    "step": "12H",
    "status": "PROVISIONAL_REPORT_GENERATED",
    "source_evidence_unchanged": True,
    "source_file_hashes": {
        p.name: before[str(p)] for p in files
    },
    "model_inference_rerun": False,
    "retraining": False,
    "threshold_modified": False,
    "approval": "PENDING",
    "outputs": outputs
}

(out / "07_Report_Manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("AEROGUARD STEP 12H - PERFORMANCE REPORT")
print("=" * 65)

print("Graphs generated: 3")
print("Comparison CSV files: 2")
print("Markdown report: CREATED")
print("Evidence manifest: CREATED")
print("Source evidence unchanged: VERIFIED")
print("Model inference rerun: NO")
print("Retraining: NO")
print("Threshold modified: NO")
print("Team Leader approval: PENDING")
print("Evidence:", out.resolve())

print("STEP 12H REPORT PACKAGE READY")
