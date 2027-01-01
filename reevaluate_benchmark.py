import json
import shutil
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from evaluator import evaluate_result


BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

TASK_FILE = BASE_DIR / "benchmark" / "tasks.json"

RAW_FILE = RESULTS_DIR / "benchmark_results.json"

OUTPUT_FILE = RESULTS_DIR / "benchmark_evaluated.csv"

ARCHIVE_DIR = RESULTS_DIR / "evaluation_v1"

ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)


# Preserve the original evaluation and analysis.

backup_file = ARCHIVE_DIR / "benchmark_evaluated.csv"

if not backup_file.exists():

    shutil.copy2(OUTPUT_FILE, backup_file)

    for folder in ["figures", "tables"]:

        source = RESULTS_DIR / folder
        destination = ARCHIVE_DIR / folder

        if source.exists():
            shutil.copytree(
                source,
                destination,
                dirs_exist_ok=True
            )


# Load the original benchmark tasks.

with open(TASK_FILE, encoding="utf-8") as f:

    tasks = {
        task["task_id"]: task
        for task in json.load(f)
    }


# Load the original model responses.

with open(RAW_FILE, encoding="utf-8") as f:

    results = json.load(f)


# Re-evaluate without making API calls.

evaluated = []

for result in results:

    task = tasks[result["task_id"]]

    row = evaluate_result(result, task)

    row["run_id"] = result["run_id"]

    evaluated.append(row)

df = pd.DataFrame(evaluated)

assert len(df) == 90
assert df["run_id"].is_unique


# Compare the original and revised evaluations.

original = pd.read_csv(backup_file)

comparison = original[
    ["run_id", "outcome", "overall_accuracy"]
].merge(
    df[["run_id", "outcome", "overall_accuracy"]],
    on="run_id",
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

changes = comparison[
    comparison["outcome_v1"]
    != comparison["outcome_v2"]
]

print("\nCHANGED EVALUATION OUTCOMES")

print(changes.to_string(index=False))

expected_changes = {
    "groq_T07_R1",
    "groq_T07_R2",
    "google_T08_R3"
}

assert set(changes["run_id"]) == expected_changes

assert (changes["outcome_v2"] == "correct").all()


# Save revised results.

df.to_csv(OUTPUT_FILE, index=False)

changes.to_csv(
    RESULTS_DIR / "evaluation_changes.csv",
    index=False
)


# Document the evaluator revision.

metadata = {
    "evaluation_version": 2,
    "evaluated_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "reason": (
        "Recognize equivalent dimensionless "
        "ratio unit expressions."
    ),
    "changed_runs": changes["run_id"].tolist(),
    "new_api_calls": 0,
    "raw_results_sha256": hashlib.sha256(
        RAW_FILE.read_bytes()
    ).hexdigest(),
    "evaluator_sha256": hashlib.sha256(
        (BASE_DIR / "evaluator.py").read_bytes()
    ).hexdigest()
}

with open(
    RESULTS_DIR / "evaluation_revision.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(metadata, f, indent=4)


# Print the revised summary.

print("\nREVISED BENCHMARK SUMMARY")

summary = df.groupby("provider").agg(
    runs=("run_id", "count"),
    correct_answers=("overall_accuracy", "sum"),
    accuracy=("overall_accuracy", "mean"),
    json_compliance=("json_compliance", "mean")
)

print(summary.round(4).to_string())

print("\nOverall accuracy:")
print(f"{df['overall_accuracy'].mean():.2%}")

print("\nRe-evaluation completed successfully.")
print("No additional API calls were made.")
