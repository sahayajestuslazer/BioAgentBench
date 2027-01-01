import json
from pathlib import Path

import pandas as pd

from evaluator import evaluate_result

BASE_DIR = Path(__file__).resolve().parent

TASK_FILE = (
    BASE_DIR / "benchmark" / "tasks.json"
)

RESULTS_DIR = BASE_DIR / "results"

# Load benchmark ground truth
with open(TASK_FILE, encoding="utf-8") as f:

    tasks = {
        task["task_id"]: task
        for task in json.load(f)
    }

pilot_files = [
    "pilot_results_v1.json",
    "pilot_results_v2.json",
    "pilot_results.json"
]

for filename in pilot_files:

    input_file = RESULTS_DIR / filename

    if not input_file.exists():

        print(f"Skipping missing file: {filename}")
        continue

    with open(input_file, encoding="utf-8") as f:

        results = json.load(f)

    evaluated = []

    for result in results:

        task = tasks[result["task_id"]]

        evaluated.append(
            evaluate_result(result, task)
        )

    df = pd.DataFrame(evaluated)

    output_file = RESULTS_DIR / (
        input_file.stem + "_evaluated.csv"
    )

    df.to_csv(output_file, index=False)

    print("\n" + "=" * 75)

    print(f"EVALUATION: {filename}")

    print("=" * 75)

    print(
        df[
            [
                "provider",
                "task_id",
                "predicted_answer",
                "overall_accuracy",
                "json_compliance",
                "outcome"
            ]
        ].to_string(index=False)
    )

    print("\nSummary by provider:")

    summary = df.groupby("provider").agg(
        runs=("task_id", "count"),
        execution_success=(
            "execution_success", "mean"
        ),
        task_completion=(
            "task_completed", "mean"
        ),
        accuracy=("overall_accuracy", "mean"),
        json_compliance=(
            "json_compliance", "mean"
        ),
        mean_latency=(
            "latency_seconds", "mean"
        ),
        mean_tokens=("total_tokens", "mean"),
        duplicate_calls=(
            "duplicate_tool_calls",
            lambda s: s.sum(min_count=1)
        )
    )

    print(summary.round(3).to_string())

    print("\nOverall metrics:")

    print(
        f"Execution success: "
        f"{df['execution_success'].mean():.2%}"
    )

    print(
        f"Task completion: "
        f"{df['task_completed'].mean():.2%}"
    )

    print(
        f"Overall accuracy: "
        f"{df['overall_accuracy'].mean():.2%}"
    )

    print(
        f"JSON compliance: "
        f"{df['json_compliance'].mean():.2%}"
    )

    print(f"\nSaved to: {output_file}")