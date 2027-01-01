import json
import random
import time
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from agent import run_agent, MODEL_CONFIG
from evaluator import evaluate_result


# ==================================================
# EXPERIMENT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

TASK_FILE = (
    BASE_DIR / "benchmark" / "tasks.json"
)

RESULTS_DIR = BASE_DIR / "results"

RAW_OUTPUT = (
    RESULTS_DIR / "benchmark_results.json"
)

EVALUATED_OUTPUT = (
    RESULTS_DIR / "benchmark_evaluated.csv"
)

METADATA_FILE = (
    RESULTS_DIR / "experiment_metadata.json"
)

PROVIDERS = [
    "openai",
    "google",
    "groq"
]

REPETITIONS = 3
RANDOM_SEED = 42

GROQ_COOLDOWN_SECONDS = 65

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_json(path, data):

    # Atomic replacement reduces the risk of
    # corrupting results during interruption.

    temporary_file = path.with_suffix(".tmp")

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )

    temporary_file.replace(path)


# ==================================================
# LOAD BENCHMARK TASKS
# ==================================================

with open(TASK_FILE, encoding="utf-8") as f:

    tasks = json.load(f)

task_lookup = {
    task["task_id"]: task
    for task in tasks
}


# ==================================================
# EXPERIMENT METADATA
# ==================================================

tracked_files = [
    "agent.py",
    "scientific_tools.py",
    "evaluator.py",
    "run_benchmark.py",
    "benchmark/tasks.json",
    "data/processed/immune_response.csv",
    "requirements-lock.txt"
]

configuration = {
    "providers": PROVIDERS,
    "models": MODEL_CONFIG,
    "repetitions": REPETITIONS,
    "random_seed": RANDOM_SEED,
    "total_tasks": len(tasks),
    "total_planned_runs": (
        len(PROVIDERS)
        * len(tasks)
        * REPETITIONS
    ),
    "groq_cooldown_seconds": (
        GROQ_COOLDOWN_SECONDS
    ),
    "python_version": (
        platform.python_version()
    ),
    "platform": platform.platform(),
    "file_hashes": {
        filename: file_hash(
            BASE_DIR / filename
        )
        for filename in tracked_files
    }
}

if METADATA_FILE.exists():

    with open(
        METADATA_FILE,
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    if metadata["configuration"] != configuration:

        raise RuntimeError(
            "Experiment configuration has changed. "
            "Do not mix results from different "
            "benchmark configurations."
        )

else:

    if RAW_OUTPUT.exists():

        raise RuntimeError(
            "Existing results found without "
            "experiment metadata."
        )

    metadata = {
        "created_at_utc": utc_now(),
        "configuration": configuration
    }

    save_json(METADATA_FILE, metadata)


# ==================================================
# GENERATE EXPERIMENT SCHEDULE
# ==================================================

schedule = []

for repetition in range(1, REPETITIONS + 1):

    for provider in PROVIDERS:

        for task in tasks:

            schedule.append({
                "run_id": (
                    f"{provider}_"
                    f"{task['task_id']}_"
                    f"R{repetition}"
                ),
                "provider": provider,
                "task_id": task["task_id"],
                "repetition": repetition
            })

# Reproducible randomized execution order
rng = random.Random(RANDOM_SEED)
rng.shuffle(schedule)

total_runs = len(schedule)


# ==================================================
# RESUME EXISTING EXPERIMENT
# ==================================================

if RAW_OUTPUT.exists():

    with open(
        RAW_OUTPUT,
        encoding="utf-8"
    ) as f:

        results = json.load(f)

else:

    results = []

completed_ids = {
    result["run_id"]
    for result in results
}

assert len(completed_ids) == len(results), (
    "Duplicate run IDs found."
)

scheduled_ids = {
    experiment["run_id"]
    for experiment in schedule
}

assert completed_ids.issubset(scheduled_ids), (
    "Unexpected run IDs found."
)

print("=" * 75)
print("BIOAGENTBENCH FORMAL EXPERIMENT")
print("=" * 75)

print(f"Total planned runs: {total_runs}")
print(f"Previously completed: {len(results)}")
print(f"Remaining: {total_runs - len(results)}")

# Start a fresh cooldown when resuming an
# interrupted experiment containing Groq runs.
last_groq_end = (
    time.monotonic()
    if any(
        r["provider"] == "groq"
        for r in results
    )
    else None
)


# ==================================================
# SAVE EVALUATED RESULTS
# ==================================================

def save_evaluated_results():

    evaluated = []

    for result in results:

        task = task_lookup[
            result["task_id"]
        ]

        row = evaluate_result(result, task)

        row["run_id"] = result["run_id"]

        evaluated.append(row)

    df = pd.DataFrame(evaluated)

    df.to_csv(
        EVALUATED_OUTPUT,
        index=False
    )

    return df


# ==================================================
# EXECUTE BENCHMARK
# ==================================================

try:

    for experiment in schedule:

        run_id = experiment["run_id"]

        if run_id in completed_ids:
            continue

        provider = experiment["provider"]

        task = task_lookup[
            experiment["task_id"]
        ]

        # Manage Groq's output-token rate limit.
        if (
            provider == "groq"
            and last_groq_end is not None
        ):

            elapsed = (
                time.monotonic()
                - last_groq_end
            )

            remaining_wait = (
                GROQ_COOLDOWN_SECONDS
                - elapsed
            )

            if remaining_wait > 0:

                print(
                    f"\nGroq cooldown: "
                    f"{remaining_wait:.1f} seconds"
                )

                time.sleep(remaining_wait)

        print("\n" + "=" * 75)

        print(
            f"Run {len(results) + 1}/{total_runs}"
        )

        print(f"Run ID: {run_id}")
        print(f"Provider: {provider}")
        print(f"Task: {task['task_id']}")
        print(
            f"Difficulty: {task['difficulty']}"
        )

        started_at = utc_now()

        # The agent receives only the question.
        result = run_agent(
            provider,
            task["question"]
        )

        finished_at = utc_now()

        if provider == "groq":

            last_groq_end = time.monotonic()

        result.update({
            "run_id": run_id,
            "task_id": task["task_id"],
            "repetition": (
                experiment["repetition"]
            ),
            "started_at_utc": started_at,
            "finished_at_utc": finished_at
        })

        # Preserve every run, including failures.
        results.append(result)
        completed_ids.add(run_id)

        save_json(RAW_OUTPUT, results)

        evaluated = evaluate_result(
            result,
            task
        )

        save_evaluated_results()

        print(
            f"Execution: {result['status']}"
        )

        print(
            f"Outcome: {evaluated['outcome']}"
        )

        print(
            f"Predicted: "
            f"{evaluated['predicted_answer']}"
        )

        print(
            f"Expected: "
            f"{task['ground_truth']}"
        )

        print(
            f"Unit correct: "
            f"{evaluated['unit_accuracy']}"
        )

        print(
            f"JSON compliant: "
            f"{evaluated['json_compliance']}"
        )

        print(
            f"Tool calls: "
            f"{result.get('tool_call_count')}"
        )

        print(
            f"Total tokens: "
            f"{result.get('total_tokens')}"
        )

        print(
            f"Latency: "
            f"{result['latency_seconds']:.2f} s"
        )

        print(
            f"Progress: "
            f"{len(results)}/{total_runs} "
            f"({len(results)/total_runs:.1%})"
        )

except KeyboardInterrupt:

    print("\nExperiment interrupted by user.")

    print(
        "Completed runs have been saved. "
        "Run this script again to resume."
    )


# ==================================================
# FINAL SUMMARY
# ==================================================

if results:

    df = save_evaluated_results()

    print("\n" + "=" * 75)

    print("BENCHMARK SUMMARY")

    print("=" * 75)

    summary = df.groupby("provider").agg(

        runs=("task_id", "count"),

        execution_success=(
            "execution_success", "mean"
        ),

        task_completion=(
            "task_completed", "mean"
        ),

        accuracy=(
            "overall_accuracy", "mean"
        ),

        json_compliance=(
            "json_compliance", "mean"
        ),

        mean_latency=(
            "latency_seconds", "mean"
        ),

        mean_tokens=(
            "total_tokens", "mean"
        ),

        mean_tool_calls=(
            "tool_call_count", "mean"
        )
    )

    print(summary.round(3).to_string())

    print("\nOutcome distribution:")

    print(
        pd.crosstab(
            df["provider"],
            df["outcome"]
        ).to_string()
    )

    print(
        f"\nCompleted: "
        f"{len(results)}/{total_runs}"
    )

    print(f"\nRaw results: {RAW_OUTPUT}")

    print(
        f"Evaluated results: "
        f"{EVALUATED_OUTPUT}"
    )

    print(f"Metadata: {METADATA_FILE}")

    if len(results) == total_runs:

        print(
            "\nFORMAL BENCHMARK COMPLETED."
        )

    else:

        print(
            "\nBENCHMARK PARTIALLY COMPLETED."
        )
