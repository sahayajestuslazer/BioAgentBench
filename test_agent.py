import time
import json
from pathlib import Path

from agent import run_agent


BASE_DIR = Path(__file__).resolve().parent

TASK_FILE = (
    BASE_DIR / "benchmark" / "tasks.json"
)

OUTPUT_FILE = (
    BASE_DIR / "results" / "pilot_results.json"
)


# Load benchmark questions
with open(TASK_FILE, encoding="utf-8") as f:

    tasks = json.load(f)


# Select pilot tasks
selected_tasks = [
    task for task in tasks
    if task["task_id"] in [
        "T01", "T04", "T10"
    ]
]


providers = [
    "openai",
    "google",
    "groq"
]


results = []

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)


for provider in providers:

    for task in selected_tasks:

        print("\n" + "=" * 70)

        print(
            f"Provider: {provider} | "
            f"Task: {task['task_id']}"
        )

        print("=" * 70)

        print(f"Question: {task['question']}")

        # Pass only the question to the agent
        result = run_agent(
            provider,
            task["question"]
        )

        result["task_id"] = task["task_id"]

        results.append(result)

        # Save results after every run
        with open(
            OUTPUT_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                results,
                f,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nStatus: {result['status']}")

        if result["status"] == "success":

            print("\nFinal answer:")

            print(result["final_answer"])

            print("\nGround truth:")

            print(
                task["ground_truth"],
                task["unit"]
            )

            print("\nTools called:")

            for call in result["tool_calls"]:

                print(
                    f"  {call['name']}: "
                    f"{call['args']}"
                )

            print("\nPerformance metrics:")

            print(
                f"LLM calls: "
                f"{result['model_calls']}"
            )

            print(
                f"Tool calls: "
                f"{result['tool_call_count']}"
            )

            print(
                f"Input tokens: "
                f"{result['input_tokens']}"
            )

            print(
                f"Output tokens: "
                f"{result['output_tokens']}"
            )

            print(
                f"Total tokens: "
                f"{result['total_tokens']}"
            )

            print(
                f"Token usage complete: "
                f"{result['token_usage_complete']}"
            )

        else:

            print(
                f"Error: {result['error']}"
            )

        print(
            f"Latency: "
            f"{result['latency_seconds']:.2f} s"
        )


print("\n" + "=" * 70)

print("PILOT EXPERIMENT COMPLETED")

print(f"Total runs: {len(results)}")

successful = sum(
    r["status"] == "success"
    for r in results
)

print(f"Successful executions: {successful}")

print(f"Failed executions: {len(results) - successful}")

print(f"Results saved to: {OUTPUT_FILE}")
