from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"

RESULT_FILE = (
    RESULTS_DIR / "benchmark_evaluated.csv"
)

FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

PROVIDERS = ["openai", "google", "groq"]

MODEL_LABELS = {
    "openai": "GPT-4o-mini",
    "google": "Gemini 3.5 Flash-Lite",
    "groq": "Qwen 3.8 27B"
}

COLORS = {
    "openai": "#2878B5",
    "google": "#359B73",
    "groq": "#E69F00"
}

CATEGORY_ORDER = [
    "retrieval",
    "computation",
    "statistics",
    "comparison",
    "modeling"
]

OUTCOME_ORDER = [
    "correct",
    "api_rate_limit",
    "incomplete_answer",
    "incorrect_number",
    "incorrect_unit",
    "recursion_limit",
    "execution_error"
]

OUTCOME_COLORS = {
    "correct": "#359B73",
    "api_rate_limit": "#E69F00",
    "incomplete_answer": "#F0D264",
    "incorrect_number": "#CC6677",
    "incorrect_unit": "#C44E52",
    "recursion_limit": "#8172B2",
    "execution_error": "#888888"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 300
})


# ==================================================
# LOAD AND VALIDATE DATA
# ==================================================

df = pd.read_csv(RESULT_FILE)

assert len(df) == 90
assert df["run_id"].is_unique
assert df["task_id"].nunique() == 10

assert (
    df.groupby(
        ["provider", "task_id"]
    ).size() == 3
).all()

assert set(df["provider"]) == set(PROVIDERS)

assert (
    df["overall_accuracy"]
    == (df["outcome"] == "correct")
).all()

labels = [
    MODEL_LABELS[p] for p in PROVIDERS
]

colors = [
    COLORS[p] for p in PROVIDERS
]


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def save_figure(fig, filename):

    fig.tight_layout()

    for extension in ["png", "pdf"]:

        output = (
            FIGURES_DIR
            / f"{filename}.{extension}"
        )

        fig.savefig(
            output,
            bbox_inches="tight"
        )

    plt.close(fig)

    print(f"Saved figure: {filename}")


def annotate_bars(ax, bars, decimals=1):

    for bar in bars:

        height = bar.get_height()

        if np.isfinite(height):

            ax.annotate(
                f"{height:.{decimals}f}",
                (
                    bar.get_x()
                    + bar.get_width() / 2,
                    height
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10
            )


# ==================================================
# 1. CONSOLIDATED MODEL SUMMARY
# ==================================================

summary_records = []

for provider in PROVIDERS:

    subset = df[
        df["provider"] == provider
    ]

    successful = subset[
        subset["execution_success"]
    ]

    no_rate_limits = subset[
        subset["outcome"] != "api_rate_limit"
    ]

    token_records = subset[
        subset["token_usage_complete"]
        & subset["total_tokens"].notna()
    ]

    trace_records = subset[
        subset["trace_available"]
    ]

    summary_records.append({

        "provider": provider,
        "model": MODEL_LABELS[provider],

        "total_runs": len(subset),

        "successful_executions": int(
            subset["execution_success"].sum()
        ),

        "completed_tasks": int(
            subset["task_completed"].sum()
        ),

        "correct_answers": int(
            subset["overall_accuracy"].sum()
        ),

        "execution_success_pct":
            subset["execution_success"].mean() * 100,

        "task_completion_pct":
            subset["task_completed"].mean() * 100,

        "numerical_accuracy_pct":
            subset["numerical_accuracy"].mean() * 100,

        "unit_accuracy_pct":
            subset["unit_accuracy"].mean() * 100,

        "overall_accuracy_pct":
            subset["overall_accuracy"].mean() * 100,

        "json_compliance_pct":
            subset["json_compliance"].mean() * 100,

        "api_rate_limit_failures": int(
            (subset["outcome"]
             == "api_rate_limit").sum()
        ),

        "accuracy_excluding_rate_limits_pct":
            no_rate_limits["overall_accuracy"].mean()
            * 100,

        "non_rate_limited_runs":
            len(no_rate_limits),

        "accuracy_successful_executions_pct":
            successful["overall_accuracy"].mean()
            * 100,

        "mean_latency_all_runs":
            subset["latency_seconds"].mean(),

        "median_latency_all_runs":
            subset["latency_seconds"].median(),

        "std_latency_all_runs":
            subset["latency_seconds"].std(),

        "mean_latency_successful_runs":
            successful["latency_seconds"].mean(),

        "median_latency_successful_runs":
            successful["latency_seconds"].median(),

        "mean_input_tokens":
            token_records["input_tokens"].mean(),

        "mean_output_tokens":
            token_records["output_tokens"].mean(),

        "mean_total_tokens":
            token_records["total_tokens"].mean(),

        "total_reported_tokens":
            token_records["total_tokens"].sum(
                min_count=1
            ),

        "token_records_available":
            len(token_records),

        "mean_model_calls":
            trace_records["model_calls"].mean(),

        "mean_tool_calls":
            trace_records["tool_call_count"].mean(),

        "total_duplicate_calls":
            trace_records["duplicate_tool_calls"].sum(
                min_count=1
            ),

        "total_tool_errors":
            trace_records["tool_error_count"].sum(
                min_count=1
            ),

        "mean_reference_tool_coverage_pct":
            trace_records[
                "reference_tool_coverage"
            ].mean() * 100,

        "trace_records_available":
            len(trace_records)
    })

summary = pd.DataFrame(summary_records)

summary.to_csv(
    TABLES_DIR / "model_summary.csv",
    index=False
)

print("\nMODEL SUMMARY")
print(summary.round(3).to_string(index=False))


# ==================================================
# 2. TASK-WISE ACCURACY
# ==================================================

task_accuracy = df.pivot_table(
    index="provider",
    columns="task_id",
    values="overall_accuracy",
    aggfunc="mean"
).reindex(PROVIDERS) * 100

task_accuracy.to_csv(
    TABLES_DIR / "task_accuracy.csv"
)

print("\nTASK-WISE ACCURACY (%)")
print(task_accuracy.round(2).to_string())


# ==================================================
# 3. CATEGORY-WISE ACCURACY
# ==================================================

category_accuracy = df.pivot_table(
    index="provider",
    columns="category",
    values="overall_accuracy",
    aggfunc="mean"
).reindex(
    index=PROVIDERS,
    columns=CATEGORY_ORDER
) * 100

category_accuracy.to_csv(
    TABLES_DIR / "category_accuracy.csv"
)

print("\nCATEGORY-WISE ACCURACY (%)")
print(category_accuracy.round(2).to_string())


# ==================================================
# 4. DIFFICULTY-WISE ACCURACY
# ==================================================

difficulty_accuracy = df.pivot_table(
    index="provider",
    columns="difficulty",
    values="overall_accuracy",
    aggfunc="mean"
).reindex(
    index=PROVIDERS,
    columns=["easy", "medium", "hard"]
) * 100

difficulty_accuracy.to_csv(
    TABLES_DIR / "difficulty_accuracy.csv"
)


# ==================================================
# 5. OUTCOME DISTRIBUTION
# ==================================================

outcomes = pd.crosstab(
    df["provider"],
    df["outcome"]
).reindex(
    index=PROVIDERS,
    columns=OUTCOME_ORDER,
    fill_value=0
)

outcomes.to_csv(
    TABLES_DIR / "outcome_distribution.csv"
)


# ==================================================
# 6. REPEATABILITY ANALYSIS
# ==================================================

repeatability = df.groupby(
    ["provider", "task_id"]
).agg(
    repetitions=("run_id", "count"),
    correct_runs=("overall_accuracy", "sum"),
    execution_successes=("execution_success", "sum"),
    mean_latency=("latency_seconds", "mean")
).reset_index()

repeatability["all_repetitions_correct"] = (
    repeatability["correct_runs"]
    == repeatability["repetitions"]
)

repeatability.to_csv(
    TABLES_DIR / "repeatability.csv",
    index=False
)


# ==================================================
# 7. DETAILED FAILURE RECORDS
# ==================================================

failures = df[
    ~df["overall_accuracy"]
].copy()

failure_columns = [
    "run_id",
    "provider",
    "task_id",
    "category",
    "difficulty",
    "repetition",
    "outcome",
    "ground_truth",
    "predicted_answer",
    "expected_unit",
    "predicted_unit",
    "latency_seconds",
    "tool_call_count",
    "tool_error_count",
    "duplicate_tool_calls"
]

failures[failure_columns].to_csv(
    TABLES_DIR / "failure_details.csv",
    index=False
)


# ==================================================
# FIGURE 1: OVERALL ACCURACY
# ==================================================

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    labels,
    summary["overall_accuracy_pct"],
    color=colors,
    width=0.55
)

annotate_bars(ax, bars)

ax.set_ylabel("Accuracy (%)")
ax.set_title("End-to-End Benchmark Accuracy")
ax.set_ylim(0, 112)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "01_overall_accuracy")


# ==================================================
# FIGURE 2: TASK ACCURACY HEATMAP
# ==================================================

fig, ax = plt.subplots(figsize=(11, 4))

image = ax.imshow(
    task_accuracy.values,
    cmap="RdYlGn",
    vmin=0,
    vmax=100,
    aspect="auto"
)

ax.set_xticks(
    range(len(task_accuracy.columns)),
    task_accuracy.columns
)

ax.set_yticks(
    range(len(PROVIDERS)),
    labels
)

for row in range(len(PROVIDERS)):

    for col in range(
        len(task_accuracy.columns)
    ):

        value = task_accuracy.iloc[row, col]

        ax.text(
            col,
            row,
            f"{value:.0f}%",
            ha="center",
            va="center",
            color=(
                "white"
                if value >= 90
                else "black"
            ),
            fontweight="bold"
        )

fig.colorbar(
    image,
    ax=ax,
    label="Accuracy (%)"
)

ax.set_title("Task-Wise Benchmark Accuracy")

save_figure(fig, "02_task_accuracy_heatmap")


# ==================================================
# FIGURE 3: OUTCOME DISTRIBUTION
# ==================================================

fig, ax = plt.subplots(figsize=(10, 5))

left = np.zeros(len(PROVIDERS))

for outcome in OUTCOME_ORDER:

    values = outcomes[outcome].to_numpy()

    if values.sum() == 0:
        continue

    ax.barh(
        labels,
        values,
        left=left,
        color=OUTCOME_COLORS[outcome],
        label=outcome.replace("_", " ").title()
    )

    for i, value in enumerate(values):

        if value > 0:

            ax.text(
                left[i] + value / 2,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=10
            )

    left += values

ax.set_xlim(0, 30)
ax.set_xlabel("Number of Experimental Runs")
ax.set_title("Benchmark Outcome Distribution")
ax.invert_yaxis()

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=3,
    frameon=False
)

save_figure(fig, "03_outcome_distribution")


# ==================================================
# FIGURE 4: LATENCY DISTRIBUTION
# ==================================================

fig, ax = plt.subplots(figsize=(8, 5))

latency_data = [
    df.loc[
        df["provider"] == provider,
        "latency_seconds"
    ].dropna().values
    for provider in PROVIDERS
]

boxplot = ax.boxplot(
    latency_data,
    patch_artist=True,
    showmeans=True
)

for patch, color in zip(
    boxplot["boxes"], colors
):

    patch.set_facecolor(color)
    patch.set_alpha(0.65)

ax.set_xticks(
    range(1, len(labels) + 1),
    labels
)

ax.set_ylabel("Execution Latency (seconds)")
ax.set_title("Latency Distribution — All Runs")
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "04_latency_distribution")


# ==================================================
# FIGURE 5: TOKEN CONSUMPTION
# ==================================================

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(PROVIDERS))

input_tokens = summary[
    "mean_input_tokens"
].to_numpy()

output_tokens = summary[
    "mean_output_tokens"
].to_numpy()

ax.bar(
    x,
    input_tokens,
    label="Input tokens",
    color="#2878B5"
)

ax.bar(
    x,
    output_tokens,
    bottom=input_tokens,
    label="Output tokens",
    color="#E69F00"
)

for i in range(len(PROVIDERS)):

    total = input_tokens[i] + output_tokens[i]

    count = summary.iloc[i][
        "token_records_available"
    ]

    ax.text(
        i,
        total + 100,
        f"{total:,.0f}\n(n={count})",
        ha="center",
        fontsize=10
    )

ax.set_xticks(x, labels)
ax.set_ylabel("Mean Reported Tokens")
ax.set_title("Token Consumption per Recorded Run")

ax.set_ylim(
    0,
    max(input_tokens + output_tokens) * 1.2
)

ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "05_token_consumption")


# ==================================================
# FIGURE 6: CONDITIONAL ACCURACY
# ==================================================

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(PROVIDERS))
width = 0.25

metrics = [
    (
        "overall_accuracy_pct",
        "All runs",
        "#2878B5",
        "total_runs"
    ),
    (
        "accuracy_excluding_rate_limits_pct",
        "Excluding API rate limits",
        "#359B73",
        "non_rate_limited_runs"
    ),
    (
        "accuracy_successful_executions_pct",
        "Successful executions only",
        "#E69F00",
        "successful_executions"
    )
]

for i, (column, label, color, count_col) in enumerate(
    metrics
):

    bars = ax.bar(
        x + (i - 1) * width,
        summary[column],
        width,
        label=label,
        color=color
    )

    for j, bar in enumerate(bars):

        height = bar.get_height()
        count = summary.iloc[j][count_col]

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 2,
            f"{height:.1f}%\n(n={count})",
            ha="center",
            fontsize=8
        )

ax.set_xticks(x, labels)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 120)
ax.set_title("End-to-End and Conditional Accuracy")

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False
)

ax.grid(axis="y", alpha=0.2)

save_figure(fig, "06_conditional_accuracy")


# ==================================================
# FIGURE 7: CATEGORY-WISE ACCURACY
# ==================================================

fig, ax = plt.subplots(figsize=(11, 5))

x = np.arange(len(CATEGORY_ORDER))
width = 0.25

for i, provider in enumerate(PROVIDERS):

    ax.bar(
        x + (i - 1) * width,
        category_accuracy.loc[provider],
        width,
        label=MODEL_LABELS[provider],
        color=COLORS[provider]
    )

ax.set_xticks(
    x,
    [c.title() for c in CATEGORY_ORDER]
)

ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 112)
ax.set_title("Accuracy by Scientific Task Category")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "07_category_accuracy")


# ==================================================
# FIGURE 8: RELIABILITY AND COMPLIANCE
# ==================================================

fig, ax = plt.subplots(figsize=(11, 5))

metric_columns = [
    "execution_success_pct",
    "task_completion_pct",
    "overall_accuracy_pct",
    "json_compliance_pct"
]

metric_labels = [
    "Execution\nsuccess",
    "Task\ncompletion",
    "Overall\naccuracy",
    "JSON\ncompliance"
]

x = np.arange(len(metric_columns))
width = 0.25

for i, provider in enumerate(PROVIDERS):

    row = summary[
        summary["provider"] == provider
    ].iloc[0]

    ax.bar(
        x + (i - 1) * width,
        row[metric_columns].astype(float),
        width,
        label=MODEL_LABELS[provider],
        color=COLORS[provider]
    )

ax.set_xticks(x, metric_labels)
ax.set_ylabel("Percentage (%)")
ax.set_ylim(0, 112)
ax.set_title("Agent Reliability and Instruction Following")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "08_reliability_compliance")


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n" + "=" * 75)
print("BIOAGENTBENCH ANALYSIS COMPLETED")
print("=" * 75)

print(f"Total experimental runs: {len(df)}")

print(
    f"Correct answers: "
    f"{df['overall_accuracy'].sum()}"
)

print(
    f"Overall benchmark accuracy: "
    f"{df['overall_accuracy'].mean():.2%}"
)

print("\nRepeatability summary:")

print(
    repeatability.groupby("provider")[
        "all_repetitions_correct"
    ].sum().to_string()
)

print("\nFailure details:")

print(
    failures[
        [
            "run_id",
            "outcome",
            "expected_unit",
            "predicted_unit"
        ]
    ].to_string(index=False)
)

print(f"\nFigures saved to: {FIGURES_DIR}")
print(f"Tables saved to: {TABLES_DIR}")

print("\nAll analysis completed successfully.")
