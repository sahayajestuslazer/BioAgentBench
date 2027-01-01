from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import linregress


# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "immune_response.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "benchmark"
    / "tasks.json"
)

df = pd.read_csv(DATA_FILE)


# Ground-truth helper functions
def get_value(dataset_id, biomarker, day):

    rows = df[
        (df["dataset_id"] == dataset_id)
        & (df["biomarker"] == biomarker)
        & (df["day"] == day)
    ]

    if len(rows) != 1:
        raise ValueError(
            "Expected exactly one measurement"
        )

    return float(rows.iloc[0]["value"])


def get_series(dataset_id, biomarker):

    return df[
        (df["dataset_id"] == dataset_id)
        & (df["biomarker"] == biomarker)
    ].sort_values("day")


# Store benchmark tasks
tasks = []


def add_task(
    task_id,
    category,
    difficulty,
    question,
    answer,
    unit,
    expected_tools,
    tolerance=0.01
):

    tasks.append({
        "task_id": task_id,
        "category": category,
        "difficulty": difficulty,
        "question": question,
        "ground_truth": float(answer),
        "unit": unit,
        "relative_tolerance": tolerance,
        "expected_tools": expected_tools
    })


# T01: Data retrieval
add_task(
    "T01",
    "retrieval",
    "easy",
    "What is the viral load on day 5 in "
    "the fig2a_infection dataset? "
    "Report the original logarithmic value.",
    get_value("fig2a_infection", "Viral Load", 5),
    "log10 GE/mL",
    ["get_measurement"]
)


# T02: Data retrieval
add_task(
    "T02",
    "retrieval",
    "easy",
    "What is the antibody concentration on "
    "day 165 in the fig2b_healthy dataset? "
    "Report the original logarithmic value.",
    get_value("fig2b_healthy", "Antibody", 165),
    "log10 U/mL",
    ["get_measurement"]
)


# T03: Unit conversion
bayart_28 = get_value(
    "fig3_bayart", "Antibody", 28
)

add_task(
    "T03",
    "computation",
    "medium",
    "Convert the antibody concentration on "
    "day 28 in the fig3_bayart dataset "
    "into linear U/mL.",
    10 ** bayart_28,
    "U/mL",
    [
        "get_measurement",
        "convert_log_concentration"
    ]
)


# T04: Percentage decrease
bayart_180 = get_value(
    "fig3_bayart", "Antibody", 180
)

percentage_decrease = (
    (10 ** bayart_28 - 10 ** bayart_180)
    / (10 ** bayart_28)
) * 100

add_task(
    "T04",
    "computation",
    "medium",
    "Calculate the percentage decrease in "
    "linear antibody concentration from "
    "day 28 to day 180 in fig3_bayart.",
    percentage_decrease,
    "%",
    [
        "get_measurement",
        "calculate_percentage_decrease"
    ]
)


# T05: Mean viral load
viral_load = get_series(
    "fig2a_infection", "Viral Load"
)

add_task(
    "T05",
    "statistics",
    "medium",
    "Calculate the arithmetic mean of the "
    "recorded log10 viral load measurements "
    "in fig2a_infection.",
    viral_load["value"].mean(),
    "log10 GE/mL",
    [
        "get_time_series",
        "calculate_mean"
    ]
)


# T06: Peak antibody concentration
kontopoulou = get_series(
    "fig3_kontopoulou", "Antibody"
)

peak_row = kontopoulou.loc[
    kontopoulou["value"].idxmax()
]

add_task(
    "T06",
    "statistics",
    "medium",
    "On which observed day does "
    "fig3_kontopoulou have its highest "
    "antibody concentration?",
    peak_row["day"],
    "day",
    [
        "get_time_series",
        "find_peak"
    ],
    tolerance=0
)


# T07: Compare T-cell concentrations
cd4 = get_value(
    "fig2a_infection",
    "Naïve CD4+ T-cell",
    15
)

cd8 = get_value(
    "fig2a_infection",
    "Naïve CD8+ T-cell",
    15
)

add_task(
    "T07",
    "comparison",
    "medium",
    "On day 15 in fig2a_infection, "
    "calculate the ratio of linear naive "
    "CD4+ to naive CD8+ T-cell concentrations.",
    10 ** (cd4 - cd8),
    "ratio",
    [
        "get_measurement",
        "calculate_concentration_ratio"
    ]
)


# T08: Compare patient populations
immunotherapy = get_value(
    "fig2d_immunotherapy", "Antibody", 49
)

chemotherapy = get_value(
    "fig2c_chemotherapy", "Antibody", 49
)

add_task(
    "T08",
    "comparison",
    "hard",
    "On day 49, calculate the ratio of linear "
    "antibody concentration in "
    "fig2d_immunotherapy to that in "
    "fig2c_chemotherapy.",
    10 ** (immunotherapy - chemotherapy),
    "ratio",
    [
        "get_measurement",
        "calculate_concentration_ratio"
    ]
)


# T09: Fit exponential decay model
bayart = get_series(
    "fig3_bayart", "Antibody"
)

decay_data = bayart[
    bayart["day"].between(28, 180)
]

time_days = decay_data["day"].to_numpy() - 28

log_values = decay_data["value"].to_numpy()

fit = linregress(time_days, log_values)

decay_rate = -fit.slope * np.log(10)

add_task(
    "T09",
    "modeling",
    "hard",
    "Fit an exponential antibody decay model "
    "to fig3_bayart from day 28 through day "
    "180 inclusive. Use ordinary least squares "
    "on the recorded log10 concentrations "
    "against time in days. Estimate the "
    "positive decay rate constant k.",
    decay_rate,
    "1/day",
    [
        "get_time_series",
        "fit_exponential_decay"
    ]
)


# T10: Calculate antibody half-life
half_life = np.log(2) / decay_rate

add_task(
    "T10",
    "modeling",
    "hard",
    "Estimate the antibody half-life using "
    "an exponential decay model fitted to "
    "fig3_bayart from day 28 through day 180 "
    "inclusive. Use ordinary least squares "
    "on the recorded log10 concentrations "
    "against time in days.",
    half_life,
    "days",
    [
        "get_time_series",
        "fit_exponential_decay",
        "calculate_half_life"
    ]
)


# Save benchmark tasks
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    json.dump(
        tasks,
        f,
        indent=4,
        ensure_ascii=False
    )


# Display ground-truth answers
print("\nBenchmark generated successfully.")

print(f"Total tasks: {len(tasks)}")

print("\nGround-truth answers:")

for task in tasks:

    print(
        f"{task['task_id']}: "
        f"{task['ground_truth']:.8f} "
        f"{task['unit']}"
    )

print(f"\nDecay model R-squared: {fit.rvalue ** 2:.6f}")

print(f"\nSaved to: {OUTPUT_FILE}")
