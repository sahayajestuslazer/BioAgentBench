import json
import math
from pathlib import Path

from scientific_tools import (
    get_measurement,
    get_time_series,
    convert_log_concentration,
    calculate_percentage_decrease,
    calculate_mean,
    find_peak,
    calculate_concentration_ratio,
    fit_exponential_decay,
    calculate_half_life,
    SCIENTIFIC_TOOLS
)


BASE_DIR = Path(__file__).resolve().parent

with open(
    BASE_DIR / "benchmark" / "tasks.json",
    encoding="utf-8"
) as f:
    tasks = json.load(f)

ground_truth = {
    task["task_id"]: task["ground_truth"]
    for task in tasks
}

results = {}


def retrieve(dataset_id, biomarker, day):

    result = get_measurement.invoke({
        "dataset_id": dataset_id,
        "biomarker": biomarker,
        "day": day
    })

    return result["value"]


# T01
results["T01"] = retrieve(
    "fig2a_infection", "Viral Load", 5
)


# T02
results["T02"] = retrieve(
    "fig2b_healthy", "Antibody", 165
)


# T03
bayart_28 = retrieve(
    "fig3_bayart", "Antibody", 28
)

results["T03"] = convert_log_concentration.invoke({
    "log_value": bayart_28
})


# T04
bayart_180 = retrieve(
    "fig3_bayart", "Antibody", 180
)

results["T04"] = calculate_percentage_decrease.invoke({
    "initial_log_value": bayart_28,
    "final_log_value": bayart_180
})


# T05
viral_load = get_time_series.invoke({
    "dataset_id": "fig2a_infection",
    "biomarker": "Viral Load"
})

results["T05"] = calculate_mean.invoke({
    "values": viral_load["values"]
})


# T06
kontopoulou = get_time_series.invoke({
    "dataset_id": "fig3_kontopoulou",
    "biomarker": "Antibody"
})

peak = find_peak.invoke({
    "days": kontopoulou["days"],
    "values": kontopoulou["values"]
})

assert len(peak["days"]) == 1

results["T06"] = peak["days"][0]


# T07
cd4 = retrieve(
    "fig2a_infection", "Naive CD4+ T-cell", 15
)

cd8 = retrieve(
    "fig2a_infection", "Naive CD8+ T-cell", 15
)

results["T07"] = calculate_concentration_ratio.invoke({
    "numerator_log_value": cd4,
    "denominator_log_value": cd8
})


# T08
immunotherapy = retrieve(
    "fig2d_immunotherapy", "Antibody", 49
)

chemotherapy = retrieve(
    "fig2c_chemotherapy", "Antibody", 49
)

results["T08"] = calculate_concentration_ratio.invoke({
    "numerator_log_value": immunotherapy,
    "denominator_log_value": chemotherapy
})


# T09
bayart = get_time_series.invoke({
    "dataset_id": "fig3_bayart",
    "biomarker": "Antibody",
    "start_day": 28,
    "end_day": 180
})

fit = fit_exponential_decay.invoke({
    "days": bayart["days"],
    "log_values": bayart["values"]
})

results["T09"] = fit["decay_rate"]


# T10
results["T10"] = calculate_half_life.invoke({
    "decay_rate": fit["decay_rate"]
})


# Verify against ground truth
passed = 0

print("=" * 65)
print("SCIENTIFIC TOOL VALIDATION")
print("=" * 65)

print(f"Available tools: {len(SCIENTIFIC_TOOLS)}")

for task_id, actual in results.items():

    expected = ground_truth[task_id]

    success = math.isclose(
        actual,
        expected,
        rel_tol=1e-9,
        abs_tol=1e-9
    )

    status = "PASS" if success else "FAIL"

    if success:
        passed += 1

    print(
        f"{task_id}: {status} | "
        f"Actual: {actual:.8f} | "
        f"Expected: {expected:.8f}"
    )

print("=" * 65)

print(f"Tests passed: {passed}/{len(tasks)}")

assert passed == len(tasks), "Tool validation failed."

print("All scientific tools validated successfully.")
