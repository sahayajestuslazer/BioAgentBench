import re
import unicodedata

from pathlib import Path
import math

import pandas as pd
import numpy as np

from scipy.stats import linregress
from langchain.tools import tool


# Load biomedical dataset
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "immune_response.csv"
)

df = pd.read_csv(DATA_FILE)


def normalize_name(name):

    # Remove accents
    name = unicodedata.normalize("NFKD", name)

    name = "".join(
        char for char in name
        if not unicodedata.combining(char)
    )

    # Normalize capitalization
    name = name.casefold().strip()

    # Replace underscores with spaces
    name = name.replace("_", " ")

    # Remove repeated whitespace
    name = re.sub(r"\s+", " ", name)

    # Explicitly supported aliases
    aliases = {
        "antibody concentration": "antibody",
        "antibody level": "antibody",
        "antibody levels": "antibody",
        "viral load concentration": "viral load"
    }

    return aliases.get(name, name)

def available_biomarkers(dataset_id):

    rows = df[df["dataset_id"] == dataset_id]

    return sorted(
        rows["biomarker"].unique().tolist()
    )

# TOOL 1: Retrieve a single measurement
@tool
def get_measurement(
    dataset_id: str,
    biomarker: str,
    day: int
) -> dict:
    """Retrieve a biomedical measurement for a
    specified dataset, biomarker and observed day.
    Returns the original value, unit and source.
    """

    rows = df[
        (df["dataset_id"] == dataset_id)
        & (
            df["biomarker"].map(normalize_name)
            == normalize_name(biomarker)
        )
        & (df["day"] == day)
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected exactly one measurement. "
            f"Received dataset_id={dataset_id!r}, "
            f"biomarker={biomarker!r}, "
            f"day={day!r}. "
            f"Found {len(rows)} matching records. "
            f"Available biomarkers: "
            f"{available_biomarkers(dataset_id)}"
        )

    return rows.iloc[0].to_dict()


# TOOL 2: Retrieve a time series
@tool
def get_time_series(
    dataset_id: str,
    biomarker: str,
    start_day: int | None = None,
    end_day: int | None = None
) -> dict:
    """Retrieve chronological measurements for a
    dataset and biomarker. Optional start_day and
    end_day specify an inclusive time range.
    Returns days, values and measurement unit.
    """

    rows = df[
        (df["dataset_id"] == dataset_id)
        & (
            df["biomarker"].map(normalize_name)
            == normalize_name(biomarker)
        )
    ].sort_values("day")

    if start_day is not None:
        rows = rows[rows["day"] >= start_day]

    if end_day is not None:
        rows = rows[rows["day"] <= end_day]

    if rows.empty:
        raise ValueError(
            f"No measurements found for "
            f"dataset_id={dataset_id!r}, "
            f"biomarker={biomarker!r}, "
            f"start_day={start_day!r}, "
            f"end_day={end_day!r}. "
            f"Available biomarkers: "
            f"{available_biomarkers(dataset_id)}"
        )

    if rows["unit"].nunique() != 1:
        raise ValueError("Inconsistent units.")

    return {
        "dataset_id": dataset_id,
        "biomarker": rows["biomarker"].iloc[0],
        "days": rows["day"].tolist(),
        "values": rows["value"].tolist(),
        "unit": rows["unit"].iloc[0]
    }


# TOOL 3: Logarithmic conversion
@tool
def convert_log_concentration(
    log_value: float
) -> float:
    """Convert a base-10 logarithmic concentration
    into its corresponding linear concentration.
    """

    return 10 ** log_value


# TOOL 4: Percentage decrease
@tool
def calculate_percentage_decrease(
    initial_log_value: float,
    final_log_value: float
) -> float:
    """Calculate percentage decrease in linear
    concentration from two log10 measurements.
    Inputs must be logarithmic values in the
    same measurement unit.
    """

    initial = 10 ** initial_log_value
    final = 10 ** final_log_value

    return ((initial - final) / initial) * 100


# TOOL 5: Arithmetic mean
@tool
def calculate_mean(
    values: list[float]
) -> float:
    """Calculate the arithmetic mean of the
    supplied numerical values without performing
    any logarithmic or linear conversion.
    """

    if not values:
        raise ValueError("Values cannot be empty.")

    return float(np.mean(values))


# TOOL 6: Find peak measurement
@tool
def find_peak(
    days: list[int],
    values: list[float]
) -> dict:
    """Identify the observed day and value of the
    maximum measurement in a time series.
    """

    if not values or len(days) != len(values):
        raise ValueError(
            "Days and values must have equal "
            "nonzero lengths."
        )

    maximum = max(values)

    return {
        "days": [
            day for day, value in zip(days, values)
            if value == maximum
        ],
        "peak_value": maximum
    }


# TOOL 7: Concentration ratio
@tool
def calculate_concentration_ratio(
    numerator_log_value: float,
    denominator_log_value: float
) -> float:
    """Calculate the ratio of linear concentrations
    from two log10 measurements with compatible
    units. Returns numerator divided by denominator.
    """

    return 10 ** (
        numerator_log_value - denominator_log_value
    )


# TOOL 8: Exponential decay fitting
@tool
def fit_exponential_decay(
    days: list[int],
    log_values: list[float]
) -> dict:
    """Fit A(t) = A0 * exp(-k * (t - t0))
    using ordinary least squares regression on
    log10 concentrations against time in days.
    Returns decay rate k, initial concentration,
    reference day and R-squared.
    """

    if len(days) != len(log_values):
        raise ValueError(
            "Days and values must have equal lengths."
        )

    if len(days) < 3:
        raise ValueError(
            "At least three observations required."
        )

    if len(set(days)) < 3:
        raise ValueError(
            "At least three distinct days required."
        )

    reference_day = min(days)

    time_days = (
        np.array(days, dtype=float) - reference_day
    )

    fit = linregress(time_days, log_values)

    decay_rate = -fit.slope * math.log(10)

    if decay_rate <= 0:
        raise ValueError(
            "The fitted series does not exhibit "
            "positive exponential decay."
        )

    return {
        "decay_rate": float(decay_rate),
        "decay_rate_unit": "1/day",
        "initial_concentration": float(
            10 ** fit.intercept
        ),
        "reference_day": reference_day,
        "r_squared": float(fit.rvalue ** 2)
    }


# TOOL 9: Antibody half-life
@tool
def calculate_half_life(
    decay_rate: float
) -> float:
    """Calculate exponential decay half-life in
    days from a positive decay rate in 1/day.
    """

    if decay_rate <= 0:
        raise ValueError(
            "Decay rate must be positive."
        )

    return math.log(2) / decay_rate


# Common tool collection for all agents
SCIENTIFIC_TOOLS = [
    get_measurement,
    get_time_series,
    convert_log_concentration,
    calculate_percentage_decrease,
    calculate_mean,
    find_peak,
    calculate_concentration_ratio,
    fit_exponential_decay,
    calculate_half_life
]
