from pathlib import Path
import re

import pandas as pd
from openpyxl import load_workbook


# Project paths
BASE_DIR = Path(__file__).resolve().parent

RAW_FILE = (
    BASE_DIR / "data" / "raw"
    / "jciinsight-8-169860-s109.xlsx"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "immune_response.csv"
)


# Dataset definitions
# Row numbers refer to the original Excel workbook.

datasets = [
    ("fig2a_infection", "Figure 2A",
     "Lucas et al. (2020)",
     "COVID-19 infection", 2, 6),

    ("fig2b_healthy", "Figure 2B",
     "Collier et al. (2021)",
     "Healthy", 2, 4),

    ("fig2c_chemotherapy", "Figure 2C",
     "Peeters et al. (2021)",
     "Chemotherapy", 2, 4),

    ("fig2d_immunotherapy", "Figure 2D",
     "Peeters et al. (2021)",
     "Immunotherapy", 2, 4),

    ("fig3_bayart", "Figure 3",
     "Bayart et al. (2021)",
     "Healthcare workers", 2, 7),

    ("fig3_collier", "Figure 3",
     "Collier et al. (2021)",
     "Vaccinated individuals", 12, 14),

    ("fig3_kontopoulou", "Figure 3",
     "Kontopoulou et al. (2022)",
     "Healthcare workers", 19, 24)
]


# Load original Excel workbook
workbook = load_workbook(
    RAW_FILE,
    data_only=True
)

records = []


# Process each dataset separately
for dataset_id, sheet, study, population, start, end in datasets:

    worksheet = workbook[sheet]

    for row in range(start, end + 1):

        day = worksheet.cell(row, 1).value

        for col in range(2, worksheet.max_column + 1):

            header = worksheet.cell(1, col).value
            value = worksheet.cell(row, col).value

            if header is None or value is None:
                continue

            # Separate biomarker name from its unit
            match = re.fullmatch(
                r"(.*?)\s*\((.*?)\)",
                header.strip()
            )

            if match is None:
                raise ValueError(
                    f"Unexpected header: {header}"
                )

            biomarker = match.group(1).strip()
            unit = match.group(2).strip()

            records.append({
                "dataset_id": dataset_id,
                "worksheet": sheet,
                "study": study,
                "population": population,
                "day": day,
                "biomarker": biomarker,
                "value": float(value),
                "unit": unit,
                "source_row": row,
                "source_column": col
            })


# Convert records into a DataFrame
df = pd.DataFrame(records)


# Validate processed data
assert len(df) == 75, "Unexpected measurement count"

assert df["dataset_id"].nunique() == 7

assert not df.isnull().any().any()

assert not df.duplicated(
    subset=["dataset_id", "day", "biomarker"]
).any()


# Save processed dataset
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)


# Display summary
print("\nPreprocessing completed successfully.")

print(f"Total measurements: {len(df)}")

print(
    f"Total datasets: "
    f"{df['dataset_id'].nunique()}"
)

print("\nMeasurements per dataset:")

print(df.groupby("dataset_id").size())

print("\nFirst five records:")

print(df.head().to_string(index=False))

print(f"\nSaved to: {OUTPUT_FILE}")
