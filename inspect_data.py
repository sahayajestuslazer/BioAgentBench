from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed"
    / "immune_response.csv"
)

df = pd.read_csv(DATA_FILE)

for dataset_id, group in df.groupby("dataset_id"):

    print("\n" + "=" * 70)
    print(f"Dataset: {dataset_id}")
    print("=" * 70)

    print(f"Study: {group['study'].iloc[0]}")
    print(f"Population: {group['population'].iloc[0]}")

    print("\nAvailable days:")
    print(sorted(group["day"].unique().tolist()))

    print("\nBiomarkers and units:")
    print(
        group[["biomarker", "unit"]]
        .drop_duplicates()
        .to_string(index=False)
    )

    print("\nMeasurements:")
    print(
        group[["day", "biomarker", "value", "unit"]]
        .to_string(index=False)
    )
