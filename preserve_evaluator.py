import hashlib
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

source = BASE_DIR / "evaluator.py"

destination = (
    BASE_DIR
    / "results"
    / "evaluation_v1"
    / "evaluator.py"
)

metadata_file = (
    BASE_DIR
    / "results"
    / "experiment_metadata.json"
)

original = source.read_bytes()

reconstructed = re.sub(
    rb'(?m)^[ \t]*"ratio\(dimensionless\)": "ratio",?[ \t]*\r?\n',
    b"",
    original
)

reconstructed = re.sub(
    rb'(?m)^[ \t]*"dimensionlessratio": "ratio",?[ \t]*\r?\n',
    b"",
    reconstructed
)

reconstructed = re.sub(
    rb'("times": "ratio"),(\r?\n[ \t]*})',
    rb'\1\2',
    reconstructed
)

destination.parent.mkdir(
    parents=True,
    exist_ok=True
)

destination.write_bytes(reconstructed)

print("Reconstructed evaluator saved to:")
print(destination)

print("\nReconstructed evaluator SHA-256:")
print(hashlib.sha256(reconstructed).hexdigest())

print("\nOriginal experiment metadata:")
print(metadata_file.read_text(encoding="utf-8"))
