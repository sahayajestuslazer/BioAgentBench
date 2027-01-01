import hashlib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

metadata_file = (
    BASE_DIR / "results" / "experiment_metadata.json"
)

metadata = json.loads(
    metadata_file.read_text(encoding="utf-8")
)

expected_hashes = metadata["configuration"]["file_hashes"]

passed = 0

print("=" * 65)
print("EXPERIMENT REPRODUCIBILITY CHECK")
print("=" * 65)

for filename, expected_hash in expected_hashes.items():

    if filename == "evaluator.py":
        path = (
            BASE_DIR
            / "results"
            / "evaluation_v1"
            / "evaluator.py"
        )
    else:
        path = BASE_DIR / filename

    if not path.exists():
        print(f"MISSING | {filename}")
        continue

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_hash == expected_hash:
        print(f"PASS | {filename}")
        passed += 1
    else:
        print(f"FAIL | {filename}")

print("=" * 65)
print(f"Files verified: {passed}/{len(expected_hashes)}")

if passed == len(expected_hashes):
    print("All original experimental file hashes match.")
else:
    print("Some experimental files require investigation.")
