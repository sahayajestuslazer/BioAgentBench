from pathlib import Path
from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent

# Load actual API keys without displaying them.
config = dotenv_values(BASE_DIR / ".env")

key_names = [
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY"
]

secrets = {
    name: config.get(name)
    for name in key_names
    if config.get(name)
}

excluded_dirs = {
    ".venv",
    ".git",
    "__pycache__",
    "venv"
}

extensions = {
    ".py",
    ".json",
    ".csv",
    ".md",
    ".txt",
    ".log",
    ".yaml",
    ".yml",
    ".toml"
}

findings = []
scanned_files = 0

print("BIOAGENTBENCH SECURITY CHECK")
print("=" * 50)

for name in key_names:
    status = "Loaded" if name in secrets else "Missing"
    print(f"{name}: {status}")

for path in BASE_DIR.rglob("*"):

    if not path.is_file():
        continue

    relative_path = path.relative_to(BASE_DIR)

    if any(
        part in excluded_dirs
        for part in relative_path.parts
    ):
        continue

    if path.name == ".env":
        continue

    if path.suffix.lower() not in extensions:
        continue

    content = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    scanned_files += 1

    for name, secret in secrets.items():

        if secret in content:
            findings.append((relative_path, name))

print(f"\nFiles scanned: {scanned_files}")

if findings:

    print("\nWARNING: Potential secret exposure")

    for path, name in findings:
        print(f"{path}: {name}")

elif len(secrets) != len(key_names):

    print("\nINCOMPLETE: Some API keys were unavailable.")

else:

    print("\nPASS: No configured API keys found")
    print("outside the .env file.")

print("\nSecurity check completed.")
