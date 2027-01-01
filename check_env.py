import os
from dotenv import load_dotenv

load_dotenv()

keys = [
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY"
]

for key in keys:
    if os.getenv(key):
        print(f"{key}: Loaded successfully")
    else:
        print(f"{key}: Missing")