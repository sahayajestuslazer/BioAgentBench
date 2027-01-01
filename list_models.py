import os
from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv()

# Google Gemini models
print("\n" + "=" * 50)
print("Available Google Gemini models")
print("=" * 50)

try:
    google_client = genai.Client(
        api_key=os.getenv("GOOGLE_API_KEY")
    )

    for model in google_client.models.list():
        print(model.name)

except Exception as e:
    print(f"Error: {e}")


# Groq models
print("\n" + "=" * 50)
print("Available Groq models")
print("=" * 50)

try:
    groq_client = Groq(
        api_key=os.getenv("GROQ_API_KEY")
    )

    for model in groq_client.models.list().data:
        print(model.id)

except Exception as e:
    print(f"Error: {e}")
