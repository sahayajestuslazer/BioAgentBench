import time
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

models = {
    "OpenAI": lambda: ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    ),

    "Google": lambda: ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        #temperature=0
    ),

    "Groq": lambda: ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0
    )
}

prompt = "What is an antibody? Answer in one sentence."

for name, create_model in models.items():

    print(f"\n{'=' * 50}")
    print(f"Testing {name}")
    print("=" * 50)

    try:
        model = create_model()

        start_time = time.perf_counter()

        response = model.invoke(prompt)

        latency = time.perf_counter() - start_time

        print("Status: SUCCESS")
        print(f"Response: {response.content}")
        print(f"Latency: {latency:.2f} seconds")
        print(f"Token usage: {response.usage_metadata}")

    except Exception as e:
        print("Status: FAILED")
        print(f"Error: {e}")
