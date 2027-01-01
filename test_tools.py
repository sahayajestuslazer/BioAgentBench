import time
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()


# Define a scientific tool
@tool
def convert_log_concentration(log_value: float) -> float:
    """Convert log10 antibody concentration into U/mL."""

    return 10 ** log_value


# Define available models
models = {
    "OpenAI": lambda: ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    ),

    "Google": lambda: ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    ),

    "Groq": lambda: ChatGroq(
        model="qwen/qwen3.8-27b",
        temperature=0
    )
}


# Common benchmark prompt
prompt = (
    "An antibody concentration is recorded as "
    "4.2 log10 U/mL. Use the available tool "
    "to convert it into U/mL."
)


# Test each model
for name, create_model in models.items():

    print(f"\n{'=' * 50}")
    print(f"Testing {name}")
    print("=" * 50)

    try:
        model = create_model()

        agent = create_agent(
            model=model,
            tools=[convert_log_concentration],
            system_prompt=(
                "You are a biomedical research assistant. "
                "Use scientific tools for calculations."
            )
        )

        start_time = time.perf_counter()

        result = agent.invoke(
            {"messages": [
                {"role": "user", "content": prompt}
            ]},
            config={"recursion_limit": 10}
        )

        latency = time.perf_counter() - start_time

        tool_used = False

        # Inspect the execution trace
        for message in result["messages"]:

            print(f"\nMessage type: {message.type}")

            if getattr(message, "tool_calls", None):
                print(f"Tool calls: {message.tool_calls}")

            if message.type == "tool":
                tool_used = True
                print(f"Tool result: {message.content}")

        print("\nFinal answer:")
        print(result["messages"][-1].content)

        print(f"\nTool executed: {tool_used}")
        print(f"Latency: {latency:.2f} seconds")

    except Exception as e:
        print(f"Error: {e}")
