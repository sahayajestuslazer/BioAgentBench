import time

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage

from scientific_tools import SCIENTIFIC_TOOLS


load_dotenv()


# Model configuration
MODEL_CONFIG = {
    "openai": "gpt-4o-mini",
    "google": "gemini-3.5-flash-lite",
    "groq": "qwen/qwen3.8-27b"
}


# Common system prompt for all agents
SYSTEM_PROMPT = """
You are a biomedical research assistant analyzing
published immune response measurements.

Follow these instructions:

1. Use the available scientific tools to retrieve
   data and perform numerical calculations.

2. Do not invent measurements or use external data.

3. Pay attention to logarithmic and linear units.

4. Use compatible measurement units when comparing
   concentrations.

5. Follow the mathematical method specified in
   the question.

6. Do not make clinical recommendations.

7. Return your final answer as a JSON object
   containing exactly these three fields:

   {
       "answer": numerical_value,
       "unit": "measurement_unit",
       "explanation": "brief explanation"
   }

Do not include Markdown code fences around the JSON.
If the task cannot be completed, return null as
the answer and explain the reason.
"""


# Initialize the selected LLM
def get_model(provider):

    if provider == "openai":

        return ChatOpenAI(
            model=MODEL_CONFIG[provider],
            temperature=0
        )

    elif provider == "google":

        return ChatGoogleGenerativeAI(
            model=MODEL_CONFIG[provider]
        )

    elif provider == "groq":

        return ChatGroq(
            model=MODEL_CONFIG[provider],
            temperature=0,
            max_tokens=256
        )

    else:

        raise ValueError(
            f"Unsupported provider: {provider}"
        )


# Normalize provider-specific response formats
def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):

                if block.get("type") == "text":
                    parts.append(
                        block.get("text", "")
                    )

        return "\n".join(parts)

    return str(content)

@wrap_tool_call
def handle_tool_errors(request, handler):

    try:
        return handler(request)

    except Exception as e:

        return ToolMessage(
            content=(
                f"Tool execution failed: {e}. "
                "Review the supplied arguments "
                "and correct them if possible."
            ),
            tool_call_id=request.tool_call["id"],
            status="error"
        )
    
# Create the common LangChain agent
def build_agent(provider):

    model = get_model(provider)

    return create_agent(
        model=model,
        tools=SCIENTIFIC_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=[handle_tool_errors]
    )


# Execute a benchmark question
def run_agent(provider, question):

    start_time = time.perf_counter()

    try:

        agent = build_agent(provider)

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            },
            config={
                "recursion_limit": 25
            }
        )

        latency = (
            time.perf_counter() - start_time
        )

        tool_calls = []
        tool_results = []

        input_tokens = 0
        output_tokens = 0
        total_tokens = 0

        usage_records = 0
        model_calls = 0

        # Extract execution information
        for message in result["messages"]:

            if message.type == "ai":

                model_calls += 1

                usage = getattr(
                    message,
                    "usage_metadata",
                    None
                )

                if usage:

                    usage_records += 1

                    input_tokens += usage.get(
                        "input_tokens", 0
                    )

                    output_tokens += usage.get(
                        "output_tokens", 0
                    )

                    total_tokens += usage.get(
                        "total_tokens", 0
                    )

                for call in getattr(
                    message,
                    "tool_calls",
                    []
                ):

                    tool_calls.append({
                        "name": call["name"],
                        "args": call["args"],
                        "id": call.get("id")
                    })

            elif message.type == "tool":

                tool_results.append({
                    "name": message.name,
                    "tool_call_id": (
                        message.tool_call_id
                    ),
                    "status": getattr(
                        message, "status", None
                    ),
                    "content": message.content
                })

        final_answer = extract_text(
            result["messages"][-1].content
        )

        return {
            "provider": provider,
            "model": MODEL_CONFIG[provider],
            "question": question,
            "status": "success",
            "final_answer": final_answer,
            "latency_seconds": latency,
            "model_calls": model_calls,
            "tool_call_count": len(tool_calls),
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "token_usage_complete": (
                usage_records == model_calls
                and model_calls > 0
            )
        }

    except Exception as e:

        return {
            "provider": provider,
            "model": MODEL_CONFIG.get(provider),
            "question": question,
            "status": "failed",
            "error": str(e),
            "latency_seconds": (
                time.perf_counter() - start_time
            )
        }
