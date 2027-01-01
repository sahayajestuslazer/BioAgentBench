import json
import math
import re
from collections import Counter

# Normalize equivalent measurement units
def normalize_unit(unit):

    if not isinstance(unit, str):
        return ""

    unit = unit.strip().casefold()

    unit = unit.replace("₁₀", "10")
    unit = unit.replace("⁻¹", "^-1")
    unit = re.sub(r"\s+", "", unit)

    aliases = {
        "percent": "%",
        "percentage": "%",
        "day": "days",
        "1/day": "day^-1",
        "day-1": "day^-1",
        "days^-1": "day^-1",
        "perday": "day^-1",
        "dimensionless": "ratio",
        "unitless": "ratio",
        "fold": "ratio",
        "times": "ratio",
        "ratio(dimensionless)": "ratio",
        "dimensionlessratio": "ratio",
    }

    return aliases.get(unit, unit)

# Check required JSON structure
def valid_answer_structure(obj):

    return (
        isinstance(obj, dict)
        and set(obj.keys()) == {
            "answer",
            "unit",
            "explanation"
        }
        and isinstance(obj["unit"], str)
        and isinstance(obj["explanation"], str)
        and (
            obj["answer"] is None
            or type(obj["answer"]) in (int, float)
        )
    )

# Extract JSON from agent response
def parse_answer(text):

    if not isinstance(text, str):
        return None, False

    # First attempt: strict JSON parsing
    try:

        obj = json.loads(text.strip())

        if valid_answer_structure(obj):
            return obj, True

        if isinstance(obj, dict):
            return obj, False

    except json.JSONDecodeError:
        pass

    # Second attempt: extract embedded JSON
    decoder = json.JSONDecoder()
    candidates = []

    for index, char in enumerate(text):

        if char != "{":
            continue

        try:

            obj, _ = decoder.raw_decode(
                text[index:]
            )

            if (
                isinstance(obj, dict)
                and "answer" in obj
                and "unit" in obj
            ):
                candidates.append(obj)

        except json.JSONDecodeError:
            continue

    # Reject ambiguous multiple answers
    if len(candidates) == 1:
        return candidates[0], False

    return None, False

# Validate a numerical answer
def evaluate_numeric(predicted, expected, tolerance):

    if type(predicted) not in (int, float):
        return False, None

    predicted = float(predicted)

    if not math.isfinite(predicted):
        return False, None

    absolute_error = abs(predicted - expected)

    if expected == 0:

        return (
            absolute_error <= tolerance,
            None
        )

    relative_error = (
        absolute_error / abs(expected)
    )

    correct = relative_error <= tolerance

    return correct, relative_error

# Analyze the tool execution trace
def evaluate_tools(result, task):

    calls = result.get("tool_calls", [])
    responses = result.get("tool_results", [])

    expected_tools = set(
        task["expected_tools"]
    )

    actual_tools = {
        call["name"]
        for call in calls
    }

    coverage = (
        len(expected_tools & actual_tools)
        / len(expected_tools)
        if expected_tools else 1.0
    )

    # Identify identical tool calls
    signatures = []

    for call in calls:

        signature = (
            call["name"],
            json.dumps(
                call["args"],
                sort_keys=True,
                ensure_ascii=False
            )
        )

        signatures.append(signature)

    counts = Counter(signatures)

    duplicate_calls = sum(
        count - 1
        for count in counts.values()
        if count > 1
    )

    # Match tool responses to tool calls
    call_names = {
        call.get("id"): call["name"]
        for call in calls
        if call.get("id") is not None
    }

    errors = 0
    pending_errors = set()
    recovered_tools = set()

    for response in responses:

        name = (
            response.get("name")
            or call_names.get(
                response.get("tool_call_id")
            )
        )

        status = response.get("status")

        if status == "error":

            errors += 1

            if name:
                pending_errors.add(name)

        elif status == "success":

            if name in pending_errors:

                recovered_tools.add(name)
                pending_errors.remove(name)

    return {
        "reference_tool_coverage": coverage,
        "all_reference_tools_called": (
            expected_tools.issubset(actual_tools)
        ),
        "duplicate_tool_calls": duplicate_calls,
        "tool_error_count": errors,
        "tool_recovery_observed": bool(
            recovered_tools
        ),
        "actual_tools": sorted(actual_tools)
    }

# Evaluate one benchmark run
def evaluate_result(result, task):

    execution_success = (
        result.get("status") == "success"
    )

    parsed, json_compliance = parse_answer(
        result.get("final_answer", "")
    )

    predicted = (
        parsed.get("answer")
        if parsed else None
    )

    predicted_unit = (
        parsed.get("unit")
        if parsed else None
    )

    task_completed = (
        execution_success
        and type(predicted) in (int, float)
        and math.isfinite(predicted)
    )

    numeric_correct, relative_error = (
        evaluate_numeric(
            predicted,
            task["ground_truth"],
            task["relative_tolerance"]
        )
    )

    unit_correct = (
        normalize_unit(predicted_unit)
        == normalize_unit(task["unit"])
    )

    overall_correct = (
        task_completed
        and numeric_correct
        and unit_correct
    )

    # Classify unsuccessful outcomes
    if not execution_success:

        error = result.get("error", "").lower()

        if (
            "429" in error
            or "rate limit" in error
            or "rate_limit" in error
        ):
            outcome = "api_rate_limit"

        elif "recursion limit" in error:
            outcome = "recursion_limit"

        else:
            outcome = "execution_error"

    elif not task_completed:
        outcome = "incomplete_answer"

    elif not numeric_correct:
        outcome = "incorrect_number"

    elif not unit_correct:
        outcome = "incorrect_unit"

    else:
        outcome = "correct"

    # Failed executions may not have a trace
    trace_available = (
        "tool_calls" in result
        and "tool_results" in result
    )

    tool_metrics = (
        evaluate_tools(result, task)
        if trace_available
        else {
            "reference_tool_coverage": None,
            "all_reference_tools_called": None,
            "duplicate_tool_calls": None,
            "tool_error_count": None,
            "tool_recovery_observed": None,
            "actual_tools": None
        }
    )

    return {
        "provider": result["provider"],
        "model": result["model"],
        "task_id": task["task_id"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "repetition": result.get("repetition"),

        "ground_truth": task["ground_truth"],
        "predicted_answer": predicted,

        "expected_unit": task["unit"],
        "predicted_unit": predicted_unit,

        "execution_success": execution_success,
        "task_completed": task_completed,
        "numerical_accuracy": numeric_correct,
        "unit_accuracy": unit_correct,
        "overall_accuracy": overall_correct,
        "json_compliance": json_compliance,

        "relative_error": relative_error,
        "outcome": outcome,

        "latency_seconds": result.get(
            "latency_seconds"
        ),

        "model_calls": result.get("model_calls"),
        "tool_call_count": result.get(
            "tool_call_count"
        ),

        "input_tokens": result.get("input_tokens"),
        "output_tokens": result.get("output_tokens"),
        "total_tokens": result.get("total_tokens"),

        "token_usage_complete": result.get(
            "token_usage_complete", False
        ),

        "trace_available": trace_available,

        **tool_metrics
    }