from cost_tracker import calculate_cost
from usage_logger import save_usage


def track_response_usage(response, model):
    usage = response.usage

    if usage is None:
        raise ValueError("Usage information is missing")

    prompt_tokens = usage.prompt_tokens
    completion_tokens = usage.completion_tokens

    cost = calculate_cost(
        prompt_tokens,
        completion_tokens,
        model,
    )

    save_usage(
        model,
        prompt_tokens,
        completion_tokens,
        cost,
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost": round(cost, 6),
    }
