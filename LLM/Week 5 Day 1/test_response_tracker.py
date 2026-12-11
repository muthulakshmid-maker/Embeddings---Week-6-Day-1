from types import SimpleNamespace

from response_tracker import track_response_usage

response = SimpleNamespace(
    usage=SimpleNamespace(
        prompt_tokens=412,
        completion_tokens=100,
    )
)

model = "gpt-4o"

result = track_response_usage(response, model)

print("Actual prompt tokens:", result["prompt_tokens"])
print("Actual completion tokens:", result["completion_tokens"])
print("Total tokens:", result["total_tokens"])
print("Actual cost: $", result["cost"])
