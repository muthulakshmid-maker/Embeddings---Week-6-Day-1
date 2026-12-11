from cost_tracker import calculate_cost
from token_counter import count_tokens
from usage_logger import save_usage

messages = [{"role": "user", "content": "Explain Python programming."}]

model = "gpt-4o"

estimated_tokens = count_tokens(messages, model)

actual_prompt_tokens = estimated_tokens
actual_completion_tokens = 50

cost = calculate_cost(
    actual_prompt_tokens,
    actual_completion_tokens,
    model,
)

save_usage(
    model,
    actual_prompt_tokens,
    actual_completion_tokens,
    cost,
)

print("Estimated input tokens:", estimated_tokens)
print("Actual input tokens:", actual_prompt_tokens)
print("Completion tokens:", actual_completion_tokens)
print(f"Cost: ${cost:.6f}")
print("Usage saved successfully!")
