import json
from pathlib import Path

CONFIG_FILE = Path(__file__).parent / "config.json"


def calculate_cost(prompt_tokens, completion_tokens, model):
    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = json.load(file)

    if model not in config["models"]:
        raise ValueError(f"Pricing not found for model: {model}")

    pricing = config["models"][model]

    input_cost = prompt_tokens * pricing["input_cost_per_1m_tokens"] / 1_000_000

    output_cost = completion_tokens * pricing["output_cost_per_1m_tokens"] / 1_000_000

    return input_cost + output_cost


if __name__ == "__main__":
    cost = calculate_cost(
        prompt_tokens=412,
        completion_tokens=100,
        model="gpt-4o",
    )

    print(f"Total API cost: ${cost:.6f}")
