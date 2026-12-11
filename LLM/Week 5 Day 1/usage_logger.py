import csv
from datetime import datetime
from pathlib import Path

LOG_FILE = Path(__file__).parent / "usage.csv"

HEADERS = [
    "timestamp",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cost",
]


def save_usage(model, prompt_tokens, completion_tokens, cost):
    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HEADERS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "timestamp": datetime.now().isoformat(),
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "cost": cost,
            }
        )


if __name__ == "__main__":
    save_usage(
        model="gpt-4o",
        prompt_tokens=412,
        completion_tokens=100,
        cost=0.002030,
    )

    print("Usage saved successfully!")
