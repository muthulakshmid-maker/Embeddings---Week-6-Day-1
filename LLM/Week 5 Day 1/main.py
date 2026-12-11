import csv
import time
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from streaming import router as streaming_router

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(streaming_router)


def ask_openai(prompt):
    """Simulate an OpenAI API response."""

    print("\nConnecting to OpenAI (Mock Mode)...")
    time.sleep(1)

    answer = f"OpenAI Mock Answer: {prompt}"

    return {
        "model": "gpt-4o-mini (simulated)",
        "answer": answer,
        "prompt_tokens": len(prompt.split()),
        "completion_tokens": len(answer.split()),
    }


def ask_claude(prompt, system):
    """Simulate an Anthropic API response."""

    print("\nConnecting to Claude (Mock Mode)...")
    time.sleep(1)

    answer = f"Claude Mock Answer: {prompt}"

    return {
        "model": "claude-3-haiku (simulated)",
        "answer": answer,
        "input_tokens": len(prompt.split()),
        "output_tokens": len(answer.split()),
        "system": system,
    }


questions = [
    "What is Artificial Intelligence?",
    "Explain Python programming.",
    "What is machine learning?",
]

system_message = "You are a helpful assistant."

for question in questions:
    print("\n" + "=" * 50)
    print("QUESTION:", question)

    openai_result = ask_openai(question)

    print("\nOPENAI")
    print("Model:", openai_result["model"])
    print("Answer:", openai_result["answer"])
    print("Prompt tokens:", openai_result["prompt_tokens"])
    print("Completion tokens:", openai_result["completion_tokens"])

    claude_result = ask_claude(question, system_message)

    print("\nANTHROPIC")
    print("Model:", claude_result["model"])
    print("Answer:", claude_result["answer"])
    print("Input tokens:", claude_result["input_tokens"])
    print("Output tokens:", claude_result["output_tokens"])


@app.get("/usage")
def get_usage():
    log_file = Path(__file__).parent / "usage.csv"

    if not log_file.exists():
        return {
            "date": date.today().isoformat(),
            "total_tokens": 0,
            "total_cost": 0.0,
        }

    total_tokens = 0
    total_cost = 0.0
    today = date.today().isoformat()

    with open(log_file, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row["timestamp"].startswith(today):
                total_tokens += int(row["total_tokens"])
                total_cost += float(row["cost"])

    return {
        "date": today,
        "total_tokens": total_tokens,
        "total_cost": round(total_cost, 6),
    }


DAILY_BUDGET = 1.00


@app.get("/budget/check")
def check_daily_budget():
    log_file = Path(__file__).parent / "usage.csv"

    today = date.today().isoformat()
    total_cost = 0.0

    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            for row in reader:
                if row["timestamp"].startswith(today):
                    total_cost += float(row["cost"])

    if total_cost >= DAILY_BUDGET:
        raise HTTPException(
            status_code=429,
            detail="Daily API budget exceeded",
        )

    return {
        "message": "Daily budget available",
        "spent": round(total_cost, 6),
        "budget": DAILY_BUDGET,
        "remaining": round(DAILY_BUDGET - total_cost, 6),
    }


def ensure_daily_budget_available():
    log_file = Path(__file__).parent / "usage.csv"

    today = date.today().isoformat()
    total_cost = 0.0

    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as file:
            reader = csv.DictReader(file)

            for row in reader:
                if row["timestamp"].startswith(today):
                    total_cost += float(row["cost"])

    if total_cost >= DAILY_BUDGET:
        raise HTTPException(
            status_code=429,
            detail="Daily API budget exceeded",
        )
