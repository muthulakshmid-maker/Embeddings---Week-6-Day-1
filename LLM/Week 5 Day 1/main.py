import time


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
