import tiktoken

MODEL_CONTEXT_LIMITS = {
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
}


def count_tokens(messages, model="gpt-4o"):
    if model not in MODEL_CONTEXT_LIMITS:
        raise ValueError(f"Unsupported model: {model}")

    encoding = tiktoken.encoding_for_model(model)

    total_tokens = 0

    for message in messages:
        total_tokens += 4

        for value in message.values():
            if isinstance(value, str):
                total_tokens += len(encoding.encode(value))

    total_tokens += 2

    context_limit = MODEL_CONTEXT_LIMITS[model]

    if total_tokens > context_limit:
        raise ValueError(f"Request exceeds context limit of {context_limit} tokens")

    return total_tokens


if __name__ == "__main__":
    messages = [{"role": "user", "content": "Hello, how are you?"}]

    tokens = count_tokens(messages)

    print("Estimated input tokens:", tokens)
