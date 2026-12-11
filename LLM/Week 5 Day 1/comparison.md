
# OpenAI vs Anthropic - Format Comparison

| Feature | OpenAI SDK | Anthropic SDK |
|---|---|---|
| Python client | OpenAI() | Anthropic() |
| API method | chat.completions.create() | messages.create() |
| Model parameter | model | model |
| Input format | messages | messages |
| System instructions | system message in messages | system parameter |
| Maximum tokens | max_tokens | max_tokens |
| Response text | choices[0].message.content | content[0].text |
| Token usage | prompt_tokens, completion_tokens | input_tokens, output_tokens |

## Key Differences

1. OpenAI uses the Chat Completions API format.
2. Anthropic uses the Messages API format.
3. OpenAI returns the answer inside choices.
4. Anthropic returns the answer inside content blocks.

## Note

This comparison describes the SDK formats.
The current assignment implementation uses mock responses
and does not make actual API requests.
