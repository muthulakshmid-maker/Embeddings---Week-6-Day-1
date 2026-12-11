import asyncio
import time

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

router = APIRouter()


def generate_response(prompt):
    """Simulate a complete non-streaming response."""
    return f"This is a simulated AI response to: {prompt}"


def stream_response(prompt, interrupt=False):
    """Simulate streaming response using a generator."""
    response = generate_response(prompt)
    chunks = response.split()

    for index, chunk in enumerate(chunks):
        if interrupt and index == 5:
            raise ConnectionError("Simulated stream interruption")

        yield chunk + " "
        time.sleep(0.2)


def test_streaming(prompt):
    print("\n========== NON-STREAMING ==========")
    start_time = time.perf_counter()
    normal_answer = generate_response(prompt)
    normal_total = time.perf_counter() - start_time

    print("Answer:", normal_answer)
    print(f"Total time: {normal_total:.2f} seconds")

    print("\n========== STREAMING ==========")
    start_time = time.perf_counter()
    first_token_time = None
    collected_chunks = []

    try:
        for chunk in stream_response(prompt):
            if first_token_time is None:
                first_token_time = time.perf_counter() - start_time

            print(chunk, end="", flush=True)
            collected_chunks.append(chunk)

    except ConnectionError as error:
        print("\nStream interrupted:", error)

    total_time = time.perf_counter() - start_time
    final_answer = "".join(collected_chunks)

    print("\n\n========== RESULTS ==========")
    print(f"Time to first token: {first_token_time:.2f} seconds")
    print(f"Total streaming time: {total_time:.2f} seconds")
    print("\nFinal answer:", final_answer)
    print("\nAnswers match:", final_answer.strip() == normal_answer.strip())


class ChatRequest(BaseModel):
    message: str


async def generate_stream(message: str, request: Request):
    response = f"You said: {message}. This is a streaming response from FastAPI."

    for word in response.split():
        if await request.is_disconnected():
            break

        yield f"data: {word} \n\n"
        await asyncio.sleep(0.3)

    if not await request.is_disconnected():
        yield "data: [DONE]\n\n"


@router.post("/chat/stream")
async def chat_stream(data: ChatRequest, request: Request):
    return StreamingResponse(
        generate_stream(data.message, request),
        media_type="text/event-stream",
    )


if __name__ == "__main__":
    prompt = "Explain how artificial intelligence works."
    test_streaming(prompt)

    print("\n========== INTERRUPTION TEST ==========")

    try:
        for chunk in stream_response(prompt, interrupt=True):
            print(chunk, end="", flush=True)

    except ConnectionError as error:
        print("\nCaught exception:", error)
        print("The stream was interrupted safely.")
