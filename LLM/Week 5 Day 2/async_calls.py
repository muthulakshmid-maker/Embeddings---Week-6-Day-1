import asyncio
import time

from google import genai
from tqdm.asyncio import tqdm_asyncio

client = genai.Client()
MODEL = "gemini-3.5-flash-lite"

questions = [
    "What is Python?",
    "What is artificial intelligence?",
    "Explain machine learning.",
    "What is an LLM?",
    "What is deep learning?",
    "Explain neural networks.",
    "What is prompt engineering?",
    "What is NLP?",
    "Explain API.",
    "What is generative AI?",
]

semaphore = asyncio.Semaphore(3)


async def ask(q):
    async with semaphore:
        start = time.time()

        try:
            await client.aio.models.generate_content(
                model=MODEL,
                contents=q,
            )

            return {
                "question": q,
                "status": "Success",
                "time": time.time() - start,
            }

        except Exception as error:  # noqa: BLE001
            return {
                "question": q,
                "status": f"Failed: {error}",
                "time": time.time() - start,
            }


async def main():
    try:
        print("\n--- Sequential Execution ---")
        sequential_start = time.time()

        sequential_results = []
        for question in questions:
            sequential_results.append(await ask(question))

        sequential_time = time.time() - sequential_start

        print(f"Sequential total: {sequential_time:.2f}s")

        print("\nWaiting 65 seconds for Gemini quota reset...")
        await asyncio.sleep(65)

        print("\n--- Parallel Execution ---")
        parallel_start = time.time()

        parallel_results = await tqdm_asyncio.gather(
            *(ask(q) for q in questions),
            desc="Processing questions",
        )

        parallel_time = time.time() - parallel_start

        print(f"Parallel total: {parallel_time:.2f}s")

        print("\n--- Results Table ---")
        print(f"{'Question':<35} {'Status':<15} {'Time':<10}")
        print("-" * 65)

        for result in parallel_results:
            if isinstance(result, Exception):
                print(f"{'Unknown':<35} {'Failed':<15} {'N/A':<10}")
            else:
                print(
                    f"{result['question']:<35} "
                    f"{result['status']:<15} "
                    f"{result['time']:.2f}s"
                )

    finally:
        await client.aio.aclose()


if __name__ == "__main__":
    asyncio.run(main())
