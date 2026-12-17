from functools import lru_cache

from google import genai

from config import GEMINI_API_KEY


@lru_cache(maxsize=1)
def get_llm_client():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing")

    print("Creating Gemini client...")
    return genai.Client(api_key=GEMINI_API_KEY)


if __name__ == "__main__":
    client1 = get_llm_client()
    client2 = get_llm_client()

    print("Same client:", client1 is client2)
