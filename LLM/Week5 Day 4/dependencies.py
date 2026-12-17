from functools import lru_cache

from config import MODEL


@lru_cache(maxsize=1)
def get_settings():
    return {"model": MODEL, "app_name": "Gemini Chat API"}
