import os
import time
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "I love programming in Python.",
    "Machine learning is fascinating.",
    "The weather is beautiful today.",
    "I enjoy reading technology books.",
    "Artificial intelligence is changing the world.",
    "Python is easy to learn.",
    "The food tastes delicious.",
    "I am learning about vector databases.",
]

embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)

print("First five values:", embeddings[0][:5])

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

start_time = time.time()

contents: Any = sentences

response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=contents,
)

if response.embeddings is None:
    raise RuntimeError("Gemini API returned no embeddings.")

gemini_embeddings = np.array([item.values for item in response.embeddings])

api_time = time.time() - start_time

print("\nGemini Embeddings")
print("Shape:", gemini_embeddings.shape)
print("Dimension:", gemini_embeddings.shape[1])
print("Execution time:", round(api_time, 3), "seconds")


sentences_100 = sentences * 13
sentences_100 = sentences_100[:100]

start_time = time.time()

local_embeddings_100 = model.encode(sentences_100)

local_time_100 = time.time() - start_time

start_time = time.time()

gemini_embeddings_list = []
batch_size = 20

for i in range(0, len(sentences_100), batch_size):
    batch = sentences_100[i : i + batch_size]

    batch_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents="batch",
    )

    if batch_response.embeddings is None:
        raise RuntimeError("Gemini returned no embeddings.")

    gemini_embeddings_list.extend([item.values for item in batch_response.embeddings])

    print(f"Processed {min(i + batch_size, len(sentences_100))}/100 sentences")

    time.sleep(60)

gemini_embeddings_100 = np.array(gemini_embeddings_list)
api_time_100 = time.time() - start_time

print(f"Gemini API shape: {gemini_embeddings_100.shape}")
print(f"Gemini API execution time: {api_time_100:.2f} seconds")


start_time = time.time()

gemini_embeddings_list = []

batch_size = 20

for i in range(0, len(sentences_100), batch_size):
    batch = sentences_100[i : i + batch_size]

    batch_contents: Any = batch

    batch_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=batch_contents,
    )

    if batch_response.embeddings is None:
        raise RuntimeError("Gemini returned no embeddings.")

    gemini_embeddings_list.extend([item.values for item in batch_response.embeddings])

gemini_embeddings_100 = np.array(gemini_embeddings_list)

api_time_100 = time.time() - start_time
