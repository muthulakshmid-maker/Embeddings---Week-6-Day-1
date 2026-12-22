from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

sentences = [
    "How do I reset my password?",
    "எனது கடவுச்சொல்லை எவ்வாறு மீட்டமைப்பது?",
    "What is the weather today?",
    "இன்று வானிலை எப்படி உள்ளது?",
]

embeddings = model.encode(sentences, convert_to_tensor=True)

similarity = util.cos_sim(embeddings, embeddings)

print("Multilingual Cosine Similarity Matrix:")
print(similarity.cpu().numpy().round(3))

print("\nEnglish and Tamil password question similarity:")
print(similarity[0][1].item())

print("\nEnglish and Tamil weather question similarity:")
print(similarity[2][3].item())
