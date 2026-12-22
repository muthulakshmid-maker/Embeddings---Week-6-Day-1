import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.decomposition import PCA

sentences = [
    "How do I reset my password?",
    "I forgot my login credentials",
    "What is the leave policy?",
    "How many casual leaves do I get?",
    "The weather in Chennai is hot",
    "Office timings are 9 to 6",
]

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(sentences, convert_to_tensor=True)

similarity_matrix = util.cos_sim(embeddings, embeddings)

print("\nCosine Similarity Matrix:")
print(np.round(similarity_matrix.cpu().numpy(), 3))

pairs = []

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = similarity_matrix[i][j].item()
        pairs.append((score, i, j))

pairs.sort(reverse=True)

print("\nTop 3 Most Similar Pairs:")
for score, i, j in pairs[:3]:
    print(f"{sentences[i]} <-> {sentences[j]}")
    print(f"Similarity: {score:.4f}\n")

least_score, least_i, least_j = pairs[-1]

print("Least Similar Pair:")
print(sentences[least_i])
print(sentences[least_j])
print(f"Similarity: {least_score:.4f}")


def words(sentence):
    return {word.strip(".,?!").lower() for word in sentence.split()}


no_common_word_pairs = []

for score, i, j in pairs:
    if not words(sentences[i]).intersection(words(sentences[j])):
        no_common_word_pairs.append((score, i, j))

if no_common_word_pairs:
    score, i, j = no_common_word_pairs[0]
    print("\nHigh Similarity Pair With No Common Words:")
    print(sentences[i])
    print(sentences[j])
    print(f"Similarity: {score:.4f}")

pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(embeddings.cpu().numpy())

plt.figure(figsize=(10, 7))

plt.scatter(
    reduced_embeddings[:, 0],
    reduced_embeddings[:, 1],
)

for i, sentence in enumerate(sentences):
    plt.annotate(
        sentence,
        (reduced_embeddings[i, 0], reduced_embeddings[i, 1]),
        fontsize=8,
    )

plt.title("Sentence Embeddings - PCA Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.grid(True)
plt.tight_layout()
plt.savefig("task2_similarity/pca_visualization.png")
plt.show()
