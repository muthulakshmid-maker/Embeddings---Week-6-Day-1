import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity


def cosine_similarity(a, b):
    """Calculate cosine similarity using NumPy."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    return np.dot(a, b) / denominator


def compare_vectors(a, b):
    """Compare our implementation with scikit-learn."""
    a_array = np.asarray(a, dtype=float)
    b_array = np.asarray(b, dtype=float)

    our_result = cosine_similarity(a_array, b_array)

    sklearn_result = sklearn_cosine_similarity(
        a_array.reshape(1, -1),
        b_array.reshape(1, -1),
    )[0, 0]

    print(f"Vectors: {a} and {b}")
    print(f"Our result:       {our_result:.4f}")
    print(f"Scikit-learn:     {sklearn_result:.4f}")
    print("-" * 50)


def main():
    print("COSINE SIMILARITY FROM SCRATCH")
    print("=" * 50)

    compare_vectors([1, 2, 3], [2, 4, 6])

    compare_vectors([1, 0], [0, 1])

    compare_vectors([1, 0], [-1, 0])

    print("\nNORMALIZATION DEMONSTRATION")

    a = np.array([1, 2, 3], dtype=float)
    b = np.array([2, 4, 6], dtype=float)

    normalized_a = a / np.linalg.norm(a)
    normalized_b = b / np.linalg.norm(b)

    cosine_value = cosine_similarity(a, b)
    dot_product = np.dot(normalized_a, normalized_b)

    print(f"Cosine similarity: {cosine_value:.4f}")
    print(f"Normalized dot product: {dot_product:.4f}")

    print("\nEXPLANATION")
    print("Cosine similarity measures the angle between vectors, not their magnitude.")
    print(
        "It ignores vector length because it divides the dot product "
        "by the product of the vector norms."
    )
    print(
        "This is useful in text embeddings because documents with "
        "similar meanings can have different vector magnitudes."
    )
    print("For normalized vectors, cosine similarity equals their dot product.")


if __name__ == "__main__":
    main()
