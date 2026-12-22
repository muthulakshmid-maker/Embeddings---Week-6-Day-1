from sentence_transformers import SentenceTransformer, util
from sklearn.cluster import KMeans

model = SentenceTransformer("all-MiniLM-L6-v2")

faqs = [
    "How do I reset my password?",
    "How can I change my account password?",
    "What should I do if I forget my login credentials?",
    "How do I update my email address?",
    "How can I contact customer support?",
    "What is the refund policy?",
    "How long does a refund take?",
    "How do I track my order?",
    "Can I cancel an order after placing it?",
    "What payment methods are accepted?",
    "How do I update my payment details?",
    "How can I create a new account?",
    "How do I delete my account?",
    "What are the customer service working hours?",
    "How can I report a technical problem?",
]

queries = [
    "I cannot access my account because I forgot my password",
    "I want to return a product and get my money back",
    "How can I check where my package is?",
]

faq_embeddings = model.encode(faqs, convert_to_tensor=True)


def semantic_search(query, top_k=3):
    query_embedding = model.encode(query, convert_to_tensor=True)

    similarities = util.cos_sim(query_embedding, faq_embeddings)[0]

    top_results = similarities.topk(k=top_k)

    print(f"\nQuery: {query}")
    print("-" * 60)

    for score, index in zip(
        top_results.values.tolist(),
        top_results.indices.tolist(),
    ):
        faq_index = int(index)

    print(f"Similarity: {float(score):.4f}")
    print(f"FAQ: {faqs[faq_index]}")
    print()


complaints = [
    "My order has not arrived yet.",
    "I have not received my order.",
    "The delivery is delayed.",
    "I cannot log in to my account.",
    "I am unable to access my account.",
    "My password reset link is not working.",
    "I was charged twice for one purchase.",
    "There are duplicate charges on my card.",
    "I want to request a refund.",
    "Please return the money for my purchase.",
    "The application crashes when I open it.",
    "The app stops working immediately after opening.",
]


def detect_duplicates(threshold=0.75):
    """Find near-duplicate customer complaints."""
    complaint_embeddings = model.encode(
        complaints,
        convert_to_tensor=True,
    )

    similarity_matrix = util.cos_sim(
        complaint_embeddings,
        complaint_embeddings,
    )

    print("\nDUPLICATE DETECTION")
    print("=" * 60)
    print(f"Similarity threshold: {threshold}")

    found_pairs = 0

    for i in range(len(complaints)):
        for j in range(i + 1, len(complaints)):
            score = float(similarity_matrix[i, j].item())

            if score >= threshold:
                found_pairs += 1
                print(f"\nSimilarity: {score:.4f}")
                print(f"Complaint 1: {complaints[i]}")
                print(f"Complaint 2: {complaints[j]}")

    if found_pairs == 0:
        print("No near-duplicate pairs found.")

    print(f"\nTotal near-duplicate pairs: {found_pairs}")


headlines = [
    "Artificial intelligence is transforming businesses",
    "New AI tools improve productivity",
    "Technology companies invest in machine learning",
    "Robots are changing manufacturing industries",
    "Cybersecurity threats increase worldwide",
    "New smartphone technology launches this year",
    "Cloud computing adoption continues to grow",
    "Software developers explore generative AI",
    "Electric vehicles gain advanced technology",
    "Tech startups attract new investments",
    # Business and finance
    "Stock markets rise after positive economic news",
    "Companies report higher quarterly profits",
    "Investors increase their stock market holdings",
    "Bank announces new financial services",
    "Inflation affects global economic growth",
    "Small businesses struggle with rising costs",
    "Major company announces business expansion",
    "Financial institutions increase interest rates",
    "Global trade improves economic activity",
    "Startup companies receive funding",
    # Sports
    "Football team wins the championship",
    "Cricket players prepare for international matches",
    "Olympic athletes train for upcoming competitions",
    "Tennis champion reaches the tournament final",
    "Basketball team celebrates a major victory",
    "National cricket team wins the series",
    "Football players prepare for the final match",
    "Athletes break records at sports events",
    "Coach announces the new team lineup",
    "Fans celebrate their team's tournament victory",
]


def run_clustering():
    """Group 30 headlines using K-Means."""
    print("\nK-MEANS HEADLINE CLUSTERING")
    print("=" * 60)

    headline_embeddings = model.encode(
        headlines,
        convert_to_numpy=True,
    )

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10,
    )

    cluster_labels = kmeans.fit_predict(headline_embeddings)

    cluster_names = {
        0: "Technology",
        1: "Business and Finance",
        2: "Sports",
    }

    for cluster_id in range(3):
        print(f"\nCluster {cluster_id}: {cluster_names[cluster_id]}")
        print("-" * 50)

        for headline, label in zip(headlines, cluster_labels):
            if int(label) == cluster_id:
                print(f"- {headline}")


products = [
    "Wireless Bluetooth headphones with noise cancellation",
    "Wired headphones with high quality sound",
    "Smartphone with advanced camera and large display",
    "Laptop with fast processor and 16GB RAM",
    "Wireless computer mouse with ergonomic design",
    "Mechanical keyboard for gaming and office work",
    "Smartwatch with fitness and health tracking",
    "Fitness tracker for monitoring daily activities",
    "Portable Bluetooth speaker with deep bass",
    "Tablet with touchscreen and long battery life",
    "External SSD storage drive with fast data transfer",
    "Webcam with HD video quality for online meetings",
    "Gaming laptop with dedicated graphics card",
    "USB wireless adapter for computer connectivity",
    "Noise cancelling earbuds with wireless charging",
]


def recommend_products(top_k=3):
    """Recommend the three most similar products."""
    print("\nPRODUCT RECOMMENDATION")
    print("=" * 60)

    query = "Wireless audio device with noise cancellation for listening to music"

    product_embeddings = model.encode(
        products,
        convert_to_tensor=True,
    )

    query_embedding = model.encode(
        query,
        convert_to_tensor=True,
    )

    similarities = util.cos_sim(
        query_embedding,
        product_embeddings,
    )[0]

    top_results = similarities.topk(k=top_k)

    print(f"Product description: {query}")
    print("\nTop 3 Recommended Products:")

    for score, index in zip(
        top_results.values.tolist(),
        top_results.indices.tolist(),
    ):
        product_index = int(index)

        print(f"\nProduct: {products[product_index]}")
        print(f"Similarity: {float(score):.4f}")


def print_business_use_cases():
    """Explain practical business applications."""
    print("\nBUSINESS USE CASES")
    print("=" * 60)

    use_cases = {
        "Semantic Search": (
            "Customer support systems can find relevant FAQs "
            "based on the meaning of customer questions."
        ),
        "Duplicate Detection": (
            "Companies can identify repeated customer complaints "
            "and avoid processing the same issue multiple times."
        ),
        "Clustering": (
            "News organizations can automatically group headlines "
            "into topics such as technology, finance, and sports."
        ),
        "Recommendation": (
            "E-commerce platforms can recommend similar products "
            "based on customer interests."
        ),
    }

    for name, explanation in use_cases.items():
        print(f"\n{name}:")
        print(explanation)


def evaluate_duplicate_detection(threshold=0.75):
    """Evaluate duplicate detection using precision and recall."""
    print("\nBONUS: PRECISION AND RECALL")
    print("=" * 60)

    complaint_embeddings = model.encode(
        complaints,
        convert_to_tensor=True,
    )

    similarity_matrix = util.cos_sim(
        complaint_embeddings,
        complaint_embeddings,
    )

    actual_duplicates = {
        (0, 1),
        (3, 4),
        (6, 7),
        (8, 9),
        (10, 11),
    }

    true_positive = 0
    false_positive = 0
    false_negative = 0
    true_negative = 0

    total_pairs = len(complaints) * (len(complaints) - 1) // 2

    for i in range(len(complaints)):
        for j in range(i + 1, len(complaints)):
            score = float(similarity_matrix[i, j].item())

            predicted_duplicate = score >= threshold
            actual_duplicate = (i, j) in actual_duplicates

            if predicted_duplicate and actual_duplicate:
                true_positive += 1
            elif predicted_duplicate and not actual_duplicate:
                false_positive += 1
            elif not predicted_duplicate and actual_duplicate:
                false_negative += 1
            else:
                true_negative += 1

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0.0
    )

    print(f"Threshold: {threshold}")
    print(f"True Positives: {true_positive}")
    print(f"False Positives: {false_positive}")
    print(f"False Negatives: {false_negative}")
    print(f"True Negatives: {true_negative}")
    print(f"Total pairs: {total_pairs}")

    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")


def main():
    print("SEMANTIC SEARCH MINI-LAB")
    print("=" * 60)

    for query in queries:
        semantic_search(query)

    detect_duplicates(threshold=0.75)
    run_clustering()
    recommend_products()
    print_business_use_cases()
    evaluate_duplicate_detection(threshold=0.75)


if __name__ == "__main__":
    main()
