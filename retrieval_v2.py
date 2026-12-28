import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Split a document into smaller chunks
def split_text(text, chunk_size=120, overlap=20):

    paragraphs = re.split(r"\n\s*\n", text.strip())

    chunks = []

    for paragraph in paragraphs:

        words = paragraph.split()

        for start in range(0, len(words), chunk_size - overlap):

            chunk = words[start:start + chunk_size]

            if chunk:
                chunks.append(" ".join(chunk))

            if start + chunk_size >= len(words):
                break

    return chunks

stemmer = PorterStemmer()

def stem_tokenizer(text):

    words = re.findall(r"\b\w+\b", text.lower())

    return [
        stemmer.stem(word)
        for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

# 2. Retrieve relevant passages
def retrieve_evidence(question, chunks, top_k=3):

    if not chunks or not question.strip():
        return []

    vectorizer = TfidfVectorizer(
    tokenizer=stem_tokenizer,
    token_pattern=None,
    ngram_range=(1, 2)
)

    # Convert document chunks to TF-IDF vectors
    chunk_vectors = vectorizer.fit_transform(chunks)

    # Convert question using same vocabulary
    question_vector = vectorizer.transform([question])

    # Calculate similarity
    scores = cosine_similarity(
        question_vector,
        chunk_vectors
    ).flatten()

    # Sort passage indices by similarity
    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        if scores[index] > 0:

            results.append({
                "passage_id": int(index) + 1,
                "text": chunks[index],
                "score": float(scores[index])
            })

    return results


# 3. Test retrieval
if __name__ == "__main__":

    document = """
    Customers can request refunds within 30 days
    of purchasing a product.

    Shipping usually takes five business days.

    Customers requesting refunds must provide
    their original receipt.

    Customer support operates Monday to Friday.
    """

    question = "What is the refund policy?"

    chunks = split_text(document)

    results = retrieve_evidence(
        question,
        chunks,
        top_k=2
    )

    print("Question:", question)

    print("\nRetrieved evidence:")

    for result in results:
        print("\nPassage:", result["passage_id"])
        print("Similarity:", round(result["score"], 4))
        print("Text:", result["text"])