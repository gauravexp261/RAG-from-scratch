from sentence_transformers import SentenceTransformer


def embedding_model():
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    return embedder