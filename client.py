from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue,
)

from embedding_model import embedding_model

embedder = embedding_model()

def create_client(collection_name):
    # chunk_texts = [c['content'] for c in chunks]
    # embeddings = embedder.encode(chunk_texts, show_progress_bar=True)
    COLLECTION_NAME = collection_name
    DIM = embedder.get_sentence_embedding_dimension()
    client = QdrantClient(path="/tmp/langchain_qdrant_3")
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=DIM,
            distance=Distance.COSINE,
        ),
    )
    return client