import faiss
import numpy as np
import pickle
import os
import logging
from app.models.embeddings import get_embedding_model
from app.core.config import settings

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self):
        self.embedder = get_embedding_model()
        self.index = None
        self.documents = []  # stores (text, metadata) tuples
        self._load_or_create()

    def _load_or_create(self):
        index_path = settings.faiss_index_path + ".faiss"
        docs_path = settings.faiss_index_path + ".pkl"
        if os.path.exists(index_path) and os.path.exists(docs_path):
            self.index = faiss.read_index(index_path)
            with open(docs_path, "rb") as f:
                self.documents = pickle.load(f)
            logger.info(f"Loaded FAISS index with {len(self.documents)} documents")
        else:
            self.index = faiss.IndexFlatL2(1536)  # OpenAI embedding dim
            logger.info("Created new FAISS index")

    def save(self):
        os.makedirs(os.path.dirname(settings.faiss_index_path), exist_ok=True)
        faiss.write_index(self.index, settings.faiss_index_path + ".faiss")
        with open(settings.faiss_index_path + ".pkl", "wb") as f:
            pickle.dump(self.documents, f)
        logger.info("FAISS index saved")

    def add_documents(self, chunks: list[dict]):
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_documents(texts)
        vectors = np.array(embeddings, dtype=np.float32)
        self.index.add(vectors)
        self.documents.extend(chunks)
        self.save()

    def similarity_search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vec = np.array(
            [self.embedder.embed_query(query)], dtype=np.float32
        )
        distances, indices = self.index.search(query_vec, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc["similarity_score"] = float(1 / (1 + dist))
                results.append(doc)
        return results
