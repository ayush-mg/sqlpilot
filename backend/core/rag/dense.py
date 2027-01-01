"""Dense vector retriever backed by BGE embeddings and NumPy cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class SchemaDoc:
    """A single indexed schema document."""

    docId: str
    text: str


@dataclass
class SearchHit:
    """A retrieved schema document with its similarity score."""

    docId: str
    text: str
    score: float


class DenseRetriever:
    """In-memory dense retriever using normalized float32 BGE embeddings."""

    DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, model: object | None = None) -> None:
        self.model_name = model_name
        self.model = model if model is not None else SentenceTransformer(model_name)
        self._docs: list[SchemaDoc] = []
        self._embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def index(self, docs: Sequence[SchemaDoc]) -> None:
        """Encode and store schema documents as a normalized float32 matrix."""
        self._docs = list(docs)
        if not self._docs:
            self._embeddings = np.empty((0, 0), dtype=np.float32)
            return

        texts = [doc.text for doc in self._docs]
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        self._embeddings = matrix

    def search(self, query: str, topK: int = 5) -> list[SearchHit]:
        """Search indexed documents using the BGE query prefix and return top-K hits."""
        if not self._docs or self._embeddings.size == 0 or topK <= 0:
            return []

        k = min(topK, len(self._docs))
        prefixed_query = f"{self.QUERY_PREFIX}{query}"
        query_embedding = self.model.encode(
            prefixed_query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)

        scores = self._embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            SearchHit(
                docId=self._docs[idx].docId,
                text=self._docs[idx].text,
                score=float(scores[idx]),
            )
            for idx in top_indices
        ]
