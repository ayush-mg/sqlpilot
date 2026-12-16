"""Unit tests for DenseRetriever."""

from __future__ import annotations

import numpy as np
import pytest

from backend.core.rag.dense import DenseRetriever, SchemaDoc, SearchHit


@pytest.fixture(scope="module")
def retriever() -> DenseRetriever:
    """Load DenseRetriever once for the test module."""
    return DenseRetriever()


def test_empty_index_returns_empty_list(retriever: DenseRetriever) -> None:
    retriever.index([])
    assert retriever.search("Find all customer orders") == []


def test_top_1_semantic_match_and_float32_matrix(retriever: DenseRetriever) -> None:
    docs = [
        SchemaDoc(
            docId="table:customers",
            text="Table customers (customer_id, full_name, email, signup_date) stores registered buyers.",
        ),
        SchemaDoc(
            docId="table:orders",
            text="Table orders (order_id, customer_id, order_total, created_at) tracks purchase transactions.",
        ),
        SchemaDoc(
            docId="table:shipments",
            text="Table shipments (shipment_id, order_id, carrier, delivered_at) tracks package delivery.",
        ),
    ]
    retriever.index(docs)

    assert retriever._embeddings.dtype == np.float32
    assert retriever._embeddings.shape[0] == len(docs)

    hits = retriever.search("Which packages were delivered by each carrier?", topK=2)
    assert len(hits) == 2
    assert all(isinstance(hit, SearchHit) for hit in hits)
    assert hits[0].docId == "table:shipments"
    assert hits[0].score >= hits[1].score


def test_topk_clamped_when_larger_than_doc_count(retriever: DenseRetriever) -> None:
    docs = [
        SchemaDoc(docId="table:products", text="Table products (product_id, name, price)."),
        SchemaDoc(docId="table:categories", text="Table categories (category_id, title)."),
    ]
    retriever.index(docs)

    hits = retriever.search("product pricing", topK=10)
    assert len(hits) == 2
    assert hits[0].docId == "table:products"
    assert retriever.search("product pricing", topK=0) == []
