import math
from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import SchemaDoc, SearchHit
from backend.core.rag.hybrid import HybridRetriever

class StubRetriever:
	def __init__(self, hits: list[SearchHit] | None = None) -> None:
		self.hits = hits or []
		self.indexedDocs: list[SchemaDoc] = []
	def index(self, docs: list[SchemaDoc]) -> None:
		self.indexedDocs = list(docs)
	def search(self, query: str, topK: int = 5) -> list[SearchHit]:
		return self.hits[:topK]

def testConsensusBoost() -> None:
	docs = [SchemaDoc("docA", "textA"), SchemaDoc("docB", "textB"), SchemaDoc("docC", "textC")]
	denseStub = StubRetriever([SearchHit("docA", "textA", 0.9), SearchHit("docB", "textB", 0.8)])
	bm25Stub = StubRetriever([SearchHit("docC", "textC", 5.0), SearchHit("docB", "textB", 4.0)])
	hybrid = HybridRetriever(denseStub, bm25Stub, rrfK=60)
	hybrid.index(docs)
	hits = hybrid.search("query", topK=3)
	assert hits[0].docId == "docB"
	assert math.isclose(hits[0].score, 2.0 / (60 + 2))

def testDeterministicTieBreaking() -> None:
	docs = [SchemaDoc("docZ", "textZ"), SchemaDoc("docA", "textA")]
	denseStub = StubRetriever([SearchHit("docZ", "textZ", 0.9)])
	bm25Stub = StubRetriever([SearchHit("docA", "textA", 5.0)])
	hybrid = HybridRetriever(denseStub, bm25Stub, rrfK=60)
	hybrid.index(docs)
	hits = hybrid.search("query", topK=2)
	assert [hit.docId for hit in hits] == ["docA", "docZ"]
	assert math.isclose(hits[0].score, hits[1].score)

def testRetrieverWeights() -> None:
	docs = [SchemaDoc("docA", "alpha revenue metric"), SchemaDoc("docB", "sku_9942_b code")]
	denseStub = StubRetriever([SearchHit("docA", "alpha revenue metric", 0.95)])
	bm25 = Bm25Retriever()
	hybrid = HybridRetriever(denseStub, bm25, rrfK=60, denseWeight=1.0, bm25Weight=2.0)
	hybrid.index(docs)
	hits = hybrid.search("sku_9942_b", topK=2)
	assert hits[0].docId == "docB"
	assert hits[0].score > hits[1].score

def testEdgeCases() -> None:
	hybrid = HybridRetriever(StubRetriever(), Bm25Retriever())
	assert hybrid.search("anything") == []
	hybrid.index([SchemaDoc("docA", "alpha")])
	assert hybrid.search("alpha", topK=0) == []
	assert hybrid.search("alpha", topK=-1) == []
