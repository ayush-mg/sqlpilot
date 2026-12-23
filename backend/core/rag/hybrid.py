from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import DenseRetriever, SchemaDoc, SearchHit

class HybridRetriever:
	def __init__(self, denseRetriever: DenseRetriever, bm25Retriever: Bm25Retriever, rrfK: int = 60, denseWeight: float = 1.0, bm25Weight: float = 1.0) -> None:
		self.denseRetriever = denseRetriever
		self.bm25Retriever = bm25Retriever
		self.rrfK = rrfK
		self.denseWeight = denseWeight
		self.bm25Weight = bm25Weight
		self.docById: dict[str, SchemaDoc] = {}
	def index(self, docs: list[SchemaDoc]) -> None:
		self.docById = {doc.docId: doc for doc in docs}
		self.denseRetriever.index(docs)
		self.bm25Retriever.index(docs)
	def search(self, query: str, topK: int = 5, candidateK: int | None = None) -> list[SearchHit]:
		if not self.docById or topK <= 0:
			return []
		fetchK = candidateK if candidateK is not None else max(topK * 3, 20)
		denseHits = self.denseRetriever.search(query, topK=fetchK)
		bm25Hits = self.bm25Retriever.search(query, topK=fetchK)
		rrfScores: dict[str, float] = {}
		for rank, hit in enumerate(denseHits, start=1):
			rrfScores[hit.docId] = rrfScores.get(hit.docId, 0.0) + (self.denseWeight / (self.rrfK + rank))
		for rank, hit in enumerate(bm25Hits, start=1):
			rrfScores[hit.docId] = rrfScores.get(hit.docId, 0.0) + (self.bm25Weight / (self.rrfK + rank))
		rankedIds = sorted(rrfScores.keys(), key=lambda docId: (-rrfScores[docId], docId))
		hits = [SearchHit(docId=docId, text=self.docById[docId].text, score=rrfScores[docId]) for docId in rankedIds[:topK]]
		return hits
