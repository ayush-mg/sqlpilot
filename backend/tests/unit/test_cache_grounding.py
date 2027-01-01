from pathlib import Path
from langgraph.types import Command
from backend.core.agent.checkpointer import createMemoryCheckpointer
from backend.core.agent.graph import buildAgentGraph
from backend.core.agent.grounding import buildDeterministicFallbackAnswer, verifyNumericGrounding
from backend.core.agent.state import AgentState, ExecutionFacts, QueryPlan, TriageResult
from backend.core.cache.literalGuard import isSemanticCacheSafe
from backend.core.cache.sqlCache import InMemoryL1Store, InMemoryL2Store, SemanticCandidate, TwoTierSqlCache
from backend.core.data.ingestion import ingestCsvFiles
from backend.core.data.joinGraph import inferJoinGraph
from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import SchemaDoc, SearchHit
from backend.core.rag.hybrid import HybridRetriever

class StubEmbedder:
	def embed(self, text: str) -> list[float]:
		lower = text.lower()
		if "mumbai" in lower and ("revenue" in lower or "sales" in lower):
			if "sum" in lower:
				return [0.99, 0.14, 0.0]
			return [1.0, 0.0, 0.0]
		if "customers" in lower and "mumbai" in lower:
			if "living" in lower:
				return [0.0, 0.99, 0.14]
			return [0.0, 1.0, 0.0]
		return [0.0, 0.0, 1.0]

class BrokenL1Store:
	def get(self, key: str) -> str | None:
		raise ConnectionError("Redis down")
	def set(self, key: str, value: str, ttlSeconds: int) -> None:
		raise ConnectionError("Redis down")

class BrokenL2Store:
	def search(self, datasetId: str, schemaVersion: str, embedding: list[float], topK: int = 3) -> list[SemanticCandidate]:
		raise ConnectionError("Redis down")
	def upsert(self, datasetId: str, schemaVersion: str, question: str, embedding: list[float], sql: str) -> None:
		raise ConnectionError("Redis down")

class StubRetriever:
	def __init__(self) -> None:
		self.docs: list[SchemaDoc] = []
	def index(self, docs: list[SchemaDoc]) -> None:
		self.docs = list(docs)
	def search(self, query: str, topK: int = 5) -> list[SearchHit]:
		return [SearchHit(docId=doc.docId, text=doc.text, score=1.0) for doc in self.docs[:topK]]

class GraphCacheStubLlm:
	def __init__(self, triage: TriageResult, sql: str, hallucinate: bool = False, answerSequence: list[str] | None = None) -> None:
		self.triage = triage
		self.sql = sql
		self.hallucinate = hallucinate
		self.answerSequence = answerSequence or []
		self.sqlCalls: int = 0
		self.synthesizeCalls: int = 0
		self.repairHints: list[str] = []
	def triageQuestion(self, question: str, schemaContext: str) -> TriageResult:
		return self.triage
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		self.sqlCalls += 1
		return QueryPlan(reasoning="Test query", sql=self.sql)
	def synthesizeAnswer(self, question: str, sql: str, facts: ExecutionFacts, repairHint: str = "") -> str:
		self.synthesizeCalls += 1
		self.repairHints.append(repairHint)
		if self.answerSequence:
			idx = min(self.synthesizeCalls - 1, len(self.answerSequence) - 1)
			return self.answerSequence[idx]
		if self.hallucinate:
			return "Total count is 9999."
		return buildDeterministicFallbackAnswer(facts)

def testL1ExactCacheHitAndIsolation() -> None:
	cache = TwoTierSqlCache(l1Store=InMemoryL1Store(), l2Store=InMemoryL2Store(), embedder=StubEmbedder())
	cache.store("ds1", "v1", "Total sales in Mumbai?", "SELECT SUM(sales) FROM orders WHERE city = 'Mumbai'")
	hit = cache.lookup("ds1", "v1", "total  sales in mumbai")
	assert hit is not None
	assert hit.tier == "L1"
	assert cache.lookup("ds2", "v1", "Total sales in Mumbai?") is None
	assert cache.lookup("ds1", "v2", "Total sales in Mumbai?") is None

def testL2SemanticHitPromotionAndLiteralGuard() -> None:
	cache = TwoTierSqlCache(l1Store=InMemoryL1Store(), l2Store=InMemoryL2Store(), embedder=StubEmbedder())
	cache.store("ds1", "v1", "Total revenue in Mumbai", "SELECT SUM(rev) FROM orders WHERE city = 'Mumbai'")
	hit = cache.lookup("ds1", "v1", "Sum of revenue in Mumbai")
	assert hit is not None
	assert hit.tier == "L2"
	assert hit.similarity >= 0.92
	promotedHit = cache.lookup("ds1", "v1", "Sum of revenue in Mumbai")
	assert promotedHit is not None
	assert promotedHit.tier == "L1"
	assert isSemanticCacheSafe("Total sales in Delhi", "Total sales in Mumbai", "SELECT SUM(sales) FROM orders WHERE city = 'Mumbai'")[0] is False
	assert isSemanticCacheSafe("Top 10 customers in 2025", "Top 5 customers in 2024", "SELECT * FROM customers LIMIT 5")[0] is False
	assert isSemanticCacheSafe("Bottom 5 customers", "Top 5 customers", "SELECT * FROM customers LIMIT 5")[0] is False
	assert isSemanticCacheSafe("Average revenue in Mumbai", "Total revenue in Mumbai", "SELECT SUM(rev) FROM orders WHERE city = 'Mumbai'")[0] is False

def testFailOpenCacheResilience() -> None:
	cache = TwoTierSqlCache(l1Store=BrokenL1Store(), l2Store=BrokenL2Store(), embedder=StubEmbedder())
	assert cache.lookup("ds1", "v1", "Total sales in Mumbai") is None
	cache.store("ds1", "v1", "Total sales in Mumbai", "SELECT 1")

def testNumericGroundingVerifier() -> None:
	facts = ExecutionFacts(succeeded=True, rowCount=1, columns=["rev", "users", "rate"], rows=[[4500.236, 1500, 0.125]])
	report = verifyNumericGrounding("In 2024, top 5 had ₹4,500.24 across 1.5K users (12.5%).", facts, question="In 2024, show top 5")
	assert report.isGrounded is True
	assert report.ungroundedNumbers == []
	badReport = verifyNumericGrounding("Total revenue was ₹9,999.", facts)
	assert badReport.isGrounded is False
	assert 9999.0 in badReport.ungroundedNumbers

def buildGraphWithCache(tmpPath: Path, triage: TriageResult, sql: str, hallucinate: bool = False, checkpointer=None, answerSequence: list[str] | None = None) -> tuple:
	csvPath = tmpPath / "customers.csv"
	dbPath = tmpPath / "cache_test.db"
	csvPath.write_text("id,name,city,revenue\n1,Alice,Mumbai,100\n2,Bob,Delhi,200\n", encoding="utf-8")
	docs = ingestCsvFiles([csvPath], dbPath)
	joinGraph = inferJoinGraph(dbPath)
	retriever = HybridRetriever(StubRetriever(), Bm25Retriever())
	retriever.index(docs)
	cache = TwoTierSqlCache(l1Store=InMemoryL1Store(), l2Store=InMemoryL2Store(), embedder=StubEmbedder())
	llm = GraphCacheStubLlm(triage, sql, hallucinate=hallucinate, answerSequence=answerSequence)
	graph = buildAgentGraph(dbPath, retriever, joinGraph, llm, checkpointer=checkpointer, sqlCache=cache)
	return graph, llm, cache

def makeInitialState(question: str) -> AgentState:
	return {"question": question, "schemaContext": "", "currentSql": "", "reasoning": "", "seenSqlHashes": [], "retryCount": 0, "maxRetries": 3, "facts": None, "status": "started", "intent": "", "directReply": "", "clarificationQuestion": "", "clarificationOptions": [], "clarificationAnswer": "", "datasetId": "ds1", "schemaVersion": "v1", "cacheHitTier": "", "finalAnswer": "", "groundingPassed": True}

def testEndToEndGraphCacheReuse(tmp_path: Path) -> None:
	graph, llm, _ = buildGraphWithCache(tmp_path, TriageResult(intent="sql"), "SELECT COUNT(*) AS cnt FROM customers WHERE city = 'Mumbai'")
	res1 = graph.invoke(makeInitialState("Count customers in Mumbai"))
	assert llm.sqlCalls == 1
	assert res1["cacheHitTier"] == ""
	assert res1["facts"].succeeded is True
	res2 = graph.invoke(makeInitialState("Count of customers living in Mumbai"))
	assert llm.sqlCalls == 1
	assert res2["cacheHitTier"] == "L2"
	assert res2["facts"].succeeded is True

def testHallucinatedAnswerTriggersFallback(tmp_path: Path) -> None:
	graph, llm, _ = buildGraphWithCache(tmp_path, TriageResult(intent="sql"), "SELECT COUNT(*) AS cnt FROM customers WHERE city = 'Mumbai'", hallucinate=True)
	res = graph.invoke(makeInitialState("Count customers in Mumbai"))
	assert llm.synthesizeCalls == 2
	assert res["groundingPassed"] is False
	assert "1" in res["finalAnswer"]
	assert "9999" not in res["finalAnswer"]

def testGroundingRepairRetrySucceedsOnSecondPass(tmp_path: Path) -> None:
	answers = [
		"Revenue difference is 1500, which is 2.5x higher than Alice (100 vs 200).",
		"Alice has revenue 100 and Bob has revenue 200.",
	]
	graph, llm, _ = buildGraphWithCache(tmp_path, TriageResult(intent="sql"), "SELECT name, revenue FROM customers ORDER BY id", answerSequence=answers)
	res = graph.invoke(makeInitialState("Compare customer revenues"))
	assert llm.synthesizeCalls == 2
	assert llm.repairHints[0] == ""
	assert "1500.0" in llm.repairHints[1]
	assert "2.5" in llm.repairHints[1]
	assert res["groundingPassed"] is True
	assert res["finalAnswer"] == answers[1]

def testClarifiedHitlQueryNotCached(tmp_path: Path) -> None:
	triage = TriageResult(intent="ambiguous", question="Define top", options=["By revenue"])
	graph, _, cache = buildGraphWithCache(tmp_path, triage, "SELECT name FROM customers ORDER BY revenue DESC LIMIT 1", checkpointer=createMemoryCheckpointer())
	config = {"configurable": {"thread_id": "hitlCacheThread"}}
	paused = graph.invoke(makeInitialState("Who is the top customer?"), config=config)
	assert "__interrupt__" in paused
	resumed = graph.invoke(Command(resume="By revenue"), config=config)
	assert resumed["status"] == "completed"
	assert cache.lookup("ds1", "v1", "Who is the top customer?") is None
