from pathlib import Path
from backend.core.agent.graph import buildAgentGraph
from backend.core.agent.grounding import buildDeterministicFallbackAnswer
from backend.core.agent.healing import findFuzzyValueHints
from backend.core.agent.state import AgentState, ExecutionFacts, QueryPlan, TriageResult
from backend.core.data.ingestion import ingestCsvFiles
from backend.core.data.joinGraph import inferJoinGraph
from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import SchemaDoc, SearchHit
from backend.core.rag.hybrid import HybridRetriever

class StubRetriever:
	def __init__(self) -> None:
		self.docs: list[SchemaDoc] = []
	def index(self, docs: list[SchemaDoc]) -> None:
		self.docs = list(docs)
	def search(self, query: str, topK: int = 5) -> list[SearchHit]:
		return [SearchHit(docId=doc.docId, text=doc.text, score=1.0) for doc in self.docs[:topK]]

class StubLlm:
	def __init__(self, plans: list[QueryPlan]) -> None:
		self.plans = plans
		self.calls: list[tuple[str, str, str]] = []
	def triageQuestion(self, question: str, schemaContext: str) -> TriageResult:
		return TriageResult(intent="sql")
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		self.calls.append((question, schemaContext, feedback))
		idx = min(len(self.calls) - 1, len(self.plans) - 1)
		return self.plans[idx]
	def synthesizeAnswer(self, question: str, sql: str, facts: ExecutionFacts, repairHint: str = "") -> str:
		return buildDeterministicFallbackAnswer(facts)

def buildTestContext(tmpPath: Path, plans: list[QueryPlan], maxRetries: int = 3) -> tuple:
	csvPath = tmpPath / "customers.csv"
	dbPath = tmpPath / "agent.db"
	csvPath.write_text("id,name,city\n1,Alice,Mumbai\n2,Bob,Delhi\n", encoding="utf-8")
	docs = ingestCsvFiles([csvPath], dbPath)
	joinGraph = inferJoinGraph(dbPath)
	retriever = HybridRetriever(StubRetriever(), Bm25Retriever())
	retriever.index(docs)
	llm = StubLlm(plans)
	graph = buildAgentGraph(dbPath, retriever, joinGraph, llm)
	initialState: AgentState = {"question": "Count customers in Mumbai", "schemaContext": "", "currentSql": "", "reasoning": "", "seenSqlHashes": [], "retryCount": 0, "maxRetries": maxRetries, "facts": None, "status": "started", "intent": "", "directReply": "", "clarificationQuestion": "", "clarificationOptions": [], "clarificationAnswer": "", "datasetId": "ds1", "schemaVersion": "v1", "cacheHitTier": "", "finalAnswer": "", "groundingPassed": True}
	return graph, llm, initialState

def testHappyPath(tmp_path: Path) -> None:
	plans = [QueryPlan(reasoning="Count Mumbai customers", sql="SELECT COUNT(*) AS cnt FROM customers WHERE city = 'Mumbai'")]
	graph, llm, initialState = buildTestContext(tmp_path, plans)
	result = graph.invoke(initialState)
	assert len(llm.calls) == 1
	assert result["status"] == "completed"
	assert result["retryCount"] == 0
	assert result["facts"].succeeded is True
	assert result["facts"].rows == [[1]]

def testRapidfuzzSelfHealing(tmp_path: Path) -> None:
	plans = [
		QueryPlan(reasoning="Typo in city", sql="SELECT name FROM customers WHERE city = 'Mumbay'"),
		QueryPlan(reasoning="Corrected city", sql="SELECT name FROM customers WHERE city = 'Mumbai'"),
	]
	graph, llm, initialState = buildTestContext(tmp_path, plans)
	result = graph.invoke(initialState)
	assert len(llm.calls) == 2
	assert "Mumbai" in llm.calls[1][2]
	assert result["status"] == "completed"
	assert result["retryCount"] == 1
	assert result["facts"].succeeded is True
	assert result["facts"].rows == [["Alice"]]

def testFirewallRejectionSelfHealing(tmp_path: Path) -> None:
	plans = [
		QueryPlan(reasoning="Unsafe drop", sql="DROP TABLE customers"),
		QueryPlan(reasoning="Safe select", sql="SELECT id, name FROM customers ORDER BY id"),
	]
	graph, llm, initialState = buildTestContext(tmp_path, plans)
	result = graph.invoke(initialState)
	assert len(llm.calls) == 2
	assert result["status"] == "completed"
	assert result["retryCount"] == 1
	assert result["facts"].rows == [[1, "Alice"], [2, "Bob"]]

def testCycleDetection(tmp_path: Path) -> None:
	plans = [
		QueryPlan(reasoning="Try 1", sql="SELECT * FROM missing_table"),
		QueryPlan(reasoning="Try 2", sql="SELECT * FROM missing_table"),
	]
	graph, llm, initialState = buildTestContext(tmp_path, plans)
	result = graph.invoke(initialState)
	assert len(llm.calls) == 2
	assert result["status"] == "cycle_detected"
	assert result["facts"].succeeded is False

def testMaxRetriesCap(tmp_path: Path) -> None:
	plans = [
		QueryPlan(reasoning="Try 1", sql="SELECT * FROM missing_one"),
		QueryPlan(reasoning="Try 2", sql="SELECT * FROM missing_two"),
		QueryPlan(reasoning="Try 3", sql="SELECT * FROM missing_three"),
	]
	graph, llm, initialState = buildTestContext(tmp_path, plans, maxRetries=3)
	result = graph.invoke(initialState)
	assert len(llm.calls) == 3
	assert result["retryCount"] == 3
	assert result["facts"].succeeded is False

def testFuzzyHintsBeyondRow500(tmp_path: Path) -> None:
	csvPath = tmp_path / "cities.csv"
	dbPath = tmp_path / "cities.db"
	rows = ["name"] + [f"Town{idx}" for idx in range(1000)] + ["Mumbai"]
	csvPath.write_text("\n".join(rows) + "\n", encoding="utf-8")
	ingestCsvFiles([csvPath], dbPath)
	hints = findFuzzyValueHints(dbPath, "SELECT * FROM cities WHERE name = 'Mumbay'")
	assert len(hints) == 1
	assert "Mumbai" in hints[0]

def testInClauseAndLikeEscaping(tmp_path: Path) -> None:
	csvPath = tmp_path / "cities.csv"
	dbPath = tmp_path / "in_cities.db"
	csvPath.write_text("name\nMumbai\nDelhi\nKolkata\n", encoding="utf-8")
	ingestCsvFiles([csvPath], dbPath)
	hints = findFuzzyValueHints(dbPath, "SELECT * FROM cities WHERE name IN ('Mumbay', 'Delhy')")
	joined = " ".join(hints)
	assert len(hints) == 2
	assert "Mumbai" in joined
	assert "Delhi" in joined
	wildcardHints = findFuzzyValueHints(dbPath, "SELECT * FROM cities WHERE name = '%%%abc'")
	assert wildcardHints == []
