import asyncio
from pathlib import Path
from langgraph.types import Command
from backend.core.agent.checkpointer import createMemoryCheckpointer
from backend.core.agent.graph import buildAgentGraph, selectRelevantJoinEdges
from backend.core.agent.grounding import buildDeterministicFallbackAnswer
from backend.core.agent.state import AgentState, ExecutionFacts, QueryPlan, TriageResult
from backend.core.data.ingestion import ingestCsvFiles
from backend.core.data.joinGraph import JoinEdge, JoinGraph, inferJoinGraph
from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import SchemaDoc, SearchHit
from backend.core.rag.hybrid import HybridRetriever

class CountingRetriever:
	def __init__(self) -> None:
		self.docs: list[SchemaDoc] = []
		self.searchCalls: int = 0
	def index(self, docs: list[SchemaDoc]) -> None:
		self.docs = list(docs)
	def search(self, query: str, topK: int = 5) -> list[SearchHit]:
		self.searchCalls += 1
		return [SearchHit(docId=doc.docId, text=doc.text, score=1.0) for doc in self.docs[:topK]]

class HitlStubLlm:
	def __init__(self, triage: TriageResult, plans: list[QueryPlan]) -> None:
		self.triage = triage
		self.plans = plans
		self.triageCalls: int = 0
		self.sqlCalls: list[tuple[str, str, str]] = []
	def triageQuestion(self, question: str, schemaContext: str) -> TriageResult:
		self.triageCalls += 1
		return self.triage
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		self.sqlCalls.append((question, schemaContext, feedback))
		idx = min(len(self.sqlCalls) - 1, len(self.plans) - 1)
		return self.plans[idx]
	def synthesizeAnswer(self, question: str, sql: str, facts: ExecutionFacts, repairHint: str = "") -> str:
		return buildDeterministicFallbackAnswer(facts)

def buildHitlContext(tmpPath: Path, triage: TriageResult, plans: list[QueryPlan], question: str = "Who is the top customer?") -> tuple:
	csvPath = tmpPath / "customers.csv"
	dbPath = tmpPath / "hitl.db"
	csvPath.write_text("id,name,revenue\n1,Alice,100\n2,Bob,200\n", encoding="utf-8")
	docs = ingestCsvFiles([csvPath], dbPath)
	joinGraph = inferJoinGraph(dbPath)
	countingRetriever = CountingRetriever()
	retriever = HybridRetriever(countingRetriever, Bm25Retriever())
	retriever.index(docs)
	llm = HitlStubLlm(triage, plans)
	checkpointer = createMemoryCheckpointer()
	graph = buildAgentGraph(dbPath, retriever, joinGraph, llm, checkpointer=checkpointer)
	initialState: AgentState = {"question": question, "schemaContext": "", "currentSql": "", "reasoning": "", "seenSqlHashes": [], "retryCount": 0, "maxRetries": 3, "facts": None, "status": "started", "intent": "", "directReply": "", "clarificationQuestion": "", "clarificationOptions": [], "clarificationAnswer": "", "datasetId": "ds1", "schemaVersion": "v1", "cacheHitTier": "", "finalAnswer": "", "groundingPassed": True}
	return graph, llm, countingRetriever, initialState

def testSyncHitlPauseResumeAndZeroReplay(tmp_path: Path) -> None:
	triage = TriageResult(intent="ambiguous", question="Define top customer", options=["By total revenue", "By order count"])
	plans = [QueryPlan(reasoning="Top by revenue", sql="SELECT name FROM customers ORDER BY revenue DESC LIMIT 1")]
	graph, llm, countingRetriever, initialState = buildHitlContext(tmp_path, triage, plans)
	config = {"configurable": {"thread_id": "syncThread1"}}
	paused = graph.invoke(initialState, config=config)
	assert "__interrupt__" in paused
	interruptPayload = paused["__interrupt__"][0].value
	assert interruptPayload["question"] == "Define top customer"
	assert interruptPayload["options"] == ["By total revenue", "By order count"]
	assert len(llm.sqlCalls) == 0
	assert llm.triageCalls == 1
	assert countingRetriever.searchCalls == 1
	resumed = graph.invoke(Command(resume="By total revenue"), config=config)
	assert "__interrupt__" not in resumed
	assert resumed["status"] == "completed"
	assert resumed["clarificationAnswer"] == "By total revenue"
	assert "By total revenue" in llm.sqlCalls[0][2]
	assert countingRetriever.searchCalls == 1
	assert llm.triageCalls == 1
	assert resumed["facts"].rows == [["Bob"]]

def testAsyncHitlPauseAndResume(tmp_path: Path) -> None:
	triage = TriageResult(intent="ambiguous", question="Define top customer", options=["By total revenue", "By order count"])
	plans = [QueryPlan(reasoning="Top by order count", sql="SELECT name FROM customers ORDER BY id DESC LIMIT 1")]
	graph, llm, countingRetriever, initialState = buildHitlContext(tmp_path, triage, plans)
	config = {"configurable": {"thread_id": "asyncThread1"}}
	async def runAsyncFlow() -> None:
		paused = await graph.ainvoke(initialState, config=config)
		assert "__interrupt__" in paused
		resumed = await graph.ainvoke(Command(resume="By order count"), config=config)
		assert resumed["status"] == "completed"
		assert resumed["clarificationAnswer"] == "By order count"
		assert llm.triageCalls == 1
		assert countingRetriever.searchCalls == 1
	asyncio.run(runAsyncFlow())

def testBlankResumeInputGuard(tmp_path: Path) -> None:
	triage = TriageResult(intent="ambiguous", question="Define top customer", options=["By total revenue"])
	plans = [QueryPlan(reasoning="Default interpretation", sql="SELECT name FROM customers ORDER BY revenue DESC LIMIT 1")]
	graph, llm, _, initialState = buildHitlContext(tmp_path, triage, plans)
	config = {"configurable": {"thread_id": "blankThread1"}}
	paused = graph.invoke(initialState, config=config)
	assert "__interrupt__" in paused
	resumed = graph.invoke(Command(resume="   "), config=config)
	assert resumed["status"] == "completed"
	assert resumed["clarificationAnswer"] == "Use the most standard business interpretation."
	assert "Use the most standard business interpretation." in llm.sqlCalls[0][2]

def testUnambiguousPassThrough(tmp_path: Path) -> None:
	triage = TriageResult(intent="sql")
	plans = [QueryPlan(reasoning="Direct query", sql="SELECT name FROM customers ORDER BY revenue DESC LIMIT 1")]
	graph, _, _, initialState = buildHitlContext(tmp_path, triage, plans)
	config = {"configurable": {"thread_id": "unambiguousThread1"}}
	result = graph.invoke(initialState, config=config)
	assert "__interrupt__" not in result
	assert result["status"] == "completed"
	assert result["facts"].rows == [["Bob"]]

def testBfsJoinPathPruning() -> None:
	edges = [
		JoinEdge("order_items", "order_id", "orders", "id", 1.0),
		JoinEdge("orders", "customer_id", "customers", "id", 1.0),
		JoinEdge("audit_logs", "admin_id", "admins", "id", 1.0),
	]
	joinGraph = JoinGraph(edges)
	selected = selectRelevantJoinEdges(joinGraph, ["order_items.price", "customers.city"])
	selectedTuples = {(e.fromTable, e.fromCol, e.toTable, e.toCol) for e in selected}
	assert ("order_items", "order_id", "orders", "id") in selectedTuples
	assert ("orders", "customer_id", "customers", "id") in selectedTuples
	assert ("audit_logs", "admin_id", "admins", "id") not in selectedTuples

def testFastPathGreetingOutOfScope(tmp_path: Path) -> None:
	triage = TriageResult(intent="sql")
	plans = [QueryPlan(reasoning="Unused", sql="SELECT 1")]
	for idx, greeting in enumerate(["hi!", "test"]):
		graph, llm, countingRetriever, initialState = buildHitlContext(tmp_path, triage, plans, question=greeting)
		config = {"configurable": {"thread_id": f"greetingThread{idx}"}}
		result = graph.invoke(initialState, config=config)
		assert result["status"] == "out_of_scope"
		assert result["directReply"].strip() != ""
		assert countingRetriever.searchCalls == 0
		assert llm.triageCalls == 0
		assert len(llm.sqlCalls) == 0

def testLlmOutOfScopeBlocking(tmp_path: Path) -> None:
	triage = TriageResult(intent="out_of_scope", directReply="Dataset questions only.")
	plans = [QueryPlan(reasoning="Unused", sql="SELECT 1")]
	graph, llm, _, initialState = buildHitlContext(tmp_path, triage, plans, question="what is 2+2?")
	config = {"configurable": {"thread_id": "oosThread1"}}
	result = graph.invoke(initialState, config=config)
	assert result["status"] == "out_of_scope"
	assert result["directReply"] == "Dataset questions only."
	assert llm.triageCalls == 1
	assert len(llm.sqlCalls) == 0
