import sqlite3
from pathlib import Path
from typing import Any, Protocol
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from backend.core.agent.grounding import buildDeterministicFallbackAnswer, verifyNumericGrounding
from backend.core.agent.healing import findFuzzyValueHints, hashSql
from backend.core.agent.state import AgentState, ExecutionFacts, QueryPlan, TriageResult
from backend.core.cache.sqlCache import TwoTierSqlCache
from backend.core.data.joinGraph import JoinEdge, JoinGraph
from backend.core.data.sandbox import ReadOnlySandbox
from backend.core.rag.hybrid import HybridRetriever
from backend.core.security.firewall import validateAndCheckCost

fastGreetingSet = {"hi", "hello", "hey", "test", "ping", "thanks", "thank you"}

def fastPathOutOfScope(question: str) -> str | None:
	cleaned = question.strip().lower().rstrip("!.?")
	if not cleaned or cleaned in fastGreetingSet:
		return "Hi! Ask me an analytics question about your uploaded dataset."
	return None

class SqlLlm(Protocol):
	def triageQuestion(self, question: str, schemaContext: str) -> TriageResult:
		...
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		...
	def synthesizeAnswer(self, question: str, sql: str, facts: ExecutionFacts, repairHint: str = "") -> str:
		...

def selectRelevantJoinEdges(joinGraph: JoinGraph, docIds: list[str]) -> list[JoinEdge]:
	tables: list[str] = []
	for docId in docIds:
		if docId.startswith("pdf_") or "." not in docId:
			continue
		tableName = docId.split(".", 1)[0]
		if tableName not in tables:
			tables.append(tableName)
	if not tables:
		return joinGraph.edges[:10]
	selected: list[JoinEdge] = []
	seenEdges: set[tuple[str, str, str, str]] = set()
	for idxA in range(len(tables)):
		for idxB in range(idxA + 1, len(tables)):
			for edge in joinGraph.findJoinPath(tables[idxA], tables[idxB]):
				key = (edge.fromTable, edge.fromCol, edge.toTable, edge.toCol)
				if key not in seenEdges:
					seenEdges.add(key)
					selected.append(edge)
	if not selected:
		tableSet = set(tables)
		selected = [edge for edge in joinGraph.edges if edge.fromTable in tableSet or edge.toTable in tableSet]
	return selected

def buildAgentGraph(dbPath: Path, retriever: HybridRetriever, joinGraph: JoinGraph, llm: SqlLlm, sandbox: ReadOnlySandbox | None = None, checkpointer: Any = None, sqlCache: TwoTierSqlCache | None = None):
	activeSandbox = sandbox if sandbox is not None else ReadOnlySandbox(dbPath)
	def cacheLookup(state: AgentState) -> dict:
		if sqlCache is None or state.get("clarificationAnswer") or fastPathOutOfScope(state["question"]) is not None:
			return {"cacheHitTier": ""}
		hit = sqlCache.lookup(state.get("datasetId", ""), state.get("schemaVersion", ""), state["question"])
		if hit is None:
			return {"cacheHitTier": ""}
		return {"cacheHitTier": hit.tier, "currentSql": hit.sql, "reasoning": f"Cache {hit.tier} hit", "intent": "sql"}
	def routeAfterCache(state: AgentState) -> str:
		return "validateAndExecute" if state.get("cacheHitTier") else "retrieveSchema"
	def retrieveSchema(state: AgentState) -> dict:
		if fastPathOutOfScope(state["question"]) is not None:
			return {"schemaContext": ""}
		hits = retriever.search(state["question"], topK=10)
		schemaLines = [f"- {hit.docId}: {hit.text}" for hit in hits]
		relevantEdges = selectRelevantJoinEdges(joinGraph, [hit.docId for hit in hits])
		joinLines = [f"- {edge.fromTable}.{edge.fromCol} = {edge.toTable}.{edge.toCol}" for edge in relevantEdges]
		contextParts = ["Schema:\n" + "\n".join(schemaLines)]
		if joinLines:
			contextParts.append("Joins:\n" + "\n".join(joinLines))
		return {"schemaContext": "\n\n".join(contextParts)}
	def triageQuestion(state: AgentState) -> dict:
		if state.get("clarificationAnswer"):
			return {"intent": "sql"}
		quickReply = fastPathOutOfScope(state["question"])
		if quickReply is not None:
			return {"intent": "out_of_scope", "directReply": quickReply, "finalAnswer": quickReply, "groundingPassed": True, "status": "out_of_scope"}
		result = llm.triageQuestion(state["question"], state["schemaContext"])
		if result.intent == "out_of_scope":
			reply = result.directReply.strip() or "I only answer analytics questions about your uploaded dataset."
			return {"intent": "out_of_scope", "directReply": reply, "finalAnswer": reply, "groundingPassed": True, "status": "out_of_scope"}
		if result.intent == "ambiguous":
			return {"intent": "ambiguous", "clarificationQuestion": result.question, "clarificationOptions": result.options}
		return {"intent": "sql", "directReply": ""}
	def awaitClarification(state: AgentState) -> dict:
		rawReply = interrupt({"question": state["clarificationQuestion"], "options": state["clarificationOptions"]})
		cleanedReply = str(rawReply).strip() if rawReply is not None else ""
		if not cleanedReply:
			cleanedReply = "Use the most standard business interpretation."
		return {"clarificationAnswer": cleanedReply, "intent": "sql"}
	def routeAfterTriage(state: AgentState) -> str:
		if state.get("intent") == "out_of_scope":
			return END
		if state.get("intent") == "ambiguous":
			return "awaitClarification"
		return "generateSql"
	def generateSql(state: AgentState) -> dict:
		feedbackParts: list[str] = []
		if state.get("clarificationAnswer"):
			feedbackParts.append(f"User clarification: {state['clarificationAnswer']}")
		facts = state.get("facts")
		if facts is not None:
			if facts.errorMessage:
				feedbackParts.append(f"Error: {facts.errorMessage}")
			if facts.fuzzyHints:
				feedbackParts.append("Hints: " + " ".join(facts.fuzzyHints))
		feedback = "\n".join(feedbackParts)
		plan = llm.generateSql(state["question"], state["schemaContext"], feedback)
		return {"currentSql": plan.sql, "reasoning": plan.reasoning}
	def validateAndExecute(state: AgentState) -> dict:
		sql = state.get("currentSql", "")
		isCached = bool(state.get("cacheHitTier"))
		sqlHash = hashSql(sql)
		seen = list(state.get("seenSqlHashes", []))
		retries = state.get("retryCount", 0)
		if not isCached and sqlHash in seen:
			return {"facts": ExecutionFacts(succeeded=False, errorMessage="Duplicate SQL detected in retry loop"), "status": "cycle_detected"}
		updatedSeen = seen if isCached else seen + [sqlHash]
		validation = validateAndCheckCost(dbPath, sql)
		if not validation.isValid:
			if isCached:
				return {"cacheHitTier": "", "facts": ExecutionFacts(succeeded=False, errorMessage=validation.reason), "status": "cache_fallback"}
			return {"seenSqlHashes": updatedSeen, "retryCount": retries + 1, "facts": ExecutionFacts(succeeded=False, errorMessage=validation.reason), "status": "retry"}
		try:
			result = activeSandbox.execute(validation.normalizedSql)
		except sqlite3.Error as exc:
			if isCached:
				return {"cacheHitTier": "", "facts": ExecutionFacts(succeeded=False, errorMessage=str(exc)), "status": "cache_fallback"}
			return {"seenSqlHashes": updatedSeen, "retryCount": retries + 1, "facts": ExecutionFacts(succeeded=False, errorMessage=str(exc)), "status": "retry"}
		if len(result.rows) == 0:
			hints = findFuzzyValueHints(dbPath, validation.normalizedSql)
			if hints:
				if isCached:
					return {"cacheHitTier": "", "facts": ExecutionFacts(succeeded=False, columns=result.columns, rows=[], errorMessage="Query returned 0 rows", fuzzyHints=hints), "status": "cache_fallback"}
				return {"seenSqlHashes": updatedSeen, "retryCount": retries + 1, "facts": ExecutionFacts(succeeded=False, columns=result.columns, rows=[], errorMessage="Query returned 0 rows", fuzzyHints=hints), "status": "retry"}
		rowsAsLists = [list(row) for row in result.rows]
		facts = ExecutionFacts(succeeded=True, rowCount=len(rowsAsLists), columns=result.columns, rows=rowsAsLists, truncated=result.truncated)
		return {"seenSqlHashes": updatedSeen, "facts": facts, "status": "completed"}
	def routeAfterExecution(state: AgentState) -> str:
		status = state.get("status")
		if status == "cache_fallback":
			return "retrieveSchema"
		if status == "completed":
			return "synthesizeAnswer"
		if status == "cycle_detected" or state.get("retryCount", 0) >= state.get("maxRetries", 3):
			return END
		return "generateSql"
	def synthesizeAnswerNode(state: AgentState) -> dict:
		facts = state.get("facts")
		if facts is None or not facts.succeeded:
			fallback = buildDeterministicFallbackAnswer(facts) if facts is not None else ""
			return {"finalAnswer": fallback, "groundingPassed": True}
		if sqlCache is not None and not state.get("cacheHitTier") and not state.get("clarificationAnswer") and facts.rowCount > 0:
			sqlCache.store(state.get("datasetId", ""), state.get("schemaVersion", ""), state["question"], state.get("currentSql", ""))
		draftAnswer = llm.synthesizeAnswer(state["question"], state.get("currentSql", ""), facts)
		report = verifyNumericGrounding(draftAnswer, facts, question=state["question"])
		if report.isGrounded:
			return {"finalAnswer": draftAnswer, "groundingPassed": True}
		repairHint = f"Remove ungrounded numbers {report.ungroundedNumbers}. Rewrite using ONLY exact numbers explicitly present in the SQL rows without calculating new sums, differences, ratios, or percentages."
		repairedAnswer = llm.synthesizeAnswer(state["question"], state.get("currentSql", ""), facts, repairHint=repairHint)
		repairedReport = verifyNumericGrounding(repairedAnswer, facts, question=state["question"])
		if repairedReport.isGrounded:
			return {"finalAnswer": repairedAnswer, "groundingPassed": True}
		return {"finalAnswer": buildDeterministicFallbackAnswer(facts), "groundingPassed": False}
	builder = StateGraph(AgentState)
	builder.add_node("cacheLookup", cacheLookup)
	builder.add_node("retrieveSchema", retrieveSchema)
	builder.add_node("triageQuestion", triageQuestion)
	builder.add_node("awaitClarification", awaitClarification)
	builder.add_node("generateSql", generateSql)
	builder.add_node("validateAndExecute", validateAndExecute)
	builder.add_node("synthesizeAnswer", synthesizeAnswerNode)
	builder.add_edge(START, "cacheLookup")
	builder.add_conditional_edges("cacheLookup", routeAfterCache, {"validateAndExecute": "validateAndExecute", "retrieveSchema": "retrieveSchema"})
	builder.add_edge("retrieveSchema", "triageQuestion")
	builder.add_conditional_edges("triageQuestion", routeAfterTriage, {"awaitClarification": "awaitClarification", "generateSql": "generateSql", END: END})
	builder.add_edge("awaitClarification", "generateSql")
	builder.add_edge("generateSql", "validateAndExecute")
	builder.add_conditional_edges("validateAndExecute", routeAfterExecution, {"retrieveSchema": "retrieveSchema", "generateSql": "generateSql", "synthesizeAnswer": "synthesizeAnswer", END: END})
	builder.add_edge("synthesizeAnswer", END)
	return builder.compile(checkpointer=checkpointer)
