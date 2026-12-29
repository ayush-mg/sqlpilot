import sqlite3
from pathlib import Path
from typing import Any, Protocol
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from backend.core.agent.healing import findFuzzyValueHints, hashSql
from backend.core.agent.state import AgentState, ClarificationCheck, ExecutionFacts, QueryPlan
from backend.core.data.joinGraph import JoinEdge, JoinGraph
from backend.core.data.sandbox import ReadOnlySandbox
from backend.core.rag.hybrid import HybridRetriever
from backend.core.security.firewall import validateAndCheckCost

class SqlLlm(Protocol):
	def checkAmbiguity(self, question: str, schemaContext: str) -> ClarificationCheck:
		...
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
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

def buildAgentGraph(dbPath: Path, retriever: HybridRetriever, joinGraph: JoinGraph, llm: SqlLlm, sandbox: ReadOnlySandbox | None = None, checkpointer: Any = None):
	activeSandbox = sandbox if sandbox is not None else ReadOnlySandbox(dbPath)
	def retrieveSchema(state: AgentState) -> dict:
		hits = retriever.search(state["question"], topK=10)
		schemaLines = [f"- {hit.docId}: {hit.text}" for hit in hits]
		relevantEdges = selectRelevantJoinEdges(joinGraph, [hit.docId for hit in hits])
		joinLines = [f"- {edge.fromTable}.{edge.fromCol} = {edge.toTable}.{edge.toCol}" for edge in relevantEdges]
		contextParts = ["Schema:\n" + "\n".join(schemaLines)]
		if joinLines:
			contextParts.append("Joins:\n" + "\n".join(joinLines))
		return {"schemaContext": "\n\n".join(contextParts)}
	def detectAmbiguity(state: AgentState) -> dict:
		if state.get("clarificationAnswer"):
			return {"isAmbiguous": False}
		check = llm.checkAmbiguity(state["question"], state["schemaContext"])
		return {"isAmbiguous": check.isAmbiguous, "clarificationQuestion": check.question, "clarificationOptions": check.options}
	def awaitClarification(state: AgentState) -> dict:
		rawReply = interrupt({"question": state["clarificationQuestion"], "options": state["clarificationOptions"]})
		cleanedReply = str(rawReply).strip() if rawReply is not None else ""
		if not cleanedReply:
			cleanedReply = "Use the most standard business interpretation."
		return {"clarificationAnswer": cleanedReply, "isAmbiguous": False}
	def routeAfterAmbiguity(state: AgentState) -> str:
		return "awaitClarification" if state.get("isAmbiguous") else "generateSql"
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
		sqlHash = hashSql(sql)
		seen = list(state.get("seenSqlHashes", []))
		retries = state.get("retryCount", 0)
		if sqlHash in seen:
			return {"facts": ExecutionFacts(succeeded=False, errorMessage="Duplicate SQL detected in retry loop"), "status": "cycle_detected"}
		updatedSeen = seen + [sqlHash]
		validation = validateAndCheckCost(dbPath, sql)
		if not validation.isValid:
			return {"seenSqlHashes": updatedSeen, "retryCount": retries + 1, "facts": ExecutionFacts(succeeded=False, errorMessage=validation.reason), "status": "retry"}
		try:
			result = activeSandbox.execute(validation.normalizedSql)
		except sqlite3.Error as exc:
			return {"seenSqlHashes": updatedSeen, "retryCount": retries + 1, "facts": ExecutionFacts(succeeded=False, errorMessage=str(exc)), "status": "retry"}
		if len(result.rows) == 0:
			hints = findFuzzyValueHints(dbPath, validation.normalizedSql)
			if hints:
				return {"seenSqlHashes": updatedSeen, "retryCount": retries + 1, "facts": ExecutionFacts(succeeded=False, columns=result.columns, rows=[], errorMessage="Query returned 0 rows", fuzzyHints=hints), "status": "retry"}
		rowsAsLists = [list(row) for row in result.rows]
		facts = ExecutionFacts(succeeded=True, rowCount=len(rowsAsLists), columns=result.columns, rows=rowsAsLists, truncated=result.truncated)
		return {"seenSqlHashes": updatedSeen, "facts": facts, "status": "completed"}
	def routeAfterExecution(state: AgentState) -> str:
		if state.get("status") in ("completed", "cycle_detected") or state.get("retryCount", 0) >= state.get("maxRetries", 3):
			return END
		return "generateSql"
	builder = StateGraph(AgentState)
	builder.add_node("retrieveSchema", retrieveSchema)
	builder.add_node("detectAmbiguity", detectAmbiguity)
	builder.add_node("awaitClarification", awaitClarification)
	builder.add_node("generateSql", generateSql)
	builder.add_node("validateAndExecute", validateAndExecute)
	builder.add_edge(START, "retrieveSchema")
	builder.add_edge("retrieveSchema", "detectAmbiguity")
	builder.add_conditional_edges("detectAmbiguity", routeAfterAmbiguity, {"awaitClarification": "awaitClarification", "generateSql": "generateSql"})
	builder.add_edge("awaitClarification", "generateSql")
	builder.add_edge("generateSql", "validateAndExecute")
	builder.add_conditional_edges("validateAndExecute", routeAfterExecution, {"generateSql": "generateSql", END: END})
	return builder.compile(checkpointer=checkpointer)
