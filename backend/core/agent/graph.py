import sqlite3
from pathlib import Path
from typing import Protocol
from langgraph.graph import END, START, StateGraph
from backend.core.agent.healing import findFuzzyValueHints, hashSql
from backend.core.agent.state import AgentState, ExecutionFacts, QueryPlan
from backend.core.data.joinGraph import JoinGraph
from backend.core.data.sandbox import ReadOnlySandbox
from backend.core.rag.hybrid import HybridRetriever
from backend.core.security.firewall import validateAndCheckCost

class SqlLlm(Protocol):
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		...

def buildAgentGraph(dbPath: Path, retriever: HybridRetriever, joinGraph: JoinGraph, llm: SqlLlm, sandbox: ReadOnlySandbox | None = None):
	activeSandbox = sandbox if sandbox is not None else ReadOnlySandbox(dbPath)
	def retrieveSchema(state: AgentState) -> dict:
		hits = retriever.search(state["question"], topK=10)
		schemaLines = [f"- {hit.docId}: {hit.text}" for hit in hits]
		joinLines = [f"- {edge.fromTable}.{edge.fromCol} = {edge.toTable}.{edge.toCol}" for edge in joinGraph.edges]
		contextParts = ["Schema:\n" + "\n".join(schemaLines)]
		if joinLines:
			contextParts.append("Joins:\n" + "\n".join(joinLines))
		return {"schemaContext": "\n\n".join(contextParts)}
	def generateSql(state: AgentState) -> dict:
		facts = state.get("facts")
		feedbackParts: list[str] = []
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
	builder.add_node("generateSql", generateSql)
	builder.add_node("validateAndExecute", validateAndExecute)
	builder.add_edge(START, "retrieveSchema")
	builder.add_edge("retrieveSchema", "generateSql")
	builder.add_edge("generateSql", "validateAndExecute")
	builder.add_conditional_edges("validateAndExecute", routeAfterExecution, {"generateSql": "generateSql", END: END})
	return builder.compile()
