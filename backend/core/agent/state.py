from typing import Literal, TypedDict
from pydantic import BaseModel, Field

class QueryPlan(BaseModel):
	reasoning: str
	sql: str

class TriageResult(BaseModel):
	intent: Literal["sql", "ambiguous", "out_of_scope"]
	question: str = ""
	options: list[str] = Field(default_factory=list)
	directReply: str = ""

class ExecutionFacts(BaseModel):
	succeeded: bool
	rowCount: int = 0
	columns: list[str] = Field(default_factory=list)
	rows: list[list] = Field(default_factory=list)
	truncated: bool = False
	errorMessage: str = ""
	fuzzyHints: list[str] = Field(default_factory=list)

class AgentState(TypedDict):
	question: str
	schemaContext: str
	currentSql: str
	reasoning: str
	seenSqlHashes: list[str]
	retryCount: int
	maxRetries: int
	facts: ExecutionFacts | None
	status: str
	intent: str
	directReply: str
	clarificationQuestion: str
	clarificationOptions: list[str]
	clarificationAnswer: str
	datasetId: str
	schemaVersion: str
	cacheHitTier: str
	finalAnswer: str
	groundingPassed: bool
