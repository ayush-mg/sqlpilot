from typing import TypedDict
from pydantic import BaseModel, Field

class QueryPlan(BaseModel):
	reasoning: str
	sql: str

class ClarificationCheck(BaseModel):
	isAmbiguous: bool
	question: str = ""
	options: list[str] = Field(default_factory=list)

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
	isAmbiguous: bool
	clarificationQuestion: str
	clarificationOptions: list[str]
	clarificationAnswer: str
