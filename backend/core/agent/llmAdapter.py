import time
from typing import TypeVar
from google import genai
from google.genai import types
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from backend.core.agent.state import ExecutionFacts, QueryPlan, TriageResult

ModelT = TypeVar("ModelT", bound=BaseModel)

triageSystemPrompt = "You are a data analytics triage assistant. Classify the user's question into one of three intents: 'sql' if it can be answered with SQL against the provided schema, 'ambiguous' if key definitions or metrics are unclear (provide a short clarifying question and 2-4 options), or 'out_of_scope' if unrelated to the dataset (provide a polite directReply)."
sqlSystemPrompt = "You are an expert SQLite data analyst. Generate a single read-only SELECT or WITH CTE query strictly using table names, column names, join edges, and sample values from the provided schema context. Compute all requested derived metrics (sums, averages, differences, ratios, percentage shares via CTEs or window functions) directly in SQLite SQL so every final number appears explicitly in the returned query rows."
answerSystemPrompt = "You are a grounded data analyst narrator. Write a concise 1-3 sentence business summary using ONLY exact numbers explicitly present in the SQL Rows or the user's question. Never perform mental arithmetic or calculate new sums, differences, averages, ratios, or percentages in prose."

class SentenceTransformerEmbedder:
	def __init__(self, modelName: str = "all-MiniLM-L6-v2") -> None:
		self.modelName = modelName
		self.model = SentenceTransformer(modelName)
	def embed(self, text: str) -> list[float]:
		vec = self.model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
		return [float(val) for val in vec.reshape(-1)]

class GeminiSqlLlm:
	def __init__(self, apiKey: str, modelName: str = "gemini-2.5-flash", maxAttempts: int = 3) -> None:
		self.apiKey = apiKey
		self.modelName = modelName
		self.maxAttempts = maxAttempts
		self.client = genai.Client(api_key=apiKey)
	def close(self) -> None:
		if hasattr(self.client, "close"):
			self.client.close()
	def callWithRetry(self, contents: str, config: types.GenerateContentConfig):
		lastError: Exception = RuntimeError("Gemini call failed")
		for attempt in range(1, self.maxAttempts + 1):
			try:
				return self.client.models.generate_content(model=self.modelName, contents=contents, config=config)
			except Exception as exc:
				lastError = exc
				if attempt < self.maxAttempts:
					time.sleep(float(attempt))
		raise lastError
	def generateStructured(self, systemInstruction: str, prompt: str, schemaModel: type[ModelT]) -> ModelT:
		config = types.GenerateContentConfig(system_instruction=systemInstruction, temperature=0.0, max_output_tokens=2048, response_mime_type="application/json", response_schema=schemaModel)
		response = self.callWithRetry(prompt, config)
		rawText = (response.text or "").strip()
		return schemaModel.model_validate_json(rawText)
	def triageQuestion(self, question: str, schemaContext: str) -> TriageResult:
		prompt = f"Schema Context:\n{schemaContext}\n\nQuestion:\n{question}"
		return self.generateStructured(triageSystemPrompt, prompt, TriageResult)
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		prompt = f"Schema Context:\n{schemaContext}\n\nQuestion:\n{question}"
		if feedback:
			prompt += f"\n\nPrevious Feedback:\n{feedback}"
		return self.generateStructured(sqlSystemPrompt, prompt, QueryPlan)
	def synthesizeAnswer(self, question: str, sql: str, facts: ExecutionFacts, repairHint: str = "") -> str:
		previewRows = facts.rows[:20]
		prompt = f"Question:\n{question}\n\nSQL:\n{sql}\n\nColumns:\n{facts.columns}\n\nRows ({facts.rowCount} total):\n{previewRows}"
		if repairHint:
			prompt += f"\n\nRepair Instruction:\n{repairHint}"
		config = types.GenerateContentConfig(system_instruction=answerSystemPrompt, temperature=0.0, max_output_tokens=512)
		response = self.callWithRetry(prompt, config)
		return (response.text or "").strip()
