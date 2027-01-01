import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from backend.api.config import Settings
from backend.api.main import createApp
from backend.core.agent.grounding import buildDeterministicFallbackAnswer
from backend.core.agent.state import ExecutionFacts, QueryPlan, TriageResult
from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import SchemaDoc, SearchHit
from backend.core.rag.hybrid import HybridRetriever

class FastStubEmbedder:
	def embed(self, text: str) -> list[float]:
		lower = text.lower()
		return [float(len(lower) % 13 + 1), 1.0, 0.5]

class FastStubDenseRetriever:
	def __init__(self) -> None:
		self.docs: list[SchemaDoc] = []
	def index(self, docs: list[SchemaDoc]) -> None:
		self.docs = list(docs)
	def search(self, query: str, topK: int = 5) -> list[SearchHit]:
		return [SearchHit(docId=doc.docId, text=doc.text, score=1.0) for doc in self.docs[:topK]]

def buildFastRetriever(docs: list[SchemaDoc]) -> HybridRetriever:
	retriever = HybridRetriever(FastStubDenseRetriever(), Bm25Retriever())
	retriever.index(docs)
	return retriever

class ApiStubLlm:
	def __init__(self, ambiguous: bool = False, repairOnRetry: bool = False) -> None:
		self.ambiguous = ambiguous
		self.repairOnRetry = repairOnRetry
		self.synthesizeCalls: int = 0
	def triageQuestion(self, question: str, schemaContext: str) -> TriageResult:
		if self.ambiguous:
			return TriageResult(intent="ambiguous", question="How should top customer be ranked?", options=["By total revenue", "By order count"])
		return TriageResult(intent="sql")
	def generateSql(self, question: str, schemaContext: str, feedback: str) -> QueryPlan:
		return QueryPlan(reasoning="Query top customer", sql="SELECT c.name, SUM(o.amount) AS total_rev FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.name ORDER BY total_rev DESC LIMIT 1")
	def synthesizeAnswer(self, question: str, sql: str, facts: ExecutionFacts, repairHint: str = "") -> str:
		self.synthesizeCalls += 1
		if self.repairOnRetry and not repairHint:
			return "Top customer is Alice with 9999 difference and 2.5x higher revenue."
		if self.repairOnRetry and repairHint:
			return "Alice has total revenue 300."
		return buildDeterministicFallbackAnswer(facts)

def makeTestSettings(tmpPath: Path, maxUploadBytes: int = 1024 * 1024, chatRateLimitPerMin: int = 20) -> Settings:
	return Settings(appEnv="development", jwtSecretKey="test-secret-key-at-least-32-chars-long", dataDir=tmpPath / "datasets", appMetaDbPath=tmpPath / "appMeta.db", maxUploadBytes=maxUploadBytes, maxUploadFiles=10, chatRateLimitPerMin=chatRateLimitPerMin)

def parseSseEvents(rawText: str) -> list[tuple[str, dict]]:
	events: list[tuple[str, dict]] = []
	for block in rawText.strip().split("\n\n"):
		if not block.strip():
			continue
		eventName = ""
		dataStr = ""
		for line in block.splitlines():
			if line.startswith("event: "):
				eventName = line[7:].strip()
			elif line.startswith("data: "):
				dataStr = line[6:].strip()
		if eventName and dataStr:
			events.append((eventName, json.loads(dataStr)))
	return events

def registerAndGetHeaders(client: TestClient, email: str, password: str = "StrongPass123") -> dict[str, str]:
	res = client.post("/api/auth/register", json={"email": email, "password": password})
	assert res.status_code == 200
	token = res.json()["accessToken"]
	return {"Authorization": f"Bearer {token}"}

def uploadSampleDataset(client: TestClient, headers: dict[str, str]) -> dict:
	customersCsv = b"id,name,city\n1,Alice,Mumbai\n2,Bob,Delhi\n"
	ordersCsv = b"id,customer_id,amount\n10,1,300\n11,2,200\n"
	files = [("files", ("customers.csv", customersCsv, "text/csv")), ("files", ("orders.csv", ordersCsv, "text/csv"))]
	res = client.post("/api/datasets/upload", data={"displayName": "Sales Demo"}, files=files, headers=headers)
	assert res.status_code == 200
	return res.json()

def testAuthFlow(tmp_path: Path) -> None:
	app = createApp(settings=makeTestSettings(tmp_path), llmOverride=ApiStubLlm(), embedderOverride=FastStubEmbedder(), retrieverBuilderOverride=buildFastRetriever)
	with TestClient(app) as client:
		regRes = client.post("/api/auth/register", json={"email": "usera@example.com", "password": "Password123"})
		assert regRes.status_code == 200
		dupRes = client.post("/api/auth/register", json={"email": "usera@example.com", "password": "Password123"})
		assert dupRes.status_code == 409
		badLogin = client.post("/api/auth/login", json={"email": "usera@example.com", "password": "WrongPassword"})
		assert badLogin.status_code == 401
		goodLogin = client.post("/api/auth/login", json={"email": "usera@example.com", "password": "Password123"})
		assert goodLogin.status_code == 200
		token = goodLogin.json()["accessToken"]
		guestRes = client.post("/api/auth/guest")
		assert guestRes.status_code == 200
		assert guestRes.json()["owner"]["isGuest"] is True
		noAuthMe = client.get("/api/auth/me")
		assert noAuthMe.status_code == 401
		authMe = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
		assert authMe.status_code == 200
		assert authMe.json()["email"] == "usera@example.com"

def testDatasetUploadRestartReloadAndJoinVersionBump(tmp_path: Path) -> None:
	app = createApp(settings=makeTestSettings(tmp_path), llmOverride=ApiStubLlm(), embedderOverride=FastStubEmbedder(), retrieverBuilderOverride=buildFastRetriever)
	with TestClient(app) as client:
		headers = registerAndGetHeaders(client, "owner1@example.com")
		payload = uploadSampleDataset(client, headers)
		dataset = payload["dataset"]
		datasetId = dataset["datasetId"]
		edges = payload["edges"]
		assert any(e["fromTable"] == "orders" and e["fromCol"] == "customer_id" and e["toTable"] == "customers" and e["toCol"] == "id" for e in edges)
		assert Path(dataset["schemaDocsPath"]).exists()
		assert Path(dataset["joinGraphPath"]).exists()
		app.state.runtimeManager.evict(datasetId)
		chatRes = client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Who is the top customer?"}, headers=headers)
		assert chatRes.status_code == 200
		events = parseSseEvents(chatRes.text)
		doneEvents = [data for name, data in events if name == "done"]
		assert len(doneEvents) == 1
		assert doneEvents[0]["status"] == "completed"
		assert doneEvents[0]["facts"]["rows"] == [["Alice", 300]]
		joinRes = client.put(f"/api/datasets/{datasetId}/joins", json={"edges": [{"fromTable": "orders", "fromCol": "customer_id", "toTable": "customers", "toCol": "id", "confidence": 1.0}]}, headers=headers)
		assert joinRes.status_code == 200
		assert joinRes.json()["schemaVersion"] == "v2"

def testUploadSecurityGuards(tmp_path: Path) -> None:
	app = createApp(settings=makeTestSettings(tmp_path, maxUploadBytes=64), llmOverride=ApiStubLlm(), embedderOverride=FastStubEmbedder(), retrieverBuilderOverride=buildFastRetriever)
	with TestClient(app) as client:
		headers = registerAndGetHeaders(client, "sec@example.com")
		badExtRes = client.post("/api/datasets/upload", data={"displayName": "Bad"}, files=[("files", ("notes.txt", b"hello", "text/plain"))], headers=headers)
		assert badExtRes.status_code in (400, 415)
		bigCsv = b"id,name\n" + (b"1,Alice\n" * 20)
		bigRes = client.post("/api/datasets/upload", data={"displayName": "TooBig"}, files=[("files", ("big.csv", bigCsv, "text/csv"))], headers=headers)
		assert bigRes.status_code == 413

def testIdorCrossUserIsolation(tmp_path: Path) -> None:
	app = createApp(settings=makeTestSettings(tmp_path), llmOverride=ApiStubLlm(ambiguous=True), embedderOverride=FastStubEmbedder(), retrieverBuilderOverride=buildFastRetriever)
	with TestClient(app) as client:
		headersA = registerAndGetHeaders(client, "usera@example.com")
		headersB = registerAndGetHeaders(client, "userb@example.com")
		datasetId = uploadSampleDataset(client, headersA)["dataset"]["datasetId"]
		streamRes = client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Top customer?"}, headers=headersA)
		assert streamRes.status_code == 200
		clarifyEvents = [data for name, data in parseSseEvents(streamRes.text) if name == "clarify"]
		assert len(clarifyEvents) == 1
		threadId = clarifyEvents[0]["threadId"]
		assert client.get(f"/api/datasets/{datasetId}", headers=headersB).status_code == 403
		assert client.put(f"/api/datasets/{datasetId}/joins", json={"edges": []}, headers=headersB).status_code == 403
		assert client.delete(f"/api/datasets/{datasetId}", headers=headersB).status_code == 403
		assert client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Count"}, headers=headersB).status_code == 403
		assert client.post("/api/chat/resume", json={"threadId": threadId, "answer": "By total revenue"}, headers=headersB).status_code == 403

def testSseStreamingHitlAndGroundingRepair(tmp_path: Path) -> None:
	llm = ApiStubLlm(ambiguous=True, repairOnRetry=True)
	app = createApp(settings=makeTestSettings(tmp_path), llmOverride=llm, embedderOverride=FastStubEmbedder(), retrieverBuilderOverride=buildFastRetriever)
	with TestClient(app) as client:
		headers = registerAndGetHeaders(client, "hitl@example.com")
		datasetId = uploadSampleDataset(client, headers)["dataset"]["datasetId"]
		streamRes = client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Who is the top customer?"}, headers=headers)
		assert streamRes.status_code == 200
		assert "text/event-stream" in streamRes.headers["content-type"]
		assert streamRes.headers.get("x-accel-buffering") == "no"
		clarifyEvents = [data for name, data in parseSseEvents(streamRes.text) if name == "clarify"]
		assert len(clarifyEvents) == 1
		threadId = clarifyEvents[0]["threadId"]
		assert clarifyEvents[0]["question"] == "How should top customer be ranked?"
		assert "By total revenue" in clarifyEvents[0]["options"]
		resumeRes = client.post("/api/chat/resume", json={"threadId": threadId, "answer": "By total revenue"}, headers=headers)
		assert resumeRes.status_code == 200
		doneEvents = [data for name, data in parseSseEvents(resumeRes.text) if name == "done"]
		assert len(doneEvents) == 1
		assert doneEvents[0]["status"] == "completed"
		assert doneEvents[0]["groundingPassed"] is True
		assert doneEvents[0]["finalAnswer"] == "Alice has total revenue 300."
		assert doneEvents[0]["facts"]["rows"] == [["Alice", 300]]
		assert llm.synthesizeCalls == 2

def testPerOwnerRateLimiting(tmp_path: Path) -> None:
	app = createApp(settings=makeTestSettings(tmp_path, chatRateLimitPerMin=2), llmOverride=ApiStubLlm(), embedderOverride=FastStubEmbedder(), retrieverBuilderOverride=buildFastRetriever)
	with TestClient(app) as client:
		headers = registerAndGetHeaders(client, "rate@example.com")
		datasetId = uploadSampleDataset(client, headers)["dataset"]["datasetId"]
		assert client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Q1"}, headers=headers).status_code == 200
		assert client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Q2"}, headers=headers).status_code == 200
		res3 = client.post("/api/chat/stream", json={"datasetId": datasetId, "question": "Q3"}, headers=headers)
		assert res3.status_code == 429

def testProductionSecretValidation() -> None:
	with pytest.raises(ValueError):
		Settings(appEnv="production").validateForRuntime()
