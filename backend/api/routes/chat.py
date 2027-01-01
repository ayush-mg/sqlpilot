import asyncio
import json
import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel
from backend.api.auth import AuthOwner, getCurrentOwner
from backend.api.store import DatasetRecord, ThreadRecord
from backend.core.agent.graph import buildAgentGraph
from backend.core.agent.state import AgentState

router = APIRouter(prefix="/api/chat", tags=["chat"])
sseHeaders = {"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}

class ChatStreamRequest(BaseModel):
	datasetId: str
	question: str
	threadId: str | None = None

class ChatResumeRequest(BaseModel):
	threadId: str
	answer: str

def formatSse(eventName: str, data: dict) -> str:
	return f"event: {eventName}\ndata: {json.dumps(data, default=str)}\n\n"

def enforceRateLimit(request: Request, owner: AuthOwner) -> None:
	allowed, retryAfter = request.app.state.rateLimiter.checkAndRecord(owner.ownerId)
	if not allowed:
		raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded", headers={"Retry-After": str(retryAfter)})

def requireDatasetOwnership(request: Request, datasetId: str, owner: AuthOwner) -> DatasetRecord:
	record = request.app.state.store.getDataset(datasetId)
	if record is None:
		raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")
	if record.ownerId != owner.ownerId:
		raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
	return record

def streamGraphResponse(request: Request, graph, inputPayload, config: dict, threadId: str) -> StreamingResponse:
	async def eventGenerator():
		try:
			async for chunk in graph.astream(inputPayload, config=config, stream_mode="updates"):
				if await request.is_disconnected():
					return
				if isinstance(chunk, dict) and "__interrupt__" in chunk:
					interruptItems = chunk["__interrupt__"]
					payload = interruptItems[0].value if interruptItems else {}
					yield formatSse("clarify", {"threadId": threadId, "question": payload.get("question", ""), "options": payload.get("options", [])})
					return
				for nodeName in chunk:
					yield formatSse("node", {"threadId": threadId, "node": nodeName})
			snapshot = await graph.aget_state(config)
			finalValues = snapshot.values if snapshot else {}
			facts = finalValues.get("facts")
			factsDict = facts.model_dump() if facts is not None and hasattr(facts, "model_dump") else None
			yield formatSse("done", {"threadId": threadId, "status": finalValues.get("status", ""), "intent": finalValues.get("intent", ""), "sql": finalValues.get("currentSql", ""), "reasoning": finalValues.get("reasoning", ""), "finalAnswer": finalValues.get("finalAnswer", ""), "groundingPassed": finalValues.get("groundingPassed", True), "cacheHitTier": finalValues.get("cacheHitTier", ""), "retryCount": finalValues.get("retryCount", 0), "facts": factsDict})
		except Exception as exc:
			yield formatSse("error", {"threadId": threadId, "message": str(exc)})
	return StreamingResponse(eventGenerator(), media_type="text/event-stream", headers=sseHeaders)

@router.post("/stream")
async def streamChat(body: ChatStreamRequest, request: Request, owner: AuthOwner = Depends(getCurrentOwner)) -> StreamingResponse:
	enforceRateLimit(request, owner)
	store = request.app.state.store
	record = requireDatasetOwnership(request, body.datasetId, owner)
	if body.threadId:
		thread = store.getThread(body.threadId)
		if thread is None:
			raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
		if thread.ownerId != owner.ownerId or thread.datasetId != body.datasetId:
			raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
		threadId = thread.threadId
	else:
		threadId = f"thr_{uuid.uuid4().hex[:12]}"
		store.createThread(ThreadRecord(threadId=threadId, datasetId=body.datasetId, ownerId=owner.ownerId, createdAt=datetime.now(timezone.utc).isoformat()))
	runtime = await asyncio.to_thread(request.app.state.runtimeManager.loadOrBuild, record)
	graph = buildAgentGraph(runtime.dbPath, runtime.retriever, runtime.joinGraph, request.app.state.llm, sandbox=runtime.sandbox, checkpointer=request.app.state.checkpointer, sqlCache=request.app.state.sqlCache)
	initialState: AgentState = {"question": body.question, "schemaContext": "", "currentSql": "", "reasoning": "", "seenSqlHashes": [], "retryCount": 0, "maxRetries": 3, "facts": None, "status": "started", "intent": "", "directReply": "", "clarificationQuestion": "", "clarificationOptions": [], "clarificationAnswer": "", "datasetId": record.datasetId, "schemaVersion": record.schemaVersion, "cacheHitTier": "", "finalAnswer": "", "groundingPassed": True}
	config = {"configurable": {"thread_id": threadId}}
	return streamGraphResponse(request, graph, initialState, config, threadId)

@router.post("/resume")
async def resumeChat(body: ChatResumeRequest, request: Request, owner: AuthOwner = Depends(getCurrentOwner)) -> StreamingResponse:
	enforceRateLimit(request, owner)
	store = request.app.state.store
	thread = store.getThread(body.threadId)
	if thread is None:
		raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
	if thread.ownerId != owner.ownerId:
		raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
	record = requireDatasetOwnership(request, thread.datasetId, owner)
	runtime = await asyncio.to_thread(request.app.state.runtimeManager.loadOrBuild, record)
	graph = buildAgentGraph(runtime.dbPath, runtime.retriever, runtime.joinGraph, request.app.state.llm, sandbox=runtime.sandbox, checkpointer=request.app.state.checkpointer, sqlCache=request.app.state.sqlCache)
	config = {"configurable": {"thread_id": body.threadId}}
	return streamGraphResponse(request, graph, Command(resume=body.answer), config, body.threadId)
