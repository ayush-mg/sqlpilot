import asyncio
import shutil
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel
from backend.api.auth import AuthOwner, getCurrentOwner
from backend.api.runtime import saveUploadSafely
from backend.api.store import DatasetRecord
from backend.core.data.ingestion import extractPdfGlossary, ingestCsvFiles
from backend.core.data.joinGraph import JoinEdge, JoinGraph, inferJoinGraph

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

class JoinEdgePayload(BaseModel):
	fromTable: str
	fromCol: str
	toTable: str
	toCol: str
	confidence: float = 1.0

class UpdateJoinsRequest(BaseModel):
	edges: list[JoinEdgePayload]

def requireOwnedDataset(request: Request, datasetId: str, owner: AuthOwner) -> DatasetRecord:
	record = request.app.state.store.getDataset(datasetId)
	if record is None:
		raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")
	if record.ownerId != owner.ownerId:
		raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied")
	return record

@router.post("/upload")
async def uploadDataset(request: Request, displayName: str = Form(...), files: list[UploadFile] = File(...), owner: AuthOwner = Depends(getCurrentOwner)) -> dict:
	settings = request.app.state.settings
	store = request.app.state.store
	runtimeManager = request.app.state.runtimeManager
	if not files or len(files) > settings.maxUploadFiles:
		raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Upload between 1 and {settings.maxUploadFiles} files")
	datasetId = f"ds_{uuid.uuid4().hex[:12]}"
	datasetDir = settings.dataDir / datasetId
	uploadDir = datasetDir / "uploads"
	dbPath = datasetDir / "dataset.db"
	schemaDocsPath = datasetDir / "schemaDocs.json"
	joinGraphPath = datasetDir / "joinGraph.json"
	try:
		savedPaths: list[Path] = []
		for uploadFile in files:
			savedPaths.append(await saveUploadSafely(uploadFile, uploadDir, settings.maxUploadBytes))
		csvPaths = [path for path in savedPaths if path.suffix.lower() == ".csv"]
		pdfPaths = [path for path in savedPaths if path.suffix.lower() == ".pdf"]
		if not csvPaths:
			raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="At least one .csv file is required")
		docs = await asyncio.to_thread(ingestCsvFiles, csvPaths, dbPath)
		for pdfPath in pdfPaths:
			pdfDocs = await asyncio.to_thread(extractPdfGlossary, pdfPath)
			docs.extend(pdfDocs)
		joinGraph = await asyncio.to_thread(inferJoinGraph, dbPath)
		await asyncio.to_thread(runtimeManager.saveArtifacts, schemaDocsPath, joinGraphPath, docs, joinGraph)
	except HTTPException:
		shutil.rmtree(datasetDir, ignore_errors=True)
		raise
	except Exception as exc:
		shutil.rmtree(datasetDir, ignore_errors=True)
		raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Failed to ingest dataset: {exc}") from exc
	tableNames = sorted({doc.docId.split(".", 1)[0] for doc in docs if not doc.docId.startswith("pdf_") and "." in doc.docId})
	now = datetime.now(timezone.utc)
	ttlHours = settings.guestDatasetTtlHours if owner.isGuest else 365 * 24
	expiresAt = (now + timedelta(hours=ttlHours)).isoformat()
	record = DatasetRecord(datasetId=datasetId, ownerId=owner.ownerId, displayName=displayName.strip() or datasetId, dbPath=str(dbPath), schemaDocsPath=str(schemaDocsPath), joinGraphPath=str(joinGraphPath), schemaVersion="v1", tableNames=tableNames, createdAt=now.isoformat(), expiresAt=expiresAt)
	store.createDataset(record)
	return {"dataset": record.model_dump(), "edges": [asdict(edge) for edge in joinGraph.edges]}

@router.get("/")
def listDatasets(request: Request, owner: AuthOwner = Depends(getCurrentOwner)) -> dict:
	records = request.app.state.store.listDatasetsByOwner(owner.ownerId)
	return {"datasets": [record.model_dump() for record in records]}

@router.get("/{datasetId}")
def getDatasetDetail(datasetId: str, request: Request, owner: AuthOwner = Depends(getCurrentOwner)) -> dict:
	record = requireOwnedDataset(request, datasetId, owner)
	joinGraph = request.app.state.runtimeManager.loadJoinGraph(Path(record.joinGraphPath))
	return {"dataset": record.model_dump(), "edges": [asdict(edge) for edge in joinGraph.edges]}

@router.put("/{datasetId}/joins")
def updateDatasetJoins(datasetId: str, body: UpdateJoinsRequest, request: Request, owner: AuthOwner = Depends(getCurrentOwner)) -> dict:
	record = requireOwnedDataset(request, datasetId, owner)
	edges = [JoinEdge(fromTable=edge.fromTable, fromCol=edge.fromCol, toTable=edge.toTable, toCol=edge.toCol, confidence=edge.confidence) for edge in body.edges]
	joinGraph = JoinGraph(edges)
	request.app.state.runtimeManager.saveJoinGraph(Path(record.joinGraphPath), joinGraph)
	newVersion = request.app.state.store.bumpSchemaVersion(datasetId)
	request.app.state.runtimeManager.evict(datasetId)
	return {"datasetId": datasetId, "schemaVersion": newVersion, "edges": [asdict(edge) for edge in joinGraph.edges]}

@router.delete("/{datasetId}")
def deleteDataset(datasetId: str, request: Request, owner: AuthOwner = Depends(getCurrentOwner)) -> dict:
	record = requireOwnedDataset(request, datasetId, owner)
	request.app.state.runtimeManager.evict(datasetId)
	request.app.state.store.deleteDataset(datasetId)
	request.app.state.runtimeManager.cleanupDatasetFiles(record)
	return {"deleted": True, "datasetId": datasetId}
