import json
import shutil
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable
from fastapi import HTTPException, UploadFile
from backend.api.store import DatasetRecord
from backend.core.data.joinGraph import JoinEdge, JoinGraph
from backend.core.data.sandbox import ReadOnlySandbox
from backend.core.rag.bm25 import Bm25Retriever
from backend.core.rag.dense import DenseRetriever, SchemaDoc
from backend.core.rag.hybrid import HybridRetriever

allowedExtensions = {".csv", ".pdf"}

@dataclass
class DatasetRuntime:
	datasetId: str
	dbPath: Path
	retriever: HybridRetriever
	joinGraph: JoinGraph
	sandbox: ReadOnlySandbox
	schemaVersion: str

class DatasetRuntimeManager:
	def __init__(self, maxEntries: int = 32, embedder: object | None = None, retrieverBuilder: Callable[[list[SchemaDoc]], HybridRetriever] | None = None) -> None:
		self.maxEntries = maxEntries
		self.embedder = embedder
		self.retrieverBuilder = retrieverBuilder
		self.lock = threading.Lock()
		self.cache: OrderedDict[str, DatasetRuntime] = OrderedDict()
	def saveArtifacts(self, schemaDocsPath: Path, joinGraphPath: Path, docs: list[SchemaDoc], joinGraph: JoinGraph) -> None:
		schemaDocsPath.parent.mkdir(parents=True, exist_ok=True)
		joinGraphPath.parent.mkdir(parents=True, exist_ok=True)
		docsPayload = [{"docId": doc.docId, "text": doc.text} for doc in docs]
		edgesPayload = [asdict(edge) for edge in joinGraph.edges]
		schemaDocsPath.write_text(json.dumps(docsPayload), encoding="utf-8")
		joinGraphPath.write_text(json.dumps(edgesPayload), encoding="utf-8")
	def saveJoinGraph(self, joinGraphPath: Path, joinGraph: JoinGraph) -> None:
		joinGraphPath.parent.mkdir(parents=True, exist_ok=True)
		edgesPayload = [asdict(edge) for edge in joinGraph.edges]
		joinGraphPath.write_text(json.dumps(edgesPayload), encoding="utf-8")
	def loadSchemaDocs(self, schemaDocsPath: Path) -> list[SchemaDoc]:
		raw = json.loads(schemaDocsPath.read_text(encoding="utf-8"))
		return [SchemaDoc(docId=item["docId"], text=item["text"]) for item in raw]
	def loadJoinGraph(self, joinGraphPath: Path) -> JoinGraph:
		raw = json.loads(joinGraphPath.read_text(encoding="utf-8"))
		edges = [JoinEdge(fromTable=item["fromTable"], fromCol=item["fromCol"], toTable=item["toTable"], toCol=item["toCol"], confidence=float(item["confidence"])) for item in raw]
		return JoinGraph(edges)
	def loadOrBuild(self, record: DatasetRecord) -> DatasetRuntime:
		with self.lock:
			cached = self.cache.get(record.datasetId)
			if cached is not None and cached.schemaVersion == record.schemaVersion:
				self.cache.move_to_end(record.datasetId)
				return cached
		docs = self.loadSchemaDocs(Path(record.schemaDocsPath))
		joinGraph = self.loadJoinGraph(Path(record.joinGraphPath))
		if self.retrieverBuilder is not None:
			retriever = self.retrieverBuilder(docs)
		else:
			sharedModel = getattr(self.embedder, "model", None)
			dense = DenseRetriever(model=sharedModel)
			bm25 = Bm25Retriever()
			retriever = HybridRetriever(dense, bm25)
			retriever.index(docs)
		dbPath = Path(record.dbPath)
		sandbox = ReadOnlySandbox(dbPath)
		runtime = DatasetRuntime(datasetId=record.datasetId, dbPath=dbPath, retriever=retriever, joinGraph=joinGraph, sandbox=sandbox, schemaVersion=record.schemaVersion)
		with self.lock:
			self.cache[record.datasetId] = runtime
			self.cache.move_to_end(record.datasetId)
			while len(self.cache) > self.maxEntries:
				self.cache.popitem(last=False)
		return runtime
	def evict(self, datasetId: str) -> None:
		with self.lock:
			self.cache.pop(datasetId, None)
	def cleanupDatasetFiles(self, record: DatasetRecord) -> None:
		datasetDir = Path(record.dbPath).parent
		if datasetDir.exists():
			shutil.rmtree(datasetDir, ignore_errors=True)

async def saveUploadSafely(uploadFile: UploadFile, destDir: Path, maxBytes: int) -> Path:
	destDir.mkdir(parents=True, exist_ok=True)
	safeName = Path(uploadFile.filename or "").name
	suffix = Path(safeName).suffix.lower()
	if not safeName or suffix not in allowedExtensions:
		raise HTTPException(status_code=415, detail="Only .csv and .pdf files are allowed")
	destPath = destDir / safeName
	totalBytes = 0
	with destPath.open("wb") as outHandle:
		while True:
			chunk = await uploadFile.read(65536)
			if not chunk:
				break
			totalBytes += len(chunk)
			if totalBytes > maxBytes:
				outHandle.close()
				destPath.unlink(missing_ok=True)
				raise HTTPException(status_code=413, detail="Uploaded file exceeds size limit")
			outHandle.write(chunk)
	return destPath
