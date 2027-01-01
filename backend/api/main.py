from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.auth import SlidingWindowRateLimiter
from backend.api.config import Settings, loadSettings
from backend.api.routes.auth import router as authRouter
from backend.api.routes.chat import router as chatRouter
from backend.api.routes.datasets import router as datasetsRouter
from backend.api.runtime import DatasetRuntimeManager
from backend.api.store import PostgresAppStore, SqliteAppStore
from backend.core.agent.checkpointer import createMemoryCheckpointer, openPostgresCheckpointer
from backend.core.agent.llmAdapter import GeminiSqlLlm, SentenceTransformerEmbedder
from backend.core.cache.sqlCache import InMemoryL1Store, InMemoryL2Store, PgVectorL2Store, RedisL1Store, TwoTierSqlCache

def createApp(settings: Settings | None = None, llmOverride=None, embedderOverride=None, retrieverBuilderOverride=None, storeOverride=None, checkpointerOverride=None, sqlCacheOverride=None) -> FastAPI:
	activeSettings = settings if settings is not None else loadSettings()
	@asynccontextmanager
	async def lifespan(app: FastAPI):
		activeSettings.validateForRuntime()
		activeSettings.dataDir.mkdir(parents=True, exist_ok=True)
		store = storeOverride if storeOverride is not None else (PostgresAppStore(activeSettings.postgresUrl) if activeSettings.postgresUrl else SqliteAppStore(activeSettings.appMetaDbPath))
		store.setup()
		embedder = embedderOverride if embedderOverride is not None else SentenceTransformerEmbedder()
		runtimeManager = DatasetRuntimeManager(maxEntries=activeSettings.runtimeCacheSize, embedder=embedder, retrieverBuilder=retrieverBuilderOverride)
		rateLimiter = SlidingWindowRateLimiter(maxRequests=activeSettings.chatRateLimitPerMin, windowSeconds=60, redisUrl=activeSettings.redisUrl)
		llm = llmOverride if llmOverride is not None else GeminiSqlLlm(apiKey=activeSettings.geminiApiKey, modelName=activeSettings.geminiModel)
		expiredDatasets = store.deleteExpiredDatasets(datetime.now(timezone.utc).isoformat())
		for expiredRecord in expiredDatasets:
			runtimeManager.evict(expiredRecord.datasetId)
			runtimeManager.cleanupDatasetFiles(expiredRecord)
		exitStack = AsyncExitStack()
		pgVectorStore = None
		if checkpointerOverride is not None:
			checkpointer = checkpointerOverride
		elif activeSettings.postgresUrl:
			checkpointer = await exitStack.enter_async_context(openPostgresCheckpointer(activeSettings.postgresUrl))
		else:
			checkpointer = createMemoryCheckpointer()
		if sqlCacheOverride is not None:
			sqlCache = sqlCacheOverride
		else:
			l1Store = RedisL1Store(activeSettings.redisUrl) if activeSettings.redisUrl else InMemoryL1Store()
			if activeSettings.postgresUrl:
				pgVectorStore = PgVectorL2Store(activeSettings.postgresUrl)
				pgVectorStore.setup()
				l2Store = pgVectorStore
			else:
				l2Store = InMemoryL2Store()
			sqlCache = TwoTierSqlCache(l1Store=l1Store, l2Store=l2Store, embedder=embedder)
		app.state.settings = activeSettings
		app.state.store = store
		app.state.runtimeManager = runtimeManager
		app.state.rateLimiter = rateLimiter
		app.state.llm = llm
		app.state.checkpointer = checkpointer
		app.state.sqlCache = sqlCache
		try:
			yield
		finally:
			await exitStack.aclose()
			if pgVectorStore is not None:
				pgVectorStore.pool.close()
			if llmOverride is None and hasattr(llm, "close"):
				llm.close()
			if storeOverride is None:
				store.close()
	app = FastAPI(title="SQLPilot API", lifespan=lifespan)
	app.add_middleware(CORSMiddleware, allow_origins=activeSettings.corsOrigins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
	app.include_router(authRouter)
	app.include_router(datasetsRouter)
	app.include_router(chatRouter)
	@app.get("/api/health")
	def healthCheck() -> dict:
		return {"status": "ok", "env": activeSettings.appEnv}
	return app
