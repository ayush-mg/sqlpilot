import hashlib
import math
import time
from dataclasses import dataclass
from typing import Literal, Protocol
from psycopg_pool import ConnectionPool
from pydantic import BaseModel
import redis
from backend.core.cache.literalGuard import isSemanticCacheSafe

class CacheHit(BaseModel):
	sql: str
	tier: Literal["L1", "L2"]
	similarity: float
	matchedQuestion: str = ""

@dataclass(frozen=True)
class SemanticCandidate:
	question: str
	sql: str
	similarity: float

class TextEmbedder(Protocol):
	def embed(self, text: str) -> list[float]:
		...

class L1Store(Protocol):
	def get(self, key: str) -> str | None:
		...
	def set(self, key: str, value: str, ttlSeconds: int) -> None:
		...

class L2Store(Protocol):
	def search(self, datasetId: str, schemaVersion: str, embedding: list[float], topK: int = 3) -> list[SemanticCandidate]:
		...
	def upsert(self, datasetId: str, schemaVersion: str, question: str, embedding: list[float], sql: str) -> None:
		...

def normalizeQuestion(question: str) -> str:
	return " ".join(question.strip().rstrip("?!.").lower().split())

def buildL1Key(datasetId: str, schemaVersion: str, question: str) -> str:
	digest = hashlib.sha256(normalizeQuestion(question).encode("utf-8")).hexdigest()
	return f"sqlpilot:l1:{datasetId}:{schemaVersion}:{digest}"

def cosineSimilarity(vecA: list[float], vecB: list[float]) -> float:
	if len(vecA) != len(vecB) or not vecA:
		return 0.0
	dot = sum(a * b for a, b in zip(vecA, vecB))
	normA = math.sqrt(sum(a * a for a in vecA))
	normB = math.sqrt(sum(b * b for b in vecB))
	if normA == 0.0 or normB == 0.0:
		return 0.0
	return dot / (normA * normB)

class InMemoryL1Store:
	def __init__(self) -> None:
		self.entries: dict[str, tuple[str, float]] = {}
	def get(self, key: str) -> str | None:
		item = self.entries.get(key)
		if item is None:
			return None
		value, expiresAt = item
		if time.monotonic() > expiresAt:
			del self.entries[key]
			return None
		return value
	def set(self, key: str, value: str, ttlSeconds: int) -> None:
		self.entries[key] = (value, time.monotonic() + ttlSeconds)

class RedisL1Store:
	def __init__(self, redisUrl: str) -> None:
		self.client = redis.Redis.from_url(redisUrl, decode_responses=True, socket_connect_timeout=1.5, socket_timeout=1.5)
	def get(self, key: str) -> str | None:
		return self.client.get(key)
	def set(self, key: str, value: str, ttlSeconds: int) -> None:
		self.client.setex(key, ttlSeconds, value)

class InMemoryL2Store:
	def __init__(self) -> None:
		self.records: list[tuple[str, str, str, list[float], str]] = []
	def search(self, datasetId: str, schemaVersion: str, embedding: list[float], topK: int = 3) -> list[SemanticCandidate]:
		scored: list[SemanticCandidate] = []
		for dId, sVer, question, vec, sql in self.records:
			if dId == datasetId and sVer == schemaVersion:
				sim = cosineSimilarity(embedding, vec)
				scored.append(SemanticCandidate(question=question, sql=sql, similarity=sim))
		scored.sort(key=lambda item: item.similarity, reverse=True)
		return scored[:topK]
	def upsert(self, datasetId: str, schemaVersion: str, question: str, embedding: list[float], sql: str) -> None:
		normQ = normalizeQuestion(question)
		self.records = [rec for rec in self.records if not (rec[0] == datasetId and rec[1] == schemaVersion and normalizeQuestion(rec[2]) == normQ)]
		self.records.append((datasetId, schemaVersion, question, list(embedding), sql))

class PgVectorL2Store:
	def __init__(self, postgresUrl: str, dimensions: int = 384, maxSize: int = 10) -> None:
		self.dimensions = dimensions
		self.pool = ConnectionPool(conninfo=postgresUrl, max_size=maxSize, open=True, kwargs={"autocommit": True, "prepare_threshold": 0})
	def setup(self) -> None:
		with self.pool.connection() as conn:
			conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
			conn.execute(f"CREATE TABLE IF NOT EXISTS sql_cache_l2 (id BIGSERIAL PRIMARY KEY, dataset_id TEXT NOT NULL, schema_version TEXT NOT NULL, question TEXT NOT NULL, embedding vector({self.dimensions}) NOT NULL, sql TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT NOW(), UNIQUE (dataset_id, schema_version, question))")
			conn.execute("CREATE INDEX IF NOT EXISTS idx_sql_cache_l2_scope ON sql_cache_l2 (dataset_id, schema_version)")
			conn.execute("CREATE INDEX IF NOT EXISTS idx_sql_cache_l2_embedding ON sql_cache_l2 USING hnsw (embedding vector_cosine_ops)")
	def search(self, datasetId: str, schemaVersion: str, embedding: list[float], topK: int = 3) -> list[SemanticCandidate]:
		vecLiteral = "[" + ",".join(str(val) for val in embedding) + "]"
		sql = "SELECT question, sql, 1 - (embedding <=> %s::vector) AS similarity FROM sql_cache_l2 WHERE dataset_id = %s AND schema_version = %s ORDER BY embedding <=> %s::vector LIMIT %s"
		with self.pool.connection() as conn:
			rows = conn.execute(sql, (vecLiteral, datasetId, schemaVersion, vecLiteral, topK)).fetchall()
		return [SemanticCandidate(question=row[0], sql=row[1], similarity=float(row[2])) for row in rows]
	def upsert(self, datasetId: str, schemaVersion: str, question: str, embedding: list[float], sql: str) -> None:
		vecLiteral = "[" + ",".join(str(val) for val in embedding) + "]"
		query = "INSERT INTO sql_cache_l2 (dataset_id, schema_version, question, embedding, sql) VALUES (%s, %s, %s, %s::vector, %s) ON CONFLICT (dataset_id, schema_version, question) DO UPDATE SET embedding = EXCLUDED.embedding, sql = EXCLUDED.sql"
		with self.pool.connection() as conn:
			conn.execute(query, (datasetId, schemaVersion, question, vecLiteral, sql))

class TwoTierSqlCache:
	def __init__(self, l1Store: L1Store | None = None, l2Store: L2Store | None = None, embedder: TextEmbedder | None = None, ttlSeconds: int = 3600, similarityThreshold: float = 0.92) -> None:
		self.l1Store = l1Store
		self.l2Store = l2Store
		self.embedder = embedder
		self.ttlSeconds = ttlSeconds
		self.similarityThreshold = similarityThreshold
	def lookup(self, datasetId: str, schemaVersion: str, question: str) -> CacheHit | None:
		l1Key = buildL1Key(datasetId, schemaVersion, question)
		if self.l1Store is not None:
			try:
				cachedSql = self.l1Store.get(l1Key)
				if cachedSql is not None:
					return CacheHit(sql=cachedSql, tier="L1", similarity=1.0, matchedQuestion=question)
			except Exception:
				pass
		if self.l2Store is not None and self.embedder is not None:
			try:
				embedding = self.embedder.embed(normalizeQuestion(question))
				candidates = self.l2Store.search(datasetId, schemaVersion, embedding, topK=3)
				for cand in candidates:
					if cand.similarity < self.similarityThreshold:
						continue
					safe, _ = isSemanticCacheSafe(question, cand.question, cand.sql)
					if safe:
						if self.l1Store is not None:
							try:
								self.l1Store.set(l1Key, cand.sql, self.ttlSeconds)
							except Exception:
								pass
						return CacheHit(sql=cand.sql, tier="L2", similarity=cand.similarity, matchedQuestion=cand.question)
			except Exception:
				pass
		return None
	def store(self, datasetId: str, schemaVersion: str, question: str, sql: str) -> None:
		if self.l1Store is not None:
			try:
				l1Key = buildL1Key(datasetId, schemaVersion, question)
				self.l1Store.set(l1Key, sql, self.ttlSeconds)
			except Exception:
				pass
		if self.l2Store is not None and self.embedder is not None:
			try:
				embedding = self.embedder.embed(normalizeQuestion(question))
				self.l2Store.upsert(datasetId, schemaVersion, question, embedding, sql)
			except Exception:
				pass
