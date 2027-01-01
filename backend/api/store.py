import json
import sqlite3
import threading
from pathlib import Path
from typing import Protocol
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

class UserRecord(BaseModel):
	userId: str
	email: str
	passwordHash: str
	createdAt: str

class DatasetRecord(BaseModel):
	datasetId: str
	ownerId: str
	displayName: str
	dbPath: str
	schemaDocsPath: str
	joinGraphPath: str
	schemaVersion: str
	tableNames: list[str]
	createdAt: str
	expiresAt: str = ""

class ThreadRecord(BaseModel):
	threadId: str
	datasetId: str
	ownerId: str
	createdAt: str

def incrementSchemaVersion(currentVersion: str) -> str:
	if currentVersion.startswith("v") and currentVersion[1:].isdigit():
		return f"v{int(currentVersion[1:]) + 1}"
	return "v2"

class AppStore(Protocol):
	def setup(self) -> None:
		...
	def close(self) -> None:
		...
	def createUser(self, user: UserRecord) -> UserRecord:
		...
	def getUserByEmail(self, email: str) -> UserRecord | None:
		...
	def getUserById(self, userId: str) -> UserRecord | None:
		...
	def createDataset(self, dataset: DatasetRecord) -> DatasetRecord:
		...
	def getDataset(self, datasetId: str) -> DatasetRecord | None:
		...
	def listDatasetsByOwner(self, ownerId: str) -> list[DatasetRecord]:
		...
	def bumpSchemaVersion(self, datasetId: str) -> str:
		...
	def deleteDataset(self, datasetId: str) -> None:
		...
	def deleteExpiredDatasets(self, nowIso: str) -> list[DatasetRecord]:
		...
	def createThread(self, thread: ThreadRecord) -> ThreadRecord:
		...
	def getThread(self, threadId: str) -> ThreadRecord | None:
		...
	def listThreadsByDataset(self, datasetId: str, ownerId: str) -> list[ThreadRecord]:
		...

class SqliteAppStore:
	def __init__(self, dbPath: Path) -> None:
		dbPath.parent.mkdir(parents=True, exist_ok=True)
		self.dbPath = dbPath
		self.lock = threading.Lock()
		self.conn = sqlite3.connect(str(dbPath), check_same_thread=False)
		self.conn.row_factory = sqlite3.Row
	def setup(self) -> None:
		with self.lock:
			self.conn.execute("CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)")
			self.conn.execute("CREATE TABLE IF NOT EXISTS datasets (dataset_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, display_name TEXT NOT NULL, db_path TEXT NOT NULL, schema_docs_path TEXT NOT NULL, join_graph_path TEXT NOT NULL, schema_version TEXT NOT NULL, table_names TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL)")
			self.conn.execute("CREATE TABLE IF NOT EXISTS threads (thread_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, owner_id TEXT NOT NULL, created_at TEXT NOT NULL)")
			self.conn.commit()
	def close(self) -> None:
		with self.lock:
			self.conn.close()
	def rowToDataset(self, row: sqlite3.Row) -> DatasetRecord:
		return DatasetRecord(datasetId=row["dataset_id"], ownerId=row["owner_id"], displayName=row["display_name"], dbPath=row["db_path"], schemaDocsPath=row["schema_docs_path"], joinGraphPath=row["join_graph_path"], schemaVersion=row["schema_version"], tableNames=json.loads(row["table_names"]), createdAt=row["created_at"], expiresAt=row["expires_at"])
	def createUser(self, user: UserRecord) -> UserRecord:
		with self.lock:
			self.conn.execute("INSERT INTO users (user_id, email, password_hash, created_at) VALUES (?, ?, ?, ?)", (user.userId, user.email, user.passwordHash, user.createdAt))
			self.conn.commit()
		return user
	def getUserByEmail(self, email: str) -> UserRecord | None:
		with self.lock:
			row = self.conn.execute("SELECT user_id, email, password_hash, created_at FROM users WHERE email = ?", (email,)).fetchone()
		if row is None:
			return None
		return UserRecord(userId=row["user_id"], email=row["email"], passwordHash=row["password_hash"], createdAt=row["created_at"])
	def getUserById(self, userId: str) -> UserRecord | None:
		with self.lock:
			row = self.conn.execute("SELECT user_id, email, password_hash, created_at FROM users WHERE user_id = ?", (userId,)).fetchone()
		if row is None:
			return None
		return UserRecord(userId=row["user_id"], email=row["email"], passwordHash=row["password_hash"], createdAt=row["created_at"])
	def createDataset(self, dataset: DatasetRecord) -> DatasetRecord:
		with self.lock:
			self.conn.execute("INSERT INTO datasets (dataset_id, owner_id, display_name, db_path, schema_docs_path, join_graph_path, schema_version, table_names, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (dataset.datasetId, dataset.ownerId, dataset.displayName, dataset.dbPath, dataset.schemaDocsPath, dataset.joinGraphPath, dataset.schemaVersion, json.dumps(dataset.tableNames), dataset.createdAt, dataset.expiresAt))
			self.conn.commit()
		return dataset
	def getDataset(self, datasetId: str) -> DatasetRecord | None:
		with self.lock:
			row = self.conn.execute("SELECT * FROM datasets WHERE dataset_id = ?", (datasetId,)).fetchone()
		if row is None:
			return None
		return self.rowToDataset(row)
	def listDatasetsByOwner(self, ownerId: str) -> list[DatasetRecord]:
		with self.lock:
			rows = self.conn.execute("SELECT * FROM datasets WHERE owner_id = ? ORDER BY created_at DESC", (ownerId,)).fetchall()
		return [self.rowToDataset(row) for row in rows]
	def bumpSchemaVersion(self, datasetId: str) -> str:
		with self.lock:
			row = self.conn.execute("SELECT schema_version FROM datasets WHERE dataset_id = ?", (datasetId,)).fetchone()
			if row is None:
				raise KeyError(datasetId)
			nextVersion = incrementSchemaVersion(row["schema_version"])
			self.conn.execute("UPDATE datasets SET schema_version = ? WHERE dataset_id = ?", (nextVersion, datasetId))
			self.conn.commit()
		return nextVersion
	def deleteDataset(self, datasetId: str) -> None:
		with self.lock:
			self.conn.execute("DELETE FROM threads WHERE dataset_id = ?", (datasetId,))
			self.conn.execute("DELETE FROM datasets WHERE dataset_id = ?", (datasetId,))
			self.conn.commit()
	def deleteExpiredDatasets(self, nowIso: str) -> list[DatasetRecord]:
		with self.lock:
			rows = self.conn.execute("SELECT * FROM datasets WHERE expires_at != '' AND expires_at <= ?", (nowIso,)).fetchall()
			expired = [self.rowToDataset(row) for row in rows]
			for item in expired:
				self.conn.execute("DELETE FROM threads WHERE dataset_id = ?", (item.datasetId,))
				self.conn.execute("DELETE FROM datasets WHERE dataset_id = ?", (item.datasetId,))
			self.conn.commit()
		return expired
	def createThread(self, thread: ThreadRecord) -> ThreadRecord:
		with self.lock:
			self.conn.execute("INSERT INTO threads (thread_id, dataset_id, owner_id, created_at) VALUES (?, ?, ?, ?)", (thread.threadId, thread.datasetId, thread.ownerId, thread.createdAt))
			self.conn.commit()
		return thread
	def getThread(self, threadId: str) -> ThreadRecord | None:
		with self.lock:
			row = self.conn.execute("SELECT thread_id, dataset_id, owner_id, created_at FROM threads WHERE thread_id = ?", (threadId,)).fetchone()
		if row is None:
			return None
		return ThreadRecord(threadId=row["thread_id"], datasetId=row["dataset_id"], ownerId=row["owner_id"], createdAt=row["created_at"])
	def listThreadsByDataset(self, datasetId: str, ownerId: str) -> list[ThreadRecord]:
		with self.lock:
			rows = self.conn.execute("SELECT thread_id, dataset_id, owner_id, created_at FROM threads WHERE dataset_id = ? AND owner_id = ? ORDER BY created_at DESC", (datasetId, ownerId)).fetchall()
		return [ThreadRecord(threadId=row["thread_id"], datasetId=row["dataset_id"], ownerId=row["owner_id"], createdAt=row["created_at"]) for row in rows]

class PostgresAppStore:
	def __init__(self, postgresUrl: str, maxSize: int = 10) -> None:
		self.pool = ConnectionPool(conninfo=postgresUrl, max_size=maxSize, open=True, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
	def setup(self) -> None:
		with self.pool.connection() as conn:
			conn.execute("CREATE TABLE IF NOT EXISTS users (user_id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL)")
			conn.execute("CREATE TABLE IF NOT EXISTS datasets (dataset_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, display_name TEXT NOT NULL, db_path TEXT NOT NULL, schema_docs_path TEXT NOT NULL, join_graph_path TEXT NOT NULL, schema_version TEXT NOT NULL, table_names TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL)")
			conn.execute("CREATE TABLE IF NOT EXISTS threads (thread_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, owner_id TEXT NOT NULL, created_at TEXT NOT NULL)")
			conn.execute("CREATE INDEX IF NOT EXISTS idx_datasets_owner ON datasets (owner_id)")
			conn.execute("CREATE INDEX IF NOT EXISTS idx_threads_dataset_owner ON threads (dataset_id, owner_id)")
	def close(self) -> None:
		self.pool.close()
	def rowToDataset(self, row: dict) -> DatasetRecord:
		return DatasetRecord(datasetId=row["dataset_id"], ownerId=row["owner_id"], displayName=row["display_name"], dbPath=row["db_path"], schemaDocsPath=row["schema_docs_path"], joinGraphPath=row["join_graph_path"], schemaVersion=row["schema_version"], tableNames=json.loads(row["table_names"]), createdAt=row["created_at"], expiresAt=row["expires_at"])
	def createUser(self, user: UserRecord) -> UserRecord:
		with self.pool.connection() as conn:
			conn.execute("INSERT INTO users (user_id, email, password_hash, created_at) VALUES (%s, %s, %s, %s)", (user.userId, user.email, user.passwordHash, user.createdAt))
		return user
	def getUserByEmail(self, email: str) -> UserRecord | None:
		with self.pool.connection() as conn:
			row = conn.execute("SELECT user_id, email, password_hash, created_at FROM users WHERE email = %s", (email,)).fetchone()
		if row is None:
			return None
		return UserRecord(userId=row["user_id"], email=row["email"], passwordHash=row["password_hash"], createdAt=row["created_at"])
	def getUserById(self, userId: str) -> UserRecord | None:
		with self.pool.connection() as conn:
			row = conn.execute("SELECT user_id, email, password_hash, created_at FROM users WHERE user_id = %s", (userId,)).fetchone()
		if row is None:
			return None
		return UserRecord(userId=row["user_id"], email=row["email"], passwordHash=row["password_hash"], createdAt=row["created_at"])
	def createDataset(self, dataset: DatasetRecord) -> DatasetRecord:
		with self.pool.connection() as conn:
			conn.execute("INSERT INTO datasets (dataset_id, owner_id, display_name, db_path, schema_docs_path, join_graph_path, schema_version, table_names, created_at, expires_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)", (dataset.datasetId, dataset.ownerId, dataset.displayName, dataset.dbPath, dataset.schemaDocsPath, dataset.joinGraphPath, dataset.schemaVersion, json.dumps(dataset.tableNames), dataset.createdAt, dataset.expiresAt))
		return dataset
	def getDataset(self, datasetId: str) -> DatasetRecord | None:
		with self.pool.connection() as conn:
			row = conn.execute("SELECT * FROM datasets WHERE dataset_id = %s", (datasetId,)).fetchone()
		if row is None:
			return None
		return self.rowToDataset(row)
	def listDatasetsByOwner(self, ownerId: str) -> list[DatasetRecord]:
		with self.pool.connection() as conn:
			rows = conn.execute("SELECT * FROM datasets WHERE owner_id = %s ORDER BY created_at DESC", (ownerId,)).fetchall()
		return [self.rowToDataset(row) for row in rows]
	def bumpSchemaVersion(self, datasetId: str) -> str:
		with self.pool.connection() as conn:
			row = conn.execute("SELECT schema_version FROM datasets WHERE dataset_id = %s", (datasetId,)).fetchone()
			if row is None:
				raise KeyError(datasetId)
			nextVersion = incrementSchemaVersion(row["schema_version"])
			conn.execute("UPDATE datasets SET schema_version = %s WHERE dataset_id = %s", (nextVersion, datasetId))
		return nextVersion
	def deleteDataset(self, datasetId: str) -> None:
		with self.pool.connection() as conn:
			conn.execute("DELETE FROM threads WHERE dataset_id = %s", (datasetId,))
			conn.execute("DELETE FROM datasets WHERE dataset_id = %s", (datasetId,))
	def deleteExpiredDatasets(self, nowIso: str) -> list[DatasetRecord]:
		with self.pool.connection() as conn:
			rows = conn.execute("DELETE FROM datasets WHERE expires_at != '' AND expires_at <= %s RETURNING *", (nowIso,)).fetchall()
			expired = [self.rowToDataset(row) for row in rows]
			for item in expired:
				conn.execute("DELETE FROM threads WHERE dataset_id = %s", (item.datasetId,))
		return expired
	def createThread(self, thread: ThreadRecord) -> ThreadRecord:
		with self.pool.connection() as conn:
			conn.execute("INSERT INTO threads (thread_id, dataset_id, owner_id, created_at) VALUES (%s, %s, %s, %s)", (thread.threadId, thread.datasetId, thread.ownerId, thread.createdAt))
		return thread
	def getThread(self, threadId: str) -> ThreadRecord | None:
		with self.pool.connection() as conn:
			row = conn.execute("SELECT thread_id, dataset_id, owner_id, created_at FROM threads WHERE thread_id = %s", (threadId,)).fetchone()
		if row is None:
			return None
		return ThreadRecord(threadId=row["thread_id"], datasetId=row["dataset_id"], ownerId=row["owner_id"], createdAt=row["created_at"])
	def listThreadsByDataset(self, datasetId: str, ownerId: str) -> list[ThreadRecord]:
		with self.pool.connection() as conn:
			rows = conn.execute("SELECT thread_id, dataset_id, owner_id, created_at FROM threads WHERE dataset_id = %s AND owner_id = %s ORDER BY created_at DESC", (datasetId, ownerId)).fetchall()
		return [ThreadRecord(threadId=row["thread_id"], datasetId=row["dataset_id"], ownerId=row["owner_id"], createdAt=row["created_at"]) for row in rows]
