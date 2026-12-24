import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class QueryResult:
	columns: list[str]
	rows: list[tuple]
	truncated: bool

class ReadOnlySandbox:
	def __init__(self, dbPath: Path, timeoutMs: int = 2000, maxRows: int = 500) -> None:
		self.dbPath = dbPath
		self.timeoutMs = timeoutMs
		self.maxRows = maxRows
	def execute(self, sql: str) -> QueryResult:
		uri = f"{self.dbPath.resolve().as_uri()}?mode=ro"
		conn = sqlite3.connect(uri, uri=True)
		try:
			conn.execute("PRAGMA query_only = ON")
			deadline = time.monotonic() + (self.timeoutMs / 1000.0)
			def checkTimeout() -> int:
				return 1 if time.monotonic() > deadline else 0
			conn.set_progress_handler(checkTimeout, 1000)
			cursor = conn.execute(sql)
			columns = [desc[0] for desc in cursor.description] if cursor.description else []
			fetched = cursor.fetchmany(self.maxRows + 1)
			truncated = len(fetched) > self.maxRows
			rows = fetched[:self.maxRows]
			return QueryResult(columns=columns, rows=rows, truncated=truncated)
		finally:
			conn.close()
