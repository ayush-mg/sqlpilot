import sqlite3
from collections import deque
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class JoinEdge:
	fromTable: str
	fromCol: str
	toTable: str
	toCol: str
	confidence: float

class JoinGraph:
	def __init__(self, edges: list[JoinEdge] | None = None) -> None:
		self.edges: list[JoinEdge] = list(edges) if edges else []
	def addEdge(self, edge: JoinEdge) -> None:
		self.removeEdge(edge.fromTable, edge.fromCol, edge.toTable, edge.toCol)
		self.edges.append(edge)
	def removeEdge(self, fromTable: str, fromCol: str, toTable: str, toCol: str) -> None:
		self.edges = [edge for edge in self.edges if not (edge.fromTable == fromTable and edge.fromCol == fromCol and edge.toTable == toTable and edge.toCol == toCol)]
	def findJoinPath(self, startTable: str, targetTable: str) -> list[JoinEdge]:
		if startTable == targetTable:
			return []
		adj: dict[str, list[tuple[str, JoinEdge]]] = {}
		for edge in self.edges:
			adj.setdefault(edge.fromTable, []).append((edge.toTable, edge))
			adj.setdefault(edge.toTable, []).append((edge.fromTable, edge))
		if startTable not in adj or targetTable not in adj:
			return []
		queue: deque[tuple[str, list[JoinEdge]]] = deque([(startTable, [])])
		visited: set[str] = {startTable}
		while queue:
			currentTable, path = queue.popleft()
			for nextTable, edge in adj.get(currentTable, []):
				if nextTable in visited:
					continue
				newPath = path + [edge]
				if nextTable == targetTable:
					return newPath
				visited.add(nextTable)
				queue.append((nextTable, newPath))
		return []

def computeNameScore(childCol: str, parentTable: str, parentCol: str) -> float:
	cCol = childCol.lower()
	pTable = parentTable.lower()
	pCol = parentCol.lower()
	if cCol == pCol and (cCol == "id" or cCol.endswith(("_id", "_key", "_code"))):
		return 1.0
	singularTable = pTable
	if pTable.endswith("ies") and len(pTable) > 3:
		singularTable = f"{pTable[:-3]}y"
	elif pTable.endswith("s") and len(pTable) > 1:
		singularTable = pTable[:-1]
	if pCol in ("id", "key", "code") and cCol in (f"{pTable}_{pCol}", f"{singularTable}_{pCol}"):
		return 1.0
	return 0.0

def loadColumnCounts(conn: sqlite3.Connection, tableName: str, colName: str) -> tuple[int, int]:
	row = conn.execute(f'SELECT COUNT("{colName}"), COUNT(DISTINCT "{colName}") FROM "{tableName}" WHERE "{colName}" IS NOT NULL').fetchone()
	if not row:
		return 0, 0
	return int(row[0]), int(row[1])

def computeSqlOverlap(conn: sqlite3.Connection, childTable: str, childCol: str, parentTable: str, parentCol: str, maxSampleRows: int = 5000) -> float:
	sql = f'SELECT COUNT(*), SUM(CASE WHEN EXISTS (SELECT 1 FROM "{parentTable}" p WHERE p."{parentCol}" = c.val) THEN 1 ELSE 0 END) FROM (SELECT DISTINCT "{childCol}" AS val FROM "{childTable}" WHERE "{childCol}" IS NOT NULL LIMIT ?) c'
	row = conn.execute(sql, (maxSampleRows,)).fetchone()
	if not row or not row[0]:
		return 0.0
	return float(row[1] or 0) / float(row[0])

def inferJoinGraph(dbPath: Path, minOverlap: float = 0.8, minConfidence: float = 0.65) -> JoinGraph:
	uri = f"{dbPath.resolve().as_uri()}?mode=ro"
	conn = sqlite3.connect(uri, uri=True)
	try:
		tableRows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall()
		tables = [row[0] for row in tableRows]
		colTypes: dict[str, dict[str, str]] = {}
		nonNullCounts: dict[tuple[str, str], int] = {}
		pkCandidates: list[tuple[str, str]] = []
		for table in tables:
			colTypes[table] = {}
			infoRows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
			for info in infoRows:
				colName = info[1]
				colType = (info[2] or "").upper()
				colTypes[table][colName] = colType
				totalNonNull, distinctCount = loadColumnCounts(conn, table, colName)
				nonNullCounts[(table, colName)] = totalNonNull
				if totalNonNull > 0 and (distinctCount / totalNonNull) >= 0.99:
					pkCandidates.append((table, colName))
		edges: list[JoinEdge] = []
		for childTable in tables:
			for childCol, childType in colTypes[childTable].items():
				if nonNullCounts[(childTable, childCol)] == 0:
					continue
				for parentTable, parentCol in pkCandidates:
					if childTable == parentTable:
						continue
					if childType != colTypes[parentTable][parentCol]:
						continue
					nameScore = computeNameScore(childCol, parentTable, parentCol)
					if nameScore <= 0.0:
						continue
					overlapScore = computeSqlOverlap(conn, childTable, childCol, parentTable, parentCol)
					confidence = 0.4 * nameScore + 0.6 * overlapScore
					if overlapScore >= minOverlap and confidence >= minConfidence:
						edges.append(JoinEdge(fromTable=childTable, fromCol=childCol, toTable=parentTable, toCol=parentCol, confidence=confidence))
		return JoinGraph(edges)
	finally:
		conn.close()
