import hashlib
import sqlite3
from pathlib import Path
from rapidfuzz import fuzz, process
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

def hashSql(sql: str) -> str:
	normalized = " ".join(sql.split()).lower()
	return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def extractEqualityLiterals(sql: str) -> list[tuple[str, str]]:
	try:
		tree = sqlglot.parse_one(sql, read="sqlite")
	except ParseError:
		return []
	pairs: list[tuple[str, str]] = []
	for node in tree.walk():
		if isinstance(node, exp.EQ):
			if isinstance(node.left, exp.Column) and isinstance(node.right, exp.Literal) and node.right.is_string:
				pairs.append((node.left.name, node.right.this))
			elif isinstance(node.right, exp.Column) and isinstance(node.left, exp.Literal) and node.left.is_string:
				pairs.append((node.right.name, node.left.this))
		elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
			for item in node.expressions:
				if isinstance(item, exp.Literal) and item.is_string:
					pairs.append((node.this.name, item.this))
	return pairs

def escapeLikePattern(text: str) -> str:
	return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

def buildTrigrams(value: str) -> list[str]:
	lowerVal = value.strip().lower()
	if not lowerVal:
		return []
	if len(lowerVal) <= 3:
		return [lowerVal]
	grams = [lowerVal[idx:idx + 3] for idx in range(len(lowerVal) - 2)]
	return list(dict.fromkeys(grams))[:15]

def findFuzzyValueHints(dbPath: Path, sql: str, scoreCutoff: int = 70) -> list[str]:
	pairs = extractEqualityLiterals(sql)
	if not pairs:
		return []
	uri = f"{dbPath.resolve().as_uri()}?mode=ro"
	conn = sqlite3.connect(uri, uri=True)
	try:
		conn.execute("PRAGMA query_only = ON")
		tableRows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall()
		colToTables: dict[str, list[str]] = {}
		for row in tableRows:
			tableName = row[0]
			infoRows = conn.execute(f'PRAGMA table_info("{tableName}")').fetchall()
			for info in infoRows:
				colToTables.setdefault(info[1], []).append(tableName)
		hints: list[str] = []
		for colName, literalVal in pairs:
			trigrams = buildTrigrams(literalVal)
			for tableName in colToTables.get(colName, []):
				valRows = []
				if trigrams:
					likeClauses = " OR ".join(f'lower("{colName}") LIKE ? ESCAPE \'\\\'' for _ in trigrams)
					likeParams = [f"%{escapeLikePattern(gram)}%" for gram in trigrams]
					valRows = conn.execute(f'SELECT DISTINCT "{colName}" FROM "{tableName}" WHERE "{colName}" IS NOT NULL AND ({likeClauses}) LIMIT 500', likeParams).fetchall()
				if not valRows:
					valRows = conn.execute(f'SELECT DISTINCT "{colName}" FROM "{tableName}" WHERE "{colName}" IS NOT NULL LIMIT 500').fetchall()
				distinctVals = [str(valRow[0]) for valRow in valRows if valRow[0] is not None]
				if not distinctVals or literalVal in distinctVals:
					continue
				matches = process.extract(literalVal, distinctVals, scorer=fuzz.WRatio, score_cutoff=scoreCutoff, limit=3)
				if matches:
					suggestions = ", ".join(f"'{match[0]}'" for match in matches)
					hints.append(f"Value '{literalVal}' not found in {tableName}.{colName}; did you mean {suggestions}?")
		return hints
	except sqlite3.Error:
		return []
	finally:
		conn.close()
