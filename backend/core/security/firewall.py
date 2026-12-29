import sqlite3
from dataclasses import dataclass
from pathlib import Path
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

@dataclass(frozen=True)
class ValidationResult:
	isValid: bool
	reason: str
	normalizedSql: str

forbiddenNodes = (exp.Drop, exp.Delete, exp.Insert, exp.Update, exp.Create, exp.Alter, exp.Command)
blockedTables = {"sqlite_master", "sqlite_schema", "sqlite_temp_master", "sqlite_temp_schema", "sqlite_sequence"}
unsafeFunctions = {"load_extension", "fts3_tokenizer", "randomblob", "zeroblob", "writefile", "readfile"}

def validateSqlAst(sql: str) -> ValidationResult:
	if not sql or not sql.strip():
		return ValidationResult(isValid=False, reason="Empty SQL query", normalizedSql="")
	try:
		parsed = sqlglot.parse(sql, read="sqlite")
	except ParseError as exc:
		return ValidationResult(isValid=False, reason=f"SQL parse error: {exc}", normalizedSql="")
	statements = [stmt for stmt in parsed if stmt is not None]
	if len(statements) != 1:
		return ValidationResult(isValid=False, reason="Only a single SQL statement is allowed", normalizedSql="")
	statement = statements[0]
	if not isinstance(statement, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
		return ValidationResult(isValid=False, reason="Only SELECT, UNION, INTERSECT, or EXCEPT queries are allowed", normalizedSql="")
	for node in statement.walk():
		if isinstance(node, forbiddenNodes):
			return ValidationResult(isValid=False, reason=f"Forbidden SQL operation: {type(node).__name__}", normalizedSql="")
		if isinstance(node, exp.Table):
			tableName = (node.name or "").strip().lower()
			if tableName in blockedTables or tableName.startswith("sqlite_") or tableName.startswith("pragma_"):
				return ValidationResult(isValid=False, reason=f"Access to system table '{tableName}' is blocked", normalizedSql="")
		if isinstance(node, (exp.Func, exp.Anonymous)):
			funcName = (node.name or "").strip().lower()
			sqlName = node.sql_name().strip().lower() if hasattr(node, "sql_name") else ""
			if funcName in unsafeFunctions or sqlName in unsafeFunctions or funcName.startswith("pragma_") or sqlName.startswith("pragma_"):
				return ValidationResult(isValid=False, reason=f"Unsafe function '{funcName or sqlName}' is blocked", normalizedSql="")
	normalized = statement.sql(dialect="sqlite")
	return ValidationResult(isValid=True, reason="ok", normalizedSql=normalized)

def checkQueryPlanCost(dbPath: Path, sql: str, maxFullScans: int = 3) -> ValidationResult:
	uri = f"{dbPath.resolve().as_uri()}?mode=ro"
	conn = sqlite3.connect(uri, uri=True)
	try:
		conn.execute("PRAGMA query_only = ON")
		rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
		scanCount = sum(1 for row in rows if row and "SCAN " in str(row[-1]))
		if scanCount > maxFullScans:
			return ValidationResult(isValid=False, reason=f"Query plan exceeds maxFullScans ({scanCount} > {maxFullScans})", normalizedSql=sql)
		return ValidationResult(isValid=True, reason="ok", normalizedSql=sql)
	except sqlite3.Error as exc:
		return ValidationResult(isValid=False, reason=f"Query plan check failed: {exc}", normalizedSql=sql)
	finally:
		conn.close()

def validateAndCheckCost(dbPath: Path, sql: str, maxFullScans: int = 3) -> ValidationResult:
	astResult = validateSqlAst(sql)
	if not astResult.isValid:
		return astResult
	return checkQueryPlanCost(dbPath, astResult.normalizedSql, maxFullScans=maxFullScans)
