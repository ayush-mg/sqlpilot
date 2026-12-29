from pathlib import Path
from backend.core.data.ingestion import ingestCsvFiles
from backend.core.security.firewall import validateAndCheckCost, validateSqlAst

def testValidAnalyticalQueriesPass() -> None:
	queries = [
		"SELECT o.id, COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.id GROUP BY o.id",
		"WITH cte AS (SELECT id FROM orders) SELECT * FROM cte",
		"SELECT id FROM orders UNION SELECT id FROM customers",
		"SELECT * FROM orders WHERE status = 'DELETED'",
	]
	for sql in queries:
		res = validateSqlAst(sql)
		assert res.isValid is True
		assert res.reason == "ok"
		assert res.normalizedSql != ""

def testDestructiveAndWriteStatementsBlocked() -> None:
	blocked = [
		"DROP TABLE orders",
		"DELETE FROM orders",
		"INSERT INTO orders VALUES (1)",
		"UPDATE orders SET status = 'x'",
		"ALTER TABLE orders ADD COLUMN x INT",
		"PRAGMA table_info(orders)",
		"ATTACH DATABASE 'evil.db' AS evil",
	]
	for sql in blocked:
		res = validateSqlAst(sql)
		assert res.isValid is False

def testStackedMultiStatementInjectionBlocked() -> None:
	res = validateSqlAst("SELECT 1; DROP TABLE orders")
	assert res.isValid is False

def testSystemTableSnoopingBlocked() -> None:
	res = validateSqlAst("SELECT * FROM sqlite_master")
	assert res.isValid is False

def testUnsafeFunctionsBlocked() -> None:
	assert validateSqlAst("SELECT load_extension('evil.so')").isValid is False
	assert validateSqlAst("SELECT randomblob(1000000)").isValid is False

def testQueryPlanCostGuard(tmp_path: Path) -> None:
	csvPaths = []
	for idx in range(1, 5):
		csvPath = tmp_path / f"t{idx}.csv"
		csvPath.write_text(f"id,val\n1,{idx}\n2,{idx + 1}\n", encoding="utf-8")
		csvPaths.append(csvPath)
	dbPath = tmp_path / "cost.db"
	ingestCsvFiles(csvPaths, dbPath)
	okRes = validateAndCheckCost(dbPath, "SELECT t1.id FROM t1 JOIN t2 ON t1.id = t2.id", maxFullScans=3)
	assert okRes.isValid is True
	blockedRes = validateAndCheckCost(dbPath, "SELECT * FROM t1, t2, t3, t4", maxFullScans=3)
	assert blockedRes.isValid is False

def testPragmaTableValuedFunctionsBlockedAndSetOpsAllowed() -> None:
	assert validateSqlAst("SELECT * FROM pragma_database_list").isValid is False
	assert validateSqlAst("SELECT * FROM pragma_table_info('orders')").isValid is False
	assert validateSqlAst("SELECT 1 INTERSECT SELECT 1").isValid is True
	assert validateSqlAst("SELECT 1 EXCEPT SELECT 2").isValid is True
