import sqlite3
from pathlib import Path
import pytest
from backend.core.data.ingestion import ingestCsvFiles, sanitizeName
from backend.core.data.sandbox import ReadOnlySandbox
from backend.core.rag.dense import SchemaDoc

def testSanitizeName() -> None:
	assert sanitizeName("2024 Total ($)") == "col_2024_total"
	assert sanitizeName("  Order-ID! ") == "order_id"
	assert sanitizeName("---", fallbackPrefix="tbl") == "tbl"

def testIngestCsvFilesAndTypeInference(tmp_path: Path) -> None:
	csvPath = tmp_path / "orders.csv"
	dbPath = tmp_path / "nested" / "test.db"
	csvPath.write_text("order_id,amount,customer_name\n1,19.99,Alice\n2,42.5,Bob\n3,,Charlie\n", encoding="utf-8")
	docs = ingestCsvFiles([csvPath], dbPath)
	assert dbPath.exists()
	assert len(docs) == 3
	assert all(isinstance(doc, SchemaDoc) for doc in docs)
	assert [doc.docId for doc in docs] == ["orders.order_id", "orders.amount", "orders.customer_name"]
	assert "INTEGER" in docs[0].text
	assert "REAL" in docs[1].text
	assert "TEXT" in docs[2].text
	assert "Alice" in docs[2].text
	sandbox = ReadOnlySandbox(dbPath)
	info = sandbox.execute("PRAGMA table_info('orders')")
	typesByCol = {row[1]: row[2] for row in info.rows}
	assert typesByCol == {"order_id": "INTEGER", "amount": "REAL", "customer_name": "TEXT"}
	rowsRes = sandbox.execute("SELECT order_id, amount, customer_name FROM orders ORDER BY order_id")
	assert rowsRes.rows == [(1, 19.99, "Alice"), (2, 42.5, "Bob"), (3, None, "Charlie")]

def testSandboxSelectExecution(tmp_path: Path) -> None:
	csvPath = tmp_path / "products.csv"
	dbPath = tmp_path / "products.db"
	csvPath.write_text("id,name,price\n1,Widget,9.5\n2,Gadget,15.0\n", encoding="utf-8")
	ingestCsvFiles([csvPath], dbPath)
	sandbox = ReadOnlySandbox(dbPath)
	res = sandbox.execute("SELECT id, name, price FROM products ORDER BY id")
	assert res.columns == ["id", "name", "price"]
	assert res.rows == [(1, "Widget", 9.5), (2, "Gadget", 15.0)]
	assert res.truncated is False

def testSandboxBlocksWriteOperations(tmp_path: Path) -> None:
	csvPath = tmp_path / "items.csv"
	dbPath = tmp_path / "items.db"
	csvPath.write_text("id,label\n1,alpha\n", encoding="utf-8")
	ingestCsvFiles([csvPath], dbPath)
	sandbox = ReadOnlySandbox(dbPath)
	with pytest.raises(sqlite3.OperationalError):
		sandbox.execute("DROP TABLE items")
	with pytest.raises(sqlite3.OperationalError):
		sandbox.execute("DELETE FROM items WHERE id = 1")
	with pytest.raises(sqlite3.OperationalError):
		sandbox.execute("INSERT INTO items VALUES (2, 'beta')")

def testSandboxTruncatesResults(tmp_path: Path) -> None:
	csvPath = tmp_path / "numbers.csv"
	dbPath = tmp_path / "numbers.db"
	csvPath.write_text("val\n1\n2\n3\n4\n5\n", encoding="utf-8")
	ingestCsvFiles([csvPath], dbPath)
	sandbox = ReadOnlySandbox(dbPath, maxRows=3)
	res = sandbox.execute("SELECT val FROM numbers ORDER BY val")
	assert res.truncated is True
	assert len(res.rows) == 3
	assert res.rows == [(1,), (2,), (3,)]

def testSandboxTimeoutAbortsSlowQuery(tmp_path: Path) -> None:
	csvPath = tmp_path / "seed.csv"
	dbPath = tmp_path / "seed.db"
	csvPath.write_text("id\n1\n", encoding="utf-8")
	ingestCsvFiles([csvPath], dbPath)
	sandbox = ReadOnlySandbox(dbPath, timeoutMs=10)
	slowSql = "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 5000000) SELECT sum(x) FROM cnt"
	with pytest.raises(sqlite3.OperationalError):
		sandbox.execute(slowSql)

def testDuplicateSanitizedColumnNames(tmp_path: Path) -> None:
	csvPath = tmp_path / "dups.csv"
	dbPath = tmp_path / "dups.db"
	csvPath.write_text("Revenue ($),Revenue (€)\n10,20\n", encoding="utf-8")
	docs = ingestCsvFiles([csvPath], dbPath)
	assert [doc.docId for doc in docs] == ["dups.revenue", "dups.revenue_2"]
	sandbox = ReadOnlySandbox(dbPath)
	res = sandbox.execute("SELECT revenue, revenue_2 FROM dups")
	assert res.columns == ["revenue", "revenue_2"]
	assert res.rows == [(10, 20)]
