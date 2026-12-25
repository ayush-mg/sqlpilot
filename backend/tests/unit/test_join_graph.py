from pathlib import Path
from backend.core.data.ingestion import ingestCsvFiles
from backend.core.data.joinGraph import JoinEdge, JoinGraph, inferJoinGraph

def testMultiHopInferenceAndBfs(tmp_path: Path) -> None:
	customersCsv = tmp_path / "customers.csv"
	ordersCsv = tmp_path / "orders.csv"
	orderItemsCsv = tmp_path / "order_items.csv"
	dbPath = tmp_path / "shop.db"
	customersCsv.write_text("id,name\n1,Alice\n2,Bob\n3,Charlie\n", encoding="utf-8")
	ordersCsv.write_text("id,customer_id,quantity\n10,1,1\n11,2,2\n12,1,1\n", encoding="utf-8")
	orderItemsCsv.write_text("id,order_id,sku\n100,10,SKU1\n101,11,SKU2\n102,12,SKU3\n", encoding="utf-8")
	ingestCsvFiles([customersCsv, ordersCsv, orderItemsCsv], dbPath)
	graph = inferJoinGraph(dbPath)
	edgePairs = {(e.fromTable, e.fromCol, e.toTable, e.toCol): e.confidence for e in graph.edges}
	assert ("orders", "customer_id", "customers", "id") in edgePairs
	assert ("order_items", "order_id", "orders", "id") in edgePairs
	assert edgePairs[("orders", "customer_id", "customers", "id")] >= 0.99
	assert edgePairs[("order_items", "order_id", "orders", "id")] >= 0.99
	path = graph.findJoinPath("order_items", "customers")
	assert len(path) == 2
	assert (path[0].fromTable, path[0].fromCol, path[0].toTable, path[0].toCol) == ("order_items", "order_id", "orders", "id")
	assert (path[1].fromTable, path[1].fromCol, path[1].toTable, path[1].toCol) == ("orders", "customer_id", "customers", "id")

def testFalsePositiveRejection(tmp_path: Path) -> None:
	customersCsv = tmp_path / "customers.csv"
	ordersCsv = tmp_path / "orders.csv"
	dbPath = tmp_path / "overlap.db"
	customersCsv.write_text("id,name\n1,Alice\n2,Bob\n3,Charlie\n", encoding="utf-8")
	ordersCsv.write_text("id,customer_id,quantity\n10,1,1\n11,2,2\n12,1,1\n", encoding="utf-8")
	ingestCsvFiles([customersCsv, ordersCsv], dbPath)
	graph = inferJoinGraph(dbPath)
	assert not any(e.fromTable == "orders" and e.fromCol == "quantity" for e in graph.edges)

def testManualOverrides() -> None:
	graph = JoinGraph()
	graph.addEdge(JoinEdge("a", "x_id", "b", "id", 0.5))
	graph.addEdge(JoinEdge("a", "x_id", "b", "id", 0.9))
	assert len(graph.edges) == 1
	assert graph.edges[0].confidence == 0.9
	graph.removeEdge("a", "x_id", "b", "id")
	assert graph.edges == []

def testDisconnectedAndSameTable() -> None:
	graph = JoinGraph([JoinEdge("a", "b_id", "b", "id", 1.0)])
	assert graph.findJoinPath("a", "a") == []
	assert graph.findJoinPath("a", "c") == []
	assert graph.findJoinPath("x", "y") == []
