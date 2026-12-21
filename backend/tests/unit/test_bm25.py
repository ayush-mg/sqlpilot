from backend.core.rag.bm25 import Bm25Retriever, tokenizeIdentifier
from backend.core.rag.dense import SchemaDoc

def testTokenizeIdentifier() -> None:
	assert tokenizeIdentifier("cust_id_v2 HTTPResponseCode totalMRR2024") == ["cust", "id", "v", "2", "http", "response", "code", "total", "mrr", "2024"]
	assert tokenizeIdentifier("  ---foo_bar-baz99! ") == ["foo", "bar", "baz", "99"]

def testExactCodeRetrieval() -> None:
	retriever = Bm25Retriever()
	docs = [SchemaDoc("col:a", "orders customer_id total_usd"), SchemaDoc("col:b", "products sku_9942_b unit_price"), SchemaDoc("col:c", "payments status_code err_cd")]
	retriever.index(docs)
	hits = retriever.search("sku_9942_b", topK=5)
	assert len(hits) == 1
	assert hits[0].docId == "col:b"
	assert hits[0].score > 0.0

def testNaturalLanguageToIdentifierMatch() -> None:
	retriever = Bm25Retriever()
	docs = [SchemaDoc("col:1", "userProfileName"), SchemaDoc("col:2", "HTTPResponseCode"), SchemaDoc("col:3", "orderCreatedTimestamp")]
	retriever.index(docs)
	hits = retriever.search("http response code", topK=3)
	assert hits[0].docId == "col:2"
	assert hits[0].score > 0.0

def testIdfRarityWeighting() -> None:
	retriever = Bm25Retriever()
	docs = [SchemaDoc("doc:1", "id customer name"), SchemaDoc("doc:2", "id order total"), SchemaDoc("doc:3", "id churn risk score")]
	retriever.index(docs)
	assert retriever.computeIdf("churn") > retriever.computeIdf("id")
	hits = retriever.search("id churn", topK=3)
	assert hits[0].docId == "doc:3"

def testReindexingAndEdgeCases() -> None:
	retriever = Bm25Retriever()
	assert retriever.search("anything") == []
	retriever.index([SchemaDoc("doc:old", "legacy_alpha_field")])
	assert retriever.search("   ---___!!!   ") == []
	assert retriever.search("legacy_alpha_field", topK=0) == []
	retriever.index([SchemaDoc("doc:new", "modern_beta_column")])
	assert retriever.search("legacy_alpha_field") == []
	newHits = retriever.search("modern_beta_column")
	assert len(newHits) == 1
	assert newHits[0].docId == "doc:new"
