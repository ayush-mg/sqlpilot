"""Benchmark dense retrieval across 20 e-commerce schema columns."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.rag.dense import DenseRetriever, SchemaDoc  # noqa: E402


SCHEMA_DOCS: list[SchemaDoc] = [
    # orders
    SchemaDoc("orders.ord_id", "orders.ord_id (BIGINT, PK): unique order identifier"),
    SchemaDoc("orders.cust_id", "orders.cust_id (BIGINT, FK): customer identifier placing the order"),
    SchemaDoc("orders.ord_ts", "orders.ord_ts (TIMESTAMP): UTC timestamp when order was placed"),
    SchemaDoc("orders.net_rev_usd", "orders.net_rev_usd (DECIMAL): net order revenue in USD after discounts and promos"),
    # customers
    SchemaDoc("customers.cust_id", "customers.cust_id (BIGINT, PK): unique customer account identifier"),
    SchemaDoc("customers.iso_cc", "customers.iso_cc (CHAR(2)): ISO 3166-1 alpha-2 country code for billing address"),
    SchemaDoc("customers.tier_lvl", "customers.tier_lvl (VARCHAR): loyalty membership tier level (tier_1, tier_2, tier_3)"),
    SchemaDoc("customers.signup_dt", "customers.signup_dt (DATE): date customer registered account"),
    # products
    SchemaDoc("products.prod_id", "products.prod_id (BIGINT, PK): unique product catalog identifier"),
    SchemaDoc("products.sku_cd", "products.sku_cd (VARCHAR): stock keeping unit code for inventory tracking"),
    SchemaDoc("products.cat_nm", "products.cat_nm (VARCHAR): product category name"),
    SchemaDoc("products.unit_msrp_usd", "products.unit_msrp_usd (DECIMAL): manufacturer suggested retail price per unit in USD"),
    # order_items
    SchemaDoc("order_items.item_id", "order_items.item_id (BIGINT, PK): unique line item identifier"),
    SchemaDoc("order_items.ord_id", "order_items.ord_id (BIGINT, FK): parent order identifier"),
    SchemaDoc("order_items.qty_sold", "order_items.qty_sold (INT): number of units purchased in this line item"),
    SchemaDoc("order_items.disc_amt_usd", "order_items.disc_amt_usd (DECIMAL): discount amount applied to line item in USD"),
    # payments
    SchemaDoc("payments.pmt_id", "payments.pmt_id (BIGINT, PK): unique payment transaction identifier"),
    SchemaDoc("payments.ord_id", "payments.ord_id (BIGINT, FK): associated order identifier"),
    SchemaDoc("payments.pmt_stat_cd", "payments.pmt_stat_cd (VARCHAR): payment gateway status code (CAPTURED, FAILED, REFUNDED)"),
    SchemaDoc("payments.err_cd", "payments.err_cd (VARCHAR): gateway decline or error code such as ERR_402 or ERR_504"),
]

QUERIES: list[tuple[str, str]] = [
    ("synonym", "total revenue after discounts"),
    ("synonym", "how many units were bought"),
    ("synonym", "which country does the buyer live in"),
    ("synonym", "when did the user create their account"),
    ("synonym", "why did the card transaction fail"),
    ("exact", "cust_id"),
    ("exact", "iso_cc"),
    ("exact", "ERR_402"),
    ("exact", "tier_2"),
    ("exact", "sku_cd"),
]


def main() -> None:
    retriever = DenseRetriever()
    retriever.index(SCHEMA_DOCS)
    print(f"Indexed {len(SCHEMA_DOCS)} SchemaDoc columns using {retriever.model_name}\n")

    for kind, query in QUERIES:
        hits = retriever.search(query, topK=3)
        print(f"[{kind.upper()}] Query: {query!r}")
        for rank, hit in enumerate(hits, start=1):
            print(f"  {rank}. {hit.docId:<24} score={hit.score:.4f} | {hit.text}")
        print()


if __name__ == "__main__":
    main()
