# Dense Retrieval Benchmark Notes (`BAAI/bge-small-en-v1.5`)

Benchmark run via `scripts/expDense.py` over **20 e-commerce `SchemaDoc` columns** spanning `orders`, `customers`, `products`, `order_items`, and `payments`, evaluated on **10 queries** (5 plain-English synonym queries and 5 exact identifier/code queries).

## Where Dense Retrieval Won

Dense retrieval performed strongly when the query expressed a clear semantic concept or when the exact token appeared in the column's indexed text:

- **Plain-English synonym matching**:
  - `"total revenue after discounts"` → `orders.net_rev_usd` (`0.7504`, `+0.0992` over rank 2 `order_items.disc_amt_usd` at `0.6512`).
  - `"how many units were bought"` → `order_items.qty_sold` (`0.7401`, `+0.1070` over rank 2 `products.unit_msrp_usd` at `0.6331`).
  - `"when did the user create their account"` → `customers.signup_dt` (`0.6937`, `+0.1041` over rank 2 `customers.cust_id` at `0.5896`).
- **Exact identifier / enum / code matching (when present in column text)**:
  - `"iso_cc"` → `customers.iso_cc` (`0.7158`, `+0.1450` margin).
  - `"ERR_402"` → `payments.err_cd` (`0.7703`, `+0.0984` margin).
  - `"tier_2"` → `customers.tier_lvl` (`0.7189`, `+0.1464` margin).
  - `"sku_cd"` → `products.sku_cd` (`0.7574`, `+0.1311` margin).

## Three Specific Failure & Score-Compression Cases

1. **Rank-1 Failure & Severe Compression on `"which country does the buyer live in"`**
   - **Observed**: `products.unit_msrp_usd` (`0.5435`) outranked the true target `customers.iso_cc` (`0.5238`), with `order_items.disc_amt_usd` (`0.5206`) virtually tied (`0.0032` gap).
   - **Why**: All top-3 scores compressed into a `0.0229` band (`0.5206–0.5435`). The description `"ISO 3166-1 alpha-2 country code for billing address"` did not align strongly enough with `"buyer live in"`, allowing unrelated columns to outrank it.

2. **Target Inversion on `"why did the card transaction fail"`**
   - **Observed**: `payments.pmt_stat_cd` (`0.6598`) ranked above `payments.err_cd` (`0.6473`) by `0.0125`, while `payments.pmt_id` also scored `0.6077`.
   - **Why**: The retriever matched surface concepts (`"FAILED"`, `"payment"`, `"transaction"`) rather than distinguishing a status enum (`CAPTURED, FAILED, REFUNDED`) from the failure-reason column (`err_cd`), compressing the top-2 into a `0.0125` margin.

3. **PK/FK Tie Compression on `"cust_id"` & High Noise Floor Across Unrelated Columns**
   - **Observed**: For `"cust_id"`, `customers.cust_id` (`0.7604`) and `orders.cust_id` (`0.7421`) differed by only `0.0183`. Across all queries, unrelated columns consistently clustered in the `0.52–0.62` range (e.g., `customers.iso_cc` scored `0.6206` for `"ERR_402"` and `0.5725` for `"tier_2"`).
   - **Why**: Normalized `bge-small-en-v1.5` embeddings exhibit a high cosine similarity floor (`~0.52+`) for short schema strings, leaving little separation between weak lexical/table matches and true misses.

## Implications for SQLPilot

- Dense retrieval alone is effective for natural-language-to-column synonyms when descriptions are rich, but struggles with terse/technical phrasing and narrow score margins.
- Combining dense retrieval with lexical/BM25 and fuzzy identifier matching (hybrid retrieval) is needed to stabilize exact identifier lookups and break tight score-compression ties.
