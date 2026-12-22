# Recipe: Recall checks (compare + recall-check)

**Goal:** Measure whether approximate HNSW search returns the same passages as an exact (seq-scan) oracle — on one question or a whole labeled set, including under **metadata filters**.

## Single question (`compare`)

```bash
uv run rag-cli compare \
  --query "What is ef_search?" \
  --k 10 --ef-search 16 --tenant-id demo
```

Output includes **recall**, **weighted recall** (1/rank weighting), and a **WARNING** when a top-3 exact passage is missing. Without `--ef-search`, `compare` uses 40, or `k` if larger.

**Keep `ef_search` >= `k`.** HNSW returns at most `ef_search` rows, so a smaller value caps recall at `ef_search / k`. The CLI warns about this. `/retrieve` raises a configured default to `k` on its own, but uses a per-request value as given and flags it with `ef_search_below_k`. Iterative scan is not capped.

With filters (same flags as `retrieve`):

```bash
uv run rag-cli compare \
  --query "metadata filter jsonb" \
  --k 10 --ef-search 16 --tenant-id demo \
  --metadata-filter '{"bench": true, "cluster": 3}'
```

## Question set (`recall-check`)

JSONL file — one object per line:

```jsonl
{"id": "a", "query": "your question", "k": 20, "tenant_id": "demo"}
{"id": "b", "query": "filtered", "metadata_filter": {"section": "returns"}, "k": 10}
```

Run:

```bash
uv run rag-cli recall-check \
  --questions examples/questions.demo.jsonl \
  --ef-search 40 --min-recall 0.85 --json
```

Exit codes: **0** pass, **1** gate or HTTP failure, **2** bad file / usage / duplicate question ids.

When `--min-recall` or `--min-weighted-recall` is set, every question must meet the threshold (worst-case, not the mean). A question answered without the vector index returns exact results, so it passes and is reported as a warning. `--require-index` fails it instead. `--sweep-ef` reports the smallest passing `ef_search` at which the vector index was used, and recommends nothing if it was never used.

**Sweep** the smallest `ef_search` that meets `--min-recall` and/or `--min-weighted-recall`:

```bash
uv run rag-cli recall-check \
  --questions examples/questions.demo.jsonl \
  --sweep-ef 20,40,96,200 \
  --min-recall 0.9 --json
```

## Planner caveat (`explain`)

Fast retrieves send `explain: true`. If the plan reports **`vector_index_used: false`** (common when filters shrink the candidate set), perfect recall does **not** prove `ef_search` is tuned — Postgres may be sorting without HNSW.

## Iterative scan (pgvector >= 0.8)

On filtered workloads, try:

```bash
uv run rag-cli recall-check \
  --questions examples/questions.demo.jsonl \
  --ef-search 40 \
  --iterative-scan relaxed_order \
  --json
```

Requires `pgvector/pgvector:0.8.7-pg16` or newer (see `docker-compose.yml`).

## Legacy script

[scripts/eval_recall.py](../../scripts/eval_recall.py) still ingests a tiny fixed set and checks **`doc_id`** hits — useful as a smoke test, not an oracle comparison.

## Reference

- [src/rag/recall.py](../../src/rag/recall.py) — scoring helpers
- [examples/questions.demo.jsonl](../../examples/questions.demo.jsonl)