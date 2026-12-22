# What your RAG search misses

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/geozelos/rag-pgvector-tuning/actions/workflows/ci.yml/badge.svg)](https://github.com/geozelos/rag-pgvector-tuning/actions/workflows/ci.yml)
[![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791.svg)](https://github.com/pgvector/pgvector)

**A RAG app answers from the passages that search returns. Fast pgvector search can drop some of those passages, and nothing reports the gap.** This project asks the same question twice: once with a full exact scan, once with the fast index. It then lists what the fast search missed, so you can set `ef_search` from measurements.

![How many passages fast search found at each ef_search setting](docs/assets/latency-recall-chart.png)

*One run on 10,000 made-up passages. Each row is one `ef_search` setting. `found` is the average share of the full-search passages that the fast search also returned. `worst` is the question that found the fewest. At `ef_search=96` the average was 31%, and the worst question found none of the full-search passages. On this weak demo index, raising `ef_search` from 20 to 200 barely changed the result. Search times on this small demo differ by fractions of a millisecond. A new index build changes the numbers. Measure your own data.*

## The idea in four sentences

RAG means retrieval-augmented generation: the model answers from passages that a search step fetched. This repo stores those passages in PostgreSQL with the pgvector extension. The default fast index is called HNSW. `ef_search` is how far that index looks: a higher value usually finds more of the right passages and can take longer.

## Why this matters

- **A miss is silent.** Search still returns a list. The model answers from that list, and the answer is just worse.
- **Averages hide one bad question.** Most questions can be complete while one loses half of its passages.
- **Asking for more rows than `ef_search` cuts the list short.** Plain pgvector returns at most `ef_search` rows. With the usual default of 40, a request for 100 rows gets 40. This API raises `ef_search` to the requested row count unless the request sets `hnsw_ef_search` itself.
- **A filter can skip the fast index.** A tenant, type, or metadata filter can make Postgres sort exactly. A check that only ran on unfiltered demo data does not describe that filtered search.

## What you get

| | |
| --- | --- |
| **See the misses** | `rag-cli compare` lists every passage the fast search dropped, by rank. |
| **Check many questions** | `rag-cli recall-check` reads a file of questions and reports the average and the worst result. |
| **Fail a build** | `--min-recall 0.9` exits with code 1 when a question falls below that bar. |
| **Pick a setting** | `--sweep-ef 20,40,96,200` reports the smallest `ef_search` that still meets the bar. |
| **See when the index was skipped** | Each check reads the query plan and warns when Postgres did not use the vector index. |
| **Plain Postgres** | FastAPI, PostgreSQL, and pgvector. The demo needs no embedding API key. |

## Before the first command

Install these first:

- Git
- Make
- Docker, with either `docker compose` or `docker-compose`
- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)

Then clone the repo and enter it:

```bash
git clone https://github.com/geozelos/rag-pgvector-tuning.git
cd rag-pgvector-tuning
```

The API listens on port 8000. Postgres listens on port 5433. If `docker compose` is missing, add `COMPOSE=docker-compose` to every `make` command, for example `make up COMPOSE=docker-compose`.

## Try it in 3 commands

```bash
make up        # start Postgres and the API in Docker; wait until this finishes
make demo      # load 10,000 demo passages and draw the chart; this takes a few minutes
make compare   # ask one question: which passages did the fast search drop?
```

`make up` is done when the command returns and `curl -s http://127.0.0.1:8000/ready` prints `"status":"ready"`. `make demo` waits for that on its own, then prints a chart. `make compare` prints a short report.

A typical `make compare` result. The question mixed two topics, and the fast search lost almost all of one topic:

```text
Question: "PostgreSQL pgvector embedding metadata filter jsonb"  k=20
Fast search (ef_search=20): 1.7 ms   Full search: 25.4 ms
Found 11 of 20 passages (recall 0.550, weighted 0.796).
Missed:
  #8  cluster-03-doc-00002 / chunk 3   "metadata filter jsonb containment tenant scope before vector ordering candidates..."
  #9  cluster-03-doc-00003 / chunk 3   "metadata filter jsonb containment tenant scope before vector ordering candidates..."
  ...
```

Your numbers will differ. A new HNSW build changes which passages the fast search drops, and one run can miss most of the 20. If one of the top 3 full-search passages is missing, the output adds a `WARNING` line and marks that passage with `!`.

`make demo` leaves a deliberately weak index so the misses are easy to see. Before you load your own documents, rebuild the default index:

```bash
uv run python scripts/rebuild_demo_hnsw.py --m 16 --ef-construction 64
```

Stop the containers with `make down`.

## Use your own documents

The demo vectors are a simple word hash. They are enough to try the commands. They are a poor stand-in for meaning. For your own documents, switch to an embedding model and use that same model when loading and when searching: [docs/recipes/real-embeddings.md](docs/recipes/real-embeddings.md).

The API stores text you have already split into passages. It does not read PDF or Word files. A passage is one row: a short piece of a document, often a paragraph or a few sentences.

Use one `tenant_id` for loading and for every later question. The examples below use `mine`.

```bash
uv run rag-cli ingest --file chunks.json
```

```json
{
  "chunks": [
    {
      "tenant_id": "mine",
      "doc_id": "handbook-ch-1",
      "chunk_index": 0,
      "content": "Your passage text.",
      "metadata": {"source": "handbook.md"}
    }
  ]
}
```

The same `tenant_id`, `doc_id`, and `chunk_index` overwrite the previous passage.

## Check your own questions

Write one question per line. Use the same `tenant_id` as the documents:

```jsonl
{"id": "refunds", "query": "How long do I have to return an item?", "k": 10, "tenant_id": "mine"}
{"id": "billing", "query": "Why was I charged twice?", "k": 10, "tenant_id": "mine", "metadata_filter": {"source": "handbook.md"}}
```

Then check them, or fail a build when one question falls below the bar:

```bash
uv run rag-cli recall-check --questions questions.jsonl --ef-search 40 --min-recall 0.9
uv run rag-cli recall-check --questions questions.jsonl --sweep-ef 10,20,40,96,200 --min-recall 0.9
```

Exit code `0` means every question met the bar. `1` means a question fell below it or the search failed. `2` means the question file is invalid. If Postgres answers a question without the vector index, the result is exact, the check still passes, and the output warns you. Add `--require-index` to fail that case instead.

The number you keep is the smallest `ef_search` that still meets your bar on your questions. Put that value in `config/profiles.yaml` as `hnsw_ef_search`, or send it on each search as `hnsw_ef_search`. In SQL the same setting is `SET hnsw.ef_search = 96`. Measure again after the documents, the index, or the bar change.

## How it works

```mermaid
flowchart LR
    question[User question] --> search[Search in Postgres]
    search --> passages[Top passages]
    passages --> llm[Model writes the answer]
    knob["ef_search: speed vs missed passages"] -.-> search
```

Each check asks the same question twice: once with an exact full scan, once with the fast HNSW index at your `ef_search`. Recall is the share of the full-scan passages that the fast search also returned. Weighted recall counts a passage at rank 1 more than one at rank 10.

Keep `ef_search` at least as large as `k`, the number of passages you ask for. Otherwise the index cannot return that many rows. There is no chat UI in this repo. The point is the search step the model never sees past.

## For engineers

The chart is a lab run. The full search is the exact top-k row ids from a sequential scan (`exact=true`). Recall is the mean fraction of those ids that HNSW returned. `make demo` rebuilds a deliberately weak HNSW (`m=6`, `ef_construction=16`, k=20) and asks ten questions that each mix two topics. Every `ef_search` value is at least `k`, so the chart shows index misses rather than the row cap. The corpus is synthetic, with many near-identical passages, so HNSW struggles more than it usually does on ordinary text. On the checked-in run, mean recall stayed near 31% from `ef_search=20` to `200`. `make demo` writes `docs/assets/` and `docs/benchmarks/`. It does not rewrite this README.

<!-- latency-recall-chart:start -->
```text
ef_search: how far the fast index looks

    ef   time_ms   found   worst  time bar / found bar
------------------------------------------------------------------------
    20     0.605   0.310   0.000  T|██████████████████░░| F|██████░░░░░░░░░░░░░░|
    40     0.629   0.310   0.000  T|██████████████████░░| F|██████░░░░░░░░░░░░░░|
    96     0.685   0.310   0.000  T|████████████████████| F|██████░░░░░░░░░░░░░░|
   200     0.678   0.315   0.000  T|████████████████████| F|██████░░░░░░░░░░░░░░|

T = median search time in ms, bar starts at zero
F = average share of the full-search passages the fast search found
worst = the question that found the smallest share
```
<!-- latency-recall-chart:end -->

> The same chart is in [`docs/assets/latency-recall-chart.txt`](docs/assets/latency-recall-chart.txt). Reproduce it with `make up && make demo`. The times depend on the machine.

### Filters and the query plan

With a selective filter such as `tenant_id`, Postgres may use a B-tree index and sort exactly, without HNSW. Recall then looks perfect while `ef_search` was never tested. `compare` and `recall-check` send `explain: true` and report `vector_index_used`. On pgvector 0.8+, `--iterative-scan relaxed_order` lets HNSW keep scanning when a filter removes candidates. Details: [docs/recipes/eval-recall.md](docs/recipes/eval-recall.md).

### Tuning walkthrough

1. **Ingest** (demo embeddings, no API key):
   ```bash
   curl -s -X POST http://127.0.0.1:8000/ingest/chunks \
     -H "Content-Type: application/json" \
     -d '{"chunks":[{"tenant_id":"demo","source_type":"doc","doc_id":"doc-a","chunk_index":0,"content":"pgvector stores embeddings in PostgreSQL."},{"tenant_id":"demo","source_type":"doc","doc_id":"doc-b","chunk_index":0,"content":"HNSW ef_search trades latency for recall."}]}'
   ```
2. **Retrieve** and note `duration_ms` and `hnsw_ef_search`:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/retrieve \
     -H "Content-Type: application/json" \
     -d '{"query":"What is ef_search?","k":5,"tenant_id":"demo"}'
   ```
3. **Retrieve with a per-request** `hnsw_ef_search` (within [config/tuner_guardrails.yaml](config/tuner_guardrails.yaml); this does not change the process-wide setting):
   ```bash
   curl -s -X POST http://127.0.0.1:8000/retrieve \
     -H "Content-Type: application/json" \
     -d '{"query":"What is ef_search?","k":5,"tenant_id":"demo","hnsw_ef_search":24}'
   ```
4. Compare `duration_ms` with step 2, or run `rag-cli compare` to list the missing row ids.
5. Optional: `PATCH /config/runtime-search` for a process-wide override, `GET /telemetry/summary`, `POST /tuner/recommend`.

OpenAPI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**Left out on purpose:** chat UI, prompt templates, a hosted LLM product, PDF/Word parsing.

### Embedding backends

| Value | Meaning |
| ----- | ------- |
| `demo` (default) | Offline word-hash vectors, **no API keys**. Useful for trying the commands. |
| `openai` | Set `OPENAI_API_KEY`. The vector length in `config/embedding.yaml` must match the model. |
| `local` | OpenAI-compatible HTTP (Ollama, TEI) via `LOCAL_EMBEDDINGS_BASE_URL` |

> [!CAUTION]
> **Embedding dimension:** `config/embedding.yaml` and the database column must match your model's vector length. The demo column is 768 numbers. OpenAI `text-embedding-3-small` defaults to 1536.

### Operator shortcuts

```bash
make help                  # list targets
make up / make down
make demo                  # seed + latency and recall chart
make compare               # passages a fast search misses vs the full search
make recall-check          # batch recall on examples/questions.demo.jsonl
make benchmark-latency     # longer load-based latency sweep
make test / make integration / make security
```

**Local API + Docker Postgres:** [docs/recipes/local-api-docker-postgres.md](docs/recipes/local-api-docker-postgres.md)

**CLI:**

```bash
uv run rag-cli retrieve --query "What is ef_search?" --k 5 --tenant-id demo --ef-search 96
uv run rag-cli retrieve --query "What is ef_search?" --k 5 --tenant-id demo --explain
uv run rag-cli compare --query "What is ef_search?" --k 10 --ef-search 16 --tenant-id demo
uv run rag-cli recall-check --questions examples/questions.demo.jsonl --ef-search 40 --min-recall 0.85 --tenant-id demo
uv run rag-cli tune-step --auto-apply
```

The demo question file already sets `tenant_id` to `demo`. Passing `--tenant-id demo` keeps a copied command consistent if you edit the file.

### Configuration

| File | Purpose |
| ---- | ------- |
| `config/embedding.yaml` | Vector length and model label |
| `config/profiles.yaml` | Index family and default search settings |
| `config/tuner_guardrails.yaml` | Bounds, cooldown, whitelist |

Environment variables: [.env.example](.env.example). Threat model: [SECURITY.md](SECURITY.md).

### Tests

```bash
uv sync --group dev
uv run pytest tests/ -q --cov=rag --cov-branch
```

## Glossary

| Term | In one sentence |
| ---- | --------------- |
| **RAG** | The model answers from passages that search fetched first. |
| **Passage** (chunk) | A short piece of a document, stored as its own row. |
| **Embedding** | The list of numbers that stands for a passage or a question, so "closest" can be computed. |
| **pgvector** | The PostgreSQL extension that stores those lists and searches them. |
| **HNSW** | The default fast index. It looks at a limited set of candidates instead of every row. |
| **tenant_id** | A label that keeps one customer's passages apart from another's. Load and search must use the same label. |
| **k** | How many passages search is asked to return. |
| **ef_search** | How many candidates the fast index inspects. Higher usually means fewer missed passages. |
| **Recall** | The share of the full-search passages that the fast search also returned. |
| **Weighted recall** | Recall where a passage at rank 1 counts more than one at rank 10. |
| **Latency** | How long one search took. The median is the middle value of the samples. |

## License

MIT. See [LICENSE](LICENSE).
