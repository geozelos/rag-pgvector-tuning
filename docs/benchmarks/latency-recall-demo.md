# ef_search latency × recall demo

Offline **feature-hash** embeddings + topical corpus — no API keys.

**Recall:** mean fraction of exact (seq-scan) top-`k` row ids recovered at each approximate `ef_search`.

Each sweep point sends `hnsw_ef_search` on that `POST /retrieve` only. It does not change process-wide tuner state.

## Setup

| Parameter | Value |
| --- | --- |
| Date (UTC) | 2026-12-22 14:49:55 UTC |
| API | `http://127.0.0.1:8000` |
| Tenant | `demo` |
| k | 20 |
| HNSW build | m=6, ef_construction=16 |
| Oracle | `exact_seqscan_topk_row_id` |
| Samples / ef | 25 (+ 3 warmup) |
| Corpus chunks | 10000 |

## Chart

```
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

## Table

| `hnsw_ef_search` | p50 (ms) | p99 (ms) | mean recall@k | worst recall@k |
| --- | ---: | ---: | ---: | ---: |
| 20 | 0.605 | 0.736 | 0.31 | 0.0 |
| 40 | 0.629 | 0.969 | 0.31 | 0.0 |
| 96 | 0.685 | 0.974 | 0.31 | 0.0 |
| 200 | 0.678 | 0.997 | 0.315 | 0.0 |

> Hardware-specific. Reproduce: `make up && make demo` (use `COMPOSE=docker-compose` if needed).
