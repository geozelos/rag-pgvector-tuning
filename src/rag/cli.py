"""Small HTTP CLI for ingest, retrieve, and tuner endpoints (automation-friendly)."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import httpx

from rag.recall import compare_one, load_questions_jsonl

COMPARE_SCHEMA_VERSION = "1"
RECALL_CHECK_SCHEMA_VERSION = "1"


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def _handle_request_error(exc: httpx.RequestError) -> int:
    print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
    return 1


def _handle_response(r: httpx.Response) -> int:
    try:
        r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail: Any
        try:
            detail = exc.response.json()
        except json.JSONDecodeError:
            detail = exc.response.text
        print(
            json.dumps(
                {"error": str(exc), "status_code": exc.response.status_code, "detail": detail},
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1
    ct = r.headers.get("content-type", "")
    if "application/json" in ct:
        _print_json(r.json())
    else:
        print(r.text)
    return 0


def _headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"X-API-Key": api_key}


def _parse_cli_json(raw: str, *, label: str) -> Any:
    """Parse JSON from CLI args; exit with stderr message on failure."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        print(
            json.dumps({"error": "invalid_json", "field": label, "detail": str(exc)}),
            file=sys.stderr,
        )
        raise SystemExit(2) from exc


def _client(base_url: str, api_key: str | None, timeout: float) -> httpx.Client:
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers=_headers(api_key),
        timeout=timeout,
    )


def _format_ms(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.1f} ms"
    return "n/a"


def _retrieve_payload_from_question(q: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"query": q["query"], "k": q["k"]}
    if q.get("tenant_id") is not None:
        payload["tenant_id"] = q["tenant_id"]
    if q.get("source_type") is not None:
        payload["source_type"] = q["source_type"]
    if q.get("metadata_filter") is not None:
        payload["metadata_filter"] = q["metadata_filter"]
    return payload


def _plan_vector_index_used(fast_body: dict[str, Any]) -> bool | None:
    plan = fast_body.get("plan")
    if not isinstance(plan, dict):
        return None
    used = plan.get("vector_index_used")
    return bool(used) if used is not None else None


def _recall_ceiling(
    *, ef_search: int, full_count: int, iterative_scan: str | None, vector_index_used: bool | None
) -> float | None:
    """Highest reachable recall when HNSW may return only ``ef_search`` rows, else ``None``."""
    if vector_index_used is False or iterative_scan not in (None, "off") or ef_search >= full_count:
        return None
    return round(ef_search / full_count, 6)


def build_compare_report(
    *,
    query: str,
    k: int,
    ef_search: int,
    exact: dict[str, Any],
    fast: dict[str, Any],
    top_n: int = 3,
    iterative_scan: str | None = None,
) -> dict[str, Any]:
    """Compare one fast HNSW retrieve against the exact top-k list."""
    scored = compare_one(
        list(exact.get("results") or []),
        list(fast.get("results") or []),
        k,
        top_n=top_n,
    )
    plan_used = _plan_vector_index_used(fast)
    scan_mode = iterative_scan or fast.get("hnsw_iterative_scan")
    report: dict[str, Any] = {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "query": query,
        "k": k,
        "hnsw_ef_search": ef_search,
        "hnsw_iterative_scan": scan_mode,
        "fast_duration_ms": fast.get("duration_ms"),
        "full_duration_ms": exact.get("duration_ms"),
        "plan": fast.get("plan"),
        "vector_index_used": plan_used,
        "recall_ceiling": _recall_ceiling(
            ef_search=ef_search,
            full_count=scored["full_count"],
            iterative_scan=scan_mode,
            vector_index_used=plan_used,
        ),
        **scored,
    }
    return report


def format_compare_text(report: dict[str, Any]) -> str:
    """Plain-language summary of passages the fast search did not return."""
    lines = [
        f'Question: "{report["query"]}"  k={report["k"]}',
        (
            f"Fast search (ef_search={report['hnsw_ef_search']}): "
            f"{_format_ms(report['fast_duration_ms'])}   "
            f"Full search: {_format_ms(report['full_duration_ms'])}"
        ),
        (
            f"Found {report['found']} of {report['full_count']} passages "
            f"(recall {report['recall']:.3f}, weighted {report['weighted_recall']:.3f})."
        ),
    ]
    if report.get("recall_ceiling") is not None:
        lines.append(
            f"WARNING: ef_search={report['hnsw_ef_search']} returns at most "
            f"{report['hnsw_ef_search']} of {report['full_count']} passages, so recall cannot exceed "
            f"{report['recall_ceiling']:.3f}. Raise --ef-search to k or use --iterative-scan."
        )
    if report.get("vector_index_used") is False:
        lines.append(
            "WARNING: query plan did not use the vector ANN index — "
            "ef_search recall is not being measured."
        )
    if report.get("top_n_missed"):
        lines.append(
            f"WARNING: at least one top-{report.get('top_n', 3)} passage is missing."
        )
    lines.append("Missed:")
    missed = report["missed"]
    if not missed:
        lines.append("  (none)")
    else:
        for item in missed:
            flag = " !" if item["rank"] <= int(report.get("top_n", 3)) else ""
            lines.append(
                f'  #{item["rank"]}{flag}  {item["doc_id"]} / chunk {item["chunk_index"]}'
                f'   "{item["snippet"]}"'
            )
    return "\n".join(lines) + "\n"


def _active_index_family(client: httpx.Client) -> str:
    """Read the active index family. Older test doubles without GET stay on HNSW."""
    getter = getattr(client, "get", None)
    if getter is None:
        return "hnsw"
    resp = getter("/config/active-profile")
    resp.raise_for_status()
    body = resp.json()
    profile = body.get("profile") if isinstance(body, dict) else None
    if isinstance(profile, dict) and profile.get("index_family"):
        return str(profile["index_family"])
    if isinstance(body, dict) and body.get("index_family"):
        return str(body["index_family"])
    return "hnsw"


def _fast_retrieve_body(
    payload: dict[str, Any],
    *,
    ef_search: int,
    iterative_scan: str | None,
    with_explain: bool,
    index_family: str,
) -> dict[str, Any]:
    fast_body: dict[str, Any] = {**payload}
    if index_family == "hnsw":
        fast_body["hnsw_ef_search"] = ef_search
        if iterative_scan is not None:
            fast_body["hnsw_iterative_scan"] = iterative_scan
    if with_explain:
        fast_body["explain"] = True
    return fast_body


def _compare_pair(
    client: httpx.Client,
    *,
    payload: dict[str, Any],
    ef_search: int,
    top_n: int,
    iterative_scan: str | None,
    with_explain: bool,
    index_family: str = "hnsw",
) -> tuple[dict[str, Any], dict[str, Any]]:
    exact_resp = client.post("/retrieve", json={**payload, "exact": True})
    exact_resp.raise_for_status()
    fast_body = _fast_retrieve_body(
        payload,
        ef_search=ef_search,
        iterative_scan=iterative_scan,
        with_explain=with_explain,
        index_family=index_family,
    )
    fast_resp = client.post("/retrieve", json=fast_body)
    fast_resp.raise_for_status()
    return exact_resp.json(), fast_resp.json()


def _aggregate_recall_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measurable = [r for r in rows if r.get("recall") is not None]
    recalls = [float(r["recall"]) for r in measurable]
    weighted = [float(r["weighted_recall"]) for r in measurable if r.get("weighted_recall") is not None]
    worst: dict[str, Any] | None = None
    if measurable:
        worst_row = min(measurable, key=lambda r: float(r["recall"]))
        worst = {
            "id": worst_row["id"],
            "query": worst_row["query"],
            "recall": worst_row["recall"],
        }
    errors = sum(1 for r in rows if r.get("error"))
    index_not_used = sum(1 for r in rows if r.get("vector_index_used") is False)
    ef_below_k = sum(1 for r in rows if r.get("recall_ceiling") is not None)
    return {
        "questions": len(rows),
        "measured": len(measurable),
        "index_not_used": index_not_used,
        "ef_below_k": ef_below_k,
        "errors": errors,
        "mean_recall": round(statistics.mean(recalls), 6) if recalls else None,
        "worst_recall": worst,
        "mean_weighted_recall": round(statistics.mean(weighted), 6) if weighted else None,
        "questions_with_top_n_miss": sum(1 for r in measurable if r.get("top_n_missed")),
    }


def _gate_failed(
    rows: list[dict[str, Any]],
    *,
    min_recall: float | None,
    min_weighted_recall: float | None,
    require_index: bool = False,
) -> bool:
    """True when a gate is set and the rows cannot prove it holds.

    A query answered without the vector index returns exact results, so it passes
    the recall thresholds. ``require_index`` fails it anyway.
    """
    if min_recall is None and min_weighted_recall is None and not require_index:
        return False
    if any(r.get("error") for r in rows):
        return True
    if require_index and any(r.get("vector_index_used") is False for r in rows):
        return True
    measurable = [r for r in rows if r.get("recall") is not None]
    if not measurable:
        return True
    if min_recall is not None and min(float(r["recall"]) for r in measurable) < min_recall:
        return True
    if min_weighted_recall is not None:
        weighted = [float(r["weighted_recall"]) for r in measurable if r.get("weighted_recall") is not None]
        if not weighted or min(weighted) < min_weighted_recall:
            return True
    return False


def run_recall_check(
    client: httpx.Client,
    questions: list[dict[str, Any]],
    *,
    ef_search: int,
    top_n: int,
    iterative_scan: str | None,
    sweep_ef: list[int] | None,
    min_recall: float | None,
    min_weighted_recall: float | None,
    require_index: bool = False,
    index_family: str = "hnsw",
) -> tuple[dict[str, Any], int]:
    """Run recall check; return payload and exit code (0 pass, 1 fail gate)."""
    ef_values = sorted(sweep_ef) if sweep_ef else [ef_search]
    oracle: dict[str, list[dict[str, Any]]] = {}
    details: list[dict[str, Any]] = []
    http_failed = False

    for q in questions:
        payload = _retrieve_payload_from_question(q)
        try:
            exact_resp = client.post("/retrieve", json={**payload, "exact": True})
            exact_resp.raise_for_status()
        except httpx.HTTPError:
            http_failed = True
            details.append({"id": q["id"], "query": q["query"], "error": "exact_retrieve_failed"})
            continue
        exact_body = exact_resp.json()
        oracle[q["id"]] = list(exact_body.get("results") or [])

    sweep_results: list[dict[str, Any]] = []
    best_ef: int | None = None
    best_mean_latency: float | None = None
    has_threshold = min_recall is not None or min_weighted_recall is not None
    rows_by_ef: dict[int, list[dict[str, Any]]] = {}

    for ef in ef_values:
        rows: list[dict[str, Any]] = []
        latencies: list[float] = []
        for q in questions:
            if q["id"] not in oracle:
                rows.append({"id": q["id"], "query": q["query"], "error": "exact_retrieve_failed"})
                continue
            payload = _retrieve_payload_from_question(q)
            fast_body = _fast_retrieve_body(
                payload,
                ef_search=ef,
                iterative_scan=iterative_scan,
                with_explain=True,
                index_family=index_family,
            )
            try:
                fast_resp = client.post("/retrieve", json=fast_body)
                fast_resp.raise_for_status()
            except httpx.HTTPError:
                http_failed = True
                rows.append({"id": q["id"], "query": q["query"], "error": "fast_retrieve_failed"})
                continue
            fast = fast_resp.json()
            scored = compare_one(oracle[q["id"]], list(fast.get("results") or []), q["k"], top_n=top_n)
            plan_used = _plan_vector_index_used(fast)
            row = {
                "id": q["id"],
                "query": q["query"],
                "k": q["k"],
                "recall": scored["recall"],
                "weighted_recall": scored["weighted_recall"],
                "top_n_missed": scored["top_n_missed"],
                "vector_index_used": plan_used,
                "recall_ceiling": _recall_ceiling(
                    ef_search=ef,
                    full_count=scored["full_count"],
                    iterative_scan=iterative_scan,
                    vector_index_used=plan_used,
                ),
                "fast_duration_ms": fast.get("duration_ms"),
                "hnsw_ef_search": ef,
            }
            rows.append(row)
            if isinstance(fast.get("duration_ms"), (int, float)):
                latencies.append(float(fast["duration_ms"]))

        rows_by_ef[ef] = rows
        agg = _aggregate_recall_rows(rows)
        mean_lat = round(statistics.mean(latencies), 3) if latencies else None
        passed = not _gate_failed(
            rows,
            min_recall=min_recall,
            min_weighted_recall=min_weighted_recall,
            require_index=require_index,
        )
        sweep_results.append(
            {
                "hnsw_ef_search": ef,
                "summary": agg,
                "mean_fast_duration_ms": mean_lat,
                "passed": passed,
            }
        )
        # A value is only worth recommending if ef_search took part in at least one plan.
        index_used = any(r.get("vector_index_used") is not False for r in rows if not r.get("error"))
        if sweep_ef and passed and index_used and best_ef is None and has_threshold:
            best_ef = ef
            best_mean_latency = mean_lat

    report_ef = best_ef if sweep_ef and best_ef is not None else ef_values[-1]
    details = rows_by_ef.get(report_ef, [])
    summary = _aggregate_recall_rows(details)
    payload: dict[str, Any] = {
        "schema_version": RECALL_CHECK_SCHEMA_VERSION,
        "hnsw_ef_search": report_ef if sweep_ef else ef_search,
        "hnsw_iterative_scan": iterative_scan,
        "top_n": top_n,
        "summary": summary,
        "details": details,
    }
    if sweep_ef:
        payload["sweep"] = sweep_results
        payload["smallest_ef_meeting_min_recall"] = best_ef
        payload["smallest_ef_mean_fast_duration_ms"] = best_mean_latency

    exit_code = 1 if http_failed or _gate_failed(
        details,
        min_recall=min_recall,
        min_weighted_recall=min_weighted_recall,
        require_index=require_index,
    ) else 0
    if sweep_ef and has_threshold and not any(s["passed"] for s in sweep_results):
        exit_code = 1
    return payload, exit_code


def format_recall_check_text(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"Recall check: {s.get('measured', 0)} measured / {s.get('questions', 0)} questions",
        f"Mean recall: {s.get('mean_recall', 'n/a')}  "
        f"Mean weighted: {s.get('mean_weighted_recall', 'n/a')}",
    ]
    worst = s.get("worst_recall")
    if worst:
        lines.append(
            f"Worst: {worst.get('recall')} ({worst.get('id')}) — \"{worst.get('query')}\""
        )
    if payload.get("smallest_ef_meeting_min_recall") is not None:
        lines.append(
            f"Smallest ef_search meeting the recall gate: {payload['smallest_ef_meeting_min_recall']} "
            f"(mean fast latency {payload.get('smallest_ef_mean_fast_duration_ms')} ms)"
        )
    if payload.get("sweep") and all(
        0 < step["summary"]["measured"] == step["summary"]["index_not_used"] for step in payload["sweep"]
    ):
        lines.append("No ef_search recommended: no question used the vector index.")
    if s.get("index_not_used"):
        lines.append(
            f"WARNING: {s['index_not_used']} question(s) did not use the vector ANN index, "
            "so ef_search had no effect on them."
        )
    if s.get("ef_below_k"):
        lines.append(
            f"WARNING: ef_search is below k for {s['ef_below_k']} question(s), which caps their recall."
        )
    if s.get("errors"):
        lines.append(f"WARNING: {s['errors']} question(s) failed to retrieve.")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rag-cli",
        description="Call rag-pgvector-tuning HTTP APIs from the shell.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Environment:
  RAG_BASE_URL   Default API origin (override with --base-url)
  RAG_API_KEY    Sent as X-API-Key when --api-key is omitted

Examples:
  rag-cli ingest --file chunks.json
  rag-cli retrieve --query "What is ef_search?" --k 5 --tenant-id demo
  rag-cli compare --query "What is ef_search?" --k 10 --ef-search 16
  rag-cli recall-check --questions examples/questions.demo.jsonl --ef-search 40 --min-recall 0.85
  rag-cli tune-step --auto-apply
""",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8000"),
        help="API origin (default: %(default)s or RAG_BASE_URL)",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("RAG_API_KEY") or os.environ.get("API_KEY"),
        help="X-API-Key header (default: RAG_API_KEY or API_KEY)",
    )
    p.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout seconds")

    sub = p.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="POST /ingest/chunks (JSON body)")
    ingest.add_argument(
        "--file",
        "-f",
        default="-",
        metavar="PATH",
        help='JSON path or "-" for stdin (default: %(default)s)',
    )

    retrieve = sub.add_parser("retrieve", help="POST /retrieve")
    retrieve.add_argument("--query", "-q", required=True)
    retrieve.add_argument("--k", type=int, default=10)
    retrieve.add_argument("--tenant-id", default=None)
    retrieve.add_argument("--source-type", default=None)
    retrieve.add_argument(
        "--ef-search",
        type=int,
        default=None,
        dest="hnsw_ef_search",
        metavar="N",
        help="Per-request hnsw_ef_search",
    )
    retrieve.add_argument(
        "--metadata-filter",
        default=None,
        metavar="JSON",
        help='Optional metadata_filter JSON (e.g. \'{"cluster":0}\')',
    )
    retrieve.add_argument(
        "--iterative-scan",
        choices=("off", "relaxed_order", "strict_order"),
        default=None,
        dest="hnsw_iterative_scan",
        help="Per-request hnsw.iterative_scan (pgvector >= 0.8)",
    )
    retrieve.add_argument("--explain", action="store_true", help="Include query plan summary")

    tune_step = sub.add_parser("tune-step", help="POST /tuner/step")
    tune_step.add_argument("--auto-apply", action="store_true", help="Pass auto_apply=true query param")

    compare = sub.add_parser(
        "compare",
        help="Show passages a fast HNSW search misses versus the exact top-k",
    )
    compare.add_argument("--query", "-q", required=True)
    compare.add_argument("--k", type=int, default=10)
    compare.add_argument("--tenant-id", default=None)
    compare.add_argument("--source-type", default=None)
    compare.add_argument("--metadata-filter", default=None, metavar="JSON")
    compare.add_argument(
        "--ef-search",
        type=int,
        default=None,
        dest="hnsw_ef_search",
        metavar="N",
        help="Per-request hnsw_ef_search (default: 40, or k if larger)",
    )
    compare.add_argument("--top-n", type=int, default=3, help="Highlight misses within top N exact ranks")
    compare.add_argument(
        "--iterative-scan",
        choices=("off", "relaxed_order", "strict_order"),
        default=None,
        dest="hnsw_iterative_scan",
    )
    compare.add_argument("--json", action="store_true")

    recall_check = sub.add_parser(
        "recall-check",
        help="Run labeled questions; optional CI gate on recall thresholds",
    )
    recall_check.add_argument("--questions", required=True, metavar="PATH", help="JSONL question file")
    recall_check.add_argument("--k", type=int, default=10)
    recall_check.add_argument("--tenant-id", default=None)
    recall_check.add_argument("--source-type", default=None)
    recall_check.add_argument("--metadata-filter", default=None, metavar="JSON")
    recall_check.add_argument(
        "--ef-search",
        type=int,
        default=40,
        dest="hnsw_ef_search",
        metavar="N",
    )
    recall_check.add_argument(
        "--sweep-ef",
        default=None,
        metavar="LIST",
        help="Comma-separated ef_search values; reports smallest meeting --min-recall",
    )
    recall_check.add_argument("--min-recall", type=float, default=None)
    recall_check.add_argument("--min-weighted-recall", type=float, default=None)
    recall_check.add_argument("--top-n", type=int, default=3)
    recall_check.add_argument(
        "--require-index",
        action="store_true",
        help="Also fail when a question is answered without the vector index",
    )
    recall_check.add_argument(
        "--iterative-scan",
        choices=("off", "relaxed_order", "strict_order"),
        default=None,
        dest="hnsw_iterative_scan",
    )
    recall_check.add_argument("--json", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv_list)

    client = _client(args.base_url, args.api_key, args.timeout)
    try:
        return _dispatch(client, args)
    except httpx.RequestError as exc:
        return _handle_request_error(exc)
    finally:
        client.close()


def _dispatch(client: httpx.Client, args: argparse.Namespace) -> int:
    if args.command == "ingest":
        if args.file == "-":
            raw = sys.stdin.read()
        else:
            raw = Path(args.file).read_text(encoding="utf-8")
        body = _parse_cli_json(raw, label="ingest_body")
        r = client.post("/ingest/chunks", json=body)
        return _handle_response(r)

    if args.command == "retrieve":
        payload: dict[str, Any] = {"query": args.query, "k": args.k}
        if args.tenant_id is not None:
            payload["tenant_id"] = args.tenant_id
        if args.source_type is not None:
            payload["source_type"] = args.source_type
        if args.metadata_filter is not None:
            payload["metadata_filter"] = _parse_cli_json(
                args.metadata_filter,
                label="metadata_filter",
            )
        if args.hnsw_ef_search is not None:
            payload["hnsw_ef_search"] = args.hnsw_ef_search
        if getattr(args, "hnsw_iterative_scan", None) is not None:
            payload["hnsw_iterative_scan"] = args.hnsw_iterative_scan
        if args.explain:
            payload["explain"] = True
        r = client.post("/retrieve", json=payload)
        return _handle_response(r)

    if args.command == "tune-step":
        r = client.post("/tuner/step", params={"auto_apply": args.auto_apply})
        return _handle_response(r)

    if args.command == "compare":
        payload: dict[str, Any] = {"query": args.query, "k": args.k}
        if args.tenant_id is not None:
            payload["tenant_id"] = args.tenant_id
        if args.source_type is not None:
            payload["source_type"] = args.source_type
        if args.metadata_filter is not None:
            payload["metadata_filter"] = _parse_cli_json(
                args.metadata_filter,
                label="metadata_filter",
            )
        ef_search = args.hnsw_ef_search
        if ef_search is None:
            ef_search = max(40, args.k)
        try:
            index_family = _active_index_family(client)
            exact_body, fast_body = _compare_pair(
                client,
                payload=payload,
                ef_search=ef_search,
                top_n=args.top_n,
                iterative_scan=args.hnsw_iterative_scan,
                with_explain=True,
                index_family=index_family,
            )
        except httpx.HTTPStatusError as exc:
            return _handle_response(exc.response)
        except httpx.RequestError as exc:
            return _handle_request_error(exc)
        report = build_compare_report(
            query=args.query,
            k=args.k,
            ef_search=ef_search,
            exact=exact_body,
            fast=fast_body,
            top_n=args.top_n,
            iterative_scan=args.hnsw_iterative_scan,
        )
        if args.json:
            _print_json(report)
        else:
            print(format_compare_text(report), end="")
        return 0

    if args.command == "recall-check":
        meta_default = (
            _parse_cli_json(args.metadata_filter, label="metadata_filter")
            if args.metadata_filter is not None
            else None
        )
        try:
            raw = Path(args.questions).read_text(encoding="utf-8")
            questions = load_questions_jsonl(
                raw,
                default_k=args.k,
                default_tenant_id=args.tenant_id,
                default_source_type=args.source_type,
                default_metadata_filter=meta_default,
            )
        except (OSError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 2
        sweep: list[int] | None = None
        if args.sweep_ef:
            try:
                sweep = [int(x.strip()) for x in args.sweep_ef.split(",") if x.strip()]
            except ValueError:
                print(
                    json.dumps(
                        {"error": "invalid_sweep_ef", "detail": args.sweep_ef},
                        indent=2,
                    ),
                    file=sys.stderr,
                )
                return 2
        try:
            index_family = _active_index_family(client)
            payload, code = run_recall_check(
                client,
                questions,
                ef_search=args.hnsw_ef_search,
                top_n=args.top_n,
                iterative_scan=args.hnsw_iterative_scan,
                sweep_ef=sweep,
                min_recall=args.min_recall,
                min_weighted_recall=args.min_weighted_recall,
                require_index=args.require_index,
                index_family=index_family,
            )
        except httpx.RequestError as exc:
            return _handle_request_error(exc)
        if args.json:
            _print_json(payload)
        else:
            print(format_recall_check_text(payload), end="")
        return code
    return 1


if __name__ == "__main__":
    sys.exit(main())