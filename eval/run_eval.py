import argparse
import contextlib
import json
import subprocess
import sys
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8")

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.core.config import settings  # noqa: E402
from app.db.qdrant import get_qdrant_client  # noqa: E402
from app.schemas.request import ChatHistoryMessage  # noqa: E402
from app.services.inference.generator import rag_generator  # noqa: E402
from app.services.inference.retriever import vector_retriever  # noqa: E402

EMPTY_SOURCE_CATEGORIES = frozenset({"unanswerable", "no_retrieval", "non_academic"})
RETRIEVAL_CATEGORIES = frozenset({"answerable", "multi_turn", "comparison"})


def _normalize_text(value: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về chữ thường không dấu để đối chiếu từ khóa và tên file."""
    decomposed = unicodedata.normalize("NFKD", value or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.replace("đ", "d").replace("Đ", "d").lower().split())


def _compact_alnum(value: str) -> str:
    """Rút gọn chuỗi chỉ giữ chữ cái/chữ số không dấu để khớp cả tên file viết liền."""
    return "".join(ch for ch in _normalize_text(value) if ch.isalnum())


def _filename_matches_group(filename: str, patterns: list[str]) -> bool:
    """Kiểm tra tên tài liệu có khớp với ít nhất một mẫu nhận diện trong nhóm hay không."""
    normalized_filename = _normalize_text(filename)
    compact_filename = _compact_alnum(filename)
    for pattern in patterns:
        normalized_pattern = _normalize_text(pattern)
        compact_pattern = _compact_alnum(pattern)
        if (normalized_pattern and normalized_pattern in normalized_filename) or (
            compact_pattern and compact_pattern in compact_filename
        ):
            return True
    return False


def resolve_keyword_groups(item: dict[str, Any]) -> list[list[str]]:
    """Chuyển đổi expected_keyword_groups (ưu tiên) hoặc expected_keywords thành danh sách nhóm AND/OR."""
    raw_groups = item.get("expected_keyword_groups")
    if raw_groups is not None:
        normalized_groups: list[list[str]] = []
        for group in raw_groups:
            cleaned_variants = [str(v).strip() for v in group if str(v).strip()]
            if cleaned_variants:
                normalized_groups.append(cleaned_variants)
        return normalized_groups

    legacy_keywords = item.get("expected_keywords") or []
    return [[cleaned] for kw in legacy_keywords if (cleaned := str(kw).strip())]


def match_keyword_groups(
    text: str,
    keyword_groups: list[list[str]],
) -> tuple[bool, list[list[str]]]:
    """Kiểm tra text có thỏa mọi nhóm từ khóa (mỗi nhóm khớp >= 1 biến thể) không."""
    if not keyword_groups:
        return bool(text and text.strip()), []

    normalized_text = _normalize_text(text)
    missing_groups: list[list[str]] = []
    for group in keyword_groups:
        matched_group = any(
            (normalized_variant := _normalize_text(variant)) and normalized_variant in normalized_text
            for variant in group
        )
        if not matched_group:
            missing_groups.append(group)
    return len(missing_groups) == 0, missing_groups


def resolve_query_type(item: dict[str, Any]) -> str:
    """Xác định loại truy vấn ('single' hoặc 'complex') để tách metric A2a và A2b."""
    explicit_type = str(item.get("query_type") or "").strip().lower()
    if explicit_type in {"single", "complex"}:
        return explicit_type
    category = str(item.get("category") or "").strip().lower()
    expected_groups = item.get("expected_source_groups") or []
    if category == "comparison" or len(expected_groups) > 1:
        return "complex"
    return "single"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Tính phân vị theo nội suy tuyến tính trên danh sách đã sắp xếp."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float | int]:
    """Tính thống kê độ trễ (avg, p50, p95, max) theo mili-giây."""
    if not latencies_ms:
        return {
            "count": 0,
            "avg_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    ordered = sorted(latencies_ms)
    return {
        "count": len(ordered),
        "avg_ms": round(sum(ordered) / len(ordered), 2),
        "p50_ms": round(_percentile(ordered, 0.50), 2),
        "p95_ms": round(_percentile(ordered, 0.95), 2),
        "max_ms": round(ordered[-1], 2),
    }


def compute_citation_precision(
    returned_filenames: list[str],
    expected_source_groups: list[list[str]],
    expect_empty_sources: bool,
) -> float:
    """Tính Citation Precision cho một mẫu đánh giá."""
    if expect_empty_sources:
        return 1.0 if len(returned_filenames) == 0 else 0.0

    if not returned_filenames:
        return 0.0

    if not expected_source_groups:
        return 1.0

    matched_sources = sum(
        1
        for filename in returned_filenames
        if any(_filename_matches_group(filename, group) for group in expected_source_groups)
    )
    return matched_sources / len(returned_filenames)


def compute_multi_doc_coverage(
    returned_filenames: list[str],
    expected_source_groups: list[list[str]],
) -> bool:
    """Kiểm tra tập nguồn trả về có bao phủ đủ mọi nhóm tài liệu kỳ vọng hay không."""
    if not expected_source_groups:
        return bool(returned_filenames)

    return all(
        any(_filename_matches_group(filename, group) for filename in returned_filenames)
        for group in expected_source_groups
    )


def _load_dataset_items(
    dataset_path: Path,
    categories: list[str] | set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Đọc toàn bộ dataset và lọc theo tập category nếu được chỉ định."""
    all_items: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if categories:
        allowed = {c.strip() for c in categories if c.strip()}
        filtered = [item for item in all_items if item.get("category") in allowed]
        return all_items, filtered
    return all_items, list(all_items)


def _get_git_commit_sha() -> str:
    """Lấy commit SHA rút gọn của sia-ai-service để gắn truy vết minh chứng."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        sha = proc.stdout.strip()
        return sha or "unknown"
    except Exception:
        return "unknown"


def _get_collection_points_count() -> int | None:
    """Truy vấn số vector point hiện có trên Qdrant collection (trả None nếu không kết nối được)."""
    try:
        client = get_qdrant_client()
        if not client.collection_exists(settings.QDRANT_COLLECTION):
            return 0
        info = client.get_collection(settings.QDRANT_COLLECTION)
        return info.points_count
    except Exception:
        return None


def evaluate_retrieval(
    dataset_path: Path,
    top_k: int = 5,
    delay: float = 0.0,
    limit: int | None = None,
    categories: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Đánh giá riêng tầng VectorRetriever (Hit-Rate@K và độ trễ A1)."""
    all_items, filtered_items = _load_dataset_items(dataset_path, categories=categories)
    retrieval_items = [
        item
        for item in filtered_items
        if str(item.get("category", "")) in RETRIEVAL_CATEGORIES
        and not bool(item.get("expect_empty_sources", False))
    ]
    if limit is not None and limit > 0:
        retrieval_items = retrieval_items[:limit]

    hits = 0
    errors = 0
    latencies: list[float] = []
    item_results: list[dict[str, Any]] = []

    print("=" * 72)
    print(f"ĐÁNH GIÁ RETRIEVAL (Top-K = {top_k})")
    print(f"Tổng mẫu dataset: {len(all_items)} | Số câu truy xuất: {len(retrieval_items)}")
    print("=" * 72)

    for idx, item in enumerate(retrieval_items):
        item_id = str(item["id"])
        category = str(item.get("category", "answerable"))
        question = str(item["question"])
        keyword_groups = resolve_keyword_groups(item)

        start_t = time.perf_counter()
        err_msg: str | None = None
        returned_filenames: list[str] = []
        missing_groups: list[list[str]] = []
        is_hit = False
        try:
            chunks = vector_retriever.retrieve(query=question, top_k=top_k)
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            latencies.append(elapsed_ms)

            combined_text = " ".join(c.content for c in chunks)
            is_hit, missing_groups = match_keyword_groups(combined_text, keyword_groups)
            returned_filenames = [c.filename for c in chunks if c.filename]
            if is_hit:
                hits += 1
            status_label = "HIT" if is_hit else "MISS"
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_t) * 1000
            errors += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            missing_groups = keyword_groups
            status_label = f"ERROR ({type(exc).__name__})"

        print(f"[{item_id}] ({category}) {status_label} ({elapsed_ms:.1f} ms) - {question}")
        item_results.append(
            {
                "id": item_id,
                "category": category,
                "question": question,
                "hit": is_hit,
                "latency_ms": round(elapsed_ms, 2),
                "returned_filenames": returned_filenames,
                "missing_keyword_groups": missing_groups,
                "error": err_msg,
            }
        )

        if delay > 0 and idx < len(retrieval_items) - 1:
            time.sleep(delay)

    total = len(retrieval_items)
    hit_rate = round((hits / total * 100), 2) if total else 0.0
    latency_stats = compute_latency_stats(latencies)

    print("\n--- KẾT QUẢ RETRIEVAL ---")
    print(f"Hit-Rate@{top_k}:       {hits}/{total} ({hit_rate:.2f}%) | Lỗi: {errors}")
    print(
        f"Độ trễ (A1):        avg={latency_stats['avg_ms']:.1f} ms | "
        f"p95={latency_stats['p95_ms']:.1f} ms | max={latency_stats['max_ms']:.1f} ms"
    )

    return {
        "dataset": str(dataset_path),
        "top_k": top_k,
        "total_dataset_items": len(all_items),
        "evaluated_count": total,
        "hits": hits,
        "errors": errors,
        "hit_rate_pct": hit_rate,
        "latency": latency_stats,
        "items": item_results,
    }


def evaluate_rag(
    dataset_path: Path,
    top_k: int = 5,
    delay: float = 0.0,
    limit: int | None = None,
    categories: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Đánh giá toàn trình Adaptive RAG: Answer Accuracy tách riêng Context Hit, A2a/A2b và A4."""
    all_items, filtered_items = _load_dataset_items(dataset_path, categories=categories)
    eval_items = filtered_items[:limit] if (limit is not None and limit > 0) else filtered_items

    all_latencies: list[float] = []
    single_latencies: list[float] = []
    complex_latencies: list[float] = []
    empty_guard_latencies: list[float] = []

    answer_hits = 0
    context_hits = 0
    retrieval_total = 0
    comparison_hits = 0
    comparison_total = 0
    empty_source_hits = 0
    empty_source_total = 0
    errors = 0

    citation_precisions: list[float] = []
    retrieval_precisions: list[float] = []
    category_buckets: dict[str, dict[str, Any]] = {}
    item_results: list[dict[str, Any]] = []

    print("=" * 76)
    print(f"ĐÁNH GIÁ ADAPTIVE RAG TOÀN TRÌNH (Top-K = {top_k})")
    print(f"Tổng mẫu dataset: {len(all_items)} | Số mẫu chạy đánh giá: {len(eval_items)}")
    print("=" * 76)

    for idx, item in enumerate(eval_items):
        item_id = str(item["id"])
        category = str(item.get("category", "answerable"))
        query_type = resolve_query_type(item)
        question = str(item["question"])
        raw_history = item.get("history") or []
        history = [
            ChatHistoryMessage(role=msg["role"], content=msg["content"])
            for msg in raw_history
        ]
        keyword_groups = resolve_keyword_groups(item)
        expected_groups: list[list[str]] = item.get("expected_source_groups") or []
        expect_empty = bool(
            item.get("expect_empty_sources", category in EMPTY_SOURCE_CATEGORIES)
        )

        bucket = category_buckets.setdefault(
            category,
            {
                "total": 0,
                "passed": 0,
                "context_hits": 0,
                "errors": 0,
                "precisions": [],
                "latencies_ms": [],
            },
        )
        bucket["total"] += 1

        if expect_empty:
            empty_source_total += 1
        else:
            retrieval_total += 1

        is_multi_doc_case = (
            not expect_empty
            and (query_type == "complex" or category == "comparison" or len(expected_groups) > 1)
        )
        if is_multi_doc_case:
            comparison_total += 1

        start_time = time.perf_counter()
        err_msg: str | None = None
        returned_filenames: list[str] = []
        answer_text = ""
        answer_matched = False
        context_matched = False
        coverage_matched: bool | None = None
        missing_answer_groups: list[list[str]] = []
        missing_context_groups: list[list[str]] = []
        precision = 0.0

        try:
            response = rag_generator.answer_question(
                question=question,
                top_k=top_k,
                history=history,
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            all_latencies.append(elapsed_ms)
            bucket["latencies_ms"].append(elapsed_ms)

            if expect_empty:
                empty_guard_latencies.append(elapsed_ms)
            elif query_type == "complex":
                complex_latencies.append(elapsed_ms)
            else:
                single_latencies.append(elapsed_ms)

            answer_text = response.answer
            returned_filenames = [source.filename for source in response.sources]
            precision = compute_citation_precision(
                returned_filenames=returned_filenames,
                expected_source_groups=expected_groups,
                expect_empty_sources=expect_empty,
            )
            citation_precisions.append(precision)
            bucket["precisions"].append(precision)

            if expect_empty:
                passed = len(returned_filenames) == 0
                if passed:
                    empty_source_hits += 1
                    bucket["passed"] += 1
                status_label = (
                    "PASS (sources=[])"
                    if passed
                    else f"FAIL (got {len(returned_filenames)} sources)"
                )
            else:
                retrieval_precisions.append(precision)
                answer_matched, missing_answer_groups = match_keyword_groups(
                    response.answer,
                    keyword_groups,
                )
                context_text = " ".join(
                    [response.answer, *(source.content for source in response.sources)]
                )
                context_matched, missing_context_groups = match_keyword_groups(
                    context_text,
                    keyword_groups,
                )
                if answer_matched:
                    answer_hits += 1
                    bucket["passed"] += 1
                if context_matched:
                    context_hits += 1
                    bucket["context_hits"] += 1

                coverage_note = ""
                if is_multi_doc_case:
                    coverage_matched = compute_multi_doc_coverage(
                        returned_filenames,
                        expected_groups,
                    )
                    if coverage_matched:
                        comparison_hits += 1
                    coverage_note = f" | multi_doc={'OK' if coverage_matched else 'MISS'}"

                ctx_note = " | ctx=OK" if (not answer_matched and context_matched) else ""
                status_label = (
                    f"{'PASS' if answer_matched else 'MISS'}{ctx_note} "
                    f"| cite_prec={precision:.2f}{coverage_note}"
                )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            errors += 1
            bucket["errors"] += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            citation_precisions.append(0.0)
            bucket["precisions"].append(0.0)
            if not expect_empty:
                retrieval_precisions.append(0.0)
            missing_answer_groups = keyword_groups
            missing_context_groups = keyword_groups
            status_label = f"ERROR ({type(exc).__name__})"

        print(
            f"[{item_id}] ({category}/{query_type}) {status_label} "
            f"({elapsed_ms:.1f} ms | sources={len(returned_filenames)}) - {question}"
        )

        item_passed = err_msg is None and (
            (len(returned_filenames) == 0) if expect_empty else answer_matched
        )
        item_results.append(
            {
                "id": item_id,
                "category": category,
                "query_type": query_type,
                "expect_empty_sources": expect_empty,
                "question": question,
                "passed": item_passed,
                "answer_hit": (len(returned_filenames) == 0) if expect_empty else answer_matched,
                "context_hit": context_matched if not expect_empty else None,
                "citation_precision": round(precision, 4),
                "multi_doc_coverage": coverage_matched,
                "latency_ms": round(elapsed_ms, 2),
                "returned_filenames": returned_filenames,
                "expected_source_groups": expected_groups,
                "missing_answer_groups": missing_answer_groups,
                "missing_context_groups": missing_context_groups,
                "answer": answer_text,
                "error": err_msg,
            }
        )

        if delay > 0 and idx < len(eval_items) - 1:
            time.sleep(delay)

    total_evaluated = len(eval_items)
    overall_hits = answer_hits + empty_source_hits
    overall_accuracy_pct = round((overall_hits / total_evaluated * 100), 2) if total_evaluated else 0.0
    answer_hit_rate_pct = round((answer_hits / retrieval_total * 100), 2) if retrieval_total else 0.0
    context_hit_rate_pct = round((context_hits / retrieval_total * 100), 2) if retrieval_total else 0.0
    comparison_hit_rate_pct = (
        round((comparison_hits / comparison_total * 100), 2) if comparison_total else 0.0
    )
    empty_source_accuracy_pct = (
        round((empty_source_hits / empty_source_total * 100), 2) if empty_source_total else 0.0
    )
    citation_precision_all_pct = (
        round((sum(citation_precisions) / len(citation_precisions) * 100), 2)
        if citation_precisions
        else 0.0
    )
    citation_precision_retrieval_pct = (
        round((sum(retrieval_precisions) / len(retrieval_precisions) * 100), 2)
        if retrieval_precisions
        else 0.0
    )

    overall_latency = compute_latency_stats(all_latencies)
    single_latency = compute_latency_stats(single_latencies)
    complex_latency = compute_latency_stats(complex_latencies)
    empty_guard_latency = compute_latency_stats(empty_guard_latencies)

    by_category: dict[str, dict[str, Any]] = {}
    for cat_name, b in category_buckets.items():
        cat_total = b["total"]
        cat_precs = b["precisions"]
        cat_lats = b["latencies_ms"]
        by_category[cat_name] = {
            "total": cat_total,
            "passed": b["passed"],
            "pass_rate_pct": round((b["passed"] / cat_total * 100), 2) if cat_total else 0.0,
            "context_hits": b["context_hits"] if cat_name not in EMPTY_SOURCE_CATEGORIES else None,
            "errors": b["errors"],
            "avg_citation_precision_pct": (
                round((sum(cat_precs) / len(cat_precs) * 100), 2) if cat_precs else 0.0
            ),
            "avg_latency_ms": round(sum(cat_lats) / len(cat_lats), 2) if cat_lats else 0.0,
        }

    print("\n--- TỔNG HỢP KẾT QUẢ ADAPTIVE RAG ---")
    print(f"Overall Accuracy (A3):         {overall_hits}/{total_evaluated} ({overall_accuracy_pct:.2f}%)")
    print(f"Answer Hit-Rate (RAG):         {answer_hits}/{retrieval_total} ({answer_hit_rate_pct:.2f}%)")
    print(f"Context Hit-Rate (Chẩn đoán):  {context_hits}/{retrieval_total} ({context_hit_rate_pct:.2f}%)")
    print(f"Multi-Doc Comparison:          {comparison_hits}/{comparison_total} ({comparison_hit_rate_pct:.2f}%)")
    print(f"Empty-Source Accuracy:         {empty_source_hits}/{empty_source_total} ({empty_source_accuracy_pct:.2f}%)")
    print(
        f"Citation Precision (A4):       all={citation_precision_all_pct:.2f}% | "
        f"retrieval={citation_precision_retrieval_pct:.2f}%"
    )
    print(
        f"Độ trễ đơn ý (A2a <= 12s):     avg={single_latency['avg_ms']:.1f} ms | "
        f"p95={single_latency['p95_ms']:.1f} ms (n={single_latency['count']})"
    )
    print(
        f"Độ trễ phức hợp (A2b <= 30s):  avg={complex_latency['avg_ms']:.1f} ms | "
        f"p95={complex_latency['p95_ms']:.1f} ms (n={complex_latency['count']})"
    )
    print(f"Số lỗi runtime:                {errors}")

    return {
        "dataset": str(dataset_path),
        "top_k": top_k,
        "total_dataset_items": len(all_items),
        "evaluated_count": total_evaluated,
        "errors": errors,
        "overall_hits": overall_hits,
        "overall_accuracy_pct": overall_accuracy_pct,
        "retrieval_total": retrieval_total,
        "answer_hits": answer_hits,
        "answer_hit_rate_pct": answer_hit_rate_pct,
        "context_hits": context_hits,
        "context_hit_rate_pct": context_hit_rate_pct,
        "comparison_total": comparison_total,
        "comparison_hits": comparison_hits,
        "comparison_hit_rate_pct": comparison_hit_rate_pct,
        "empty_source_total": empty_source_total,
        "empty_source_hits": empty_source_hits,
        "empty_source_accuracy_pct": empty_source_accuracy_pct,
        "citation_precision_all_pct": citation_precision_all_pct,
        "citation_precision_retrieval_pct": citation_precision_retrieval_pct,
        "latency": {
            "overall": overall_latency,
            "single_intent": single_latency,
            "complex": complex_latency,
            "empty_source_guard": empty_guard_latency,
        },
        "by_category": by_category,
        "items": item_results,
    }


def build_metric_checks(
    retrieval_report: dict[str, Any] | None,
    rag_report: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Đối chiếu kết quả đo được với các ngưỡng cam kết A1, A2a, A2b, A3, A4."""
    checks: list[dict[str, Any]] = []

    a1_avg = retrieval_report["latency"]["avg_ms"] if retrieval_report else None
    a1_count = retrieval_report["latency"]["count"] if retrieval_report else 0
    checks.append(
        {
            "code": "A1",
            "name": "Thời gian truy xuất Vector trung bình",
            "threshold": "<= 2000 ms (2.0 s)",
            "measured": f"{a1_avg:.1f} ms" if (a1_avg is not None and a1_count > 0) else "N/A",
            "passed": (a1_avg <= 2000.0) if (a1_avg is not None and a1_count > 0) else None,
        }
    )

    single_lat = rag_report["latency"]["single_intent"] if rag_report else None
    checks.append(
        {
            "code": "A2a",
            "name": "Thời gian phản hồi câu hỏi đơn ý trung bình",
            "threshold": "<= 12000 ms (12.0 s)",
            "measured": (
                f"{single_lat['avg_ms']:.1f} ms (n={single_lat['count']})"
                if (single_lat and single_lat["count"] > 0)
                else "N/A"
            ),
            "passed": (single_lat["avg_ms"] <= 12000.0)
            if (single_lat and single_lat["count"] > 0)
            else None,
        }
    )

    complex_lat = rag_report["latency"]["complex"] if rag_report else None
    checks.append(
        {
            "code": "A2b",
            "name": "Thời gian phản hồi câu hỏi phức hợp trung bình",
            "threshold": "<= 30000 ms (30.0 s)",
            "measured": (
                f"{complex_lat['avg_ms']:.1f} ms (n={complex_lat['count']})"
                if (complex_lat and complex_lat["count"] > 0)
                else "N/A"
            ),
            "passed": (complex_lat["avg_ms"] <= 30000.0)
            if (complex_lat and complex_lat["count"] > 0)
            else None,
        }
    )

    a3_val = rag_report["overall_accuracy_pct"] if rag_report else None
    a3_count = rag_report["evaluated_count"] if rag_report else 0
    checks.append(
        {
            "code": "A3",
            "name": "Độ chính xác câu trả lời trên bộ câu hỏi mẫu",
            "threshold": ">= 80.0%",
            "measured": (
                f"{a3_val:.2f}% ({rag_report['overall_hits']}/{a3_count})"
                if (rag_report and a3_count > 0 and a3_val is not None)
                else "N/A"
            ),
            "passed": (a3_val >= 80.0) if (a3_val is not None and a3_count > 0) else None,
        }
    )

    a4_val = rag_report["citation_precision_all_pct"] if rag_report else None
    checks.append(
        {
            "code": "A4",
            "name": "Độ chính xác trích dẫn nguồn (Citation Precision)",
            "threshold": ">= 80.0%",
            "measured": f"{a4_val:.2f}%" if (rag_report and a3_count > 0 and a4_val is not None) else "N/A",
            "passed": (a4_val >= 80.0) if (a4_val is not None and a3_count > 0) else None,
        }
    )

    return checks


def render_markdown_report(report: dict[str, Any]) -> str:
    """Tạo báo cáo Markdown kèm Bảng 5.12 và phân tích các mẫu chưa đạt để lưu evidence."""
    meta = report.get("metadata", {})
    checks = report.get("metric_checks", [])
    retrieval = report.get("retrieval")
    rag = report.get("rag")

    lines: list[str] = [
        "# BÁO CÁO ĐÁNH GIÁ CHATBOT AI (ADAPTIVE RAG)",
        "",
        "## 1. Thông tin phiên chạy",
        "",
        f"- **Thời điểm (UTC):** `{meta.get('timestamp_utc', 'unknown')}`",
        f"- **Commit SHA:** `{meta.get('git_commit', 'unknown')}`",
        f"- **Dataset:** `{meta.get('dataset', '')}`",
        f"- **Top-K:** `{meta.get('top_k', '')}`",
        f"- **Chat model:** `{meta.get('chat_model', '')}`",
        f"- **Embedding model:** `{meta.get('embedding_model', '')}`",
        f"- **Collection Qdrant:** `{meta.get('qdrant_collection', '')}` (points: `{meta.get('qdrant_points_count')}`)",
        "",
        "## 2. Đối chiếu Metric Cam kết (Bảng 5.12)",
        "",
        "| Mã Metric | Chỉ số đánh giá | Ngưỡng cam kết | Kết quả đo thực tế | Trạng thái |",
        "| :---: | :--- | :--- | :--- | :---: |",
    ]

    for chk in checks:
        passed = chk.get("passed")
        status_str = "Đạt" if passed is True else ("Chưa đạt" if passed is False else "Chưa đo")
        lines.append(
            f"| `{chk['code']}` | {chk['name']} | {chk['threshold']} | {chk['measured']} | {status_str} |"
        )

    if retrieval:
        r_lat = retrieval["latency"]
        lines.extend(
            [
                "",
                "## 3. Kết quả tầng truy xuất Vector (Retrieval)",
                "",
                f"- **Hit-Rate@{retrieval['top_k']}:** `{retrieval['hits']}/{retrieval['evaluated_count']}` (`{retrieval['hit_rate_pct']:.2f}%`)",
                f"- **Độ trễ (ms):** avg `{r_lat['avg_ms']}` | p50 `{r_lat['p50_ms']}` | p95 `{r_lat['p95_ms']}` | max `{r_lat['max_ms']}`",
                f"- **Số lỗi runtime:** `{retrieval['errors']}`",
            ]
        )

    if rag:
        lat_map = rag["latency"]
        lines.extend(
            [
                "",
                "## 4. Kết quả toàn trình Adaptive RAG",
                "",
                f"- **Overall Accuracy (A3):** `{rag['overall_hits']}/{rag['evaluated_count']}` (`{rag['overall_accuracy_pct']:.2f}%`)",
                f"- **Answer Hit-Rate (câu hỏi cần RAG):** `{rag['answer_hits']}/{rag['retrieval_total']}` (`{rag['answer_hit_rate_pct']:.2f}%`)",
                f"- **Context Hit-Rate (chẩn đoán tầng truy xuất):** `{rag['context_hits']}/{rag['retrieval_total']}` (`{rag['context_hit_rate_pct']:.2f}%`)",
                f"- **Multi-Doc Comparison Coverage:** `{rag['comparison_hits']}/{rag['comparison_total']}` (`{rag['comparison_hit_rate_pct']:.2f}%`)",
                f"- **Empty-Source Guard Accuracy:** `{rag['empty_source_hits']}/{rag['empty_source_total']}` (`{rag['empty_source_accuracy_pct']:.2f}%`)",
                f"- **Citation Precision (A4):** toàn bộ `{rag['citation_precision_all_pct']:.2f}%` | câu RAG `{rag['citation_precision_retrieval_pct']:.2f}%`",
                f"- **Số lỗi runtime:** `{rag['errors']}`",
                "",
                "### Phân tích độ trễ theo nhóm truy vấn",
                "",
                "| Nhóm truy vấn | Số mẫu | Trung bình (ms) | P50 (ms) | P95 (ms) | Max (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for bucket_key, bucket_label in [
            ("single_intent", "Đơn ý (A2a)"),
            ("complex", "Phức hợp / So sánh (A2b)"),
            ("empty_source_guard", "Ngoài phạm vi / Chào hỏi"),
            ("overall", "Toàn bộ"),
        ]:
            b_lat = lat_map[bucket_key]
            lines.append(
                f"| {bucket_label} | {b_lat['count']} | {b_lat['avg_ms']} | {b_lat['p50_ms']} | {b_lat['p95_ms']} | {b_lat['max_ms']} |"
            )

        lines.extend(
            [
                "",
                "### Phân tích theo nhóm câu hỏi (Category)",
                "",
                "| Category | Tổng | Đạt | Tỷ lệ đạt (%) | Cite Prec TB (%) | Độ trễ TB (ms) | Lỗi |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for cat_name, cat_stats in rag["by_category"].items():
            lines.append(
                f"| `{cat_name}` | {cat_stats['total']} | {cat_stats['passed']} | "
                f"{cat_stats['pass_rate_pct']:.2f}% | {cat_stats['avg_citation_precision_pct']:.2f}% | "
                f"{cat_stats['avg_latency_ms']:.1f} | {cat_stats['errors']} |"
            )

        failed_items = [item for item in rag["items"] if not item["passed"] or item["error"]]
        lines.extend(["", "## 5. Chi tiết các mẫu chưa đạt / lỗi", ""])
        if not failed_items:
            lines.append("Tất cả các mẫu trong phiên đánh giá đều đạt.")
        else:
            for item in failed_items:
                preview = " ".join((item.get("answer") or "").split())[:220]
                lines.append(
                    f"- **`[{item['id']}]` ({item['category']}/{item['query_type']}):** {item['question']}"
                )
                if item.get("error"):
                    lines.append(f"  - Lỗi: `{item['error']}`")
                else:
                    lines.append(
                        f"  - Cite Precision: `{item['citation_precision']}` | Nguồn trả về: `{item['returned_filenames']}`"
                    )
                    if item.get("missing_answer_groups"):
                        lines.append(f"  - Thiếu nhóm từ khóa ở answer: `{item['missing_answer_groups']}`")
                    if item.get("context_hit") is True:
                        lines.append("  - Ghi chú chẩn đoán: Context có đủ từ khóa nhưng Answer chưa nêu đầy đủ.")
                    if preview:
                        lines.append(f"  - Trích câu trả lời: {preview}")

    return "\n".join(lines) + "\n"


def _write_text_report(path: Path, content: str) -> None:
    """Ghi báo cáo ra đĩa với UTF-8 và tự tạo thư mục cha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy bộ đánh giá cho Adaptive RAG / Retrieval")
    parser.add_argument(
        "--dataset",
        type=str,
        default="eval/dataset.json",
        help="Đường dẫn tới file dataset.json",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Giá trị K khi truy xuất")
    parser.add_argument(
        "--mode",
        choices=["rag", "retrieval", "both"],
        default="rag",
        help="Chế độ đánh giá: 'rag', 'retrieval', hoặc 'both'",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Thời gian nghỉ (giây) giữa các câu hỏi để tránh rate-limit Gemini Free Tier",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Giới hạn số mẫu chạy thử (mặc định chạy toàn bộ)",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help="Danh sách category muốn lọc, phân tách bởi dấu phẩy (vd: answerable,comparison)",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Đường dẫn file JSON xuất kết quả chi tiết",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=None,
        help="Đường dẫn file Markdown xuất báo cáo Bảng 5.12",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    category_filter = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if args.categories
        else None
    )

    retrieval_report: dict[str, Any] | None = None
    rag_report: dict[str, Any] | None = None

    if args.mode in {"retrieval", "both"}:
        retrieval_report = evaluate_retrieval(
            dataset_path,
            top_k=args.top_k,
            delay=args.delay,
            limit=args.limit,
            categories=category_filter,
        )

    if args.mode in {"rag", "both"}:
        rag_report = evaluate_rag(
            dataset_path,
            top_k=args.top_k,
            delay=args.delay,
            limit=args.limit,
            categories=category_filter,
        )

    metric_checks = build_metric_checks(retrieval_report, rag_report)
    combined_report: dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_commit": _get_git_commit_sha(),
            "dataset": str(dataset_path),
            "top_k": args.top_k,
            "mode": args.mode,
            "chat_model": settings.CHAT_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL,
            "qdrant_collection": settings.QDRANT_COLLECTION,
            "qdrant_points_count": _get_collection_points_count(),
        },
        "metric_checks": metric_checks,
        "retrieval": retrieval_report,
        "rag": rag_report,
    }

    print("\n--- ĐỐI CHIẾU NGƯỠNG CAM KẾT (A1–A4) ---")
    for chk in metric_checks:
        passed = chk["passed"]
        badge = "PASS" if passed is True else ("FAIL" if passed is False else "SKIP")
        print(f"[{badge}] {chk['code']} ({chk['threshold']}): {chk['measured']}")

    if args.output_json:
        _write_text_report(
            Path(args.output_json),
            json.dumps(combined_report, ensure_ascii=False, indent=2),
        )
        print(f"Đã lưu báo cáo JSON tại: {args.output_json}")

    if args.output_md:
        _write_text_report(Path(args.output_md), render_markdown_report(combined_report))
        print(f"Đã lưu báo cáo Markdown tại: {args.output_md}")


if __name__ == "__main__":
    main()
