import json
import sys
from pathlib import Path
from unittest.mock import patch

from app.schemas.request import ChatHistoryMessage, ChatRequest
from app.schemas.response import ChatResponse, RetrievedChunk, SourceCitation
from eval import run_eval

DATASET_PATH = Path(__file__).resolve().parent.parent / "eval" / "dataset.json"
VALID_CATEGORIES = frozenset(
    {
        "answerable",
        "multi_turn",
        "comparison",
        "unanswerable",
        "no_retrieval",
        "non_academic",
    }
)


def test_eval_dataset_integrity_and_schema():
    """Bộ eval/dataset.json phải có ít nhất 60 mẫu, ID duy nhất và đúng schema cho mọi category."""
    items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert len(items) >= 60

    seen_ids: set[str] = set()
    for item in items:
        item_id = item["id"]
        assert item_id not in seen_ids
        seen_ids.add(item_id)

        category = item["category"]
        assert category in VALID_CATEGORIES
        assert item["query_type"] in {"single", "complex"}

        # Mọi câu hỏi phải hợp lệ với ChatRequest hiện hành (<= 2000 ký tự, không rỗng)
        raw_history = item.get("history") or []
        history = [ChatHistoryMessage(**msg) for msg in raw_history]
        ChatRequest(question=item["question"], history=history)

        if category in run_eval.EMPTY_SOURCE_CATEGORIES:
            assert item.get("expect_empty_sources") is True
        else:
            assert item.get("expect_empty_sources", False) is False
            assert len(item.get("expected_keyword_groups") or []) >= 1
            for group in item["expected_keyword_groups"]:
                assert len(group) >= 1
            assert len(item.get("expected_source_groups") or []) >= 1
            for src_group in item["expected_source_groups"]:
                assert len(src_group) >= 1


def test_keyword_matching_and_latency_helpers():
    """Kiểm tra đối chiếu nhóm từ khóa tiếng Việt không dấu, citation precision và phân vị độ trễ."""
    item_new = {"expected_keyword_groups": [["0.8", "0,8"], ["3 lan", "ba lan"]]}
    assert run_eval.resolve_keyword_groups(item_new) == [["0.8", "0,8"], ["3 lan", "ba lan"]]

    item_legacy = {"expected_keywords": ["14 tín chỉ", "24 tín chỉ"]}
    assert run_eval.resolve_keyword_groups(item_legacy) == [["14 tín chỉ"], ["24 tín chỉ"]]

    matched, missing = run_eval.match_keyword_groups(
        "Điểm trung bình dưới 0,8 và bị cảnh báo 3 lần liên tiếp.",
        item_new["expected_keyword_groups"],
    )
    assert matched is True
    assert missing == []

    matched_fail, missing_fail = run_eval.match_keyword_groups(
        "Điểm trung bình dưới 0,8.",
        item_new["expected_keyword_groups"],
    )
    assert matched_fail is False
    assert missing_fail == [["3 lan", "ba lan"]]

    assert run_eval.compute_citation_precision([], [], expect_empty_sources=True) == 1.0
    assert run_eval.compute_citation_precision(["a.pdf"], [], expect_empty_sources=True) == 0.0
    assert (
        run_eval.compute_citation_precision(
            ["CTDT_ATTT_TuK2026.pdf", "Other.pdf"],
            [["attt"]],
            expect_empty_sources=False,
        )
        == 0.5
    )
    assert run_eval.compute_multi_doc_coverage(
        ["CTDT_CNTT_ChuaRoHe_TuK2026.pdf", "CTDT_CNTT_VietNhat_TuK2026_QD3136.pdf"],
        [["ctdt_cntt_chuarohe"], ["vietnhat", "qd3136"]],
    )

    stats = run_eval.compute_latency_stats([100.0, 200.0, 300.0, 400.0])
    assert stats["count"] == 4
    assert stats["avg_ms"] == 250.0
    assert stats["p50_ms"] == 250.0
    assert stats["max_ms"] == 400.0
    assert run_eval.compute_latency_stats([])["count"] == 0


def test_evaluate_rag_separates_answer_vs_context_and_handles_errors(tmp_path):
    """evaluate_rag phải tách answer_hit khỏi context_hit, tách A2a/A2b và chịu lỗi từng câu."""
    sample_dataset = tmp_path / "mini_dataset.json"
    sample_dataset.write_text(
        json.dumps(
            [
                {
                    "id": "s1",
                    "category": "answerable",
                    "query_type": "single",
                    "question": "Tối thiểu và tối đa tín chỉ?",
                    "expected_keyword_groups": [["10"], ["28"]],
                    "expected_source_groups": [["qd3116"]],
                },
                {
                    "id": "s2",
                    "category": "comparison",
                    "query_type": "complex",
                    "question": "So sánh CNTT chuẩn và Việt Nhật?",
                    "expected_keyword_groups": [["150"], ["160"]],
                    "expected_source_groups": [["cntt_chuarohe"], ["vietnhat"]],
                },
                {
                    "id": "s3",
                    "category": "unanswerable",
                    "query_type": "single",
                    "question": "Hỗ trợ vé máy bay miễn phí?",
                    "expected_keyword_groups": [],
                    "expect_empty_sources": True,
                },
                {
                    "id": "s4",
                    "category": "answerable",
                    "query_type": "single",
                    "question": "Câu hỏi gây lỗi API",
                    "expected_keyword_groups": [["15"]],
                    "expected_source_groups": [["kkht"]],
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    responses = [
        # s1: context có cả 10 và 28, nhưng answer chỉ nói 10 => answer_hit=False, context_hit=True
        ChatResponse(
            question="Tối thiểu và tối đa tín chỉ?",
            answer="Sinh viên đăng ký tối thiểu 10 tín chỉ.",
            sources=[
                SourceCitation(
                    document_id="doc-1",
                    filename="QD3116_Quy_che.pdf",
                    score=0.9,
                    content="Tối thiểu 10 tín chỉ và tối đa 28 tín chỉ.",
                )
            ],
        ),
        # s2: trả lời đúng cả 150 & 160 kèm 2 nguồn khớp
        ChatResponse(
            question="So sánh CNTT chuẩn và Việt Nhật?",
            answer="CNTT chuẩn 150 tín chỉ còn Việt Nhật 160 tín chỉ.",
            sources=[
                SourceCitation(
                    document_id="doc-2",
                    filename="CTDT_CNTT_ChuaRoHe_TuK2026.pdf",
                    score=0.91,
                    content="Khối lượng 150 TC.",
                ),
                SourceCitation(
                    document_id="doc-3",
                    filename="CTDT_CNTT_VietNhat_TuK2026.pdf",
                    score=0.89,
                    content="Khối lượng 160 TC.",
                ),
            ],
        ),
        # s3: unanswerable trả sources=[]
        ChatResponse(
            question="Hỗ trợ vé máy bay miễn phí?",
            answer="Hệ thống không tìm thấy thông tin.",
            sources=[],
        ),
    ]

    def fake_answer(question: str, **_kwargs):
        if "lỗi API" in question:
            raise RuntimeError("Transient 500")
        return responses.pop(0)

    with patch.object(run_eval.rag_generator, "answer_question", side_effect=fake_answer):
        result = run_eval.evaluate_rag(sample_dataset, top_k=5)

    assert result["evaluated_count"] == 4
    assert result["errors"] == 1
    assert result["retrieval_total"] == 3
    assert result["answer_hits"] == 1
    assert result["context_hits"] == 2
    assert result["empty_source_hits"] == 1
    assert result["overall_hits"] == 2
    assert result["comparison_hits"] == 1
    assert result["latency"]["single_intent"]["count"] == 1
    assert result["latency"]["complex"]["count"] == 1
    assert result["latency"]["empty_source_guard"]["count"] == 1
    assert result["items"][0]["answer_hit"] is False
    assert result["items"][0]["context_hit"] is True
    assert result["items"][3]["error"] == "RuntimeError: Transient 500"
    assert result["items"][3]["passed"] is False


def test_evaluate_cli_both_mode_writes_json_and_markdown(tmp_path, monkeypatch):
    """CLI mode='both' chạy retrieval + rag và xuất đủ báo cáo JSON và Markdown Bảng 5.12."""
    mini_dataset = tmp_path / "dataset.json"
    mini_dataset.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "category": "answerable",
                    "query_type": "single",
                    "question": "Thời gian đào tạo Kỹ sư tài năng?",
                    "expected_keyword_groups": [["5 nam", "05 nam"]],
                    "expected_source_groups": [["kysutainang", "ky su tai nang"]],
                },
                {
                    "id": "q2",
                    "category": "comparison",
                    "query_type": "complex",
                    "question": "So sánh ATTT và KTDL?",
                    "expected_keyword_groups": [["150"]],
                    "expected_source_groups": [["attt"], ["ktdl"]],
                },
                {
                    "id": "q3",
                    "category": "no_retrieval",
                    "query_type": "single",
                    "question": "Xin chào!",
                    "expected_keyword_groups": [],
                    "expect_empty_sources": True,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "reports" / "eval.json"
    out_md = tmp_path / "reports" / "eval.md"

    def fake_retrieve(query: str, **_kwargs):
        return [
            RetrievedChunk(
                id="p1",
                content="Thời gian đào tạo 05 năm, khối lượng 150 TC.",
                score=0.92,
                filename="CTDT_CNTT_KySuTaiNang_Ban2026.pdf",
            )
        ]

    def fake_answer(question: str, **_kwargs):
        if "Xin chào" in question:
            return ChatResponse(question=question, answer="Xin chào bạn!", sources=[])
        if "Kỹ sư tài năng" in question:
            return ChatResponse(
                question=question,
                answer="Chương trình Kỹ sư tài năng có thời gian đào tạo 05 năm.",
                sources=[
                    SourceCitation(
                        document_id="d3",
                        filename="CTDT_CNTT_KySuTaiNang_Ban2026.pdf",
                        score=0.87,
                        content="05 năm.",
                    ),
                ],
            )
        return ChatResponse(
            question=question,
            answer="Cả hai chương trình đều có khối lượng 150 tín chỉ.",
            sources=[
                SourceCitation(
                    document_id="d1",
                    filename="CTDT_ATTT_ChuaRoHe_TuK2026.pdf",
                    score=0.9,
                    content="150 TC.",
                ),
                SourceCitation(
                    document_id="d2",
                    filename="CTDT_KTDL_ChuaRoHe_TuK2026.pdf",
                    score=0.88,
                    content="150 TC.",
                ),
            ],
        )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_eval.py",
            "--dataset",
            str(mini_dataset),
            "--mode",
            "both",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ],
    )

    with (
        patch.object(run_eval.vector_retriever, "retrieve", side_effect=fake_retrieve),
        patch.object(run_eval.rag_generator, "answer_question", side_effect=fake_answer),
        patch.object(run_eval, "_get_collection_points_count", return_value=2880),
        patch.object(run_eval, "_get_git_commit_sha", return_value="abc1234"),
    ):
        run_eval.main()

    assert out_json.exists()
    assert out_md.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["metadata"]["git_commit"] == "abc1234"
    assert report["metadata"]["qdrant_points_count"] == 2880
    assert report["retrieval"]["hit_rate_pct"] == 100.0
    assert report["rag"]["overall_accuracy_pct"] == 100.0
    assert [chk["code"] for chk in report["metric_checks"]] == ["A1", "A2a", "A2b", "A3", "A4"]
    assert all(chk["passed"] is True for chk in report["metric_checks"])

    md_text = out_md.read_text(encoding="utf-8")
    assert "Bảng 5.12" in md_text
    assert "`abc1234`" in md_text
    assert "100.00%" in md_text
