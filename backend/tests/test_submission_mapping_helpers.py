from types import SimpleNamespace

from app.models import Answer, Grade, Question, Rubric
from app.services.platform import SubmissionService


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def json(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls += 1
        return self.payload

    async def json_with_telemetry(self, *args, **kwargs):  # noqa: ANN002, ANN003
        self.calls += 1
        return self.payload, {
            "model": "fake-llm",
            "latency_ms": 12,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "response_length": 20,
            "retries": 0,
        }


class _NullStage:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def complete(self, **kwargs):  # noqa: ANN003
        return None

    async def fail(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None


class NullMonitor:
    async def get_or_create_pipeline(self, db, submission_id, assessment_id):  # noqa: ANN001
        return SimpleNamespace(id=1)

    def stage(self, db, pipeline_run_id, stage, **kwargs):  # noqa: ANN001, ANN003
        return _NullStage()

    async def fail_pipeline(self, db, pipeline_run_id, message):  # noqa: ANN001
        return None

    async def complete_pipeline(self, db, pipeline_run_id, **kwargs):  # noqa: ANN001, ANN003
        return None


class FakeScalarResult:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class FakeDB:
    def __init__(self, scalar_rows):
        self.scalar_rows = list(scalar_rows)
        self.added = []
        self.committed = False

    async def scalars(self, query):  # noqa: ANN001
        return FakeScalarResult(self.scalar_rows.pop(0))

    async def scalar(self, query):  # noqa: ANN001
        return self.scalar_rows.pop(0)

    async def execute(self, query):  # noqa: ANN001
        return None

    def add(self, row):  # noqa: ANN001
        self.added.append(row)

    async def flush(self):
        for index, row in enumerate(self.added, start=1):
            if getattr(row, "id", None) is None:
                row.id = index

    async def commit(self):
        self.committed = True

    async def rollback(self):
        return None

    async def refresh(self, row):  # noqa: ANN001
        return None


def _page(page: int, text: str):
    return SimpleNamespace(page=page, text=text, confidence=0.91, blocks=[], preprocessing="thresholded")


def _question(question_id: int, number: str, text: str, marks: float = 1.0):
    return SimpleNamespace(id=question_id, number=number, text=text, marks=marks, order_index=question_id)


def test_normalize_answer_text_preserves_line_order() -> None:
    service = SubmissionService()

    normalized = service._normalize_answer_text(" 1. First   line \n\n second    line ")

    assert normalized == "1. First line\nsecond line"


def test_extract_candidate_segments_uses_question_anchors() -> None:
    service = SubmissionService()
    text = "Q1. Photosynthesis happens in leaves.\nIt uses sunlight.\nQ2. Respiration uses oxygen."

    snippets = service._extract_candidate_segments(text, ["1", "2"])

    assert snippets[0]["question_number"] == "1"
    assert "Photosynthesis" in snippets[0]["text"]
    assert snippets[1]["question_number"] == "2"
    assert "Respiration" in snippets[1]["text"]


def test_chunk_questions_respects_batch_size() -> None:
    service = SubmissionService()
    questions = [SimpleNamespace(id=index, number=str(index)) for index in range(1, 7)]

    batches = service._chunk_questions(questions, 2)

    assert [len(batch) for batch in batches] == [2, 2, 2]


def test_bounded_mapping_confidence_clamps_empty_answer_to_low_confidence() -> None:
    service = SubmissionService()

    confidence = service._bounded_mapping_confidence(0.98, "")

    assert confidence <= 0.1


def test_regex_map_answers_uses_numbered_blocks_before_llm() -> None:
    service = SubmissionService()
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
    ]
    pages = [
        {
            "page": 1,
            "text": "1. Photosynthesis uses sunlight to make food.\n2. Respiration releases energy from food.",
            "confidence": 0.91,
            "blocks": [],
            "preprocessing": "thresholded",
        }
    ]

    result = service._regex_map_answers(questions, pages)

    assert "sunlight" in result[1]["answer_text"]
    assert result[1]["confidence"] >= 0.95
    assert result[1]["page_numbers"] == [1]


def test_serialize_submission_detail_includes_review_evidence() -> None:
    service = SubmissionService()
    question = SimpleNamespace(id=7, number="QSA-1", order_index=1, text="Explain the function of cell wall.")
    answer = SimpleNamespace(
        id=5,
        submission_id=3,
        question_id=7,
        raw_answer_text="suppost & rigidlity",
        answer_text="support and rigidity",
        confidence=0.92,
        page_numbers=[1],
        match_tier="answer_block",
        mapping_reason="matched via answer block display_number=1",
        question=question,
    )
    submission = SimpleNamespace(
        id=3,
        assessment_id=2,
        student_name="Student",
        student_identifier=None,
        language="en",
        detected_language="en",
        original_file_path="/tmp/submission.pdf",
        original_filename="submission.pdf",
        status="teacher_review",
        extracted_text="support and rigidity",
        created_at="2026-06-30T00:00:00",
        assessment=SimpleNamespace(questions=[question]),
        answers=[answer],
        grades=[],
        ocr_results=[
            SimpleNamespace(
                page_number=1,
                layout_json={
                    "processed_image_path": "/tmp/missing.png",
                    "answer_blocks": [
                        {
                            "display_number": "1",
                            "raw_anchor": "1)",
                            "page_numbers": [1],
                            "primary_page_number": 1,
                            "confidence": 0.92,
                            "line_range": [2, 4],
                            "raw_text": "suppost & rigidlity",
                            "cleaned_text": "support and rigidity",
                            "cleanup_corrections": [{"original": "suppost", "corrected": "support"}],
                        }
                    ],
                    "blocks": [],
                },
            )
        ],
    )

    payload = service.serialize_submission_detail(submission)

    assert payload["answers"][0]["display_number"] == "1"
    assert payload["answers"][0]["review_evidence"]["anchor"] == "1)"
    assert payload["answers"][0]["review_evidence"]["raw_block_text"] == "suppost & rigidlity"
    assert payload["answers"][0]["review_evidence"]["cleaned_block_text"] == "support and rigidity"


def test_serialize_submission_detail_exposes_contamination_review_fields() -> None:
    service = SubmissionService()
    question = SimpleNamespace(id=7, number="QSA-1", order_index=1, text="Explain evaporation.")
    answer = SimpleNamespace(
        id=5,
        submission_id=3,
        question_id=7,
        raw_answer_text="Q5 Solid directly changes to Vapour",
        answer_text="The rate increases with temperature.",
        confidence=0.3,
        page_numbers=[1],
        match_tier="needs_review",
        mapping_reason="contaminated answer block contains inner anchor Q5",
        question=question,
    )
    submission = SimpleNamespace(
        id=3,
        assessment_id=2,
        student_name="Student",
        student_identifier=None,
        language="en",
        detected_language="en",
        original_file_path="/tmp/submission.pdf",
        original_filename="submission.pdf",
        status="teacher_review",
        extracted_text="",
        created_at="2026-06-30T00:00:00",
        assessment=SimpleNamespace(questions=[question]),
        answers=[answer],
        grades=[],
        ocr_results=[
            SimpleNamespace(
                page_number=1,
                layout_json={
                    "processed_image_path": "/tmp/missing.png",
                    "answer_blocks": [
                        {
                            "display_number": "1",
                            "raw_anchor": "6)",
                            "page_numbers": [1],
                            "primary_page_number": 1,
                            "confidence": 0.3,
                            "line_range": [2, 4],
                            "raw_text": "Q5 Solid directly changes to Vapour\nThe rate increases with temperature.",
                            "cleaned_text": "The rate increases with temperature.",
                            "needs_review": True,
                            "review_reason": "contaminated answer block contains inner anchor Q5",
                            "cleanup_reason": "",
                            "contamination_anchor": "Q5",
                        }
                    ],
                    "blocks": [],
                },
            )
        ],
    )

    payload = service.serialize_submission_detail(submission)

    assert payload["answers"][0]["match_tier"] == "needs_review"
    assert payload["answers"][0]["review_evidence"]["needs_review"] is True
    assert payload["answers"][0]["review_evidence"]["review_reason"] == "contaminated answer block contains inner anchor Q5"
    assert payload["answers"][0]["review_evidence"]["contamination_anchor"] == "Q5"


def test_cleanup_answer_blocks_preserves_numbers_and_option_labels() -> None:
    service = SubmissionService()

    cleaned = service._cleanup_answer_blocks(
        [
            {
                "display_number": "1",
                "raw_text": "1) B celloluose suppost",
                "answer_text": "1) B celloluose suppost",
            }
        ],
        {"cellulose", "support"},
        0.95,
    )

    assert cleaned[0]["cleaned_text"].startswith("1) B")
    assert "cellulose" in cleaned[0]["cleaned_text"]
    assert "support" in cleaned[0]["cleaned_text"]


def test_cleanup_answer_blocks_does_not_correct_common_valid_word_to_vocabulary_term() -> None:
    service = SubmissionService()

    cleaned = service._cleanup_answer_blocks(
        [{"display_number": "7", "raw_text": "plasma membrane is present in all cells", "answer_text": "plasma membrane is present in all cells"}],
        {"wall", "membrane", "cells"},
        0.95,
    )

    assert " all cells" in cleaned[0]["cleaned_text"]
    assert "wall cells" not in cleaned[0]["cleaned_text"]


def test_trim_contaminated_answer_block_removes_leaked_prefix() -> None:
    service = SubmissionService()

    cleaned = service._trim_contaminated_answer_blocks(
        [
            {
                "display_number": "6",
                "raw_text": "Q5 Solid directly changes to Vapour\nThe rate of evaporation increases in temperature and also increase in surface area.",
                "answer_text": "Q5 Solid directly changes to Vapour\nThe rate of evaporation increases in temperature and also increase in surface area.",
            }
        ]
    )

    assert cleaned[0]["answer_text"] == "The rate of evaporation increases in temperature and also increase in surface area."
    assert cleaned[0]["cleanup_reason"] == "trimmed leaked prefix before inner anchor Q5"
    assert cleaned[0]["needs_review"] is False


def test_trim_contaminated_answer_block_marks_ambiguous_content_for_review() -> None:
    service = SubmissionService()

    cleaned = service._trim_contaminated_answer_blocks(
        [
            {
                "display_number": "6",
                "raw_text": "The rate increases with temperature.\nQ5 Solid directly changes to Vapour\nIt also increases with surface area.",
                "answer_text": "The rate increases with temperature.\nQ5 Solid directly changes to Vapour\nIt also increases with surface area.",
            }
        ]
    )

    assert cleaned[0]["needs_review"] is True
    assert "inner anchor Q5" in cleaned[0]["review_reason"]


def test_reconcile_page_anchors_merges_missing_selected_variant_anchor_and_rejects_out_of_range() -> None:
    service = SubmissionService()
    page = SimpleNamespace(
        ocr_runs=[
            {
                "selected_variant": True,
                "preprocessing": "sharpened",
                "anchor_records": [
                    {"anchor": "1)", "display_number": "1", "page": 1, "line_index": 0, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "1) A"},
                    {"anchor": "2)", "display_number": "2", "page": 1, "line_index": 1, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "2) B"},
                    {"anchor": "3)", "display_number": "3", "page": 1, "line_index": 2, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "3) C"},
                    {"anchor": "4)", "display_number": "4", "page": 1, "line_index": 3, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "4) D"},
                    {"anchor": "5)", "display_number": "5", "page": 1, "line_index": 4, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "5) E"},
                    {"anchor": "6)", "display_number": "6", "page": 1, "line_index": 5, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "6) F"},
                    {"anchor": "8)", "display_number": "8", "page": 1, "line_index": 7, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "8) H"},
                    {"anchor": "9)", "display_number": "9", "page": 1, "line_index": 8, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "9) noise"},
                ],
            },
            {
                "selected_variant": False,
                "preprocessing": "original",
                "anchor_records": [
                    {"anchor": "7)", "display_number": "7", "page": 1, "line_index": 6, "bbox": [0, 0, 1, 1], "confidence": 0.88, "line_text": "7) descriptive answer"},
                ],
            },
        ],
        anchors=[],
        selected_variant_anchors=[],
        merged_anchors=[],
        repaired_anchors=[],
        rejected_anchors=[],
    )

    service._reconcile_page_anchors(page, [str(i) for i in range(1, 9)])

    merged = [anchor["display_number"] for anchor in page.merged_anchors]
    assert merged == [str(i) for i in range(1, 9)]
    assert any(anchor.get("display_number") == "9" for anchor in page.rejected_anchors)


def test_reconcile_page_anchors_repairs_d_to_missing_7() -> None:
    service = SubmissionService()
    page = SimpleNamespace(
        ocr_runs=[
            {
                "selected_variant": True,
                "preprocessing": "original",
                "anchor_records": [
                    {"anchor": "6)", "display_number": "6", "page": 1, "line_index": 5, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "6) answer six"},
                    {"anchor": "D)", "display_number": "", "candidate_type": "alpha_like", "page": 1, "line_index": 6, "bbox": [0, 0, 1, 1], "confidence": 0.86, "line_text": "D) descriptive answer text"},
                    {"anchor": "8)", "display_number": "8", "page": 1, "line_index": 7, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "8) answer eight"},
                ],
            }
        ],
        anchors=[],
        selected_variant_anchors=[],
        merged_anchors=[],
        repaired_anchors=[],
        rejected_anchors=[],
    )

    service._reconcile_page_anchors(page, [str(i) for i in range(1, 9)])

    assert any(anchor.get("display_number") == "7" for anchor in page.repaired_anchors)
    assert [anchor["display_number"] for anchor in page.merged_anchors][-3:] == ["6", "7", "8"]


def test_reconcile_page_anchors_repairs_93_to_missing_3_and_preserves_raw_anchor() -> None:
    service = SubmissionService()
    page = SimpleNamespace(
        ocr_runs=[
            {
                "selected_variant": True,
                "preprocessing": "original",
                "anchor_records": [
                    {"anchor": "2)", "display_number": "2", "candidate_type": "numeric", "page": 1, "line_index": 1, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "2) B) High energy particles escape first"},
                    {"anchor": "93)", "display_number": "93", "candidate_type": "numeric", "page": 1, "line_index": 2, "bbox": [0, 0, 1, 1], "confidence": 0.84, "line_text": "93) Diffusion is movement of particles"},
                    {"anchor": "4)", "display_number": "4", "candidate_type": "numeric", "page": 1, "line_index": 3, "bbox": [0, 0, 1, 1], "confidence": 0.9, "line_text": "4) Sublimation"},
                ],
            }
        ],
        anchors=[],
        selected_variant_anchors=[],
        merged_anchors=[],
        repaired_anchors=[],
        rejected_anchors=[],
    )

    service._reconcile_page_anchors(page, [str(i) for i in range(1, 8)])

    assert any(anchor.get("display_number") == "3" for anchor in page.repaired_anchors)
    repaired = next(anchor for anchor in page.repaired_anchors if anchor.get("display_number") == "3")
    assert repaired["raw_anchor"] == "93)"
    assert repaired["repaired_anchor"] == "3)"
    assert [anchor["display_number"] for anchor in page.merged_anchors] == ["2", "3", "4"]


def test_llm_fallback_fills_answer_when_regex_and_fuzzy_fail() -> None:
    service = SubmissionService(llm=FakeLLM({"answers": [{"question_id": 1, "question_number": "1", "answer_text": "Paris is the capital city.", "page_numbers": [1], "confidence": 0.75, "mapping_reason": "semantic match from OCR text"}]}))
    service.monitor = NullMonitor()
    questions = [_question(1, "1", "What is the capital of France?")]
    ocr = SimpleNamespace(pages=[_page(1, "Answer written by student: Paris is the capital city.")])

    import asyncio

    result, meta = asyncio.run(service._map_answers(questions, ocr, 10, "abc"))

    assert result[1]["answer_text"] == "Paris is the capital city."
    assert result[1]["match_tier"] == "llm"
    assert result[1]["mapping_reason"] == "semantic match from OCR text"
    assert meta["used"] is True


def test_llm_fallback_does_not_overwrite_high_confidence_numbered_match() -> None:
    fake_llm = FakeLLM({"answers": [{"question_id": 1, "question_number": "1", "answer_text": "Wrong replacement", "page_numbers": [1], "confidence": 0.9}]})
    service = SubmissionService(llm=fake_llm)
    service.monitor = NullMonitor()
    questions = [_question(1, "1", "Define photosynthesis.")]
    ocr = SimpleNamespace(pages=[_page(1, "1. Photosynthesis uses sunlight to make food.")])

    import asyncio

    result, _meta = asyncio.run(service._map_answers(questions, ocr, 10, "abc"))

    assert fake_llm.calls == 0
    assert "sunlight" in result[1]["answer_text"]
    assert result[1]["match_tier"] == "numbered"


def test_empty_llm_answer_gets_low_confidence() -> None:
    service = SubmissionService(llm=FakeLLM({"answers": [{"question_id": 1, "question_number": "1", "answer_text": "", "page_numbers": [], "confidence": 0.9, "mapping_reason": "not found"}]}))
    service.monitor = NullMonitor()
    questions = [_question(1, "1", "State Newton's first law.")]
    ocr = SimpleNamespace(pages=[_page(1, "Only rough work is visible.")])

    import asyncio

    result, _meta = asyncio.run(service._map_answers(questions, ocr, 10, "abc"))

    assert result[1]["answer_text"] == ""
    assert result[1]["confidence"] <= 0.10
    assert result[1]["match_tier"] == "missing"


def test_llm_fallback_maps_multi_page_text_to_correct_question() -> None:
    service = SubmissionService(llm=FakeLLM({"answers": [{"question_id": 2, "question_number": "2", "answer_text": "Evaporation is followed by condensation.", "page_numbers": [2], "confidence": 0.78, "mapping_reason": "multi-page semantic match"}]}))
    service.monitor = NullMonitor()
    questions = [_question(1, "1", "Define evaporation."), _question(2, "2", "Explain the water cycle.")]
    ocr = SimpleNamespace(pages=[_page(1, "Cover page and rough work."), _page(2, "Evaporation is followed by condensation.")])

    import asyncio

    result, _meta = asyncio.run(service._map_answers(questions, ocr, 10, "abc"))

    assert result[2]["answer_text"] == "Evaporation is followed by condensation."
    assert result[2]["page_numbers"] == [2]
    assert result[2]["match_tier"] == "llm"


def test_llm_fallback_handles_repeated_question_text() -> None:
    service = SubmissionService(llm=FakeLLM({"answers": [{"question_id": 2, "question_number": "2", "answer_text": "Second version gives nitrogen and oxygen.", "page_numbers": [1], "confidence": 0.74, "mapping_reason": "semantic match between repeated prompts"}]}))
    service.monitor = NullMonitor()
    questions = [_question(1, "1", "Name two gases."), _question(2, "2", "Name two gases.")]
    ocr = SimpleNamespace(pages=[_page(1, "First response mentions hydrogen.\nSecond version gives nitrogen and oxygen.")])

    import asyncio

    result, _meta = asyncio.run(service._map_answers(questions, ocr, 10, "abc"))

    assert result[2]["answer_text"] == "Second version gives nitrogen and oxygen."
    assert result[2]["match_tier"] == "llm"


def test_llm_fallback_maps_board_style_subquestions() -> None:
    service = SubmissionService(llm=FakeLLM({"answers": [{"question_id": 11, "question_number": "1(a)", "answer_text": "Mitochondria release energy.", "page_numbers": [1], "confidence": 0.8, "mapping_reason": "semantic match for board-style subquestion"}, {"question_id": 12, "question_number": "1(b)(i)", "answer_text": "The graph increases at first.", "page_numbers": [1], "confidence": 0.72, "mapping_reason": "semantic match for roman numeral subquestion"}]}))
    service.monitor = NullMonitor()
    questions = [_question(11, "1(a)", "State the function of mitochondria."), _question(12, "1(b)(i)", "Interpret the first part of the case-study graph.")]
    ocr = SimpleNamespace(pages=[_page(1, "Section A\nMitochondria release energy.\nOR\nThe graph increases at first.")])

    import asyncio

    result, _meta = asyncio.run(service._map_answers(questions, ocr, 10, "abc"))

    assert result[11]["answer_text"] == "Mitochondria release energy."
    assert result[12]["answer_text"] == "The graph increases at first."
    assert result[11]["match_tier"] == "llm"


def test_grade_uses_explicit_queries_and_returns_serialized_dicts() -> None:
    answer = Answer(id=5, submission_id=3, question_id=7, answer_text="Student answer", confidence=0.9, page_numbers=[1])
    question = Question(id=7, assessment_id=2, number="1", text="Explain photosynthesis.", marks=2, question_type="short", order_index=1)
    rubric = Rubric(
        id=9,
        question_id=7,
        learning_objective="",
        keywords=[],
        expected_concepts=[],
        marking_criteria=[],
        partial_marking=[],
        model_answer="Plants make food using sunlight.",
        total_marks=2,
    )
    db = FakeDB([[answer], [question], [rubric]])
    service = SubmissionService(llm=FakeLLM({"awarded_marks": 1.5, "criterion_scores": [], "strengths": ["clear"], "weaknesses": [], "improvement_suggestions": [], "confidence_score": 0.8}))
    service.monitor = NullMonitor()
    submission = SimpleNamespace(id=3, assessment_id=2, status=None)

    import asyncio

    result = asyncio.run(service.grade(db, submission))

    assert result[0]["answer_id"] == 5
    assert result[0]["question_id"] == 7
    assert result[0]["awarded_marks"] == 1.5
    assert db.committed is True


def test_grade_normalizes_object_feedback_items_to_strings() -> None:
    answer = Answer(id=5, submission_id=3, question_id=7, answer_text="Student answer", confidence=0.9, page_numbers=[1])
    question = Question(id=7, assessment_id=2, number="1", text="Explain photosynthesis.", marks=2, question_type="short", order_index=1)
    rubric = Rubric(
        id=9,
        question_id=7,
        learning_objective="",
        keywords=[],
        expected_concepts=[],
        marking_criteria=[],
        partial_marking=[],
        model_answer="Plants make food using sunlight.",
        total_marks=2,
    )
    db = FakeDB([[answer], [question], [rubric]])
    service = SubmissionService(
        llm=FakeLLM(
            {
                "awarded_marks": 1.0,
                "criterion_scores": [],
                "strengths": [{"description": "Uses the key idea correctly."}],
                "weaknesses": [{"issue": "Misses chlorophyll mention.", "reason": "Needed for full marks."}],
                "improvement_suggestions": [{"suggestion": "Mention chlorophyll explicitly."}],
                "confidence_score": 0.8,
            }
        )
    )
    service.monitor = NullMonitor()
    submission = SimpleNamespace(id=3, assessment_id=2, status=None)

    import asyncio

    result = asyncio.run(service.grade(db, submission))

    assert result[0]["strengths"] == ["Uses the key idea correctly."]
    assert result[0]["weaknesses"] == ["Misses chlorophyll mention."]
    assert result[0]["suggestions"] == ["Mention chlorophyll explicitly."]


def test_serialize_grade_normalizes_legacy_object_feedback_items() -> None:
    service = SubmissionService(llm=FakeLLM({}))
    grade = Grade(
        id=1,
        submission_id=3,
        question_id=7,
        answer_id=5,
        awarded_marks=1,
        max_marks=2,
        criterion_scores=[],
        strengths=[{"strength": "Correct term used."}],
        weaknesses=[{"issue": "Missing one contrast point.", "reason": "Needed explicit comparison."}],
        suggestions=[{"suggestion": "Add one more comparison point."}],
        confidence_score=0.8,
    )

    payload = service._serialize_grade(grade)

    assert payload["strengths"] == ["Correct term used."]
    assert payload["weaknesses"] == ["Missing one contrast point."]
    assert payload["suggestions"] == ["Add one more comparison point."]


def test_grade_uses_deterministic_mcq_grading_without_llm() -> None:
    answer = Answer(id=5, submission_id=3, question_id=7, answer_text="Option B", confidence=0.9, page_numbers=[1])
    question = Question(
        id=7,
        assessment_id=2,
        number="Q1",
        text="Which option is correct?",
        marks=1,
        question_type="mcq",
        options_json={"A": "Wrong", "B": "Correct"},
        correct_option="B",
        order_index=1,
    )
    rubric = Rubric(
        id=9,
        question_id=7,
        learning_objective="",
        keywords=[],
        expected_concepts=[],
        marking_criteria=[{"criterion": "Exact option match"}],
        partial_marking=[],
        model_answer="Correct",
        total_marks=1,
    )
    fake_llm = FakeLLM({"awarded_marks": 0})
    db = FakeDB([[answer], [question], [rubric]])
    service = SubmissionService(llm=fake_llm)
    service.monitor = NullMonitor()
    submission = SimpleNamespace(id=3, assessment_id=2, status=None)

    import asyncio

    result = asyncio.run(service.grade(db, submission))

    assert result[0]["awarded_marks"] == 1
    assert result[0]["confidence_score"] == 0.99
    assert result[0]["criterion_scores"][0]["reason"] == "Matched correct option."
    assert fake_llm.calls == 0
    assert db.committed is True


def test_normalize_mcq_value_strips_question_anchor_and_preserves_option_letter() -> None:
    service = SubmissionService()

    assert service._normalize_mcq_value("Q1) B) Liquid") == "b"
    assert service._normalize_mcq_value("1) B) Liquid") == "b"
    assert service._normalize_mcq_value("B) Liquid") == "b"
    assert service._normalize_mcq_value("Q1 - C") == "c"


def test_serialize_grade_preserves_backend_mcq_reason_for_ui() -> None:
    service = SubmissionService()
    grade = Grade(
        id=1,
        submission_id=3,
        question_id=7,
        answer_id=5,
        awarded_marks=1,
        max_marks=1,
        criterion_scores=[{"criterion": "Exact MCQ answer", "awarded": 1, "max": 1, "reason": "Matched correct option."}],
        strengths=[],
        weaknesses=[],
        suggestions=[],
        confidence_score=0.99,
    )

    payload = service._serialize_grade(grade)

    assert payload["criterion_scores"][0]["reason"] == "Matched correct option."


def test_regex_map_answers_marks_review_required_block_as_needs_review() -> None:
    service = SubmissionService()
    questions = [SimpleNamespace(id=1, number="1", order_index=1)]

    result = service._regex_map_answers(
        questions,
        [{"page": 1, "text": ""}],
        answer_blocks=[
            {
                "display_number": "1",
                "answer_text": "Polluted answer",
                "raw_text": "Polluted answer",
                "page_numbers": [1],
                "needs_review": True,
                "review_reason": "contaminated answer block contains inner anchor Q5",
            }
        ],
    )

    assert result[1]["match_tier"] == "needs_review"
    assert "inner anchor Q5" in result[1]["mapping_reason"]


def test_grade_creates_placeholder_for_review_required_answer_without_llm() -> None:
    answer = Answer(id=5, submission_id=3, question_id=7, answer_text="Polluted answer", confidence=0.9, page_numbers=[1], match_tier="needs_review", mapping_reason="contaminated answer block contains inner anchor Q5")
    question = Question(
        id=7,
        assessment_id=2,
        number="Q1",
        text="Explain evaporation.",
        marks=2,
        question_type="short",
        options_json={},
        correct_option=None,
        order_index=1,
    )
    rubric = Rubric(
        id=9,
        question_id=7,
        learning_objective="",
        keywords=[],
        expected_concepts=[],
        marking_criteria=[{"criterion": "Concept"}],
        partial_marking=[],
        model_answer="",
        total_marks=2,
    )
    fake_llm = FakeLLM({"awarded_marks": 2})
    db = FakeDB([[answer], [question], [rubric]])
    service = SubmissionService(llm=fake_llm)
    service.monitor = NullMonitor()
    submission = SimpleNamespace(id=3, assessment_id=2, status=None)

    import asyncio

    result = asyncio.run(service.grade(db, submission))

    assert result[0]["awarded_marks"] == 0
    assert result[0]["criterion_scores"][0]["reason"] == "Automatic grading skipped: answer requires review."
    assert fake_llm.calls == 0


def test_approve_uses_explicit_queries_and_returns_serialized_feedback() -> None:
    grade = Grade(id=1, submission_id=3, question_id=7, answer_id=5, awarded_marks=1, max_marks=2, criterion_scores=[], strengths=[], weaknesses=[], suggestions=[], confidence_score=0.8)
    db = FakeDB([[grade], 1])
    service = SubmissionService(llm=FakeLLM({}))
    service.monitor = NullMonitor()
    submission = SimpleNamespace(id=3, assessment_id=2, status=None)

    import asyncio

    result = asyncio.run(service.approve(db, submission, "Looks good"))

    assert result["submission_id"] == 3
    assert result["comments"] == "Looks good"
    assert result["approved_final_grade"] is True
    assert grade.approved is True
