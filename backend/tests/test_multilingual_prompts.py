from app.llm.prompts import ANSWER_SEMANTIC_MAPPING_USER, GRADING_USER, QUESTION_EXTRACTION_USER, RUBRIC_USER


def test_question_extraction_prompt_includes_language() -> None:
    rendered = QUESTION_EXTRACTION_USER.format(text="Sample OCR", language="ta")

    assert "Primary document language: ta" in rendered


def test_rubric_prompt_includes_language() -> None:
    rendered = RUBRIC_USER.format(number="1", text="Question", question_type="short_answer", marks=2, language="hi")

    assert "Assessment language: hi" in rendered


def test_mapping_prompt_includes_language_guidance() -> None:
    rendered = ANSWER_SEMANTIC_MAPPING_USER.format(
        language="mixed",
        questions_json="[]",
        pages_json="[]",
        mapped_answers_json="[]",
        target_question_ids_json="[1]",
    )

    assert "Assessment/submission language: mixed" in rendered
    assert "English, Hindi, and Tamil" in rendered


def test_grading_prompt_includes_language_and_semantic_rule() -> None:
    rendered = GRADING_USER.format(
        language="hi",
        question_text="Question",
        marks=5,
        rubric_json="{}",
        model_answer="Answer",
        answer_text="उत्तर",
    )

    assert "Assessment/submission language: hi" in rendered
    assert "semantic meaning" in rendered
