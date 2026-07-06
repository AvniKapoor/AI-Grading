from fastapi.testclient import TestClient
from datetime import UTC, datetime

from app.api.routes import get_db
from app.main import app
from app.models import Assessment, AssessmentSection, AssessmentSourceType, AssessmentStatus, Question, Rubric
from app.schemas import AssessmentOut
from app.services.lesson_planner_service import LessonPlannerService


def _payload():
    return [
        {
            "unit_id": "SCI_IX_U1",
            "unit_title": "Matter - Nature and Behaviour",
            "chapter": ["Matter in Our Surroundings"],
            "board": "CBSE",
            "class": "IX",
            "assessment": "Unit 1",
            "section": "A",
            "questions": [
                {
                    "question_id": "Q1",
                    "marks": 1,
                    "question": "Which process spreads ink in water?",
                    "options": {"A": "Filtration", "B": "Diffusion"},
                },
                {
                    "question_id": "Q2",
                    "marks": 2,
                    "case_study": "A beaker contains salt water.",
                    "question": "Which method separates salt?",
                    "options": {"A": "Evaporation", "B": "Sedimentation"},
                },
            ],
        },
        {
            "unit_id": "SCI_IX_U1",
            "unit_title": "Matter - Nature and Behaviour",
            "assessment": "Unit 1",
            "section": "B",
            "question_type": "Short Answer Questions",
            "questions": [
                {
                    "question_id": "Q3",
                    "marks": 2,
                    "question": "Define diffusion.",
                }
            ],
        },
        {
            "answer_key_type": "MCQ Answer Key",
            "answers": [
                {"question_id": "Q1", "correct_option": "B", "correct_answer": "Diffusion"},
                {"question_id": "Q2", "correct_option": "A", "correct_answer": "Evaporation"},
            ],
        },
        {
            "answer_key_type": "Short Answer Key",
            "answers": [
                {"question_id": "Q3", "answer": "Diffusion is movement from high concentration to low concentration."}
            ],
        },
    ]


class FakeDB:
    def __init__(self):
        self.added = []
        self.committed = False

    def add(self, row):  # noqa: ANN001
        self.added.append(row)

    async def flush(self):
        for index, row in enumerate(self.added, start=1):
            if getattr(row, "id", None) is None:
                row.id = index

    async def commit(self):
        self.committed = True

    async def refresh(self, row):  # noqa: ANN001
        return None


def test_preview_normalizes_sections_answers_case_studies_and_summary() -> None:
    preview = LessonPlannerService().preview(payload=_payload())

    assert preview["metadata"]["board"] == "CBSE"
    assert preview["metadata"]["class_name"] == "IX"
    assert preview["metadata"]["assessment_title"] == "Unit 1"
    assert preview["metadata"]["language"] == "en"
    assert [section["name"] for section in preview["sections"]] == ["A", "B"]
    assert preview["sections"][0]["questions"][0]["correct_option"] == "B"
    assert preview["sections"][0]["questions"][1]["case_study"] == "A beaker contains salt water."
    assert preview["sections"][1]["questions"][0]["model_answer"].startswith("Diffusion is movement")
    assert preview["summary"] == {
        "total_questions": 3,
        "mcqs": 2,
        "short_answers": 1,
        "long_answers": 0,
        "total_marks": 5.0,
    }


def test_preview_route_rejects_invalid_json() -> None:
    client = TestClient(app)

    response = client.post("/lesson-planner/preview", json={"raw_json": "{bad json"})

    assert response.status_code == 422
    assert "Invalid JSON" in response.json()["detail"]


def test_preview_route_does_not_require_database() -> None:
    async def fail_get_db():  # noqa: ANN001
        raise AssertionError("Preview route should not request a database session.")
        yield

    app.dependency_overrides[get_db] = fail_get_db
    client = TestClient(app)

    response = client.post("/lesson-planner/preview", json={"payload": _payload()})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["summary"]["total_questions"] == 3


def test_import_creates_assessment_sections_questions_and_rubrics() -> None:
    db = FakeDB()

    import asyncio

    assessment = asyncio.run(LessonPlannerService().import_assessment(db, payload=_payload()))

    assert isinstance(assessment, Assessment)
    assert assessment.source_type == AssessmentSourceType.lesson_planner
    assert assessment.board == "CBSE"
    assert assessment.class_name == "IX"
    assert assessment.language == "en"
    assert assessment.status.value == "rubrics_ready"
    assert db.committed is True
    assert len([row for row in db.added if isinstance(row, AssessmentSection)]) == 2
    questions = [row for row in db.added if isinstance(row, Question)]
    assert len(questions) == 3
    assert questions[0].options_json == {"A": "Filtration", "B": "Diffusion"}
    assert questions[0].correct_option == "B"
    assert questions[1].case_study == "A beaker contains salt water."
    rubrics = [row for row in db.added if isinstance(row, Rubric)]
    assert len(rubrics) == 3
    assert rubrics[0].model_answer == "Diffusion"
    assert rubrics[2].model_answer.startswith("Diffusion is movement")


def test_assessment_source_type_serializes_as_string() -> None:
    assessment = Assessment(
        id=1,
        assessment_title="Unit 1",
        subject="Science",
        grade="IX",
        source_type=AssessmentSourceType.lesson_planner,
        chapter=[],
        original_file_path="",
        original_filename="lesson_planner.json",
        content_type="application/json",
        status=AssessmentStatus.rubrics_ready,
        extracted_text="",
        extracted_json={},
        language="ta",
        detected_language="ta",
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )

    serialized = AssessmentOut.model_validate(assessment).model_dump()

    assert serialized["source_type"] == "lesson_planner"
    assert serialized["language"] == "ta"
    assert serialized["detected_language"] == "ta"


def test_preview_uses_explicit_language_when_provided() -> None:
    preview = LessonPlannerService().preview(payload=_payload(), language="hi")

    assert preview["metadata"]["language"] == "hi"
