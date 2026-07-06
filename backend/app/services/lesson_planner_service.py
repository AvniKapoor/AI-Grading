import json
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Assessment, AssessmentSection, AssessmentSourceType, AssessmentStatus, Question, Rubric
from app.utils.language import normalize_language


class LessonPlannerService:
    def preview(self, raw_json: str | None = None, payload: Any | None = None, language: str | None = None) -> dict[str, Any]:
        data = self._load_payload(raw_json, payload)
        blocks = data if isinstance(data, list) else [data]
        if not blocks or not all(isinstance(block, dict) for block in blocks):
            raise ValueError("Lesson planner JSON must be an object or an array of objects.")

        metadata = self._metadata(blocks, language)
        answer_map = self._answer_map(blocks)
        question_blocks = [block for block in blocks if isinstance(block.get("questions"), list)]
        sectioned_blocks = [block for block in question_blocks if str(block.get("section") or "").strip()]
        selected_question_blocks = sectioned_blocks or question_blocks
        if not selected_question_blocks:
            raise ValueError("Lesson planner JSON must include at least one questions section.")

        sections: list[dict[str, Any]] = []
        for section_index, block in enumerate(selected_question_blocks, start=1):
            questions = [
                self._normalize_question(item, block, answer_map)
                for item in block.get("questions", [])
                if isinstance(item, dict)
            ]
            if not questions:
                continue
            section_name = str(block.get("section") or section_index).strip()
            sections.append(
                {
                    "name": section_name,
                    "title": f"Section {section_name}" if section_name else None,
                    "question_type": self._clean_text(block.get("question_type")),
                    "total_questions": len(questions),
                    "total_marks": sum(float(question["marks"]) for question in questions),
                    "questions": questions,
                }
            )

        if not sections:
            raise ValueError("Lesson planner JSON did not contain importable questions.")

        summary = self._summary(sections)
        return {"metadata": metadata, "sections": sections, "summary": summary}

    async def import_assessment(self, db: AsyncSession, raw_json: str | None = None, payload: Any | None = None, language: str | None = None) -> Assessment:
        preview = self.preview(raw_json, payload, language)
        metadata = preview["metadata"]
        assessment = Assessment(
            assessment_title=metadata.get("assessment_title") or "Lesson Planner Assessment",
            subject=metadata.get("unit_title"),
            grade=metadata.get("class_name"),
            language=metadata.get("language") or normalize_language(language),
            source_type=AssessmentSourceType.lesson_planner,
            board=metadata.get("board"),
            class_name=metadata.get("class_name"),
            unit_id=metadata.get("unit_id"),
            unit_title=metadata.get("unit_title"),
            chapter=metadata.get("chapter") if isinstance(metadata.get("chapter"), list) else [],
            total_marks=float(preview["summary"]["total_marks"]),
            original_file_path="",
            original_filename="lesson_planner.json",
            content_type="application/json",
            status=AssessmentStatus.rubrics_ready,
            extracted_text="",
            extracted_json=preview,
        )
        db.add(assessment)
        await db.flush()

        order_index = 1
        for section_index, section_data in enumerate(preview["sections"], start=1):
            section = AssessmentSection(
                assessment_id=assessment.id,
                name=section_data["name"],
                title=section_data.get("title"),
                question_type=section_data.get("question_type"),
                order_index=section_index,
                metadata_json={
                    "total_questions": section_data["total_questions"],
                    "total_marks": section_data["total_marks"],
                },
            )
            db.add(section)
            await db.flush()

            for question_data in section_data["questions"]:
                question = Question(
                    assessment_id=assessment.id,
                    section_id=section.id,
                    number=question_data["number"],
                    text=question_data["text"],
                    marks=float(question_data["marks"]),
                    question_type=question_data["question_type"],
                    options_json=question_data.get("options") or {},
                    correct_option=question_data.get("correct_option"),
                    case_study=question_data.get("case_study"),
                    order_index=order_index,
                )
                db.add(question)
                await db.flush()
                db.add(self._rubric_for(question, question_data))
                order_index += 1

        await db.commit()
        await db.refresh(assessment)
        return assessment

    def _load_payload(self, raw_json: str | None, payload: Any | None) -> Any:
        if payload is not None:
            return payload
        if raw_json is None or not raw_json.strip():
            raise ValueError("Provide lesson planner JSON as raw_json or payload.")
        try:
            return json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc.msg}") from exc

    def _metadata(self, blocks: list[dict[str, Any]], language: str | None = None) -> dict[str, Any]:
        source = next((block for block in blocks if isinstance(block.get("questions"), list)), blocks[0])
        chapter = source.get("chapter") or []
        if isinstance(chapter, str):
            chapter = [chapter]
        if not isinstance(chapter, list):
            chapter = []
        return {
            "board": self._clean_text(source.get("board")),
            "class_name": self._clean_text(source.get("class")),
            "unit_id": self._clean_text(source.get("unit_id")),
            "unit_title": self._clean_text(source.get("unit_title")),
            "chapter": [str(item).strip() for item in chapter if str(item).strip()],
            "assessment_title": self._clean_text(source.get("assessment") or source.get("assessment_title") or source.get("assignment_title")),
            "language": normalize_language(source.get("language") or language),
        }

    def _answer_map(self, blocks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        answers: dict[str, dict[str, Any]] = {}
        for block in blocks:
            rows = block.get("answers")
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                question_id = self._clean_text(row.get("question_id"))
                if not question_id:
                    continue
                answers[question_id] = {
                    "correct_option": self._clean_text(row.get("correct_option")),
                    "model_answer": self._clean_text(row.get("correct_answer") or row.get("answer")),
                }
        return answers

    def _normalize_question(
        self,
        item: dict[str, Any],
        block: dict[str, Any],
        answer_map: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        question_id = self._clean_text(item.get("question_id")) or str(len(answer_map) + 1)
        options = item.get("options") if isinstance(item.get("options"), dict) else {}
        normalized_options = {str(key).strip(): str(value).strip() for key, value in options.items() if str(key).strip()}
        answer = answer_map.get(question_id, {})
        question_type = self._question_type(item, block, normalized_options)
        return {
            "question_id": question_id,
            "number": question_id,
            "text": self._clean_text(item.get("question")) or "",
            "marks": max(0.0, float(item.get("marks") or block.get("marks_per_question") or 1)),
            "question_type": question_type,
            "options": normalized_options,
            "correct_option": answer.get("correct_option") or self._clean_text(item.get("correct_option")),
            "model_answer": answer.get("model_answer") or self._clean_text(item.get("answer") or item.get("model_answer")),
            "case_study": self._clean_text(item.get("case_study")) or None,
        }

    def _question_type(self, item: dict[str, Any], block: dict[str, Any], options: dict[str, str]) -> str:
        if options:
            return "case_mcq" if self._clean_text(item.get("case_study")) else "mcq"
        raw_type = self._clean_text(item.get("question_type") or block.get("question_type") or block.get("answer_key_type")).lower()
        if "long" in raw_type:
            return "long"
        if "short" in raw_type:
            return "short"
        marks = float(item.get("marks") or block.get("marks_per_question") or 0)
        return "long" if marks >= 5 else "short"

    def _summary(self, sections: list[dict[str, Any]]) -> dict[str, Any]:
        questions = [question for section in sections for question in section["questions"]]
        return {
            "total_questions": len(questions),
            "mcqs": sum(1 for question in questions if "mcq" in question["question_type"]),
            "short_answers": sum(1 for question in questions if question["question_type"] == "short"),
            "long_answers": sum(1 for question in questions if question["question_type"] == "long"),
            "total_marks": sum(float(question["marks"]) for question in questions),
        }

    def _rubric_for(self, question: Question, question_data: dict[str, Any]) -> Rubric:
        is_mcq = "mcq" in question.question_type
        model_answer = str(question_data.get("model_answer") or "")
        criteria = []
        if is_mcq:
            criteria = [
                {
                    "criterion": "Exact option match",
                    "max": question.marks,
                    "correct_option": question.correct_option,
                }
            ]
        return Rubric(
            question_id=question.id,
            learning_objective="",
            keywords=[],
            expected_concepts=[],
            marking_criteria=criteria,
            partial_marking=[],
            model_answer=model_answer,
            total_marks=question.marks,
        )

    def _clean_text(self, value: Any) -> str:
        return str(value or "").strip()
