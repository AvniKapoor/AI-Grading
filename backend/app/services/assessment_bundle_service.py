import json
import re
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Assessment, AssessmentSection, AssessmentSourceType, AssessmentStatus, Question, Rubric
from app.utils.language import normalize_language


class AssessmentBundleService:
    TYPE_ORDER = {"mcq": 0, "very_short": 1, "short": 2, "long": 3}
    SUPPORTED_TYPES = set(TYPE_ORDER)

    def preview(self, raw_json: str | None = None, payload: Any | None = None, language: str | None = None) -> dict[str, Any]:
        data = self._load_payload(raw_json, payload)
        if not isinstance(data, dict):
            raise ValueError("Assessment bundle JSON must be an object.")

        root = data.get("assessment") if isinstance(data.get("assessment"), dict) else data
        meta = root.get("assessmentMeta") if isinstance(root.get("assessmentMeta"), dict) else {}
        answer_key = root.get("answerKey") if isinstance(root.get("answerKey"), dict) else {}
        answer_map = self._answer_map(answer_key, root)
        guidance = self._string_list(answer_key.get("generalMarkingGuidance") or root.get("generalMarkingGuidance"))
        blueprint = root.get("blueprint") if isinstance(root.get("blueprint"), dict) else {}

        questions = self._questions(root, answer_map, guidance, blueprint)
        if not questions:
            raise ValueError("Assessment bundle must include at least one importable question.")
        questions.sort(key=lambda q: (self.TYPE_ORDER.get(q["question_type"], 99), q["source_index"]))
        for index, question in enumerate(questions, start=1):
            question["order_index"] = index
            question.pop("source_index", None)

        errors = self._validate(questions)
        sections = self._sections(questions)
        metadata = self._metadata(data, root, meta, language)
        total_marks = sum(float(question["marks"]) for question in questions)
        summary = {
            "total_questions": len(questions),
            "mcqs": sum(1 for q in questions if q["question_type"] == "mcq"),
            "very_short_answers": sum(1 for q in questions if q["question_type"] == "very_short"),
            "short_answers": sum(1 for q in questions if q["question_type"] == "short"),
            "long_answers": sum(1 for q in questions if q["question_type"] == "long"),
            "total_marks": total_marks,
            "valid": not errors,
        }
        return {
            "metadata": metadata,
            "sections": sections,
            "questions": questions,
            "answer_key": [
                {
                    "question_id": q["question_id"],
                    "correct_option": q.get("correct_option"),
                    "model_answer": q.get("model_answer") or "",
                    "marks": q["marks"],
                }
                for q in questions
            ],
            "rubrics": [
                {
                    "question_id": q["question_id"],
                    "marking_criteria": q["rubric"]["marking_criteria"],
                    "total_marks": q["rubric"]["total_marks"],
                    "expected_concepts": q["rubric"]["expected_concepts"],
                    "keywords": q["rubric"]["keywords"],
                }
                for q in questions
            ],
            "general_marking_guidance": guidance,
            "summary": summary,
            "errors": errors,
        }

    async def import_assessment(self, db: AsyncSession, raw_json: str | None = None, payload: Any | None = None, language: str | None = None) -> Assessment:
        preview = self.preview(raw_json, payload, language)
        if preview["errors"]:
            raise ValueError("Fix validation errors before import: " + "; ".join(preview["errors"]))
        metadata = preview["metadata"]
        assessment = Assessment(
            assessment_title=metadata.get("assessment_title") or "Assessment Bundle",
            subject=metadata.get("subject"),
            grade=metadata.get("class_name"),
            language=metadata.get("language") or normalize_language(language),
            source_type=AssessmentSourceType.lesson_planner,
            board=metadata.get("board"),
            class_name=metadata.get("class_name"),
            unit_id=metadata.get("unit_id"),
            unit_title=metadata.get("unit_title"),
            chapter=metadata.get("chapter") if isinstance(metadata.get("chapter"), list) else [],
            total_marks=float(preview["summary"]["total_marks"]),
            instructions="\n".join(metadata.get("instructions") or []),
            original_file_path="",
            original_filename="assessment_bundle.json",
            content_type="application/json",
            status=AssessmentStatus.rubrics_ready,
            extracted_text="",
            extracted_json=preview,
        )
        db.add(assessment)
        await db.flush()

        section_by_name: dict[str, AssessmentSection] = {}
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
            section_by_name[section.name] = section

        for question_data in preview["questions"]:
            section = section_by_name.get(question_data["section"])
            question = Question(
                assessment_id=assessment.id,
                section_id=section.id if section else None,
                number=question_data["question_id"],
                text=question_data["text"],
                marks=float(question_data["marks"]),
                question_type=question_data["question_type"],
                options_json=question_data.get("options") or {},
                correct_option=question_data.get("correct_option"),
                case_study=question_data.get("case_study"),
                order_index=int(question_data["order_index"]),
            )
            db.add(question)
            await db.flush()
            rubric_data = question_data["rubric"]
            db.add(
                Rubric(
                    question_id=question.id,
                    learning_objective=rubric_data.get("learning_objective") or "",
                    keywords=rubric_data.get("keywords") or [],
                    expected_concepts=rubric_data.get("expected_concepts") or [],
                    marking_criteria=rubric_data.get("marking_criteria") or [],
                    partial_marking=[],
                    model_answer=question_data.get("model_answer") or "",
                    total_marks=float(question_data["marks"]),
                )
            )

        await db.commit()
        await db.refresh(assessment)
        return assessment

    def _load_payload(self, raw_json: str | None, payload: Any | None) -> Any:
        if payload is not None:
            return payload
        if raw_json is None or not raw_json.strip():
            raise ValueError("Provide assessment bundle JSON as raw_json or payload.")
        try:
            return json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc.msg}") from exc

    def _metadata(self, data: dict[str, Any], root: dict[str, Any], meta: dict[str, Any], language: str | None) -> dict[str, Any]:
        instructions = meta.get("instructions")
        if isinstance(instructions, str):
            instructions = [instructions]
        if not isinstance(instructions, list):
            instructions = []
        return {
            "assessment_title": self._clean(meta.get("title") or root.get("title") or data.get("title")),
            "session_number": data.get("sessionNumber") or data.get("session_number"),
            "duration": data.get("duration") or meta.get("durationMinutes"),
            "assessment_type": self._clean(meta.get("assessmentType")),
            "subject": self._clean(data.get("subject") or root.get("subject")),
            "board": self._clean(data.get("board") or root.get("board")),
            "class_name": self._clean(data.get("class") or data.get("class_name") or root.get("class") or root.get("class_name")),
            "unit_id": self._clean(data.get("unit_id") or root.get("unit_id")),
            "unit_title": self._clean(data.get("unit_title") or root.get("unit_title") or data.get("title")),
            "chapter": self._string_list(data.get("chapter") or root.get("chapter")),
            "language": normalize_language(meta.get("language") or root.get("language") or language),
            "instructions": [str(item).strip() for item in instructions if str(item).strip()],
            "raw_meta": meta,
        }

    def _answer_map(self, answer_key: dict[str, Any], root: dict[str, Any]) -> dict[str, dict[str, Any]]:
        rows: list[Any] = []
        for key in ("mcq", "veryShortAnswer", "shortAnswer", "longAnswer", "answers", "questions"):
            value = answer_key.get(key)
            if isinstance(value, list):
                rows.extend(value)
        if isinstance(root.get("answers"), list):
            rows.extend(root["answers"])
        mapped: dict[str, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            qid = self._clean(row.get("id") or row.get("question_id"))
            if not qid:
                continue
            mapped[qid] = row
        return mapped

    def _questions(self, root: dict[str, Any], answer_map: dict[str, dict[str, Any]], guidance: list[str], blueprint: dict[str, Any]) -> list[dict[str, Any]]:
        rows: list[tuple[str, dict[str, Any]]] = []
        for key in ("mcq", "veryShortAnswer", "shortAnswer", "longAnswer", "questions"):
            value = root.get(key)
            if isinstance(value, list):
                rows.extend((key, item) for item in value if isinstance(item, dict))
        result = []
        for index, (section_key, item) in enumerate(rows, start=1):
            question_id = self._clean(item.get("id") or item.get("question_id"))
            answer = answer_map.get(question_id, {})
            question_type = self._question_type(item, section_key)
            options = self._options(item.get("options"))
            model_answer = self._clean(answer.get("model_answer") or answer.get("answer") or item.get("model_answer") or item.get("answer"))
            correct_option = self._correct_option(answer.get("correct_option") or answer.get("answer") or item.get("correct_option") or item.get("answer"), options)
            marks = self._number(answer.get("marks") if answer.get("marks") is not None else item.get("marks"), 0)
            criteria = self._criteria(answer.get("rubric") or item.get("rubric"), marks, question_type, correct_option, guidance)
            learning_outcomes = self._learning_outcomes(item, question_id, blueprint)
            topics = self._string_list(item.get("topicCoverage") or item.get("topic_coverage"))
            result.append(
                {
                    "question_id": question_id,
                    "section": self._section_name(question_type),
                    "text": self._clean(item.get("question") or item.get("text")),
                    "marks": marks,
                    "question_type": question_type,
                    "options": options,
                    "correct_option": correct_option if question_type == "mcq" else None,
                    "model_answer": model_answer,
                    "case_study": self._clean(item.get("case_study") or item.get("caseStudy")) or None,
                    "learning_outcomes": learning_outcomes,
                    "topic_coverage": topics,
                    "difficulty": self._clean(item.get("difficulty")),
                    "bloom_level": self._clean(item.get("bloomsLevel") or item.get("bloom_level")),
                    "rubric": {
                        "learning_objective": "; ".join(learning_outcomes),
                        "keywords": self._keywords(item, answer, model_answer, topics),
                        "expected_concepts": self._expected_concepts(item, answer, topics),
                        "marking_criteria": criteria,
                        "total_marks": marks,
                        "general_marking_guidance": guidance,
                        "difficulty": self._clean(item.get("difficulty")),
                        "bloom_level": self._clean(item.get("bloomsLevel") or item.get("bloom_level")),
                        "topic_coverage": topics,
                    },
                    "source_index": index,
                }
            )
        return result

    def _validate(self, questions: list[dict[str, Any]]) -> list[str]:
        errors: list[str] = []
        seen: set[str] = set()
        for question in questions:
            label = question.get("question_id") or "(missing id)"
            if not question.get("question_id"):
                errors.append("Missing question ID.")
            elif question["question_id"] in seen:
                errors.append(f"Duplicate question ID: {question['question_id']}")
            seen.add(str(question.get("question_id")))
            if question["question_type"] not in self.SUPPORTED_TYPES:
                errors.append(f"{label}: unsupported question type {question['question_type']}.")
            if float(question.get("marks") or 0) <= 0:
                errors.append(f"{label}: every question must have marks.")
            if question["question_type"] == "mcq":
                if not question.get("options"):
                    errors.append(f"{label}: MCQ options are required.")
                if not question.get("correct_option"):
                    errors.append(f"{label}: MCQs must have correct_option.")
            else:
                if not question.get("model_answer"):
                    errors.append(f"{label}: subjective questions must have model_answer.")
                criteria = question["rubric"].get("marking_criteria") or []
                if not criteria:
                    errors.append(f"{label}: missing rubric.")
                total = sum(self._criterion_marks(row) for row in criteria if isinstance(row, dict))
                if abs(total - float(question.get("marks") or 0)) > 0.001:
                    errors.append(f"{label}: rubric marks total {total:g}, expected {float(question.get('marks') or 0):g}.")
        return errors

    def _sections(self, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        labels = {
            "mcq": ("MCQ", "MCQ"),
            "very_short": ("VSA", "Very Short Answer"),
            "short": ("SA", "Short Answer"),
            "long": ("LA", "Long Answer"),
        }
        sections = []
        for qtype in ("mcq", "very_short", "short", "long"):
            rows = [q for q in questions if q["question_type"] == qtype]
            if not rows:
                continue
            name, title = labels[qtype]
            sections.append(
                {
                    "name": name,
                    "title": title,
                    "question_type": qtype,
                    "total_questions": len(rows),
                    "total_marks": sum(float(q["marks"]) for q in rows),
                    "questions": rows,
                }
            )
        return sections

    def _question_type(self, item: dict[str, Any], section_key: str) -> str:
        raw = self._clean(item.get("questionSubtype") or item.get("question_type") or section_key).lower()
        raw = raw.replace("_", "").replace("-", "").replace(" ", "")
        if raw in {"mcq", "multiplechoice"}:
            return "mcq"
        if raw in {"veryshortanswer", "vsa", "veryshort"}:
            return "very_short"
        if raw in {"shortanswer", "short", "sa"}:
            return "short"
        if raw in {"longanswer", "long", "la"}:
            return "long"
        return raw or "unknown"

    def _section_name(self, question_type: str) -> str:
        return {"mcq": "MCQ", "very_short": "VSA", "short": "SA", "long": "LA"}.get(question_type, "Other")

    def _options(self, value: Any) -> dict[str, str]:
        if isinstance(value, dict):
            return {str(k).strip().upper(): str(v).strip() for k, v in value.items() if str(k).strip()}
        if not isinstance(value, list):
            return {}
        options: dict[str, str] = {}
        for index, row in enumerate(value):
            text = str(row or "").strip()
            match = re.match(r"^([A-Z])[\).:\-\s]+(.+)$", text, flags=re.IGNORECASE)
            key = match.group(1).upper() if match else chr(ord("A") + index)
            options[key] = (match.group(2).strip() if match else text)
        return options

    def _correct_option(self, value: Any, options: dict[str, str]) -> str | None:
        text = self._clean(value)
        if not text:
            return None
        match = re.match(r"^(?:option\s*)?([A-Z])(?:[\).:\-\s]|$)", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
        normalized = self._normalize(text)
        for key, option_text in options.items():
            if normalized == self._normalize(option_text):
                return key
        return text

    def _criteria(self, value: Any, marks: float, question_type: str, correct_option: str | None, guidance: list[str]) -> list[dict[str, Any]]:
        if question_type == "mcq":
            return [{"criterion": "Correct option", "description": "Award full marks for the correct option.", "marks": marks, "max": marks, "correct_option": correct_option}]
        if isinstance(value, list):
            criteria = []
            fallback = marks / len(value) if value else 0
            for row in value:
                if isinstance(row, dict):
                    criterion_marks = self._criterion_marks(row) or fallback
                    criteria.append({**row, "marks": criterion_marks, "max": criterion_marks})
                else:
                    criterion_marks = self._marks_from_text(str(row)) or fallback
                    criteria.append({"criterion": str(row).strip(), "description": str(row).strip(), "marks": criterion_marks, "max": criterion_marks})
            return criteria
        if guidance:
            return [{"criterion": "Conceptual correctness", "description": "Apply the general marking guidance.", "marks": marks, "max": marks}]
        return []

    def _learning_outcomes(self, item: dict[str, Any], question_id: str, blueprint: dict[str, Any]) -> list[str]:
        values = self._string_list(item.get("learningOutcomes") or item.get("learningOutcomeIds") or item.get("learning_outcomes"))
        coverage = blueprint.get("learningOutcomeCoverage")
        if isinstance(coverage, list):
            for row in coverage:
                if not isinstance(row, dict):
                    continue
                refs = row.get("questionRefs")
                if isinstance(refs, list) and question_id in refs and row.get("outcome"):
                    values.append(str(row["outcome"]).strip())
        return [value for index, value in enumerate(values) if value and value not in values[:index]]

    def _keywords(self, item: dict[str, Any], answer: dict[str, Any], model_answer: str, topics: list[str]) -> list[str]:
        values = self._string_list(item.get("keywords") or answer.get("keywords"))
        values.extend(topics)
        for token in re.findall(r"\b[A-Za-z][A-Za-z]{4,}\b", model_answer):
            if len(values) >= 12:
                break
            values.append(token)
        return [value for index, value in enumerate(values) if value and value not in values[:index]]

    def _expected_concepts(self, item: dict[str, Any], answer: dict[str, Any], topics: list[str]) -> list[str]:
        values = self._string_list(item.get("expectedConcepts") or item.get("expected_concepts") or answer.get("expected_concepts"))
        values.extend(topics)
        return [value for index, value in enumerate(values) if value and value not in values[:index]]

    def _string_list(self, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()]
        return []

    def _number(self, value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _criterion_marks(self, row: dict[str, Any]) -> float:
        return self._number(row.get("marks", row.get("max", row.get("score", 0))), 0)

    def _marks_from_text(self, text: str) -> float:
        match = re.search(r"(\d+(?:\.\d+)?)\s*marks?", text, flags=re.IGNORECASE)
        return float(match.group(1)) if match else 0

    def _normalize(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

    def _clean(self, value: Any) -> str:
        return str(value or "").strip()
