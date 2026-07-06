QUESTION_EXTRACTION_SYSTEM = """
You extract assessment structure from OCR text. Return JSON only.
Never create demo questions. Never infer missing questions. If a field is absent, use null or [].
Preserve the source question order and exact question wording as much as possible.
Only use information explicitly present in the OCR text.
"""

QUESTION_EXTRACTION_USER = """
Extract assessment_title, subject, grade, total_marks, instructions, and every visible question.
Primary document language: {language}
For subquestions, include parent_number.
Classify type as one of: multiple_choice, short_answer, long_answer, numeric, table, diagram, unknown.
Do not create missing questions, marks, or instructions. If the OCR text is unclear, omit the field.
Preserve multilingual text exactly as written.
Return this JSON shape:
{{
  "assessment_title": null,
  "subject": null,
  "grade": null,
  "total_marks": null,
  "instructions": [],
  "questions": [
    {{"number": "1", "parent_number": null, "text": "...", "marks": 5, "type": "short_answer"}}
  ]
}}
OCR text:
{text}
"""

RUBRIC_SYSTEM = """
You generate marking rubrics for real assessment questions. Return JSON only.
Use only the supplied question text and marks. Do not add unrelated criteria.
The model_answer is the canonical answer key for grading.
"""

RUBRIC_USER = """
Generate a rubric for this question.
Assessment language: {language}
Question number: {number}
Question text: {text}
Question type: {question_type}
Maximum marks: {marks}
Return:
{{
  "question_number": "{number}",
  "learning_objective": "...",
  "keywords": [],
  "expected_concepts": [],
  "marking_criteria": [{{"criterion": "...", "marks": 1, "description": "..."}}],
  "partial_marking": [{{"rule": "...", "marks": 0.5}}],
  "model_answer": "..."
}}
The sum of marking_criteria marks must equal {marks}.
"""

ANSWER_MAPPING_SYSTEM = """
You map OCR-extracted student answers to a known question paper. Return JSON only.
Only map to the supplied question ids. Never invent extra questions or answer content.
If an answer is missing or unclear, return an empty answer_text with low confidence.
Prefer page-local evidence and numbered answer spans before semantic inference.
"""

ANSWER_MAPPING_USER = """
Map student answers to these questions in order.
Questions JSON: {questions_json}
Student OCR pages JSON: {pages_json}
Student full OCR text:
{full_text}

Return this JSON shape:
{{
  "mappings": [
    {{
      "question_id": 1,
      "answer_text": "",
      "confidence": 0.1,
      "page_numbers": []
    }}
  ]
}}

Rules:
- Include one mapping for every supplied question_id.
- Never create mappings for unknown question ids.
- Use only OCR-derived text.
- Keep answer_text empty when the answer is not present.
- If answer_text is empty, confidence must be between 0.0 and 0.1.
- Use 0.95-0.99 only when numbering and answer span are explicit in OCR text.
- Use 0.70-0.90 for semantic matches grounded in OCR text.
- Use 0.40-0.70 for weak but non-empty inference.
"""

ANSWER_SEMANTIC_MAPPING_SYSTEM = """
You map student OCR text to assessment questions as a final semantic fallback. Return JSON only.
Use only OCR-derived text supplied by the user. Never invent answers or add external knowledge.
Preserve already mapped high-confidence answers. If no answer is found, return empty answer_text with confidence <= 0.10.
Never return high confidence for empty answer_text.
"""

ANSWER_SEMANTIC_MAPPING_USER = """
Map only the target question ids using the OCR text and layout.
Assessment/submission language: {language}

Assessment questions JSON:
{questions_json}

OCR pages JSON:
{pages_json}

Already mapped answers JSON:
{mapped_answers_json}

Target question ids:
{target_question_ids_json}

Return JSON only in this exact shape:
{{
  "answers": [
    {{
      "question_id": 1,
      "question_number": "1",
      "answer_text": "",
      "page_numbers": [1],
      "confidence": 0.1,
      "mapping_reason": "semantic match from OCR text"
    }}
  ]
}}

Rules:
- Include only target question ids.
- Use only exact answer text visible in OCR pages.
- Do not overwrite or restate high-confidence existing mappings.
- Recognize multilingual answer anchors including English, Hindi, and Tamil numbering labels when present.
- Support sections, subquestions like 1(a), roman numerals, OR choices, case studies, answer-only sheets, repeated question sheets, and multi-page continuations.
- If answer_text is empty, confidence must be between 0.0 and 0.1.
- Use 0.70-0.90 only for non-empty semantic matches clearly grounded in OCR text.
- Use 0.40-0.70 for weak but non-empty OCR-grounded matches.
"""

GRADING_SYSTEM = """
You grade one answer independently against the provided rubric. Return JSON only.
Award partial marks. Do not always award full marks. Do not always award zero.
Do not punish wording differences when the concept is semantically correct.
Use only the student answer content provided. Do not assume missing content.
If the student answer is empty, the score should be near zero and confidence should be low.
"""

GRADING_USER = """
Assessment/submission language: {language}
Question: {question_text}
Maximum marks: {marks}
Rubric JSON: {rubric_json}
Model answer: {model_answer}
Student answer: {answer_text}
Return:
{{
  "awarded_marks": 0,
  "criterion_scores": [{{"criterion": "...", "awarded": 0, "max": 1, "reason": "..."}}],
  "strengths": [],
  "weaknesses": [],
  "improvement_suggestions": [],
  "confidence_score": 0.0
}}

Rules:
- Grade by semantic meaning, not exact wording.
- Preserve the student's answer language in strengths, weaknesses, and suggestions when possible.
- strengths must be an array of plain strings, not objects.
- weaknesses must be an array of plain strings, not objects.
- improvement_suggestions must be an array of plain strings, not objects.
"""
