from __future__ import annotations

from app.document_ai.models import DocumentPage, SubjectScore


class SubjectClassifier:
    def classify(self, page: DocumentPage, legacy_subject: str) -> list[SubjectScore]:
        scores: list[SubjectScore] = []
        text = "\n".join(block.unicode_text for block in page.blocks).lower()
        if legacy_subject and legacy_subject != "Unknown":
            scores.append(SubjectScore(subject=legacy_subject, confidence=0.9, evidence=["legacy_subject"]))
        if any(token in text for token in ("sin", "cos", "tan", "matrix", "det")):
            scores.append(SubjectScore(subject="Mathematics", confidence=0.7, evidence=["math_keywords"]))
        if any(token in text for token in ("h₂", "co₂", "benzene", "covalent", "acid", "amide", "ester", "→")):
            scores.append(SubjectScore(subject="Chemistry", confidence=0.7, evidence=["chemistry_keywords"]))
        if any(token in text for token in ("cell", "chlorophyll", "nucleus")):
            scores.append(SubjectScore(subject="Biology", confidence=0.6, evidence=["biology_keywords"]))
        if any(token in text for token in ("current", "force", "lens", "wave")):
            scores.append(SubjectScore(subject="Physics", confidence=0.6, evidence=["physics_keywords"]))
        if any(token in text for token in ("algorithm", "flowchart", "python", "binary", "hexadecimal", "pseudocode")):
            scores.append(SubjectScore(subject="Computer Science", confidence=0.65, evidence=["cs_keywords"]))
        if any(token in text for token in ("poem", "essay", "grammar", "comprehension", "figure of speech")):
            scores.append(SubjectScore(subject="English", confidence=0.6, evidence=["english_keywords"]))
        if any(token in text for token in ("है", "प्रश्न", "उत्तर", "संधि", "समास", "वाक्य")):
            scores.append(SubjectScore(subject="Hindi", confidence=0.65, evidence=["hindi_script_keywords"]))
        if any(token in text for token in ("தமிழ்", "வினா", "பதில்", "இலக்கம்")):
            scores.append(SubjectScore(subject="Tamil", confidence=0.65, evidence=["tamil_script_keywords"]))
        if any(token in text for token in ("civics", "democracy", "constitution", "parliament", "citizenship")):
            scores.append(SubjectScore(subject="Political Science", confidence=0.6, evidence=["political_science_keywords"]))
        if any(token in text for token in ("economics", "demand", "supply", "inflation", "gdp", "market")):
            scores.append(SubjectScore(subject="Economics", confidence=0.6, evidence=["economics_keywords"]))
        if any(token in text for token in ("map", "latitude", "longitude", "climate", "soil", "monsoon")):
            scores.append(SubjectScore(subject="Geography", confidence=0.6, evidence=["geography_keywords"]))
        if any(token in text for token in ("revolt", "empire", "dynasty", "freedom struggle", "medieval")):
            scores.append(SubjectScore(subject="History", confidence=0.6, evidence=["history_keywords"]))
        if any(token in text for token in ("social science", "society", "resources", "population")):
            scores.append(SubjectScore(subject="Social Science", confidence=0.55, evidence=["social_science_keywords"]))
        deduped: dict[str, SubjectScore] = {}
        for score in scores:
            existing = deduped.get(score.subject)
            if existing is None or score.confidence > existing.confidence:
                deduped[score.subject] = score
        return list(deduped.values())
