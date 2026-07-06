"""
Staged Qwen2.5-VL OCR pipeline for AI grading.

Stage 1: Raw OCR — model reads every visible word, returns full_text + page_has_diagram
Stage 2: Structure extraction — deterministic regex from full_text (headings, questions, answers)
Stage 3: Equation extraction — deterministic regex from full_text (equations, chemical, scientific)
Stage 4: Diagram extraction — model call only if page_has_diagram
Stage 5: Merge all results into final response shape

Robustness: if any stage after Stage 1 fails, keep Stage 1 output and continue.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import Settings, get_settings
from app.document_ai.adapters import LegacyOCRAdapter
from app.document_ai.pipeline import DocumentAIPipeline
from app.llm import LLMClient
from app.ocr.diagnostics import get_correlation_id
from app.ocr.stage_extractor import (
    extract_equations,
    extract_structure,
    detect_diagram_presence,
    extract_diagram_labels_from_text,
)
from app.utils.language import detect_language_from_text

logger = logging.getLogger(__name__)

# ── Stage 1: Raw OCR prompt ────────────────────────────────────────────────

STAGE1_SYSTEM = r"""You are a strict Optical Character Recognition (OCR) engine.

Your ONLY task is to transcribe the handwritten text in the image exactly as it appears.

Preserve visible math and science notation in LaTeX when it improves equation fidelity.
Keep prose as plain text.

IMPORTANT FOR MATHEMATICS

Preserve equation structure.

If a fraction is handwritten vertically,
convert it into inline notation.

Examples

ev
---
2πr

becomes

ev/(2πr)

Do NOT output

ev
2πr

Similarly,

mc²
---
2

becomes

mc²/2

Never separate numerator and denominator.

Keep superscripts.

Keep subscripts.

Keep Greek letters.

Keep mathematical symbols.

If an equation or formula is clearer as LaTeX, emit LaTeX for that span.
Examples:
- \frac{ev}{2\pi r}
- mc^2 / 2
- N_2 + 3H_2 \rightarrow 2NH_3

IMPORTANT FOR CHEMISTRY

This page may contain:
- molecular formulas
- chemical equations
- organic structural formulas
- carbon compounds
- hydrocarbons
- Lewis structures
- electron dot structures
- functional groups
- reaction arrows
- balancing equations
- bond-line structures
- cyclic ring structures
- aromatic rings
- labelled chemistry diagrams
- periodic element symbols

Do not treat chemical structures as normal handwritten text.

If a structural formula is drawn across multiple lines, preserve the visible layout in the transcription.

Do not collapse a displayed structure into a shorter flat line when the original layout shows vertical bonds or attached atoms.

If a structural formula is drawn across multiple lines, preserve the visible layout in the transcription.

Do not collapse a displayed structure into a shorter flat line when the original layout shows vertical bonds or attached atoms.

Preserve exactly:
- element symbols
- capital/lowercase letters
- subscripts as Unicode where possible
- superscripts as Unicode where possible
- charges
- arrows
- bonds
- brackets
- coefficients
- states such as (s), (l), (g), (aq)

Prefer LaTeX for equations and formulas when it preserves structure.

You may also use Unicode for non-equation symbols when that is the clearest visible form.

If handwritten bond lines are visible, output them as plain text.

If a chemistry diagram shows a ring structure such as benzene, cyclohexene, or another cyclic compound:
- preserve the ring as a visible diagram on the page
- do not rewrite the ring as a linear chain
- do not convert a hexagonal ring into H-C=C-C-H style text
- do not flatten alternate double bonds into unrelated line text
- do not merge two separate ring diagrams into one text block
- If you see letters connected by lines such as H-C, C=C, C≡C, or H-C=C-H, treat that block as a drawing.
- Do not transcribe the letters or the lines from that drawing block.
- Immediately stop transcribing that block and insert the tag [Diagram].
- Do not use characters like |, /, \, =, or - to draw shapes in the transcription.

If two different titled structures appear on the same page, such as Structure of Benzene and Structure of Cyclohexene:
- keep them as separate structures
- preserve the heading and nearby notes for each structure separately
- do not mix the formula or bond description of one structure into the other

Examples:
- N₂ + 3H₂ → 2NH₃
- CH₃-CH₂-CH₃
- O=C=O
- HC≡CH
- No. of covalent bonds = 10

If the image shows

    H   H   H
    |   |   |
H - C - C - C - H
    |   |   |
    H   H   H

then the transcription should preserve that visible structure layout.

If visually clear, diagrams metadata may also include:
- structure_text: CH₃-CH₂-CH₃
- atom_counts: {"C": 3, "H": 8}
- bonds: ["C-C", "C-C", "C-H × 8"]

Do not flatten visible chemistry structures into unrelated text.

Do not infer invisible atoms or bonds.

If there is a drawing or chemical structure in the middle of the text, insert the tag [Diagram] in the text stream.
Do not describe the diagram.
Do not use ASCII art.

Return JSON only using this schema:
{
  "transcribed_text": ""
}

Rules:
- Preserve reading order.
- Preserve line breaks.
- Preserve original spelling exactly.
- Preserve punctuation, numbering, labels, and headings exactly.
- Preserve equations, symbols, numbers, units, and scientific terms exactly.
- Preserve LaTeX equation markup when present.
- Do not paraphrase equations into prose.
- Do not flatten visible equation structure into unrelated text.
- Do not explain.
- Do not solve equations.
- Do not summarize.
- Do not paraphrase.
- Do not rewrite text.
- Do not normalize wording.
- Do not omit visible text.
- Do not infer missing letters, atoms, bonds, words, or symbols.
"""

STAGE1_USER = """Read every visible handwritten and printed word on this page. Return JSON only with transcribed_text."""

FALLBACK_STAGE1_SYSTEM = r"""You are a strict Optical Character Recognition (OCR) engine.

Your ONLY task is to transcribe the handwritten text in the image exactly as it appears.

IMPORTANT FOR CHEMISTRY

This page may contain:
- molecular formulas
- chemical equations
- organic structural formulas
- carbon compounds
- hydrocarbons
- Lewis structures
- electron dot structures
- functional groups
- reaction arrows
- bond-line structures
- cyclic ring structures
- aromatic rings
- labelled chemistry diagrams
- periodic element symbols

Do not treat chemical structures as normal handwritten text.

Preserve exactly:
- element symbols
- capital/lowercase letters
- subscripts as Unicode where possible
- superscripts as Unicode where possible
- charges
- arrows
- bonds
- brackets
- coefficients
- states such as (s), (l), (g), (aq)

Prefer LaTeX for equations and formulas when it preserves structure.

You may also use Unicode for non-equation symbols when that is the clearest visible form.

If handwritten bond lines are visible, output them as plain text.

If a chemistry diagram shows a ring structure such as benzene, cyclohexene, or another cyclic compound:
- preserve the ring as a visible diagram on the page
- do not rewrite the ring as a linear chain
- do not convert a hexagonal ring into H-C=C-C-H style text
- do not flatten alternate double bonds into unrelated line text
- do not merge two separate ring diagrams into one text block

If two different titled structures appear on the same page, such as Structure of Benzene and Structure of Cyclohexene:
- keep them as separate structures
- preserve the heading and nearby notes for each structure separately
- do not mix the formula or bond description of one structure into the other

Examples:
- N₂ + 3H₂ → 2NH₃
- CH₃-CH₂-CH₃
- O=C=O
- HC≡CH
- No. of covalent bonds = 10

If the image shows

    H   H   H
    |   |   |
H - C - C - C - H
    |   |   |
    H   H   H

then the transcription should preserve that visible structure layout.

If visually clear, diagrams metadata may also include:
- structure_text: CH₃-CH₂-CH₃
- atom_counts: {"C": 3, "H": 8}
- bonds: ["C-C", "C-C", "C-H × 8"]

Do not flatten visible chemistry structures into unrelated text.

Do not infer invisible atoms or bonds.

If there is a drawing or chemical structure in the middle of the text, insert the tag [Diagram] in the text stream.

Do not describe the diagram.

Do not use ASCII art.

Return OCR text only, preserving LaTeX for equations and formulas when it is clearer.

Do not explain.

Do not paraphrase.

Do not rewrite text.

Do not normalize wording.

Do not output JSON.
"""

CHEMISTRY_NORMALIZER_SYSTEM = """You are a Chemistry Data Normalizer for an AI Grading System.

You will be provided with raw, verbatim OCR text from a student's handwritten answer sheet.

Your task is to clean, structure, and normalize this text to create an additive student_answers object for the grading engine.

NORMALIZATION RULES
1. STRICT PRESERVATION (CRITICAL): Do not paraphrase, summarize, or rewrite the student's sentences. Keep the exact sentence structure and phrasing. Only fix literal spelling errors caused by bad handwriting when the intended chemistry term is clear.
2. CHEMICAL FORMULAS: Normalize chemical formulas to use Unicode subscripts when clearly recognizable.
3. DIAGRAMS: If the raw text contains [Diagram], infer a brief, objective description from surrounding context.
4. CALCULATIONS: Format mathematical steps clearly, but do not add steps the student did not write.
5. Do not turn flattened bond text into explanatory prose or invent missing structure details.

OUTPUT FORMAT
Output ONLY valid JSON using this schema:
{
  "student_answers": [
    {
      "topic": "",
      "normalized_text": "",
      "chemical_formulas": [],
      "diagram_description": "",
      "calculations": ""
    }
  ]
}
"""

HINDI_STAGE1_APPEND = """IMPORTANT FOR HINDI / DEVANAGARI

The page may contain handwritten Hindi notes, grammar exercises, questions, answers, or textbook notes.

Your job is OCR only.

Do not behave like a translator.

Do not translate.

Do not behave like an editor.

Do not behave like a proofreader.

Do not behave like a summarizer.

Do not paraphrase.

Do not rewrite text.

Do not normalize spelling.

Do not autocorrect handwriting.

Do not infer intended words.

Do not replace uncommon Hindi words with more common words.

Do not guess missing characters.

Do not complete partially visible words.

Copy exactly what is visible.

Preserve mixed Hindi and English exactly.

Preserve exactly:
- spelling
- punctuation
- numbering
- bullets
- arrows
- indentation
- headings
- line breaks
- paragraph breaks
- question numbers
- answer labels
- question and answer separation

Preserve Devanagari exactly:
- matras
- half letters
- conjunct letters
- anusvara
- chandrabindu
- visarga
- nukta

Do not replace one Hindi character with another because it looks more likely.

If a word or span cannot be read confidently, output [unclear] only for that word or span.

Never replace the entire line.

Never replace the entire paragraph.

Never invent text.

Do not OCR notebook ruling, page borders, shadows, page folds, punch holes, decorations, or stains.
"""

# ── Stage 4: Diagram extraction prompt ─────────────────────────────────────

STAGE4_SYSTEM = """You are a diagram analysis engine.

Analyze only the diagrams, figures, charts, and graphs on this page.
Return JSON only using this schema:
{
  "diagrams": [
    {
      "present": true,
      "type": "",
      "description": "",
      "location": "",
      "labels": [],
      "caption": "",
      "structure_text": "",
      "formula": "",
      "atom_counts": {},
      "bond_counts": {},
      "bonds": [],
      "relationships": []
    }
  ]
}

Rules:
- Extract every visible label attached to the figure.
- Extract every caption.
- Describe arrows/label connections only if clearly visible.
- For chemistry diagrams, preserve visible bonds, atom labels, structure text, and formula text when clearly visible.
- If a diagram shows connected C/H/O/N/Cl/Br/F/I atoms with bond lines, use type "organic_structural_formula".
- If a chemistry diagram shows a cyclic ring such as benzene or cyclohexene, keep it as a ring structure in the diagram analysis.
- Do not flatten a ring into H-C=C-C-H or other linear text when the visible drawing is cyclic.
- One molecular diagram = one diagram object. Do not merge benzene and cyclohexene into one diagram.
- If two titled structures are shown separately on the same page, return two diagram objects.
- Only include structure_text, formula, atom_counts, bond_counts, and bonds when visually clear.
- If visible, count single bonds and double bonds separately in bond_counts, for example {"single": 6, "double": 3}.
- Do not infer hidden hydrogens or invisible bonds.
- Do not explain theory.
- Do not invent labels.
- If no diagram is present, return {"diagrams": []}.
"""

STAGE4_USER = """Analyze only the diagrams on this page. Extract labels, captions, and relationships. Return JSON only."""


@dataclass
class QwenOCRPage:
    page: int
    structured_json: dict[str, Any]
    projected_text: str
    normalized_text: str
    detected_language: str | None
    confidence: float
    original_image_path: str
    processed_image_path: str


@dataclass
class QwenOCRRun:
    pages: list[QwenOCRPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.projected_text for page in self.pages if page.projected_text.strip())

    @property
    def normalized_text(self) -> str:
        return "\n\n".join(page.normalized_text for page in self.pages if page.normalized_text.strip())

    @property
    def average_confidence(self) -> float:
        if not self.pages:
            return 0.0
        return sum(page.confidence for page in self.pages) / len(self.pages)


class QwenOCRService:
    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)
        self.document_ai_pipeline = DocumentAIPipeline()
        self.legacy_ocr_adapter = LegacyOCRAdapter()

    async def extract_pages(
        self,
        image_paths: list[Path],
        language: str | None = None,
        debug_context: dict[str, Any] | None = None,
        selected_subject: str | None = None,
    ) -> QwenOCRRun:
        pages: list[QwenOCRPage] = []
        for page_number, image_path in enumerate(image_paths, start=1):
            image_meta = self._inspect_image(image_path)
            logger.info(
                "qwen_ocr.page.started page=%s path=%s exists=%s size=%s width=%s height=%s language=%s model=%s",
                page_number,
                str(image_path),
                image_meta["exists"],
                image_meta["size_bytes"],
                image_meta["width"],
                image_meta["height"],
                language or "unknown",
                self.settings.ocr_vision_model,
            )

            # Resize image to 1280px longest side, JPEG quality 75
            resized_path = self._resize_image(image_path)

            # ── Stage 1: Raw OCR ───────────────────────────────────────────
            stage1_result, stage1_debug = await self._run_stage1(resized_path, language)
            full_text = str(stage1_result.get("full_text", "") or "")
            normalized_full_text = self._normalize_ocr_text(full_text)
            page_has_diagram = stage1_result.get("page_has_diagram", False)

            if not full_text.strip():
                logger.warning(
                    "qwen_ocr.stage1.empty page=%s path=%s",
                    page_number, str(image_path),
                )
                # Try fallback text extraction
                logger.info(
                    "qwen_ocr.stage1.fallback_calling_ollama model=%s image_path=%s language=%s",
                    self.settings.ocr_vision_model,
                    str(resized_path),
                    language or "unknown",
                )
                fallback_text = await self.llm.image_text(
                    system=self._fallback_stage1_system_prompt(language),
                    user=self._fallback_stage1_user_prompt(language),
                    image_path=resized_path,
                    model=self.settings.ocr_vision_model,
                    timeout_seconds=self.settings.ocr_vision_timeout_seconds,
                )
                if fallback_text.strip():
                    full_text = fallback_text
                    normalized_full_text = self._normalize_ocr_text(fallback_text)

            if not full_text.strip():
                raise RuntimeError(
                    f"Qwen OCR produced no text for page {page_number} using model {self.settings.ocr_vision_model}. "
                    f"Path: {image_path}"
                )

            # ── Stage 2: Structure extraction (deterministic) ──────────────
            structure = self._safe_extract(extract_structure, full_text, "structure")

            # ── Stage 3: Equation extraction (deterministic) ───────────────
            equations = self._safe_extract(extract_equations, full_text, "equations")

            # ── Stage 4: Diagram extraction ─────────────────────────────────
            # Trigger on: model-reported page_has_diagram FROM Stage 1
            #              OR deterministic keyword detection from full_text
            #              OR empty diagrams from model but keywords in text
            diagrams: list[dict[str, Any]] = []
            diagram_labels: list[str] = []
            text_has_diagram = detect_diagram_presence(full_text)
            should_extract_diagrams = page_has_diagram or text_has_diagram
            if should_extract_diagrams:
                logger.info(
                    "qwen_ocr.stage4.triggered page=%s page_has_diagram=%s text_has_diagram=%s",
                    page_number, page_has_diagram, text_has_diagram,
                )
                stage4_result = await self._run_stage4(resized_path)
                diagrams = stage4_result.get("diagrams", [])
                # Collect all labels from diagrams
                for d in diagrams:
                    labels = d.get("labels", [])
                    if isinstance(labels, list):
                        diagram_labels.extend(str(lbl) for lbl in labels if lbl)
                # Fallback: if model returned empty diagrams but text has keywords,
                # extract diagram labels from text
                if not diagrams and text_has_diagram:
                    text_labels = extract_diagram_labels_from_text(full_text)
                    if text_labels:
                        diagram_labels.extend(text_labels)
                        diagrams.append({
                            "present": True,
                            "type": "inferred",
                            "location": "",
                            "labels": text_labels,
                            "caption": "",
                            "relationships": [],
                        })
                        logger.info(
                            "qwen_ocr.stage4.fallback page=%s labels_from_text=%s",
                            page_number, text_labels,
                        )
            else:
                logger.info(
                    "qwen_ocr.stage4.skipped page=%s page_has_diagram=%s text_has_diagram=%s",
                    page_number, page_has_diagram, text_has_diagram,
                )

            # ── Stage 5: Merge ─────────────────────────────────────────────
            merged = self._merge_results(
                page_number=page_number,
                full_text=full_text,
                page_has_diagram=page_has_diagram,
                structure=structure,
                equations=equations,
                diagrams=diagrams,
                diagram_labels=diagram_labels,
                selected_subject=selected_subject,
            )
            if merged.get("subject") == "Chemistry":
                merged["student_answers"] = await self._run_chemistry_normalizer(
                    full_text=full_text,
                    chemistry_extraction=merged.get("chemistry_extraction", {}),
                )

            projected_text = normalized_full_text or full_text
            confidence = 0.85  # default confidence for staged pipeline

            self._save_stage1_debug_artifacts(
                debug_context=debug_context,
                page_number=page_number,
                original_image_path=image_path,
                resized_image_path=resized_path,
                image_meta=image_meta,
                stage1_debug=stage1_debug,
                stage1_raw_full_text=full_text,
                stage1_normalized_full_text=normalized_full_text,
                final_page_result={
                    "page": page_number,
                    "full_text": full_text,
                    "normalized_full_text": normalized_full_text,
                    "page_has_diagram": page_has_diagram,
                    "structured_json": merged,
                },
            )

            logger.info(
                "qwen_ocr.page.completed page=%s path=%s full_text_len=%s questions=%s equations=%s diagrams=%s",
                page_number,
                str(image_path),
                len(full_text),
                len(merged.get("questions", [])),
                len(merged.get("equations", [])),
                len(merged.get("diagrams", [])),
            )

            pages.append(
                QwenOCRPage(
                    page=page_number,
                    structured_json=merged,
                    projected_text=projected_text,
                    normalized_text=normalized_full_text,
                    detected_language=detect_language_from_text(projected_text, language),
                    confidence=confidence,
                    original_image_path=str(image_path),
                    processed_image_path=str(resized_path),
                )
            )
        return QwenOCRRun(pages=pages)

    # ── Stage 1: Raw OCR ───────────────────────────────────────────────────

    async def _run_stage1(self, image_path: Path, language: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run Stage 1 raw OCR. Returns {"full_text": str, "page_has_diagram": bool}."""
        system_prompt = self._stage1_system_prompt(language)
        user_prompt = self._stage1_user_prompt(language)
        logger.info(
            "qwen_ocr.stage1.calling_ollama model=%s image_path=%s language=%s",
            self.settings.ocr_vision_model,
            str(image_path),
            language or "unknown",
        )
        try:
            result, debug = await self.llm.image_json_with_debug(
                system=system_prompt,
                user=user_prompt,
                image_path=image_path,
                model=self.settings.ocr_vision_model,
                timeout_seconds=self.settings.ocr_vision_timeout_seconds,
            )
            if not isinstance(result, dict):
                return {"full_text": "", "page_has_diagram": False}, {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                }
            transcribed_text = str(
                result.get("transcribed_text", result.get("full_text", result.get("raw_text", ""))) or ""
            )
            payload = {
                "full_text": transcribed_text,
                "page_has_diagram": bool(
                    result.get("page_has_diagram", result.get("diagram_present", False))
                    or "[Diagram]" in transcribed_text
                    or detect_diagram_presence(transcribed_text)
                ),
            }
            debug["system_prompt"] = system_prompt
            debug["user_prompt"] = user_prompt
            debug["parsed_json"] = result
            return payload, debug
        except Exception as exc:
            logger.warning("qwen_ocr.stage1.failed error=%s", exc)
            return {"full_text": "", "page_has_diagram": False}, {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "error": str(exc),
            }

    async def _run_chemistry_normalizer(
        self,
        full_text: str,
        chemistry_extraction: dict[str, Any],
    ) -> list[dict[str, Any]]:
        normalizer_text = self._scrub_ascii_chemistry(full_text) if self._detect_chemistry_flattening(full_text) else full_text
        user_prompt = f"RAW OCR INPUT:\n{normalizer_text}"
        logger.info(
            "qwen_ocr.chemistry_normalizer.calling_ollama model=%s text_length=%s",
            self.settings.ollama_model,
            len(normalizer_text),
        )
        try:
            result = await self.llm.json(
                system=CHEMISTRY_NORMALIZER_SYSTEM,
                user=user_prompt,
                timeout_seconds=self.settings.llm_timeout_seconds,
            )
            if isinstance(result, dict) and isinstance(result.get("student_answers"), list):
                normalized = self._normalize_student_answers(result.get("student_answers"))
                if normalized:
                    return normalized
        except Exception as exc:
            logger.warning("qwen_ocr.chemistry_normalizer.failed error=%s", exc)
        return self._fallback_student_answers(full_text, chemistry_extraction)

    def _stage1_system_prompt(self, language: str | None) -> str:
        normalized = str(language or "").strip().lower()
        if normalized in {"hi", "hindi", "devanagari"}:
            base = STAGE1_SYSTEM.replace(
                "- Correct obvious word-level OCR mistakes only when the intended word is clearly visible.\n",
                "",
            ).rstrip()
            return f"{base}\n\n{HINDI_STAGE1_APPEND.strip()}"
        return STAGE1_SYSTEM

    def _stage1_user_prompt(self, language: str | None) -> str:
        normalized = str(language or "").strip().lower()
        if normalized in {"hi", "hindi", "devanagari"}:
            return (
                "Language hint: Hindi (Devanagari). "
                "OCR only. Copy exactly what is visible. "
                "Use [unclear] only for unreadable words or short spans. "
                f"{STAGE1_USER}"
            )
        return f"Language hint: {language or 'unknown'}. {STAGE1_USER}"

    def _fallback_stage1_system_prompt(self, language: str | None) -> str:
        normalized = str(language or "").strip().lower()
        if normalized in {"hi", "hindi", "devanagari"}:
            return (
                f"{FALLBACK_STAGE1_SYSTEM.rstrip()}\n\n"
                f"{HINDI_STAGE1_APPEND.strip()}\n\n"
                "Return OCR text only, preserving LaTeX for equations and formulas when it is clearer.\n"
                "Do not explain.\n"
                "Do not output JSON."
            )
        return FALLBACK_STAGE1_SYSTEM

    def _fallback_stage1_user_prompt(self, language: str | None) -> str:
        normalized = str(language or "").strip().lower()
        if normalized in {"hi", "hindi", "devanagari"}:
            return (
                "Language hint: Hindi (Devanagari). "
                "OCR only. Copy exactly what is visible. "
                "Use [unclear] only for unreadable words or short spans. "
                "Return OCR text only, preserving LaTeX for equations and formulas when it is clearer."
            )
        return "Transcribe every visible handwritten and printed word on this page. Preserve LaTeX for equations and formulas when it is clearer."

    # ── Stage 4: Diagram extraction ────────────────────────────────────────

    async def _run_stage4(self, image_path: Path) -> dict[str, Any]:
        """Run Stage 4 diagram extraction. Returns {"diagrams": [...]}."""
        logger.info(
            "qwen_ocr.stage4.calling_ollama model=%s image_path=%s",
            self.settings.ocr_vision_model,
            str(image_path),
        )
        try:
            result = await self.llm.image_json(
                system=STAGE4_SYSTEM,
                user=STAGE4_USER,
                image_path=image_path,
                model=self.settings.ocr_vision_model,
                timeout_seconds=self.settings.ocr_vision_timeout_seconds,
            )
            if not isinstance(result, dict):
                return {"diagrams": []}
            diagrams = result.get("diagrams", [])
            if not isinstance(diagrams, list):
                return {"diagrams": []}
            # Normalize each diagram
            normalized = []
            for d in diagrams:
                if not isinstance(d, dict):
                    continue
                labels = d.get("labels", [])
                if not isinstance(labels, list):
                    labels = []
                normalized.append({
                    "present": bool(d.get("present", True)),
                    "type": str(d.get("type", "") or ""),
                    "description": str(d.get("description", "") or ""),
                    "location": str(d.get("location", "") or ""),
                    "labels": [str(lbl) for lbl in labels if lbl],
                    "caption": str(d.get("caption", "") or ""),
                    "structure_text": str(d.get("structure_text", "") or ""),
                    "formula": str(d.get("formula", "") or ""),
                    "atom_counts": self._normalize_atom_counts(d.get("atom_counts")),
                    "bond_counts": self._normalize_atom_counts(d.get("bond_counts")),
                    "bonds": self._normalize_string_list(d.get("bonds")),
                    "relationships": d.get("relationships", []),
                })
            return {"diagrams": normalized}
        except Exception as exc:
            logger.warning("qwen_ocr.stage4.failed error=%s", exc)
            return {"diagrams": []}

    # ── Safe extraction wrapper ────────────────────────────────────────────

    def _safe_extract(self, extract_fn, full_text: str, stage_name: str) -> dict[str, Any]:
        """Run a deterministic extraction function safely. Returns result or empty dict on failure."""
        try:
            result = extract_fn(full_text)
            if isinstance(result, dict):
                return result
            logger.warning("qwen_ocr.stage.%s.invalid_type type=%s", stage_name, type(result).__name__)
            return {}
        except Exception as exc:
            logger.warning("qwen_ocr.stage.%s.failed error=%s", stage_name, exc)
            return {}

    # ── Merge results ──────────────────────────────────────────────────────

    def _merge_results(
        self,
        full_text: str,
        page_has_diagram: bool,
        structure: dict[str, Any],
        equations: dict[str, Any],
        diagrams: list[dict[str, Any]],
        diagram_labels: list[str],
        selected_subject: str | None = None,
        page_number: int = 1,
    ) -> dict[str, Any]:
        """Merge all stages into the final response shape."""
        inferred_subject = self._detect_subject(full_text, diagrams)
        subject, subject_mismatch_warning = self._resolve_subject(selected_subject, inferred_subject)
        document_type = self._detect_document_type(full_text, structure, diagrams)
        filtered = self._filter_structure(full_text, structure, document_type)
        normalized_diagrams = self._normalize_merged_diagrams(diagrams, subject)
        if subject == "Chemistry":
            normalized_diagrams = self._split_merged_chemistry_diagrams(
                normalized_diagrams,
                filtered.get("headings", []),
                full_text,
            )
            normalized_diagrams = self._renumber_diagrams(normalized_diagrams, subject)
        normalized_equations = equations.get("equations", [])
        normalized_chemical_equations = equations.get("chemical_equations", [])
        warnings = self._build_extraction_warnings(
            full_text=full_text,
            subject=subject,
            document_type=document_type,
            page_has_diagram=page_has_diagram,
            diagrams=normalized_diagrams,
            equations=normalized_equations,
            chemical_equations=normalized_chemical_equations,
        )
        if subject_mismatch_warning and subject_mismatch_warning not in warnings:
            warnings.append(subject_mismatch_warning)
        blocks = self._build_blocks(
            full_text=full_text,
            structure=filtered,
            equations=normalized_equations,
            chemical_equations=normalized_chemical_equations,
            diagrams=normalized_diagrams,
            document_type=document_type,
        )
        metrics = self._build_evaluation_metrics(
            full_text=full_text,
            blocks=blocks,
            page_has_diagram=page_has_diagram,
            diagrams=normalized_diagrams,
            equations=normalized_equations,
            chemical_equations=normalized_chemical_equations,
            warnings=warnings,
        )
        merged = {
            "document_type": document_type,
            "subject": subject,
            "full_text": full_text,
            "reading_order_confidence": metrics["reading_order_quality"],
            "ocr_confidence": 0.85,
            "page_has_diagram": page_has_diagram,
            "blocks": blocks,
            "structured_json": {
                "headings": filtered.get("headings", []),
                "questions": filtered.get("questions", []),
                "answers": filtered.get("answers", []),
            },
            "headings": filtered.get("headings", []),
            "questions": filtered.get("questions", []),
            "answers": filtered.get("answers", []),
            "equations": normalized_equations,
            "chemical_equations": normalized_chemical_equations,
            "scientific_notation": equations.get("scientific_notation", []),
            "diagrams": normalized_diagrams,
            "diagram_labels": diagram_labels,
            "tables": [],
            "captions": [],
            "crop_regions": [],
            "diagram_present": page_has_diagram,
            "extraction_warnings": warnings,
            "evaluation_metrics": metrics,
        }
        if subject == "Chemistry":
            merged["chemistry_extraction"] = self._build_chemistry_extraction(
                document_type=document_type,
                subject=subject,
                full_text=full_text,
                page_has_diagram=page_has_diagram,
                structure=filtered,
                equations=normalized_equations,
                chemical_equations=normalized_chemical_equations,
                diagrams=normalized_diagrams,
                tables=merged["tables"],
                ocr_confidence=merged["ocr_confidence"],
                extraction_warnings=warnings,
            )
        if subject == "Mathematics":
            merged["mathematics_extraction"] = self._build_mathematics_extraction(
                document_type=document_type,
                subject=subject,
                full_text=full_text,
                page_has_diagram=page_has_diagram,
                structure=filtered,
                equations=normalized_equations,
                diagrams=normalized_diagrams,
                ocr_confidence=merged["ocr_confidence"],
                extraction_warnings=warnings,
            )
        if subject == "Physics":
            merged["physics_extraction"] = self._build_physics_extraction(
                document_type=document_type,
                subject=subject,
                full_text=full_text,
                page_has_diagram=page_has_diagram,
                structure=filtered,
                equations=normalized_equations,
                diagrams=normalized_diagrams,
                ocr_confidence=merged["ocr_confidence"],
                extraction_warnings=warnings,
            )
        if subject == "Biology":
            merged["biology_extraction"] = self._build_biology_extraction(
                document_type=document_type,
                subject=subject,
                full_text=full_text,
                page_has_diagram=page_has_diagram,
                structure=filtered,
                diagrams=normalized_diagrams,
                ocr_confidence=merged["ocr_confidence"],
                extraction_warnings=warnings,
            )
        canonical_document = self.document_ai_pipeline.build_from_legacy(
            page_number=page_number,
            legacy_payload=merged,
        )
        return self.legacy_ocr_adapter.attach(merged, canonical_document)

    def _resolve_subject(self, selected_subject: str | None, inferred_subject: str) -> tuple[str, str | None]:
        normalized = str(selected_subject or "").strip()
        if not normalized:
            return inferred_subject, None
        canonical_map = {
            "chemistry": "Chemistry",
            "mathematics": "Mathematics",
            "maths": "Mathematics",
            "math": "Mathematics",
            "physics": "Physics",
            "biology": "Biology",
            "hindi": "Hindi",
            "english": "English",
        }
        canonical = canonical_map.get(normalized.lower(), normalized)
        if inferred_subject != "Unknown" and canonical != inferred_subject:
            return canonical, f"subject_mismatch_selected_{canonical.lower()}_inferred_{inferred_subject.lower()}"
        return canonical, None

    def _detect_subject(self, full_text: str, diagrams: list[dict[str, Any]]) -> str:
        text = full_text.lower()
        if detect_language_from_text(full_text, "en") == "hi":
            return "Hindi"
        if any(word in text for word in ("flower", "heart", "cell", "reproduction", "chlorophyll", "trophic")):
            return "Biology"
        if any(
            word in text
            for word in (
                "chemistry",
                "benzene",
                "covalent bond",
                "covalent bonds",
                "alkane",
                "reaction",
                "ch₃",
                "ch₂",
                "h-c",
                "c-c",
                "aldehyde",
                "aldehydes",
                "ketone",
                "ketones",
                "carboxylic acid",
                "carboxylic acids",
                "acylhalide",
                "acyl halide",
                "amide",
                "ester",
                "alkyl",
                "aryl",
            )
        ):
            return "Chemistry"
        if any(arrow in full_text for arrow in ("→", "->", "⇌")) and re.search(r"[A-Z][a-z]?[0-9₀₁₂₃₄₅₆₇₈₉]*\s*\+\s*[A-Z][a-z]?", full_text):
            return "Chemistry"
        if any(word in text for word in ("lens", "ampere", "force", "current", "wave", "vacuum", "light in glass")):
            return "Physics"
        if any(
            word in text
            for word in (
                "triangle",
                "surface area",
                "geometry",
                "cube",
                "hemisphere",
                "radius",
                "diameter",
                "matrix",
                "determinant",
                "trigonometry",
                "prove",
                "lhs",
                "rhs",
                "tan ",
                "sin",
                "cos",
                "cosec",
                "sec²",
                "sec^2",
                "a⁻¹",
                "a^-1",
            )
        ):
            return "Mathematics"
        if any(word in text for word in ("essay", "poem", "grammar", "noun", "verb")):
            return "English"
        for diagram in diagrams:
            dtype = str(diagram.get("type") or "")
            if dtype in {"chemistry_structure", "organic_structural_formula"}:
                return "Chemistry"
            if dtype == "physics_diagram":
                return "Physics"
            if dtype == "biology_diagram":
                return "Biology"
            if dtype == "geometry_figure":
                return "Mathematics"
        return "Unknown"

    def _detect_document_type(self, full_text: str, structure: dict[str, Any], diagrams: list[dict[str, Any]]) -> str:
        text = full_text.lower()
        if self._looks_like_chemistry_notes(full_text, structure):
            return "Chemistry Notes"
        if structure.get("headings") and not any(marker in text for marker in ("?", "what", "define", "explain", "choose")):
            return "Handwritten Notes"
        if diagrams and len(diagrams) >= max(1, len(full_text.splitlines()) // 8):
            return "Diagram Notes"
        if structure.get("questions") and any(marker in text for marker in ("ans", "answer", "उत्तर")):
            return "Answer Sheet"
        if structure.get("questions"):
            return "Question Paper" if any(token in text for token in ("what", "define", "explain", "choose", "?")) else "Worksheet"
        if structure.get("headings") and len(full_text.splitlines()) >= 2:
            return "Handwritten Notes"
        return "Unknown"

    def _filter_structure(self, full_text: str, structure: dict[str, Any], document_type: str) -> dict[str, Any]:
        headings = structure.get("headings", [])
        questions = structure.get("questions", [])
        answers = structure.get("answers", [])
        if document_type in {"Handwritten Notes", "Chemistry Notes"}:
            questions = [q for q in questions if self._looks_like_real_question(q)]
            answers = [a for a in answers if self._looks_like_real_answer(a)]
        if document_type == "Chemistry Notes":
            headings = self._recover_chemistry_headings(full_text, headings)
        return {"headings": headings, "questions": questions, "answers": answers}

    def _looks_like_real_question(self, question: dict[str, Any]) -> bool:
        text = str(question.get("text") or "").strip().lower()
        return any(marker in text for marker in ("?", "what", "define", "explain", "state", "why", "how"))

    def _looks_like_real_answer(self, answer: dict[str, Any]) -> bool:
        text = str(answer.get("text") or "").strip()
        return bool(text)

    def _normalize_merged_diagrams(self, diagrams: list[dict[str, Any]], subject: str) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for index, diagram in enumerate(diagrams, start=1):
            item = dict(diagram)
            labels = [str(label) for label in item.get("labels", [])] if isinstance(item.get("labels"), list) else []
            dtype = self._diagram_type(item, subject)
            item["diagram_id"] = f"d{index}"
            item["type"] = dtype
            item["title"] = str(item.get("title") or "")
            item["description"] = str(item.get("description") or "")
            item["labels"] = labels
            item["caption"] = str(item.get("caption") or "")
            item["dimensions"] = self._normalize_string_list(item.get("dimensions"))
            item["relationships"] = self._normalize_string_list(item.get("relationships"))
            item["confidence"] = float(item.get("confidence") or 0.85)
            item["needs_review"] = bool(item.get("needs_review", dtype == "chemistry_structure"))
            if dtype == "chemistry_structure":
                item["structure_text"] = str(item.get("structure_text") or "")
                item["formula"] = str(item.get("formula") or "")
                item["atom_counts"] = self._normalize_atom_counts(item.get("atom_counts"))
                item["bond_counts"] = self._normalize_atom_counts(item.get("bond_counts"))
                item["bonds"] = self._normalize_string_list(item.get("bonds"))
            normalized.append(item)
        return normalized

    def _looks_like_chemistry_notes(self, full_text: str, structure: dict[str, Any]) -> bool:
        lowered = full_text.lower()
        heading_texts = " ".join(str(item.get("text") or "").lower() for item in structure.get("headings", []))
        markers = (
            "general formula",
            "structure of ",
            "trick to calculate",
            "cycloalkenes",
            "cycloalkynes",
            "covalant bonds",
            "covalent bonds",
            "aldehydes",
            "ketones",
            "ketons",
            "carboxylic acids",
            "acylhalide",
            "acyl halide",
            "amide",
            "ester",
        )
        return any(marker in lowered or marker in heading_texts for marker in markers)

    def _canonical_chemistry_heading(self, line: str) -> str:
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith("general formula"):
            return "General formula"
        if lowered.startswith("trick to calculate"):
            return stripped.rstrip(":")
        if lowered.startswith("structure of "):
            return stripped.rstrip()
        return stripped

    def _recover_chemistry_headings(self, full_text: str, headings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        recovered = [dict(item) for item in headings if str(item.get("text") or "").strip()]
        seen = {str(item.get("text") or "").strip().rstrip(":").lower() for item in recovered}
        patterns = [
            r"^Cycloalkenes.*Cycloalkynes.*$",
            r"^General formula.*$",
            r"^Structure of .+?:?$",
            r"^Trick to calculate .+?:?$",
        ]
        lines = [line.strip() for line in full_text.splitlines() if line.strip()]
        if len(lines) >= 2 and any(token in lines[0].lower() for token in ("aldehyd", "keton")) and "carboxylic" in lines[1].lower():
            combined = f"{lines[0]} {lines[1]}".strip()
            key = combined.rstrip(":").strip().lower()
            if key not in seen:
                recovered.insert(0, {"text": combined})
                seen.add(key)
        for line in lines:
            if any(re.match(pattern, line, flags=re.IGNORECASE) for pattern in patterns):
                canonical = self._canonical_chemistry_heading(line)
                key = canonical.rstrip(":").strip().lower()
                if key not in seen:
                    recovered.append({"text": canonical})
                    seen.add(key)
        return recovered

    def _renumber_diagrams(self, diagrams: list[dict[str, Any]], subject: str) -> list[dict[str, Any]]:
        renumbered: list[dict[str, Any]] = []
        for index, diagram in enumerate(diagrams, start=1):
            item = dict(diagram)
            item["diagram_id"] = f"d{index}"
            item["type"] = self._diagram_type(item, subject)
            renumbered.append(item)
        return renumbered

    def _diagram_type(self, diagram: dict[str, Any], subject: str) -> str:
        dtype = str(diagram.get("type") or "")
        content = " ".join(
            [
                dtype.lower(),
                str(diagram.get("description") or "").lower(),
                str(diagram.get("caption") or "").lower(),
                " ".join(str(label).lower() for label in diagram.get("labels", []) if isinstance(label, str)),
            ]
        )
        if any(token in content for token in ("benzene", "cyclo", "c-h", "c=c", "bond", "ch₃", "ch₂", "carbon")):
            return "chemistry_structure"
        if any(token in content for token in ("cube", "hemisphere", "triangle", "radius", "diameter", "angle")):
            return "geometry_figure"
        if "graph" in content or "x-axis" in content or "y-axis" in content:
            return "graph"
        if any(token in content for token in ("wave", "lens", "toroid", "current", "field", "vector")):
            return "physics_diagram"
        if any(token in content for token in ("flower", "heart", "cell", "stamen", "pistil", "root", "leaf")):
            return "biology_diagram"
        if any(token in content for token in ("flow", "process", "cycle")):
            return "flowchart"
        if "table" in content:
            return "table_diagram"
        if "map" in content:
            return "map"
        return {
            "Chemistry": "chemistry_structure",
            "Physics": "physics_diagram",
            "Biology": "biology_diagram",
            "Mathematics": "geometry_figure",
        }.get(subject, "unknown_diagram")

    def _build_blocks(
        self,
        full_text: str,
        structure: dict[str, Any],
        equations: list[dict[str, Any]],
        chemical_equations: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
        document_type: str,
    ) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        order = 1
        equation_texts = {entry.get("text", "") for entry in equations}
        chem_texts = {entry.get("text", "") for entry in chemical_equations}
        heading_texts = {entry.get("text", "") for entry in structure.get("headings", [])}
        question_texts = {entry.get("text", "") for entry in structure.get("questions", [])}
        answer_texts = {entry.get("text", "") for entry in structure.get("answers", [])}
        for idx, line in enumerate([line.strip() for line in full_text.splitlines() if line.strip()], start=1):
            block_type = "paragraph"
            if idx == 1 and (line in heading_texts or document_type == "Handwritten Notes"):
                block_type = "title"
            elif line in heading_texts:
                block_type = "heading"
            elif line in chem_texts:
                block_type = "chemical_equation"
            elif line in equation_texts:
                block_type = "equation"
            elif line in question_texts:
                block_type = "question"
            elif line in answer_texts:
                block_type = "answer"
            elif line.startswith(("-", "*", "•")):
                block_type = "bullet"
            if self._looks_like_flattened_structure_line(line):
                block_type = "paragraph"
            blocks.append({
                "block_id": f"b{order}",
                "type": block_type if block_type in {"title", "heading", "subheading", "paragraph", "bullet", "question", "answer", "equation", "chemical_equation", "diagram", "table", "caption", "label", "unknown"} else "unknown",
                "text": line,
                "order": order,
                "confidence": 0.85,
            })
            order += 1
        for diagram in diagrams:
            blocks.append({
                "block_id": f"b{order}",
                "type": "diagram",
                "text": str(diagram.get("caption") or diagram.get("description") or diagram.get("type") or ""),
                "order": order,
                "confidence": float(diagram.get("confidence") or 0.85),
            })
            order += 1
        return blocks

    def _build_extraction_warnings(
        self,
        full_text: str,
        subject: str,
        document_type: str,
        page_has_diagram: bool,
        diagrams: list[dict[str, Any]],
        equations: list[dict[str, Any]],
        chemical_equations: list[dict[str, Any]],
    ) -> list[str]:
        warnings: list[str] = []
        if page_has_diagram and diagrams and any(not item.get("labels") for item in diagrams):
            warnings.append("diagram_detected_but_labels_incomplete")
        if "\\frac" in full_text or ("=" in full_text and "/" in full_text and "\n" in full_text):
            warnings.append("equation_format_may_be_incomplete")
        if subject == "Chemistry" and ("H-C" in full_text or "H - C" in full_text) and "|" not in full_text:
            warnings.append("chemistry_structure_may_be_flattened")
        if subject == "Chemistry" and self._looks_like_chemistry_notes(full_text, {"headings": []}) and not self._recover_chemistry_headings(full_text, []):
            warnings.append("section_heading_recovery_uncertain")
        if subject == "Chemistry" and any(self._diagram_contains_multiple_structures(item) for item in diagrams):
            warnings.append("multiple_structures_merged_by_model")
        if subject == "Hindi" and "[unclear]" in full_text:
            warnings.append("hindi_handwriting_low_confidence")
        if "ev/(2πr)" not in full_text and "2πr" in full_text and "\n" in full_text:
            warnings.append("math_fraction_layout_uncertain")
        if not equations and any(token in full_text for token in ("=", "×", "÷", "/")):
            warnings.append("normal_text_was_removed_from_equations")
        if document_type == "Handwritten Notes" and chemical_equations and not any("→" in entry.get("text", "") for entry in chemical_equations):
            warnings.append("chemical_equation_classification_uncertain")
        return warnings

    def _build_evaluation_metrics(
        self,
        full_text: str,
        blocks: list[dict[str, Any]],
        page_has_diagram: bool,
        diagrams: list[dict[str, Any]],
        equations: list[dict[str, Any]],
        chemical_equations: list[dict[str, Any]],
        warnings: list[str],
    ) -> dict[str, Any]:
        line_count = max(len([line for line in full_text.splitlines() if line.strip()]), 1)
        block_count = len(blocks)
        text_coverage = min(1.0, block_count / line_count) if full_text.strip() else 0.0
        reading_order_quality = 0.9 if block_count else 0.0
        layout_quality = min(1.0, 0.5 + (block_count / max(line_count, 1)) * 0.5) if block_count else 0.0
        diagram_quality = None if not page_has_diagram else (0.85 if diagrams else 0.2)
        equation_quality = None if not (equations or chemical_equations) else 0.85
        structure_quality = 0.3 if "chemistry_structure_may_be_flattened" in warnings else (0.85 if diagrams else 0.7)
        needs_teacher_review = bool(warnings)
        return {
            "text_coverage": round(text_coverage, 3),
            "reading_order_quality": round(reading_order_quality, 3),
            "layout_quality": round(layout_quality, 3),
            "diagram_quality": diagram_quality,
            "equation_quality": equation_quality,
            "structure_quality": round(structure_quality, 3),
            "needs_teacher_review": needs_teacher_review,
        }

    def _build_chemistry_extraction(
        self,
        document_type: str,
        subject: str,
        full_text: str,
        page_has_diagram: bool,
        structure: dict[str, Any],
        equations: list[dict[str, Any]],
        chemical_equations: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
        tables: list[dict[str, Any]],
        ocr_confidence: float,
        extraction_warnings: list[str],
    ) -> dict[str, Any]:
        split_diagrams = self._renumber_diagrams(
            self._split_merged_chemistry_diagrams(diagrams, structure.get("headings", []), full_text),
            subject,
        )
        molecular_structures = self._to_molecular_structures(split_diagrams)
        chemistry_warnings = [warning for warning in extraction_warnings if warning.startswith("chemistry_")]
        for warning in extraction_warnings:
            if warning in {"multiple_structures_merged_by_model", "section_heading_recovery_uncertain"} and warning not in chemistry_warnings:
                chemistry_warnings.append(warning)
        if molecular_structures and any(item.get("needs_review") for item in molecular_structures):
            if "structure_connectivity_not_visible" not in chemistry_warnings:
                chemistry_warnings.append("structure_connectivity_not_visible")
        numerical_steps = self._extract_numerical_steps(full_text, equations)
        if any(step.get("layout_uncertain") for step in numerical_steps):
            if "numerical_step_layout_uncertain" not in chemistry_warnings:
                chemistry_warnings.append("numerical_step_layout_uncertain")
        filtered_chemical_equations: list[dict[str, Any]] = []
        for entry in chemical_equations:
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            if self._looks_like_true_chemical_equation(text):
                filtered_chemical_equations.append(entry)
        if filtered_chemical_equations and not any(self._equation_has_conditions(str(entry.get("text") or "")) for entry in filtered_chemical_equations):
            if "equation_conditions_may_be_incomplete" not in chemistry_warnings:
                chemistry_warnings.append("equation_conditions_may_be_incomplete")
        reaction_information = self._extract_reaction_information(full_text)
        if filtered_chemical_equations and not reaction_information:
            chemistry_warnings.append("reaction_name_missing")
        needs_teacher_review = bool(chemistry_warnings) or any(item.get("needs_review") for item in molecular_structures)
        blocks = self._build_blocks(
            full_text=full_text,
            structure=structure,
            equations=equations,
            chemical_equations=filtered_chemical_equations,
            diagrams=split_diagrams,
            document_type=document_type,
        )
        return {
            "document_type": document_type,
            "subject": subject,
            "topic": self._chemistry_topic(full_text, structure.get("headings", []), split_diagrams),
            "question_type": self._chemistry_question_type(full_text, structure, split_diagrams),
            "page_has_diagram": page_has_diagram,
            "full_text": full_text,
            "headings": structure.get("headings", []),
            "questions": structure.get("questions", []),
            "answers": structure.get("answers", []),
            "chemical_formulae": self._extract_chemical_formulae(full_text),
            "chemical_equations": filtered_chemical_equations,
            "reaction_information": reaction_information,
            "molecular_structures": molecular_structures,
            "numerical_steps": numerical_steps,
            "tables": tables,
            "graphs": self._extract_graphs(split_diagrams, full_text),
            "ocr_confidence": ocr_confidence,
            "needs_teacher_review": needs_teacher_review,
            "warnings": chemistry_warnings,
            "header": self._extract_note_header_fields(full_text, blocks),
            "content": self._build_chemistry_notes_content(
                full_text=full_text,
                headings=structure.get("headings", []),
                diagrams=split_diagrams,
            ),
        }

    def _build_mathematics_extraction(
        self,
        document_type: str,
        subject: str,
        full_text: str,
        page_has_diagram: bool,
        structure: dict[str, Any],
        equations: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
        ocr_confidence: float,
        extraction_warnings: list[str],
    ) -> dict[str, Any]:
        geometry_figures = [d for d in diagrams if str(d.get("type") or "") == "geometry_figure"]
        return {
            "document_type": document_type,
            "subject": subject,
            "topic": self._mathematics_topic(full_text, structure),
            "question_type": self._mathematics_question_type(full_text, equations, geometry_figures),
            "page_has_diagram": page_has_diagram,
            "full_text": full_text,
            "headings": structure.get("headings", []),
            "questions": structure.get("questions", []),
            "answers": structure.get("answers", []),
            "equations": equations,
            "numerical_steps": self._extract_numerical_steps(full_text, equations),
            "geometry_figures": geometry_figures,
            "matrix_expressions": self._extract_matrix_expressions(full_text, equations),
            "trigonometry_steps": self._extract_trigonometry_steps(full_text, equations),
            "units": self._extract_units(full_text),
            "ocr_confidence": ocr_confidence,
            "warnings": [w for w in extraction_warnings if "chemistry_" not in w],
        }

    def _build_physics_extraction(
        self,
        document_type: str,
        subject: str,
        full_text: str,
        page_has_diagram: bool,
        structure: dict[str, Any],
        equations: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
        ocr_confidence: float,
        extraction_warnings: list[str],
    ) -> dict[str, Any]:
        graphs = self._extract_graphs(diagrams, full_text)
        physics_diagrams = [d for d in diagrams if str(d.get("type") or "") == "physics_diagram"]
        return {
            "document_type": document_type,
            "subject": subject,
            "page_has_diagram": page_has_diagram,
            "full_text": full_text,
            "headings": structure.get("headings", []),
            "questions": structure.get("questions", []),
            "answers": structure.get("answers", []),
            "equations": equations,
            "numerical_steps": self._extract_numerical_steps(full_text, equations),
            "units": self._extract_units(full_text),
            "graphs": graphs,
            "diagrams": physics_diagrams,
            "ocr_confidence": ocr_confidence,
            "warnings": [w for w in extraction_warnings if "chemistry_" not in w],
        }

    def _build_biology_extraction(
        self,
        document_type: str,
        subject: str,
        full_text: str,
        page_has_diagram: bool,
        structure: dict[str, Any],
        diagrams: list[dict[str, Any]],
        ocr_confidence: float,
        extraction_warnings: list[str],
    ) -> dict[str, Any]:
        biology_diagrams = [d for d in diagrams if str(d.get("type") or "") == "biology_diagram"]
        definitions = [line.strip() for line in full_text.splitlines() if " - " in line and len(line.split()) > 2]
        return {
            "document_type": document_type,
            "subject": subject,
            "page_has_diagram": page_has_diagram,
            "full_text": full_text,
            "headings": structure.get("headings", []),
            "questions": structure.get("questions", []),
            "answers": structure.get("answers", []),
            "definitions": definitions,
            "diagrams": biology_diagrams,
            "ocr_confidence": ocr_confidence,
            "warnings": [w for w in extraction_warnings if "chemistry_" not in w],
        }

    def _extract_chemical_formulae(self, full_text: str) -> list[str]:
        formula_pattern = re.compile(
            r"(?<![A-Za-z0-9])(?:[A-Z][a-z]?(?:[0-9₀₁₂₃₄₅₆₇₈₉]+)?)+(?:·(?:[0-9₀₁₂₃₄₅₆₇₈₉]+)?(?:[A-Z][a-z]?(?:[0-9₀₁₂₃₄₅₆₇₈₉]+)?)+)*(?![A-Za-z])"
        )
        symbolic_formula_pattern = re.compile(r"\bCnH[0-9n₀₁₂₃₄₅₆₇₈₉\-]+\b", flags=re.IGNORECASE)
        results: list[str] = []
        seen: set[str] = set()
        for line in full_text.splitlines():
            for match in symbolic_formula_pattern.finditer(line):
                token = match.group(0).strip()
                if token not in seen:
                    seen.add(token)
                    results.append(token)
            for match in formula_pattern.finditer(line):
                token = match.group(0).strip()
                if len(token) < 2 or token in seen:
                    continue
                if token.lower() in {"no", "sp", "dna"}:
                    continue
                if not any(char.isdigit() or char in "₀₁₂₃₄₅₆₇₈₉·" for char in token):
                    continue
                seen.add(token)
                results.append(token)
        return results

    def _normalize_student_answers(self, answers: list[Any]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for item in answers:
            if not isinstance(item, dict):
                continue
            formulas = item.get("chemical_formulas")
            normalized.append({
                "topic": str(item.get("topic") or ""),
                "normalized_text": str(item.get("normalized_text") or ""),
                "chemical_formulas": [str(entry) for entry in formulas if str(entry).strip()] if isinstance(formulas, list) else [],
                "diagram_description": str(item.get("diagram_description") or "None"),
                "calculations": str(item.get("calculations") or "None"),
            })
        return normalized

    def _fallback_student_answers(
        self,
        full_text: str,
        chemistry_extraction: dict[str, Any],
    ) -> list[dict[str, Any]]:
        content = chemistry_extraction.get("content", []) if isinstance(chemistry_extraction, dict) else []
        if not isinstance(content, list):
            content = []
        fallback: list[dict[str, Any]] = []
        for section in content:
            if not isinstance(section, dict):
                continue
            topic = str(section.get("section") or "")
            normalized_text = self._student_answer_text_from_section(section)
            formulas = self._unicode_formula_list_from_section(section)
            diagram_description = "None"
            if section.get("structure_diagram") == "present":
                properties = section.get("properties")
                if isinstance(properties, list):
                    bond_values = [
                        str(prop.get("value") or "")
                        for prop in properties
                        if isinstance(prop, dict) and str(prop.get("property") or "").lower() == "bond type"
                    ]
                    diagram_description = bond_values[0] if bond_values else "Chemical structure diagram"
            calculations = "None"
            method = section.get("method")
            if isinstance(method, dict):
                example = method.get("example")
                if isinstance(example, dict):
                    calculations = str(example.get("calculation") or "None").replace("⇒", "=")
            fallback.append({
                "topic": topic,
                "normalized_text": normalized_text,
                "chemical_formulas": formulas,
                "diagram_description": diagram_description,
                "calculations": calculations,
            })
        if fallback:
            return fallback
        return [{
            "topic": str(chemistry_extraction.get("topic") or "Chemistry"),
            "normalized_text": full_text,
            "chemical_formulas": [self._unicode_formula_text(item) for item in self._extract_chemical_formulae(full_text)],
            "diagram_description": "Chemical structure diagram" if "[Diagram]" in full_text else "None",
            "calculations": "None",
        }]

    def _student_answer_text_from_section(self, section: dict[str, Any]) -> str:
        if isinstance(section.get("points"), list):
            return "\n".join(str(item) for item in section["points"] if str(item).strip())
        if isinstance(section.get("formulas"), list):
            lines: list[str] = []
            for item in section["formulas"]:
                if not isinstance(item, dict):
                    continue
                compound = str(item.get("compound") or "").strip()
                formula = self._unicode_formula_text(str(item.get("formula") or ""))
                note = str(item.get("note") or "").strip()
                line = f"{compound}: {formula}".strip(": ")
                if note:
                    line = f"{line} ({note})"
                lines.append(line)
            return "\n".join(lines)
        if isinstance(section.get("properties"), list):
            lines = []
            for item in section["properties"]:
                if not isinstance(item, dict):
                    continue
                lines.append(f'{item.get("property", "")}: {item.get("value", "")}'.strip(": "))
            return "\n".join(lines)
        if isinstance(section.get("method"), dict):
            method = section["method"]
            parts = []
            if method.get("compound_type") and method.get("formula"):
                parts.append(f'{method["compound_type"]}: {method["formula"]}')
            example = method.get("example")
            if isinstance(example, dict):
                parts.append(
                    f'{example.get("compound", "")} ({example.get("molecular_formula", "")}): {example.get("calculation", "")}'.strip()
                )
            return "\n".join(part for part in parts if part.strip())
        return ""

    def _unicode_formula_list_from_section(self, section: dict[str, Any]) -> list[str]:
        formulas: list[str] = []
        if isinstance(section.get("formulas"), list):
            for item in section["formulas"]:
                if isinstance(item, dict):
                    value = str(item.get("formula") or "").strip()
                    if value:
                        formulas.append(self._unicode_formula_text(value))
        if isinstance(section.get("properties"), list):
            for item in section["properties"]:
                if isinstance(item, dict) and str(item.get("property") or "").lower() == "formula":
                    value = str(item.get("value") or "").strip()
                    if value:
                        formulas.append(self._unicode_formula_text(value))
        if isinstance(section.get("method"), dict):
            example = section["method"].get("example")
            if isinstance(example, dict):
                value = str(example.get("molecular_formula") or "").strip()
                if value:
                    formulas.append(self._unicode_formula_text(value))
        return formulas

    def _unicode_formula_text(self, text: str) -> str:
        mapping = str.maketrans({
            "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
            "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
            "-": "₋", "n": "ₙ",
        })
        result: list[str] = []
        subscript_mode = False
        for char in text:
            if char.isalpha() and char.isupper():
                subscript_mode = True
                result.append(char)
                continue
            if char in "0123456789-" and subscript_mode:
                result.append(char.translate(mapping))
                continue
            if char == "n" and subscript_mode:
                result.append(char.translate(mapping))
                continue
            result.append(char)
        return "".join(result)

    def _extract_reaction_information(self, full_text: str) -> list[dict[str, Any]]:
        pattern = re.compile(
            r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\s+"
            r"(Reduction|Oxidation|Reaction|Substitution|Addition|Elimination|Hydrogenation|Halogenation|Nitration)\b"
        )
        results: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for match in pattern.finditer(full_text):
            reaction_name = f"{match.group(1)} {match.group(2)}"
            reaction_type = match.group(2)
            key = (reaction_name, reaction_type)
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "reaction_name": reaction_name,
                "reaction_type": reaction_type,
                "confidence": 0.85,
            })
        return results

    def _extract_numerical_steps(self, full_text: str, equations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        step_texts: list[str] = []
        equation_texts = [str(entry.get("text") or "").strip() for entry in equations if str(entry.get("text") or "").strip()]
        for line in [line.strip() for line in full_text.splitlines() if line.strip()]:
            if self._looks_like_numerical_step(line) and not self._looks_like_formula_note_line(line) and line not in step_texts:
                step_texts.append(line)
        for text in equation_texts:
            if self._looks_like_numerical_step(text) and not self._looks_like_formula_note_line(text) and text not in step_texts:
                step_texts.append(text)
        return [
            {
                "step": text,
                "order": index,
                "layout_uncertain": "/" in text and "=" in text and not any(char.isdigit() for char in text.split("/")[-1]),
            }
            for index, text in enumerate(step_texts, start=1)
        ]

    def _extract_graphs(self, diagrams: list[dict[str, Any]], full_text: str) -> list[dict[str, Any]]:
        graphs: list[dict[str, Any]] = []
        for diagram in diagrams:
            dtype = str(diagram.get("type") or "")
            caption = str(diagram.get("caption") or "")
            description = str(diagram.get("description") or "")
            labels = [str(label) for label in diagram.get("labels", []) if isinstance(label, str)]
            haystack = " ".join([dtype, caption, description, *labels]).lower()
            if dtype == "graph" or any(token in haystack for token in ("titration", "energy profile", "reaction coordinate", "potential graph", "x-axis", "y-axis")):
                graphs.append({
                    "diagram_id": str(diagram.get("diagram_id") or ""),
                    "type": dtype or "graph",
                    "caption": caption,
                    "labels": labels,
                })
        return graphs

    def _extract_units(self, full_text: str) -> list[str]:
        matches = re.findall(r"\b(?:cm|mm|m|km|N|J|W|V|A|Ω|Hz|m/s|m/s\^2|kg|g)\b", full_text)
        seen: set[str] = set()
        units: list[str] = []
        for item in matches:
            if item not in seen:
                seen.add(item)
                units.append(item)
        return units

    def _extract_matrix_expressions(self, full_text: str, equations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        lines = [line.strip() for line in full_text.splitlines() if line.strip()]
        equation_texts = [str(entry.get("text") or "").strip() for entry in equations if str(entry.get("text") or "").strip()]
        candidates = lines + [text for text in equation_texts if text not in lines]
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        patterns = (
            re.compile(r"\bmatrix\b", re.IGNORECASE),
            re.compile(r"\b[A-Z]\s*x\s*=\s*[A-Z]\b"),
            re.compile(r"\b[A-Z][⁻-]?[1]?\s*[A-Z]?\b"),
            re.compile(r"\|[A-Z]\|"),
        )
        for index, text in enumerate(candidates, start=1):
            if text in seen:
                continue
            if any(pattern.search(text) for pattern in patterns):
                seen.add(text)
                results.append({"text": text, "order": index})
        return results

    def _extract_trigonometry_steps(self, full_text: str, equations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        lines = [line.strip() for line in full_text.splitlines() if line.strip()]
        equation_texts = [str(entry.get("text") or "").strip() for entry in equations if str(entry.get("text") or "").strip()]
        candidates = lines + [text for text in equation_texts if text not in lines]
        trig_pattern = re.compile(r"\b(?:sin|cos|tan|cot|sec|cosec|lhs|rhs)\b|[θ°]", re.IGNORECASE)
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, text in enumerate(candidates, start=1):
            if text in seen:
                continue
            if trig_pattern.search(text):
                seen.add(text)
                results.append({"text": text, "order": index})
        return results

    def _mathematics_topic(self, full_text: str, structure: dict[str, Any]) -> str:
        for heading in structure.get("headings", []):
            text = str(heading.get("text") or "").strip()
            if text:
                return text
        lowered = full_text.lower()
        if "matrix" in lowered:
            return "Matrices"
        if any(token in lowered for token in ("sin", "cos", "tan", "cosec", "sec", "trigonometry")):
            return "Trigonometry"
        first_line = next((line.strip() for line in full_text.splitlines() if line.strip()), "")
        return first_line

    def _mathematics_question_type(
        self,
        full_text: str,
        equations: list[dict[str, Any]],
        geometry_figures: list[dict[str, Any]],
    ) -> str:
        lowered = full_text.lower()
        if "matrix" in lowered or any("A x = B" in str(entry.get("text") or "") for entry in equations):
            return "Matrix"
        if any(token in lowered for token in ("sin", "cos", "tan", "cosec", "sec", "lhs", "rhs", "prove")):
            return "Trigonometry"
        if geometry_figures:
            return "Geometry"
        return "General"

    def _to_molecular_structures(self, diagrams: list[dict[str, Any]]) -> list[dict[str, Any]]:
        structures: list[dict[str, Any]] = []
        for diagram in diagrams:
            if str(diagram.get("type") or "") != "chemistry_structure":
                continue
            atoms = self._normalize_visible_atoms(diagram.get("atoms"))
            bonds = self._normalize_visible_bonds(diagram.get("graph_bonds") or diagram.get("connectivity_bonds"))
            needs_review = bool(diagram.get("needs_review")) or not atoms or not bonds
            structures.append({
                "id": str(diagram.get("diagram_id") or ""),
                "title": str(diagram.get("title") or ""),
                "formula_if_written": str(diagram.get("formula") or ""),
                "labels": [str(label) for label in diagram.get("labels", []) if isinstance(label, str)],
                "atoms": atoms,
                "bonds": bonds,
                "functional_groups_written": self._normalize_string_list(diagram.get("functional_groups_written")),
                "diagram_caption": str(diagram.get("caption") or ""),
                "confidence": float(diagram.get("confidence") or 0.85),
                "needs_review": needs_review,
            })
        return structures

    def _extract_note_header_fields(self, full_text: str, blocks: list[dict[str, Any]]) -> dict[str, str]:
        del full_text, blocks
        return {"date": "", "page": ""}

    def _build_chemistry_notes_content(
        self,
        full_text: str,
        headings: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        sections = self._group_chemistry_sections(full_text, headings, diagrams)
        matched = self._match_diagrams_to_chemistry_sections(sections, diagrams)
        content: list[dict[str, Any]] = []
        for section in matched:
            title = section["section"]
            lines = section["lines"]
            lowered = title.lower()
            entry: dict[str, Any] = {"section": title}
            if lowered.startswith("general formula"):
                formulas: list[dict[str, str]] = []
                for line in lines:
                    formula_match = re.search(r"(CnH[0-9n₀₁₂₃₄₅₆₇₈₉\-]+)\s*\[([^\]]+)\](?:\s*\(([^)]+)\))?", line, flags=re.IGNORECASE)
                    if formula_match:
                        item = {
                            "compound": formula_match.group(2).strip(),
                            "formula": formula_match.group(1).strip(),
                        }
                        if formula_match.group(3):
                            item["note"] = formula_match.group(3).strip()
                        formulas.append(item)
                if formulas:
                    entry["formulas"] = formulas
            elif lowered.startswith("structure of "):
                properties: list[dict[str, str]] = []
                for line in lines:
                    if ":" in line:
                        left, right = [part.strip() for part in line.split(":", 1)]
                        if left and right:
                            properties.append({"property": left, "value": right})
                            continue
                    if line:
                        properties.append({"property": "Bond Type", "value": line})
                if properties:
                    entry["properties"] = properties
                if section.get("diagram_present"):
                    entry["structure_diagram"] = "present"
            elif lowered.startswith("trick to calculate"):
                method: dict[str, Any] = {}
                for line in lines:
                    if "→" in line and not method:
                        left, right = [part.strip() for part in line.split("→", 1)]
                        method["compound_type"] = left
                        method["formula"] = right
                    elif re.search(r"\b(?:Eg|Eq)\b", line, flags=re.IGNORECASE):
                        example_match = re.search(r"(?:Eg|Eq)\s*:\s*([^(]+)\(([^)]+)\)\s*[⇒→]\s*(.+)", line, flags=re.IGNORECASE)
                        if example_match:
                            method["example"] = {
                                "compound": example_match.group(1).strip(),
                                "molecular_formula": example_match.group(2).strip(),
                                "calculation": example_match.group(3).strip(),
                            }
                if method:
                    entry["method"] = method
            else:
                points = [line for line in lines if line]
                if points and title.lower().startswith("cycloalkenes") and points[0].startswith("("):
                    points[0] = f"{title} {points[0]}".strip()
                if points:
                    entry["points"] = points
            content.append(entry)
        return content

    def _group_chemistry_sections(
        self,
        full_text: str,
        headings: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        del diagrams
        recovered_headings = self._recover_chemistry_headings(full_text, headings)
        heading_texts = [str(item.get("text") or "").strip().rstrip(":") for item in recovered_headings if str(item.get("text") or "").strip()]
        lines = [line.strip() for line in full_text.splitlines() if line.strip()]
        sections: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        for line in lines:
            canonical = self._canonical_chemistry_heading(line).rstrip(":")
            if canonical in heading_texts or any(canonical.lower() == text.lower() for text in heading_texts):
                current = {"section": canonical, "lines": [], "diagram_present": False}
                sections.append(current)
                if line.strip() != canonical and not self._looks_like_flattened_structure_line(line):
                    current["lines"].append(line.strip())
                continue
            if current is None:
                current = {"section": canonical, "lines": [], "diagram_present": False}
                sections.append(current)
                continue
            if not self._looks_like_flattened_structure_line(line):
                current["lines"].append(line)
        return sections

    def _match_diagrams_to_chemistry_sections(
        self,
        sections: list[dict[str, Any]],
        diagrams: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        matched = [dict(section) for section in sections]
        for section in matched:
            title = str(section.get("section") or "").lower()
            if not title.startswith("structure of "):
                continue
            for diagram in diagrams:
                haystack = " ".join(
                    [
                        str(diagram.get("title") or ""),
                        str(diagram.get("caption") or ""),
                        str(diagram.get("description") or ""),
                        str(diagram.get("formula") or ""),
                    ]
                ).lower()
                if title.replace(":", "") in haystack or title.replace("structure of ", "") in haystack:
                    section["diagram_present"] = True
                    break
        return matched

    def _split_merged_chemistry_diagrams(
        self,
        diagrams: list[dict[str, Any]],
        headings: list[dict[str, Any]],
        full_text: str,
    ) -> list[dict[str, Any]]:
        chemistry_count = sum(1 for item in diagrams if str(item.get("type") or "") == "chemistry_structure")
        if chemistry_count > 1:
            return diagrams
        structure_headings = [
            str(item.get("text") or "").strip().rstrip(":")
            for item in self._recover_chemistry_headings(full_text, headings)
            if str(item.get("text") or "").strip().lower().startswith("structure of ")
        ]
        normalized: list[dict[str, Any]] = []
        for diagram in diagrams:
            if not self._diagram_contains_multiple_structures(diagram) or len(structure_headings) < 2:
                normalized.append(diagram)
                continue
            formulas = self._parse_listish_strings(diagram.get("formula"))
            descriptions = self._parse_listish_strings(diagram.get("description")) or [str(diagram.get("description") or "")]
            bonds = self._parse_listish_strings(diagram.get("bonds"))
            bond_counts = diagram.get("bond_counts")
            for index, heading in enumerate(structure_headings):
                item = dict(diagram)
                item["title"] = heading
                item["caption"] = heading
                if index < len(formulas):
                    item["formula"] = formulas[index]
                if index < len(descriptions) and descriptions[index]:
                    item["description"] = descriptions[index]
                if bonds:
                    item["bonds"] = [bonds[index]] if index < len(bonds) else []
                if isinstance(bond_counts, list) and index < len(bond_counts):
                    item["bond_counts"] = bond_counts[index]
                normalized.append(item)
        return normalized

    def _diagram_contains_multiple_structures(self, diagram: dict[str, Any]) -> bool:
        text_parts = [
            str(diagram.get("caption") or ""),
            str(diagram.get("description") or ""),
            str(diagram.get("formula") or ""),
            str(diagram.get("structure_text") or ""),
            str(diagram.get("title") or ""),
        ]
        combined = " ".join(text_parts).lower()
        return (
            "benzene" in combined and "cyclohexene" in combined
        ) or "[" in str(diagram.get("formula") or "") or "[" in str(diagram.get("structure_text") or "")

    def _parse_listish_strings(self, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        text = str(value or "").strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            parts = re.findall(r"'([^']+)'|\"([^\"]+)\"", text)
            extracted = [first or second for first, second in parts if (first or second)]
            if extracted:
                return extracted
        return [text]

    def _chemistry_topic(self, full_text: str, headings: list[dict[str, Any]], diagrams: list[dict[str, Any]]) -> str:
        for heading in headings:
            text = str(heading.get("text") or "").strip()
            if text:
                return text
        lines = [line.strip() for line in full_text.splitlines() if line.strip()]
        if len(lines) >= 2 and any(token in lines[0].lower() for token in ("aldehyd", "keton")) and "carboxylic" in lines[1].lower():
            return f"{lines[0]} {lines[1]}".strip().rstrip(":")
        first_line = next((line.strip() for line in full_text.splitlines() if line.strip()), "")
        if first_line:
            return first_line.rstrip(":")
        keyword_map = {
            "benzene": "Benzene",
            "cyclohexene": "Cyclohexene",
            "covalen": "Covalent Bonds",
            "hydrocarbon": "Hydrocarbons",
            "aldehyd": "Aldehydes, Ketones and Carboxylic Acids",
            "keton": "Aldehydes, Ketones and Carboxylic Acids",
            "carboxylic": "Aldehydes, Ketones and Carboxylic Acids",
        }
        lowered = full_text.lower()
        for token, topic in keyword_map.items():
            if token in lowered:
                return topic
        for diagram in diagrams:
            title = str(diagram.get("title") or "").strip()
            if title:
                return title
        return ""

    def _chemistry_question_type(self, full_text: str, structure: dict[str, Any], diagrams: list[dict[str, Any]]) -> str:
        has_structure = any(str(diagram.get("type") or "") == "chemistry_structure" for diagram in diagrams)
        has_reaction = any(self._looks_like_true_chemical_equation(str(line).strip()) for line in full_text.splitlines())
        has_numerical = any(self._looks_like_numerical_step(line.strip()) for line in full_text.splitlines())
        theory_markers = self._looks_like_chemistry_notes(full_text, structure) or bool(structure.get("answers")) or sum(1 for line in full_text.splitlines() if len(line.split()) > 5) >= 2
        if has_structure and theory_markers and not has_reaction and not has_numerical:
            return "Theory"
        categories = sum(int(flag) for flag in (has_structure, has_reaction, has_numerical, theory_markers))
        if categories > 1:
            return "Mixed"
        if has_structure:
            return "Structure Identification"
        if has_reaction:
            return "Reaction"
        if has_numerical:
            return "Numerical"
        if theory_markers:
            return "Theory"
        return "Unknown"

    def _looks_like_true_chemical_equation(self, text: str) -> bool:
        lowered = text.lower()
        if not any(arrow in text for arrow in ("→", "->", "⇌")):
            return False
        if any(token in lowered for token in ("no. of", "number of", "rule", "chapter", "binary fission", "no. of c", "no. of h")):
            return False
        if not re.search(r"(?:^|\s)(?:[0-9]+)?[A-Z][a-z]?(?:[0-9₀₁₂₃₄₅₆₇₈₉()]*)", text):
            return False
        return any(symbol in text for symbol in ("+", "→", "->", "⇌"))

    def _equation_has_conditions(self, text: str) -> bool:
        lowered = text.lower()
        return any(token in lowered for token in ("(s)", "(l)", "(g)", "(aq)", "heat", "pressure", "catalyst", "pd/", "pt", "ni"))

    def _looks_like_numerical_step(self, text: str) -> bool:
        return bool(re.search(r"\d", text) and any(symbol in text for symbol in ("=", "/", "×", "x", "*", "^", "⁰", "¹", "²", "³")))

    def _looks_like_flattened_structure_line(self, text: str) -> bool:
        stripped = text.strip()
        if len(stripped) <= 1:
            return stripped in {"H", "C", "O", "N"}
        return bool(re.fullmatch(r"[A-Za-z0-9₀₁₂₃₄₅₆₇₈₉≡=\-|\s()]+", stripped)) and any(token in stripped for token in (" - ", "=", "≡"))

    def _looks_like_formula_note_line(self, text: str) -> bool:
        lowered = text.strip().lower()
        return lowered.startswith("general formula") or bool(re.search(r"\bcnh[0-9n₀₁₂₃₄₅₆₇₈₉\-]+\b", lowered))

    def _normalize_visible_atoms(self, atoms: Any) -> list[dict[str, Any]]:
        if not isinstance(atoms, list):
            return []
        normalized: list[dict[str, Any]] = []
        for item in atoms:
            if not isinstance(item, dict):
                continue
            element = str(item.get("element") or "").strip()
            if not element:
                continue
            try:
                normalized.append({
                    "id": int(item.get("id")),
                    "element": element,
                    "x": float(item.get("x")),
                    "y": float(item.get("y")),
                })
            except (TypeError, ValueError):
                continue
        return normalized

    def _normalize_visible_bonds(self, bonds: Any) -> list[dict[str, Any]]:
        if not isinstance(bonds, list):
            return []
        normalized: list[dict[str, Any]] = []
        for item in bonds:
            if not isinstance(item, dict):
                continue
            bond_type = str(item.get("type") or "").strip().lower()
            if bond_type not in {"single", "double", "triple"}:
                continue
            try:
                normalized.append({
                    "from": int(item.get("from")),
                    "to": int(item.get("to")),
                    "type": bond_type,
                })
            except (TypeError, ValueError):
                continue
        return normalized

    # ── Image resizing ─────────────────────────────────────────────────────

    def _resize_image(self, image_path: Path) -> Path:
        """Resize image so longest side is 1280px, save as JPEG quality 75."""
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning("qwen_ocr.resize.failed cannot_read path=%s", image_path)
                return image_path

            height, width = image.shape[:2]
            longest = max(width, height)

            if longest <= 1280:
                # Still re-encode as JPEG quality 75 for consistency
                return self._save_jpeg(image, image_path)

            scale = 1280.0 / longest
            new_width = int(width * scale)
            new_height = int(height * scale)
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

            return self._save_jpeg(resized, image_path)
        except Exception as exc:
            logger.warning("qwen_ocr.resize.error path=%s error=%s", image_path, exc)
            return image_path

    def _save_jpeg(self, image: np.ndarray, original_path: Path) -> Path:
        """Save image as JPEG quality 75 alongside original."""
        stem = original_path.stem
        parent = original_path.parent
        jpeg_path = parent / f"{stem}_resized.jpg"
        ok = cv2.imwrite(str(jpeg_path), image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            logger.warning("qwen_ocr.save_jpeg.failed path=%s", jpeg_path)
            return original_path
        return jpeg_path

    def _normalize_ocr_text(self, text: str) -> str:
        """Preserve LaTeX spans and convert common Unicode math into LaTeX-friendly text."""
        normalized = str(text or "").strip()
        if not normalized:
            return ""

        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

        normalized = self._latexify_unicode_math(normalized)

        # Reduce simple LaTeX fractions iteratively while preserving delimiters.
        frac_pattern = re.compile(
            r"\\frac\s*\{([^{}]+)\}\s*\{((?:[^{}]|\{[^{}]*\})+)\}"
        )
        while True:
            updated = frac_pattern.sub(r"(\1)/(\2)", normalized)
            if updated == normalized:
                break
            normalized = updated

        normalized = self._repair_multiline_equations(normalized)
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r" *\n *", "\n", normalized)
        return normalized.strip()

    def _latexify_unicode_math(self, text: str) -> str:
        replacements = {
            "≈": r"\approx",
            "×": r"\times",
            "÷": r"\div",
            "→": r"\rightarrow",
            "⇒": r"\Rightarrow",
            "⇌": r"\rightleftharpoons",
            "↔": r"\leftrightarrow",
            "≠": r"\neq",
            "≤": r"\leq",
            "≥": r"\geq",
            "±": r"\pm",
            "°": r"^\circ",
            "′": r"^\prime",
            "″": r"^{\prime\prime}",
            "π": r"\pi ",
            "α": r"\alpha ",
            "β": r"\beta ",
            "γ": r"\gamma ",
            "δ": r"\delta ",
            "θ": r"\theta ",
            "λ": r"\lambda ",
            "μ": r"\mu ",
            "σ": r"\sigma ",
            "φ": r"\phi ",
            "ω": r"\omega ",
        }
        normalized = text
        for unicode_symbol, latex_symbol in replacements.items():
            normalized = normalized.replace(unicode_symbol, latex_symbol)
        normalized = self._latexify_script_runs(normalized)
        return normalized

    def _latexify_script_runs(self, text: str) -> str:
        superscript_translation = str.maketrans(
            {
                "⁰": "0",
                "¹": "1",
                "²": "2",
                "³": "3",
                "⁴": "4",
                "⁵": "5",
                "⁶": "6",
                "⁷": "7",
                "⁸": "8",
                "⁹": "9",
                "⁺": "+",
                "⁻": "-",
                "⁼": "=",
                "⁽": "(",
                "⁾": ")",
                "ⁿ": "n",
                "ᵃ": "a",
                "ᵇ": "b",
                "ᶜ": "c",
                "ᵈ": "d",
                "ᵉ": "e",
                "ᶠ": "f",
                "ᵍ": "g",
                "ʰ": "h",
                "ⁱ": "i",
                "ʲ": "j",
                "ᵏ": "k",
                "ˡ": "l",
                "ᵐ": "m",
                "ᵒ": "o",
                "ᵖ": "p",
                "ʳ": "r",
                "ˢ": "s",
                "ᵗ": "t",
                "ᵘ": "u",
                "ᵛ": "v",
                "ʷ": "w",
                "ˣ": "x",
                "ʸ": "y",
                "ᶻ": "z",
            }
        )
        subscript_translation = str.maketrans(
            {
                "₀": "0",
                "₁": "1",
                "₂": "2",
                "₃": "3",
                "₄": "4",
                "₅": "5",
                "₆": "6",
                "₇": "7",
                "₈": "8",
                "₉": "9",
                "₊": "+",
                "₋": "-",
                "₌": "=",
                "₍": "(",
                "₎": ")",
                "ₐ": "a",
                "ₑ": "e",
                "ₕ": "h",
                "ᵢ": "i",
                "ⱼ": "j",
                "ₖ": "k",
                "ₗ": "l",
                "ₘ": "m",
                "ₙ": "n",
                "ₒ": "o",
                "ₚ": "p",
                "ᵣ": "r",
                "ₛ": "s",
                "ₜ": "t",
                "ᵤ": "u",
                "ᵥ": "v",
                "ₓ": "x",
            }
        )

        superscript_chars = r"⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"
        subscript_chars = r"₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"
        superscript_pattern = re.compile(rf"(?<!\\)([A-Za-z0-9)\]}])([{re.escape(superscript_chars)}]+)")
        subscript_pattern = re.compile(rf"(?<!\\)([A-Za-z0-9)\]}])([{re.escape(subscript_chars)}]+)")

        text = superscript_pattern.sub(lambda match: f"{match.group(1)}^{{{match.group(2).translate(superscript_translation)}}}", text)
        text = subscript_pattern.sub(lambda match: f"{match.group(1)}_{{{match.group(2).translate(subscript_translation)}}}", text)
        return text

    def _repair_multiline_equations(self, text: str) -> str:
        """Join OCR-split equation lines when they represent a single stacked expression."""
        lines = [line.strip() for line in text.splitlines()]
        repaired: list[str] = []
        idx = 0

        while idx < len(lines):
            current = lines[idx]
            if not current:
                if repaired and repaired[-1]:
                    repaired.append("")
                idx += 1
                continue

            if idx + 1 < len(lines):
                combined = self._combine_stacked_equation_lines(current, lines[idx + 1])
                if combined is not None:
                    current = combined
                    idx += 2
                    repaired.append(current)
                    continue

            repaired.append(current)
            idx += 1

        result: list[str] = []
        previous_blank = True
        for line in repaired:
            if not line:
                if not previous_blank:
                    result.append("")
                previous_blank = True
                continue
            result.append(line)
            previous_blank = False
        return "\n".join(result)

    def _combine_stacked_equation_lines(self, upper: str, lower: str) -> str | None:
        upper = upper.strip()
        lower = lower.strip()
        if not upper or not lower:
            return None
        if self._looks_like_prose(upper) or self._looks_like_prose(lower):
            return None

        if upper.endswith("=") and self._looks_like_math_fragment(lower):
            return f"{upper} {lower}"

        if "=" in upper and self._looks_like_fraction_piece(lower):
            left, right = upper.split("=", 1)
            right = right.strip()
            if right and self._looks_like_fraction_piece(right) and not any(op in right for op in ("+", "-", "*", "/", "=")):
                return f"{left.strip()} = ({right})/({lower})"

        return None

    def _looks_like_fraction_piece(self, value: str) -> bool:
        token = value.strip().strip("()[]")
        if not token or len(token) > 24:
            return False
        if "=" in token:
            return False
        if re.search(r"[,:;!?]", token):
            return False
        words = re.findall(r"[A-Za-z]+", token)
        if len(words) > 1:
            return False
        if words and any(len(word) > 3 for word in words):
            return False
        if re.search(r"\b(according|therefore|because|where|whose|which|answer|question|orbit|multiple)\b", token.lower()):
            return False
        return bool(re.fullmatch(r"[A-Za-z0-9πμΩα-ωΑ-Ω^_+\-*/.=(){}\[\]\s]+", token))

    def _looks_like_math_fragment(self, value: str) -> bool:
        token = value.strip()
        return bool(token) and (
            bool(re.search(r"[=+\-*/^]", token))
            or bool(re.search(r"\d", token))
            or bool(re.search(r"[πμΩα-ωΑ-Ω]", token))
        )

    def _looks_like_prose(self, value: str) -> bool:
        token = value.strip().lower()
        if not token:
            return False
        if len(re.findall(r"[a-z]{3,}", token)) >= 3:
            return True
        return bool(re.search(r"\b(according|therefore|because|orbit|momentum|multiple|value|revolve|integral)\b", token))

    # ── Legacy methods kept for backward compatibility ─────────────────────

    def _normalize_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Legacy normalize — kept for test compatibility."""
        if not isinstance(payload, dict):
            raise RuntimeError("Qwen OCR did not return a JSON object.")
        source = self._best_payload_node(payload)
        normalized = {
            "full_text": self._string_value(source, "full_text", "text", "page_text", "content", "raw_text"),
            "diagram_present": bool(source.get("diagram_present", False)),
            "diagram_labels": self._normalize_diagram_labels(source.get("diagram_labels")),
            "headings": self._normalize_items(source.get("headings")),
            "questions": self._normalize_items(source.get("questions")),
            "answers": self._normalize_items(source.get("answers")),
            "tables": self._normalize_tables(source.get("tables")),
            "equations": self._normalize_items(source.get("equations")),
            "chemical_equations": self._normalize_items(source.get("chemical_equations")),
            "scientific_notation": self._normalize_items(source.get("scientific_notation")),
            "diagrams": self._normalize_diagrams(source.get("diagrams")),
            "captions": self._normalize_items(source.get("captions")),
            "crop_regions": self._normalize_crop_regions(source.get("crop_regions")),
        }
        if not normalized["full_text"]:
            normalized["full_text"] = self._project_text(normalized)
        if not normalized["full_text"]:
            normalized["full_text"] = self._fallback_text_from_payload(source)
        return normalized

    def _normalize_diagram_labels(self, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item) for item in value if isinstance(item, str)]
        return []

    def _normalize_string_list(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if str(item).strip()]

    def _normalize_atom_counts(self, value: Any) -> dict[str, int]:
        if not isinstance(value, dict):
            return {}
        counts: dict[str, int] = {}
        for key, raw in value.items():
            if not isinstance(key, str) or not key.strip():
                continue
            if isinstance(raw, bool):
                continue
            if isinstance(raw, int):
                counts[key] = raw
                continue
            if isinstance(raw, float) and raw.is_integer():
                counts[key] = int(raw)
                continue
            if isinstance(raw, str) and raw.strip().isdigit():
                counts[key] = int(raw.strip())
        return counts

    def _save_stage1_debug_artifacts(
        self,
        debug_context: dict[str, Any] | None,
        page_number: int,
        original_image_path: Path,
        resized_image_path: Path,
        image_meta: dict[str, Any],
        stage1_debug: dict[str, Any],
        stage1_raw_full_text: str,
        stage1_normalized_full_text: str,
        final_page_result: dict[str, Any],
    ) -> None:
        if not self.settings.ocr_debug_save_stage1:
            return
        run_id = str((debug_context or {}).get("run_id") or "").strip()
        if not run_id:
            return
        try:
            target_dir = self._stage1_debug_root() / run_id / str(page_number)
            target_dir.mkdir(parents=True, exist_ok=True)
            raw_body = stage1_debug.get("raw_response") if isinstance(stage1_debug.get("raw_response"), dict) else {}
            raw_content = str(stage1_debug.get("message_content") or "")
            raw_thinking = str(stage1_debug.get("message_thinking") or "")
            parsed_json = stage1_debug.get("parsed_json") if isinstance(stage1_debug.get("parsed_json"), dict) else {}
            raw_model_text = str(parsed_json.get("transcribed_text", parsed_json.get("full_text", parsed_json.get("raw_text", ""))) or "")
            chemistry_detected = (
                self._contains_chemistry_markers(raw_content)
                or self._contains_chemistry_markers(raw_model_text)
                or self._contains_chemistry_markers(stage1_normalized_full_text)
            )
            raw_layout = self._contains_multiline_chemistry_layout(raw_model_text)
            normalized_layout = self._contains_multiline_chemistry_layout(stage1_normalized_full_text)
            flattened_raw = chemistry_detected and not raw_layout and (
                self._detect_chemistry_flattening(raw_model_text)
                or (not raw_layout and self._contains_flat_chemistry_chain(raw_model_text))
            )
            lost_in_post = chemistry_detected and raw_layout and not normalized_layout

            (target_dir / "stage1_system_prompt.txt").write_text(str(stage1_debug.get("system_prompt") or ""), encoding="utf-8")
            (target_dir / "stage1_user_prompt.txt").write_text(str(stage1_debug.get("user_prompt") or ""), encoding="utf-8")
            (target_dir / "stage1_raw_ollama_response.json").write_text(json.dumps(raw_body, ensure_ascii=False, indent=2), encoding="utf-8")
            (target_dir / "stage1_message_content.txt").write_text(raw_content, encoding="utf-8")
            if raw_thinking.strip():
                (target_dir / "stage1_message_thinking.txt").write_text(raw_thinking, encoding="utf-8")
            (target_dir / "stage1_parsed_json.json").write_text(json.dumps(parsed_json, ensure_ascii=False, indent=2), encoding="utf-8")
            (target_dir / "stage1_raw_full_text.txt").write_text(stage1_raw_full_text, encoding="utf-8")
            (target_dir / "stage1_normalized_full_text.txt").write_text(stage1_normalized_full_text, encoding="utf-8")
            (target_dir / "final_page_result.json").write_text(json.dumps(final_page_result, ensure_ascii=False, indent=2), encoding="utf-8")
            metadata = {
                "run_id": run_id,
                "correlation_id": get_correlation_id(),
                "filename": (debug_context or {}).get("filename"),
                "page_number": page_number,
                "model": stage1_debug.get("model") or self.settings.ocr_vision_model,
                "image_path": str(original_image_path),
                "resized_image_path": str(resized_image_path),
                "image_width": image_meta.get("width"),
                "image_height": image_meta.get("height"),
                "prompt_length": len(str(stage1_debug.get("system_prompt") or "")) + len(str(stage1_debug.get("user_prompt") or "")),
                "response_length": len(raw_content),
                "done_reason": stage1_debug.get("done_reason"),
                "eval_count": stage1_debug.get("eval_count"),
                "total_duration": stage1_debug.get("total_duration"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "chemistry_structure_debug_detected": chemistry_detected,
                "chemistry_structure_lost_in_postprocessing": lost_in_post,
                "chemistry_structure_flattened_by_model": flattened_raw,
            }
            (target_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("qwen_stage1_debug_saved path=%s", target_dir)
            logger.info("qwen_stage1_raw_content_length=%s", len(stage1_raw_full_text))
            logger.info("qwen_stage1_normalized_text_length=%s", len(stage1_normalized_full_text))
            logger.info("qwen_stage1_done_reason=%s", metadata["done_reason"])
            logger.info("qwen_stage1_eval_count=%s", metadata["eval_count"])
        except Exception as exc:
            logger.warning("qwen_stage1_debug_save_failed run_id=%s page=%s error=%s", run_id, page_number, exc)

    def _stage1_debug_root(self) -> Path:
        return Path(__file__).resolve().parents[2] / "debug" / "ocr_stage1"

    def _contains_chemistry_markers(self, text: str) -> bool:
        content = str(text or "")
        return bool(re.search(r"(?:No\.\s*of\s*covalent\s*bonds|CH₃|CH₂|C-C|H-C|[CHO N]\s*-\s*[CHO N]|→|≡|=)", content))

    def _detect_chemistry_flattening(self, transcribed_text: str) -> bool:
        content = str(transcribed_text or "")
        bond_pattern = re.compile(r"[A-Z]\s*[-=≡|/\\]\s*[A-Z]")
        if bond_pattern.search(content):
            return True
        line_bond_pattern = re.compile(r"^[\s|=\-/\\]{3,}$", re.MULTILINE)
        return bool(line_bond_pattern.search(content))

    def _scrub_ascii_chemistry(self, text: str) -> str:
        content = str(text or "")
        bond_line_pattern = re.compile(r"^.*[A-Z]\s*[-=≡|/\\]\s*[A-Z].*$", re.MULTILINE)
        cleaned_text = bond_line_pattern.sub("[Diagram]", content)
        cleaned_text = re.sub(r"(?:\[Diagram\]\s*){2,}", "[Diagram]\n", cleaned_text)
        return cleaned_text

    def _contains_multiline_chemistry_layout(self, text: str) -> bool:
        content = str(text or "")
        return (
            "|" in content
            and "H - C - C - C - H" in content
            and content.count("\n") >= 3
        )

    def _contains_flat_chemistry_chain(self, text: str) -> bool:
        content = str(text or "")
        return "H-C-C-C-H" in content or "H - C - C - C - H" in content or "CH₃-CH₂-CH₃" in content

    def _inspect_image(self, image_path: Path) -> dict[str, Any]:
        exists = image_path.exists()
        size_bytes = image_path.stat().st_size if exists else 0
        if not exists:
            raise RuntimeError(f"Image file missing before OCR: {image_path}")
        if size_bytes <= 0:
            raise RuntimeError(f"Image file is empty before OCR: {image_path}")
        try:
            image = cv2.imread(str(image_path))
        except Exception as exc:
            raise RuntimeError(f"Image could not be opened: {image_path}") from exc
        if image is None:
            raise RuntimeError(f"Image could not be opened: {image_path}")
        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Image dimensions could not be read: {image_path}")
        return {"exists": exists, "size_bytes": size_bytes, "width": width, "height": height}

    def _has_meaningful_text(self, payload: dict[str, Any]) -> bool:
        if str(payload.get("full_text") or "").strip():
            return True
        if payload.get("diagram_present"):
            return True
        for key in (
            "headings", "questions", "answers", "tables", "equations",
            "chemical_equations", "scientific_notation", "diagram_labels", "captions", "diagrams",
        ):
            items = payload.get(key, [])
            if isinstance(items, list) and items:
                return True
        return False

    def _best_payload_node(self, payload: dict[str, Any]) -> dict[str, Any]:
        for key in ("document", "result", "page", "data", "ocr", "extraction"):
            node = payload.get(key)
            if isinstance(node, dict):
                return node
        return payload

    def _string_value(self, payload: dict[str, Any], *keys: str) -> str:
        for key in keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    def _normalize_items(self, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        items: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            text = self._string_from_item(item)
            items.append({
                "text": text,
                "number": str(item.get("number") or item.get("question_number") or ""),
                "question_number": str(item.get("question_number") or item.get("number") or ""),
                "bbox": self._bbox(item.get("bbox")),
                "confidence": self._confidence(item.get("confidence")),
            })
        return items

    def _normalize_tables(self, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        tables: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            rows = item.get("rows") if isinstance(item.get("rows"), list) else []
            norm_rows = [[str(cell) for cell in row] for row in rows if isinstance(row, list)]
            tables.append({"rows": norm_rows, "bbox": self._bbox(item.get("bbox")), "confidence": self._confidence(item.get("confidence"))})
        return tables

    def _normalize_diagrams(self, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        diagrams: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            labels = [str(label) for label in item.get("labels", [])] if isinstance(item.get("labels"), list) else []
            diagrams.append({
                "type": str(item.get("type") or ""),
                "bbox": self._bbox(item.get("bbox")),
                "description": str(item.get("description") or ""),
                "location": str(item.get("location") or ""),
                "labels": labels,
                "caption": str(item.get("caption") or ""),
                "structure_text": str(item.get("structure_text") or ""),
                "formula": str(item.get("formula") or ""),
                "atom_counts": self._normalize_atom_counts(item.get("atom_counts")),
                "bonds": self._normalize_string_list(item.get("bonds")),
                "confidence": self._confidence(item.get("confidence")),
                "crop_region": self._bbox(item.get("crop_region")),
            })
        return diagrams

    def _normalize_crop_regions(self, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        regions: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            regions.append({"kind": str(item.get("kind") or "diagram"), "bbox": self._bbox(item.get("bbox")), "confidence": self._confidence(item.get("confidence"))})
        return regions

    def _bbox(self, value: Any) -> list[float]:
        if isinstance(value, (list, tuple)) and len(value) >= 4:
            numbers = [float(item) for item in value[:4] if isinstance(item, (int, float))]
            if len(numbers) == 4:
                return numbers
        return [0.0, 0.0, 0.0, 0.0]

    def _confidence(self, value: Any) -> float:
        try:
            score = float(value)
        except Exception:
            return 0.0
        return max(0.0, min(score, 1.0))

    def _average_confidence(self, payload: dict[str, Any]) -> float:
        scores: list[float] = []
        for key in ("headings", "questions", "answers", "equations", "chemical_equations", "scientific_notation", "diagram_labels", "captions", "diagrams", "crop_regions"):
            for item in payload.get(key, []):
                if isinstance(item, dict):
                    scores.append(self._confidence(item.get("confidence")))
        return sum(scores) / len(scores) if scores else 0.0

    def _project_text(self, payload: dict[str, Any]) -> str:
        parts: list[str] = []
        if str(payload.get("full_text") or "").strip():
            return str(payload["full_text"]).strip()
        for heading in payload.get("headings", []):
            text = str(heading.get("text") or "").strip()
            if text:
                parts.append(text)
        for question in payload.get("questions", []):
            number = str(question.get("number") or question.get("question_number") or "").strip()
            text = str(question.get("text") or "").strip()
            if number or text:
                parts.append(f"{number} {text}".strip())
        for answer in payload.get("answers", []):
            number = str(answer.get("question_number") or "").strip()
            text = str(answer.get("text") or "").strip()
            if number or text:
                parts.append(f"{number} {text}".strip())
        for table in payload.get("tables", []):
            rows = table.get("rows") or []
            for row in rows:
                if isinstance(row, list):
                    parts.append(" | ".join(str(cell) for cell in row))
        for key in ("equations", "chemical_equations", "scientific_notation", "captions"):
            for item in payload.get(key, []):
                text = str(item.get("text") or "").strip()
                if text:
                    parts.append(text)
        diagram_labels = payload.get("diagram_labels", [])
        if isinstance(diagram_labels, list):
            for label in diagram_labels:
                lbl = str(label).strip()
                if lbl:
                    parts.append(lbl)
        for diagram in payload.get("diagrams", []):
            labels = ", ".join(str(label) for label in diagram.get("labels", []))
            caption = str(diagram.get("caption") or "").strip()
            if labels:
                parts.append(labels)
            if caption:
                parts.append(caption)
        return "\n".join(part for part in parts if part).strip()

    def _string_from_item(self, item: dict[str, Any]) -> str:
        for key in ("text", "content", "value", "label", "caption", "raw_text"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    def _fallback_text_from_payload(self, payload: dict[str, Any]) -> str:
        parts: list[str] = []

        def visit(value: Any) -> None:
            if isinstance(value, str):
                text = value.strip()
                if text:
                    parts.append(text)
                return
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in {"bbox", "crop_region", "location", "confidence", "type"}:
                        continue
                    visit(child)
                return
            if isinstance(value, list):
                for child in value:
                    visit(child)

        visit(payload)
        seen: set[str] = set()
        unique_parts: list[str] = []
        for part in parts:
            if part not in seen:
                seen.add(part)
                unique_parts.append(part)
        return "\n".join(unique_parts).strip()

    def dump_json(self, payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False, indent=2)
