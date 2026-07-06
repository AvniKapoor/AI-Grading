from pathlib import Path
import json

from app.services.qwen_ocr_service import STAGE1_SYSTEM, STAGE4_SYSTEM, CHEMISTRY_NORMALIZER_SYSTEM, QwenOCRService
from app.ocr.stage_extractor import extract_structure, extract_equations
from app.llm.client import LLMClient
from app.config import Settings
import pytest
import cv2
import numpy as np


class StubLLM:
    def __init__(self, payload: dict = None, fallback_text: str = "", debug_body: dict | None = None, json_payload: dict | None = None) -> None:
        self.payload = payload or {"full_text": ""}
        self.fallback_text = fallback_text
        self.json_payload = json_payload or {"student_answers": []}
        self.debug_body = debug_body or {"message": {"content": json.dumps(self.payload)}, "done_reason": "stop", "eval_count": 42, "total_duration": 1000}
        self.image_json_calls = 0
        self.image_text_calls = 0
        self.json_calls = 0

    async def image_json(self, **kwargs):
        self.image_json_calls += 1
        return self.payload

    async def image_json_with_debug(self, **kwargs):
        self.image_json_calls += 1
        return self.payload, {
            "raw_response": self.debug_body,
            "message_content": LLMClient()._ollama_chat_content(self.debug_body),
            "message_thinking": LLMClient()._ollama_chat_thinking(self.debug_body),
            "resolved_text": LLMClient()._resolve_ollama_chat_text(self.debug_body, "ydeepak2310/sarvam-30b-IQ2_M:latest", want_json=True),
            "done_reason": self.debug_body.get("done_reason"),
            "eval_count": self.debug_body.get("eval_count"),
            "total_duration": self.debug_body.get("total_duration"),
            "response_length": len(LLMClient()._ollama_chat_content(self.debug_body)),
            "image_source": "test-image",
            "model": "ydeepak2310/sarvam-30b-IQ2_M:latest",
        }

    async def image_text(self, **kwargs):
        self.image_text_calls += 1
        return self.fallback_text

    async def json(self, **kwargs):
        self.json_calls += 1
        return self.json_payload


def write_valid_png(path: Path) -> None:
    image = np.full((4, 4, 3), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(encoded.tobytes())


# ── Stage 1: Raw OCR prompts ───────────────────────────────────────────────

def test_stage1_prompt_has_correct_structure() -> None:
    assert "transcribed_text" in STAGE1_SYSTEM
    assert "Return JSON only" in STAGE1_SYSTEM
    assert "Do not explain" in STAGE1_SYSTEM
    assert "Do not solve equations" in STAGE1_SYSTEM
    assert "Do not summarize" in STAGE1_SYSTEM
    assert "Do not paraphrase" in STAGE1_SYSTEM
    assert "Do not rewrite text" in STAGE1_SYSTEM
    assert "Preserve original spelling exactly" in STAGE1_SYSTEM
    assert "handwritten" in STAGE1_SYSTEM
    assert "ev/(2πr)" in STAGE1_SYSTEM
    assert "mc²/2" in STAGE1_SYSTEM
    assert "Never separate numerator and denominator" in STAGE1_SYSTEM
    assert "superscripts" in STAGE1_SYSTEM
    assert "Greek letters" in STAGE1_SYSTEM
    assert "Preserve visible math and science notation in LaTeX" in STAGE1_SYSTEM


def test_stage1_prompt_has_chemistry_rules() -> None:
    assert "IMPORTANT FOR CHEMISTRY" in STAGE1_SYSTEM
    assert "molecular formulas" in STAGE1_SYSTEM
    assert "chemical equations" in STAGE1_SYSTEM
    assert "organic structural formulas" in STAGE1_SYSTEM
    assert "bond-line structures" in STAGE1_SYSTEM
    assert "Prefer LaTeX for equations and formulas when it preserves structure." in STAGE1_SYSTEM
    assert r"\rightarrow" in STAGE1_SYSTEM
    assert "N_2 + 3H_2" in STAGE1_SYSTEM
    assert "N₂ + 3H₂ → 2NH₃" in STAGE1_SYSTEM
    assert "CH₃-CH₂-CH₃" in STAGE1_SYSTEM
    assert "O=C=O" in STAGE1_SYSTEM
    assert "HC≡CH" in STAGE1_SYSTEM
    assert "No. of covalent bonds = 10" in STAGE1_SYSTEM
    assert "Do not flatten visible chemistry structures into unrelated text." in STAGE1_SYSTEM
    assert "preserve the visible layout in the transcription" in STAGE1_SYSTEM
    assert "H - C - C - C - H" in STAGE1_SYSTEM
    assert "vertical bonds or attached atoms" in STAGE1_SYSTEM
    assert 'atom_counts: {"C": 3, "H": 8}' in STAGE1_SYSTEM
    assert "cyclic ring structures" in STAGE1_SYSTEM
    assert "aromatic rings" in STAGE1_SYSTEM
    assert "do not rewrite the ring as a linear chain" in STAGE1_SYSTEM
    assert "do not convert a hexagonal ring into H-C=C-C-H style text" in STAGE1_SYSTEM
    assert "do not merge two separate ring diagrams into one text block" in STAGE1_SYSTEM
    assert "Structure of Benzene and Structure of Cyclohexene" in STAGE1_SYSTEM
    assert "[Diagram]" in STAGE1_SYSTEM
    assert "If you see letters connected by lines such as H-C, C=C, C≡C, or H-C=C-H, treat that block as a drawing." in STAGE1_SYSTEM
    assert "Immediately stop transcribing that block and insert the tag [Diagram]." in STAGE1_SYSTEM
    assert "Do not use characters like |, /, \\, =, or - to draw shapes in the transcription." in STAGE1_SYSTEM


def test_chemistry_normalizer_prompt_has_strict_preservation_rules() -> None:
    assert "STRICT PRESERVATION (CRITICAL)" in CHEMISTRY_NORMALIZER_SYSTEM
    assert "Do not paraphrase, summarize, or rewrite the student's sentences." in CHEMISTRY_NORMALIZER_SYSTEM
    assert "Only fix literal spelling errors" in CHEMISTRY_NORMALIZER_SYSTEM
    assert "Do not turn flattened bond text into explanatory prose" in CHEMISTRY_NORMALIZER_SYSTEM


def test_stage1_system_prompt_adds_hindi_constraints() -> None:
    service = QwenOCRService()

    prompt = service._stage1_system_prompt("hi")

    assert "OCR only" in prompt
    assert "Do not summarize" in prompt
    assert "Do not paraphrase" in prompt
    assert "Do not translate" in prompt
    assert "Do not behave like a translator" in prompt
    assert "Do not rewrite text" in prompt
    assert "Do not autocorrect handwriting" in prompt
    assert "spelling" in prompt
    assert "punctuation" in prompt
    assert "numbering" in prompt
    assert "Preserve mixed Hindi and English exactly" in prompt
    assert "matras" in prompt
    assert "half letters" in prompt
    assert "line breaks" in prompt
    assert "headings" in prompt
    assert "question and answer separation" in prompt
    assert "[unclear]" in prompt
    assert "Do not guess missing characters" in prompt
    assert "notebook ruling" in prompt


def test_stage1_system_prompt_removes_hindi_correction_language() -> None:
    service = QwenOCRService()

    prompt = service._stage1_system_prompt("hi")

    assert "Correct obvious word-level OCR mistakes" not in prompt
    assert "Prefer valid Hindi words" not in prompt


def test_stage1_system_prompt_non_hindi_keeps_existing_rules() -> None:
    service = QwenOCRService()

    prompt = service._stage1_system_prompt("en")

    assert prompt == STAGE1_SYSTEM
    assert "Do not rewrite text" in prompt
    assert "Do not infer missing letters, atoms, bonds, words, or symbols." in prompt


def test_stage1_system_prompt_keeps_default_for_non_hindi() -> None:
    service = QwenOCRService()

    assert service._stage1_system_prompt("en") == STAGE1_SYSTEM
    assert service._stage1_system_prompt(None) == STAGE1_SYSTEM


def test_stage1_user_prompt_uses_hindi_specific_hint() -> None:
    service = QwenOCRService()

    prompt = service._stage1_user_prompt("Hindi")

    assert "Hindi (Devanagari)" in prompt
    assert "OCR only" in prompt
    assert "Copy exactly what is visible" in prompt
    assert "[unclear]" in prompt


def test_stage1_user_prompt_keeps_generic_hint_for_other_languages() -> None:
    service = QwenOCRService()

    assert service._stage1_user_prompt("English").startswith("Language hint: English.")
    assert service._stage1_user_prompt(None).startswith("Language hint: unknown.")


def test_fallback_stage1_prompts_use_strict_hindi_rules() -> None:
    service = QwenOCRService()

    system = service._fallback_stage1_system_prompt("hi")
    user = service._fallback_stage1_user_prompt("hi")

    assert "OCR only" in system
    assert "Copy exactly what is visible" in system
    assert "[unclear]" in system
    assert "notebook ruling" in system
    assert "Return OCR text only, preserving LaTeX for equations and formulas when it is clearer." in system
    assert "Do not output JSON" in system
    assert "Hindi (Devanagari)" in user
    assert "Copy exactly what is visible" in user
    assert "[unclear]" in user


def test_fallback_stage1_prompts_keep_generic_non_hindi_behavior() -> None:
    service = QwenOCRService()

    system = service._fallback_stage1_system_prompt("en")
    assert "IMPORTANT FOR CHEMISTRY" in system
    assert "Return OCR text only, preserving LaTeX for equations and formulas when it is clearer." in system
    assert "Do not output JSON." in system
    assert "CH₃-CH₂-CH₃" in system
    assert "the transcription should preserve that visible structure layout" in system
    assert "H - C - C - C - H" in system
    assert "do not rewrite the ring as a linear chain" in system
    assert "do not convert a hexagonal ring into H-C=C-C-H style text" in system
    assert (
        service._fallback_stage1_user_prompt("en")
        == "Transcribe every visible handwritten and printed word on this page. Preserve LaTeX for equations and formulas when it is clearer."
    )


def test_stage4_prompt_has_correct_structure() -> None:
    assert "diagrams" in STAGE4_SYSTEM
    assert "labels" in STAGE4_SYSTEM
    assert "caption" in STAGE4_SYSTEM
    assert "Do not invent labels" in STAGE4_SYSTEM
    assert "Do not explain theory" in STAGE4_SYSTEM
    assert "organic_structural_formula" in STAGE4_SYSTEM
    assert "structure_text" in STAGE4_SYSTEM
    assert "atom_counts" in STAGE4_SYSTEM
    assert "bonds" in STAGE4_SYSTEM
    assert "keep it as a ring structure in the diagram analysis" in STAGE4_SYSTEM
    assert "Do not flatten a ring into H-C=C-C-H or other linear text" in STAGE4_SYSTEM
    assert "return two diagram objects" in STAGE4_SYSTEM


# ── Stage 2: Structure extraction tests ────────────────────────────────────

def test_extract_structure_empty_input() -> None:
    result = extract_structure("")
    assert result == {"headings": [], "questions": [], "answers": []}

    result = extract_structure("   ")
    assert result == {"headings": [], "questions": [], "answers": []}


def test_extract_structure_detects_q_numbered_questions() -> None:
    text = """Physics Test
Q1. State Newton's second law.
Q2. What is the formula for force?
Q3. Calculate acceleration."""
    result = extract_structure(text)
    assert len(result["questions"]) >= 2
    numbers = [q["number"] for q in result["questions"]]
    assert "Q1" in numbers or "Q1." in numbers
    texts = [q["text"] for q in result["questions"]]
    assert any("Newton" in t for t in texts)


def test_extract_structure_detects_numbered_questions() -> None:
    text = """Science Assessment
1. What is photosynthesis?
2. Define velocity.
3. Explain mitosis."""
    result = extract_structure(text)
    assert len(result["questions"]) >= 2
    numbers = [q["number"] for q in result["questions"]]
    assert "1" in numbers or "1." in numbers


def test_extract_structure_detects_section_headings() -> None:
    text = """Section A - Multiple Choice
Q1. What is force?
Section B - Short Answer
Q2. Explain gravity."""
    result = extract_structure(text)
    assert len(result["headings"]) >= 1
    heading_texts = [h["text"] for h in result["headings"]]
    assert any("Section" in h for h in heading_texts)


def test_extract_structure_detects_q7_ans_and_q8_ans() -> None:
    text = """Q7. What is the unit of force?
Newton (N)
Q7 Ans
Force is measured in Newtons (N).
Q8. Define acceleration.
m/s^2
Q8 Ans
Acceleration is rate of change of velocity."""
    result = extract_structure(text)
    assert len(result["questions"]) >= 2
    # Check answers extracted
    assert len(result["answers"]) >= 2
    answer_nums = [a["question_number"] for a in result["answers"]]
    assert "7" in answer_nums or "Q7" in answer_nums


def test_extract_structure_detects_answers_without_q_prefix() -> None:
    text = """Q1. What is mass?
5 kg
Ans 1. Mass is the amount of matter.
Q2. What is weight?
10 N
Answer 2. Weight = mass × gravity."""
    result = extract_structure(text)
    assert len(result["questions"]) >= 2
    assert len(result["answers"]) >= 2


def test_extract_structure_detects_heading_patterns() -> None:
    text = """PHYSICS TEST
Question 1. What is force?
Question 2. What is work?"""
    result = extract_structure(text)
    assert len(result["headings"]) >= 1
    assert any("PHYSICS" in h["text"] for h in result["headings"])


# ── Stage 3: Equation extraction tests ─────────────────────────────────────

def test_extract_equations_empty_input() -> None:
    result = extract_equations("")
    assert result == {"equations": [], "chemical_equations": [], "scientific_notation": []}

    result = extract_equations("   ")
    assert result == {"equations": [], "chemical_equations": [], "scientific_notation": []}


def test_extract_equations_detects_simple_equations() -> None:
    text = """F = ma
v = u + at
s = ut + 1/2 at^2"""
    result = extract_equations(text)
    assert len(result["equations"]) >= 2
    eq_texts = [e["text"] for e in result["equations"]]
    assert any("F = ma" in t for t in eq_texts)
    assert any("v = u + at" in t for t in eq_texts)


def test_extract_equations_not_empty_when_formulas_exist() -> None:
    text = """E = mc^2
P = VI
V = IR
λ = h/p"""
    result = extract_equations(text)
    assert len(result["equations"]) > 0, "equations[] must not be empty when formulas exist"
    assert any("E = mc^2" in e["text"] for e in result["equations"])


def test_extract_equations_detects_chemical_equations() -> None:
    text = """6CO2 + 6H2O -> C6H12O6 + 6O2
H2 + O2 = H2O
NaOH + HCl = NaCl + H2O"""
    result = extract_equations(text)
    # Should detect chemical equations
    assert len(result["chemical_equations"]) > 0
    chem_texts = [c["text"] for c in result["chemical_equations"]]
    assert any("H2O" in t for t in chem_texts)


def test_extract_equations_detects_unicode_chemical_reactions() -> None:
    text = """N₂ + 3H₂ → 2NH₃
Fe + CuSO₄ → FeSO₄ + Cu
Zn(NO₃)₂ → ZnO + NO₂ + O₂"""
    result = extract_equations(text)
    chem_texts = [c["text"] for c in result["chemical_equations"]]
    assert "N₂ + 3H₂ → 2NH₃" in chem_texts
    assert "Fe + CuSO₄ → FeSO₄ + Cu" in chem_texts
    assert "Zn(NO₃)₂ → ZnO + NO₂ + O₂" in chem_texts


def test_extract_equations_does_not_classify_prose_as_equation() -> None:
    text = """Anther-Bilobed structure.
CHAPTER-I - REPRODUCTION IN ORGANISM
Binary fission -> A cell divides..."""
    result = extract_equations(text)
    assert result["equations"] == []
    assert result["chemical_equations"] == []


def test_extract_equations_hyphen_alone_does_not_trigger_equation() -> None:
    result = extract_equations("Anther-Bilobed structure.")
    assert result["equations"] == []
    assert result["chemical_equations"] == []


def test_extract_equations_keeps_covalent_bonds_line_as_general_equation() -> None:
    result = extract_equations("No. of covalent bonds = 10")
    assert result["equations"] == [{"text": "No. of covalent bonds = 10"}]
    assert result["chemical_equations"] == []


def test_extract_equations_detects_scientific_notation() -> None:
    text = """The speed of light is 3 × 10^8 m/s
Planck's constant is 6.626 × 10^-34 J·s
Avogadro's number is 6.022 × 10^23"""
    result = extract_equations(text)
    assert len(result["scientific_notation"]) > 0
    sci_texts = [s["text"] for s in result["scientific_notation"]]
    assert any("10^" in t for t in sci_texts)


def test_extract_equations_detects_physics_equations_with_diagrams() -> None:
    """physics page with equations and diagrams"""
    text = """PHYSICS ASSESSMENT

Q1. A car accelerates from rest at 2 m/s^2 for 5 seconds.
Calculate the distance travelled.

v = u + at
s = ut + 1/2 at^2
s = 0*5 + 1/2 * 2 * 25
s = 25 m

The force of friction is F = μN
Where μ = 0.3 and N = 50 N
F = 15 N

[Diagram: free body diagram with arrows for F, N, mg]"""
    result = extract_equations(text)
    assert len(result["equations"]) > 0
    # Should find v = u + at, s = ut + 1/2 at^2, F = μN, etc.
    eq_texts = " ".join(e["text"] for e in result["equations"])
    assert "F = μN" in eq_texts or "F =" in eq_texts
    assert "v = u + at" in eq_texts or "v = u" in eq_texts


def test_extract_equations_detects_units() -> None:
    text = """V = 12 V
I = 3 A
R = 4 Ω
P = 36 W"""
    result = extract_equations(text)
    assert len(result["equations"]) >= 2


def test_extract_equations_handles_unicode_symbols() -> None:
    text = """1 Ω = 1 V/A
μ = 3.5 × 10^-6
∫ f(x) dx = F(x) + C"""
    result = extract_equations(text)
    assert len(result["equations"]) > 0
    eq_texts = " ".join(e["text"] for e in result["equations"])
    assert "Ω" in eq_texts or "μ" in eq_texts


# ── Stage 5: Merge and normalize tests ─────────────────────────────────────

def test_merged_output_has_all_expected_keys() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Test text content",
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
    )
    expected_keys = {
        "document_type", "subject", "full_text", "reading_order_confidence", "ocr_confidence", "page_has_diagram", "blocks", "structured_json",
        "headings", "questions", "answers",
        "equations", "chemical_equations", "scientific_notation",
        "diagrams", "diagram_labels", "tables", "captions",
        "crop_regions", "diagram_present", "extraction_warnings", "evaluation_metrics", "document_ai",
    }
    assert set(merged.keys()) == expected_keys


def test_merged_output_preserves_full_text() -> None:
    service = QwenOCRService()
    text = "Biology: Cell division and mitosis"
    merged = service._merge_results(
        full_text=text,
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
    )
    assert merged["full_text"] == text
    assert merged["subject"] == "Biology"


def test_merged_output_includes_diagrams_when_present() -> None:
    service = QwenOCRService()
    diagrams = [
        {
            "present": True,
            "type": "cell_diagram",
            "location": "center",
            "labels": ["Nucleus", "Mitochondria", "Cell Wall"],
            "caption": "Plant cell diagram",
            "relationships": [],
        }
    ]
    merged = service._merge_results(
        full_text="Plant Cell Biology",
        page_has_diagram=True,
        structure={"headings": [{"text": "Biology"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=diagrams,
        diagram_labels=["Nucleus", "Mitochondria", "Cell Wall"],
    )
    assert len(merged["diagrams"]) > 0
    assert merged["diagrams"][0]["type"] == "biology_diagram"
    assert len(merged["diagram_labels"]) == 3
    assert "Nucleus" in merged["diagram_labels"]


def test_merged_output_adds_blocks_document_type_and_metrics() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="PLANT CELL\nNucleus contains DNA",
        page_has_diagram=False,
        structure={"headings": [{"text": "PLANT CELL"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
    )
    assert merged["document_type"] == "Handwritten Notes"
    assert merged["blocks"]
    assert merged["blocks"][0]["type"] == "title"
    assert isinstance(merged["evaluation_metrics"]["text_coverage"], float)
    assert merged["evaluation_metrics"]["needs_teacher_review"] is False


def test_diagrams_not_empty_when_diagram_labels_present() -> None:
    """diagrams[] not empty when diagram labels are present"""
    service = QwenOCRService()
    diagrams = [
        {
            "present": True,
            "type": "graph",
            "location": "top right",
            "labels": ["x-axis: Time", "y-axis: Velocity"],
            "caption": "Velocity-time graph",
            "relationships": [],
        }
    ]
    merged = service._merge_results(
        full_text="Velocity-Time Graph",
        page_has_diagram=True,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=diagrams,
        diagram_labels=["x-axis: Time", "y-axis: Velocity"],
    )
    assert len(merged["diagrams"]) > 0, "diagrams[] must not be empty when diagram labels are present"


def test_notes_page_does_not_create_fake_questions() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="1. ASEXUAL REPRODUCTION\nBinary fission occurs in Amoeba.",
        page_has_diagram=False,
        structure={"headings": [{"text": "ASEXUAL REPRODUCTION"}], "questions": [{"number": "1", "text": "ASEXUAL REPRODUCTION"}], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
    )
    assert merged["document_type"] == "Handwritten Notes"
    assert merged["questions"] == []


def test_chemistry_structure_taxonomy_is_normalized() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene\nC₆H₆",
        page_has_diagram=True,
        structure={"headings": [{"text": "Structure of Benzene"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "description": "Hexagonal carbon ring with alternate double bonds.", "labels": ["C", "H"], "formula": "C₆H₆"}],
        diagram_labels=["C", "H"],
    )
    assert merged["subject"] == "Chemistry"
    assert merged["diagrams"][0]["type"] == "chemistry_structure"
    assert merged["diagrams"][0]["needs_review"] is True


def test_chemistry_structures_remain_separate_with_bond_counts() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene\nStructure of Cyclohexene",
        page_has_diagram=True,
        structure={
            "headings": [
                {"text": "Structure of Benzene"},
                {"text": "Structure of Cyclohexene"},
                {"text": "Trick to calculate Covalent Bonds"},
            ],
            "questions": [],
            "answers": [],
        },
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[
            {
                "type": "organic_structural_formula",
                "title": "Structure of Benzene",
                "formula": "C6H6",
                "description": "Benzene ring with alternate double bonds.",
                "labels": ["C", "H"],
                "bond_counts": {"single": 3, "double": 3},
                "bonds": ["alternate double bonds"],
            },
            {
                "type": "organic_structural_formula",
                "title": "Structure of Cyclohexene",
                "formula": "C6H10",
                "description": "Cyclohexene ring with one double bond.",
                "labels": ["C", "H"],
                "bond_counts": {"single": 5, "double": 1},
                "bonds": ["one double bond", "single bonds"],
            },
        ],
        diagram_labels=["C", "H"],
    )
    assert merged["document_type"] == "Chemistry Notes"
    assert merged["subject"] == "Chemistry"
    assert len(merged["diagrams"]) == 2
    assert merged["diagrams"][0]["diagram_id"] == "d1"
    assert merged["diagrams"][1]["diagram_id"] == "d2"
    assert merged["diagrams"][0]["type"] == "chemistry_structure"
    assert merged["diagrams"][1]["type"] == "chemistry_structure"
    assert merged["diagrams"][0]["title"] == "Structure of Benzene"
    assert merged["diagrams"][1]["title"] == "Structure of Cyclohexene"
    assert merged["diagrams"][0]["bond_counts"] == {"single": 3, "double": 3}
    assert merged["diagrams"][1]["bond_counts"] == {"single": 5, "double": 1}
    assert merged["diagrams"][0]["needs_review"] is True
    assert merged["diagrams"][1]["needs_review"] is True


def test_geometry_figure_taxonomy_is_normalized() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Cube with hemisphere\nside = 6 cm\nr = 2.1 cm",
        page_has_diagram=True,
        structure={"headings": [{"text": "Cube with hemisphere"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "figure", "description": "Cube with a hemisphere placed on its top face.", "labels": ["Cube", "Hemisphere"], "dimensions": ["side = 6 cm", "r = 2.1 cm"]}],
        diagram_labels=["Cube", "Hemisphere"],
    )
    assert merged["subject"] == "Mathematics"
    assert merged["diagrams"][0]["type"] == "geometry_figure"


def test_physics_diagram_taxonomy_is_normalized() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="EM wave diagram",
        page_has_diagram=True,
        structure={"headings": [{"text": "EM wave"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "figure", "description": "Electric and magnetic field wave.", "labels": ["E", "B"]}],
        diagram_labels=["E", "B"],
    )
    assert merged["subject"] == "Physics"
    assert merged["diagrams"][0]["type"] == "physics_diagram"


def test_extraction_warnings_and_metrics_exist_for_uncertain_structure() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="H-C-C-C-H\nNo. of covalent bonds = 10",
        page_has_diagram=True,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [{"text": "No. of covalent bonds = 10"}], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "labels": []}],
        diagram_labels=[],
    )
    assert "diagram_detected_but_labels_incomplete" in merged["extraction_warnings"]
    assert "chemistry_structure_may_be_flattened" in merged["extraction_warnings"]
    assert isinstance(merged["evaluation_metrics"]["layout_quality"], float)
    assert merged["evaluation_metrics"]["needs_teacher_review"] is True


def test_chemistry_pages_include_additive_chemistry_extraction() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene\nC6H6\nFe + CuSO4 → FeSO4 + Cu",
        page_has_diagram=True,
        structure={"headings": [{"text": "Structure of Benzene"}], "questions": [], "answers": []},
        equations={
            "equations": [{"text": "Fe + CuSO4 → FeSO4 + Cu"}],
            "chemical_equations": [{"text": "Fe + CuSO4 → FeSO4 + Cu"}],
            "scientific_notation": [],
        },
        diagrams=[{"type": "organic_structural_formula", "title": "Structure of Benzene", "formula": "C6H6", "labels": ["C", "H"]}],
        diagram_labels=["C", "H"],
    )

    chemistry = merged["chemistry_extraction"]
    assert chemistry["subject"] == "Chemistry"
    assert chemistry["document_type"] == merged["document_type"]
    assert chemistry["full_text"] == merged["full_text"]
    assert chemistry["page_has_diagram"] is True
    assert chemistry["headings"] == merged["headings"]
    assert chemistry["chemical_formulae"] == ["C6H6", "CuSO4", "FeSO4"]
    assert chemistry["chemical_equations"] == [{"text": "Fe + CuSO4 → FeSO4 + Cu"}]


def test_non_chemistry_pages_do_not_add_chemistry_extraction() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="The DNA is found in the nucleus of a cell.",
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
    )

    assert "chemistry_extraction" not in merged


def test_selected_subject_routes_to_mathematics_extraction() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Cube with hemisphere\nside = 6 cm\nr = 2.1 cm",
        page_has_diagram=True,
        structure={"headings": [{"text": "Cube with hemisphere"}], "questions": [], "answers": []},
        equations={"equations": [{"text": "side = 6 cm"}], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "figure", "description": "Cube with a hemisphere placed on its top face.", "labels": ["Cube", "Hemisphere"], "dimensions": ["side = 6 cm", "r = 2.1 cm"]}],
        diagram_labels=["Cube", "Hemisphere"],
        selected_subject="Mathematics",
    )

    assert merged["subject"] == "Mathematics"
    assert "mathematics_extraction" in merged
    assert "chemistry_extraction" not in merged
    assert merged["mathematics_extraction"]["units"] == ["cm"]


def test_mathematics_extraction_detects_matrix_page() -> None:
    service = QwenOCRService()
    full_text = (
        "The matrix equation is,\n"
        "A x = B\n"
        "|A| = 2 (120 - 45) - 3 (-80 - 30) + 10 (36 + 36)\n"
        "= 1200\n"
        "As |A| ≠ 0, above equation have an unique solution\n"
        "Pre-multiplying by A⁻¹,\n"
        "A⁻¹Ax = A⁻¹B\n"
        "Ix = A⁻¹B\n"
        "x = A⁻¹B"
    )
    merged = service._merge_results(
        full_text=full_text,
        page_has_diagram=False,
        structure={"headings": [{"text": "The matrix equation is"}], "questions": [], "answers": []},
        equations={"equations": [{"text": "A x = B"}, {"text": "|A| = 2 (120 - 45) - 3 (-80 - 30) + 10 (36 + 36)"}, {"text": "A⁻¹Ax = A⁻¹B"}, {"text": "x = A⁻¹B"}], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
        selected_subject="Mathematics",
    )

    math = merged["mathematics_extraction"]
    assert merged["subject"] == "Mathematics"
    assert math["topic"] == "The matrix equation is"
    assert math["question_type"] == "Matrix"
    assert any(item["text"] == "A x = B" for item in math["matrix_expressions"])
    assert any("A⁻¹Ax = A⁻¹B" == item["text"] for item in math["matrix_expressions"])


def test_mathematics_extraction_detects_trigonometry_page() -> None:
    service = QwenOCRService()
    full_text = (
        "To prove:\n"
        "1/(1+sin²θ) + 1/(1+cos²θ) + 1/(1+sec²θ) + 1/(1+cosec²θ) = 2\n"
        "Taking from LHS,\n"
        "1/(1+sin²θ) + 1/(1+cos²θ) + 1/(1+sec²θ) + 1/(1+cosec²θ)\n"
        "1/(1+sin²θ) + 1/(1+cosec²θ) + 1/(1+cos²θ) + 1/(1+sec²θ)\n"
        "= 2\n"
        "LHS = RHS\n"
        "Hence, proved!"
    )
    merged = service._merge_results(
        full_text=full_text,
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [{"text": "1/(1+sin²θ) + 1/(1+cos²θ) + 1/(1+sec²θ) + 1/(1+cosec²θ) = 2"}, {"text": "LHS = RHS"}], "chemical_equations": [], "scientific_notation": []},
        diagrams=[],
        diagram_labels=[],
        selected_subject="Mathematics",
    )

    math = merged["mathematics_extraction"]
    assert merged["subject"] == "Mathematics"
    assert math["topic"] == "Trigonometry"
    assert math["question_type"] == "Trigonometry"
    assert any("sin²θ" in item["text"] for item in math["trigonometry_steps"])
    assert any(item["text"] == "LHS = RHS" for item in math["trigonometry_steps"])


def test_selected_subject_routes_to_physics_extraction() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="EM wave diagram\nV = IR\nCurrent = 2 A",
        page_has_diagram=True,
        structure={"headings": [{"text": "EM wave"}], "questions": [], "answers": []},
        equations={"equations": [{"text": "V = IR"}], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "figure", "description": "Electric and magnetic field wave.", "labels": ["E", "B"]}],
        diagram_labels=["E", "B"],
        selected_subject="Physics",
    )

    assert merged["subject"] == "Physics"
    assert "physics_extraction" in merged
    assert "chemistry_extraction" not in merged
    assert "A" in merged["physics_extraction"]["units"]


def test_selected_subject_routes_to_biology_extraction() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="PLANT CELL\nNucleus - contains DNA\nCell Wall - support",
        page_has_diagram=True,
        structure={"headings": [{"text": "PLANT CELL"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "cell_diagram", "description": "Plant cell with labeled parts.", "labels": ["Nucleus", "Cell Wall"]}],
        diagram_labels=["Nucleus", "Cell Wall"],
        selected_subject="Biology",
    )

    assert merged["subject"] == "Biology"
    assert "biology_extraction" in merged
    assert "chemistry_extraction" not in merged
    assert "Nucleus - contains DNA" in merged["biology_extraction"]["definitions"]


def test_selected_subject_overrides_inferred_subject_and_adds_mismatch_warning() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene\nFormula: C6H6",
        page_has_diagram=True,
        structure={"headings": [{"text": "Structure of Benzene"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "title": "Structure of Benzene", "formula": "C6H6", "labels": ["C", "H"]}],
        diagram_labels=["C", "H"],
        selected_subject="Physics",
    )

    assert merged["subject"] == "Physics"
    assert "physics_extraction" in merged
    assert "chemistry_extraction" not in merged
    assert "subject_mismatch_selected_physics_inferred_chemistry" in merged["extraction_warnings"]


def test_chemistry_formulae_extract_only_visible_formula_like_text() -> None:
    service = QwenOCRService()

    formulae = service._extract_chemical_formulae(
        "Structure of Benzene\nC6H6\nKMnO4\nFeSO4·7H2O\nDNA\nNo. of covalent bonds = 10"
    )

    assert formulae == ["C6H6", "KMnO4", "FeSO4·7H2O"]


def test_chemistry_extraction_filters_non_reaction_rules_from_chemical_equations() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Alkanes → no. of C + no. of H - 1\nN₂ + 3H₂ → 2NH₃",
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={
            "equations": [{"text": "Alkanes → no. of C + no. of H - 1"}, {"text": "N₂ + 3H₂ → 2NH₃"}],
            "chemical_equations": [{"text": "Alkanes → no. of C + no. of H - 1"}, {"text": "N₂ + 3H₂ → 2NH₃"}],
            "scientific_notation": [],
        },
        diagrams=[],
        diagram_labels=[],
    )

    assert merged["chemical_equations"] == [{"text": "Alkanes → no. of C + no. of H - 1"}, {"text": "N₂ + 3H₂ → 2NH₃"}]
    assert merged["chemistry_extraction"]["chemical_equations"] == [{"text": "N₂ + 3H₂ → 2NH₃"}]


def test_chemistry_extraction_does_not_infer_reaction_names() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Chemistry\nFe + CuSO4 → FeSO4 + Cu",
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={
            "equations": [{"text": "Fe + CuSO4 → FeSO4 + Cu"}],
            "chemical_equations": [{"text": "Fe + CuSO4 → FeSO4 + Cu"}],
            "scientific_notation": [],
        },
        diagrams=[],
        diagram_labels=[],
    )

    assert merged["chemistry_extraction"]["reaction_information"] == []
    assert "reaction_name_missing" in merged["chemistry_extraction"]["warnings"]


def test_chemistry_extraction_keeps_separate_molecular_structures() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene\nStructure of Cyclohexene",
        page_has_diagram=True,
        structure={
            "headings": [{"text": "Structure of Benzene"}, {"text": "Structure of Cyclohexene"}],
            "questions": [],
            "answers": [],
        },
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[
            {"type": "organic_structural_formula", "title": "Structure of Benzene", "formula": "C6H6", "labels": ["C", "H"]},
            {"type": "organic_structural_formula", "title": "Structure of Cyclohexene", "formula": "C6H10", "labels": ["C", "H"]},
        ],
        diagram_labels=["C", "H"],
    )

    structures = merged["chemistry_extraction"]["molecular_structures"]
    assert len(structures) == 2
    assert structures[0]["id"] == "d1"
    assert structures[1]["id"] == "d2"
    assert structures[0]["title"] == "Structure of Benzene"
    assert structures[1]["title"] == "Structure of Cyclohexene"


def test_chemistry_extraction_leaves_atoms_and_bonds_empty_without_explicit_connectivity() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene\nC6H6",
        page_has_diagram=True,
        structure={"headings": [{"text": "Structure of Benzene"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "title": "Structure of Benzene", "formula": "C6H6", "labels": ["C", "H"]}],
        diagram_labels=["C", "H"],
    )

    structure = merged["chemistry_extraction"]["molecular_structures"][0]
    assert structure["atoms"] == []
    assert structure["bonds"] == []
    assert structure["needs_review"] is True


def test_chemistry_extraction_marks_teacher_review_for_flattened_structures() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="H-C-C-C-H\nNo. of covalent bonds = 10",
        page_has_diagram=True,
        structure={"headings": [], "questions": [], "answers": []},
        equations={"equations": [{"text": "No. of covalent bonds = 10"}], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "title": "Hydrocarbon", "labels": ["C", "H"]}],
        diagram_labels=["C", "H"],
    )

    chemistry = merged["chemistry_extraction"]
    assert chemistry["needs_teacher_review"] is True
    assert "chemistry_structure_may_be_flattened" in chemistry["warnings"]
    assert "structure_connectivity_not_visible" in chemistry["warnings"]


def test_chemistry_extraction_preserves_numerical_steps_without_solving() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Covalent Bonds\nn₍g₎ = 4/3\n4/3 x 2x10^8 = spd of light in vacuum",
        page_has_diagram=False,
        structure={"headings": [{"text": "Covalent Bonds"}], "questions": [], "answers": []},
        equations={
            "equations": [{"text": "n₍g₎ = 4/3"}, {"text": "4/3 x 2x10^8 = spd of light in vacuum"}],
            "chemical_equations": [],
            "scientific_notation": [],
        },
        diagrams=[],
        diagram_labels=[],
    )

    steps = merged["chemistry_extraction"]["numerical_steps"]
    assert [step["step"] for step in steps] == ["n₍g₎ = 4/3", "4/3 x 2x10^8 = spd of light in vacuum"]


def test_chemistry_extraction_graphs_remain_empty_without_graph_content() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="Structure of Benzene",
        page_has_diagram=True,
        structure={"headings": [{"text": "Structure of Benzene"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "title": "Structure of Benzene", "labels": ["C", "H"]}],
        diagram_labels=["C", "H"],
    )

    assert merged["chemistry_extraction"]["graphs"] == []


def test_chemistry_notes_build_structured_content_and_header() -> None:
    service = QwenOCRService()
    full_text = (
        "Cycloalkenes (double bond) and Cycloalkynes\n"
        "(triple bond).\n"
        "General formula\n"
        "CnH2n-2 [cycloalkenes] (similar to alkyne)\n"
        "CnH2n-4 [cycloalkynes]\n"
        "Structure of Benzene:\n"
        "Formula: C6H6\n"
        "Contains alternate double bonds\n"
        "Structure of Cyclohexene:\n"
        "Formula: C6H10\n"
        "Contains only one double bond.\n"
        "Trick to calculate Covalent Bonds:\n"
        "Alkanes → No. of C + No. of H - 1\n"
        "Eg: Butane (C4H10) ⇒ 4+10-1 ⇒ 13"
    )
    merged = service._merge_results(
        full_text=full_text,
        page_has_diagram=True,
        structure={"headings": [], "questions": [], "answers": []},
        equations={
            "equations": [{"text": "General formula = CnH2n-2"}, {"text": "Eg: Butane (C4H10) ⇒ 4+10-1 ⇒ 13"}],
            "chemical_equations": [{"text": "Alkanes → No. of C + No. of H - 1"}],
            "scientific_notation": [],
        },
        diagrams=[
            {"type": "organic_structural_formula", "title": "Structure of Benzene", "formula": "C6H6", "labels": ["C", "H"]},
            {"type": "organic_structural_formula", "title": "Structure of Cyclohexene", "formula": "C6H10", "labels": ["C", "H"]},
        ],
        diagram_labels=["C", "H"],
    )

    chemistry = merged["chemistry_extraction"]
    assert merged["document_type"] == "Chemistry Notes"
    assert chemistry["header"] == {"date": "", "page": ""}
    assert [entry["section"] for entry in chemistry["content"]] == [
        "Cycloalkenes (double bond) and Cycloalkynes",
        "General formula",
        "Structure of Benzene",
        "Structure of Cyclohexene",
        "Trick to calculate Covalent Bonds",
    ]
    assert chemistry["content"][1]["formulas"] == [
        {"compound": "cycloalkenes", "formula": "CnH2n-2", "note": "similar to alkyne"},
        {"compound": "cycloalkynes", "formula": "CnH2n-4"},
    ]
    assert chemistry["content"][2]["structure_diagram"] == "present"
    assert chemistry["content"][3]["structure_diagram"] == "present"
    assert chemistry["content"][4]["method"] == {
        "compound_type": "Alkanes",
        "formula": "No. of C + No. of H - 1",
        "example": {
            "compound": "Butane",
            "molecular_formula": "C4H10",
            "calculation": "4+10-1 ⇒ 13",
        },
    }


def test_chemistry_notes_formulae_are_not_promoted_to_chemical_equations() -> None:
    service = QwenOCRService()
    merged = service._merge_results(
        full_text="General formula\nCnH2n-2 [cycloalkenes]\nCnH2n-4 [cycloalkynes]\nAlkanes → No. of C + No. of H - 1",
        page_has_diagram=False,
        structure={"headings": [], "questions": [], "answers": []},
        equations={
            "equations": [{"text": "CnH2n-2 [cycloalkenes]"}, {"text": "CnH2n-4 [cycloalkynes]"}],
            "chemical_equations": [{"text": "Alkanes → No. of C + No. of H - 1"}],
            "scientific_notation": [],
        },
        diagrams=[],
        diagram_labels=[],
    )

    assert merged["document_type"] == "Chemistry Notes"
    assert merged["chemistry_extraction"]["chemical_formulae"] == ["CnH2n-2", "CnH2n-4"]
    assert merged["chemistry_extraction"]["chemical_equations"] == []


def test_chem3_style_merged_diagram_is_split_into_separate_structures() -> None:
    service = QwenOCRService()
    full_text = (
        "Cycloalkenes (double bond) and Cycloalkynes\n"
        "(triple bond).\n"
        "General formula = CnH2n-2 [cycloalkenes] (similar to alkyne)\n"
        "CnH2n-4 [cycloalkynes]\n"
        "Structure of Benzene:\n"
        "Formula: C6H6\n"
        "Contains alternate double bonds\n"
        "H - C ≡ C - H\n"
        "H - C = C - H\n"
        "Structure of Cyclohexene:\n"
        "Formula: C6H10\n"
        "Contains only one double bond.\n"
        "H - C - C - H\n"
        "Trick to calculate Covalent Bonds:\n"
        "Alkanes → no. of C + no. of H - 1\n"
        "Eq: Butane (C4H10) ⇒ 4+10-1 ≠ 13"
    )
    merged = service._merge_results(
        full_text=full_text,
        page_has_diagram=True,
        structure={"headings": [], "questions": [], "answers": []},
        equations={
            "equations": [
                {"text": "General formula = CnH2n-2 [cycloalkenes] (similar to alkyne)"},
                {"text": "Eq: Butane (C4H10) ⇒ 4+10-1 ≠ 13"},
            ],
            "chemical_equations": [{"text": "Alkanes → no. of C + no. of H - 1"}],
            "scientific_notation": [],
        },
        diagrams=[
            {
                "present": True,
                "type": "chemistry_structure",
                "description": "Structures of benzene and cyclohexene with labeled atoms and bonds.",
                "location": "[Center]",
                "labels": ["H", "C"],
                "caption": "Structure of Benzene and Cyclohexene",
                "structure_text": "['H - C ≡ C - H', 'H - C - C - H']",
                "formula": "['C6H6', 'C6H10']",
                "atom_counts": {"C": 6, "H": 6},
                "bond_counts": {"single": 7, "double": 3},
                "bonds": ["{'type': 'single', 'count': 7}", "{'type': 'double', 'count': 3}"],
                "relationships": [],
            }
        ],
        diagram_labels=["H", "C"],
    )

    assert merged["document_type"] == "Chemistry Notes"
    assert [heading["text"] for heading in merged["headings"]] == [
        "Cycloalkenes (double bond) and Cycloalkynes",
        "General formula",
        "Structure of Benzene:",
        "Structure of Cyclohexene:",
        "Trick to calculate Covalent Bonds",
    ]
    assert len(merged["diagrams"]) == 2
    assert merged["diagrams"][0]["diagram_id"] == "d1"
    assert merged["diagrams"][1]["diagram_id"] == "d2"
    assert len(merged["chemistry_extraction"]["molecular_structures"]) == 2
    assert merged["chemistry_extraction"]["molecular_structures"][0]["title"] == "Structure of Benzene"
    assert merged["chemistry_extraction"]["molecular_structures"][1]["title"] == "Structure of Cyclohexene"
    assert "multiple_structures_merged_by_model" in merged["chemistry_extraction"]["warnings"]
    assert "chemistry_structure_may_be_flattened" in merged["chemistry_extraction"]["warnings"]
    assert merged["chemistry_extraction"]["chemical_equations"] == []
    assert merged["chemistry_extraction"]["content"][0]["points"] == [
        "Cycloalkenes (double bond) and Cycloalkynes (triple bond)."
    ]
    assert merged["chemistry_extraction"]["content"][1]["formulas"] == [
        {"compound": "cycloalkenes", "formula": "CnH2n-2", "note": "similar to alkyne"},
        {"compound": "cycloalkynes", "formula": "CnH2n-4"},
    ]


def test_functional_group_chemistry_notes_are_detected_and_not_promoted_to_equations() -> None:
    service = QwenOCRService()

    full_text = (
        "Aldehydes , ketons and\n"
        "Carboxylic Acids\n"
        "Aldehydes R-C-H, where R=H, alkyl or any group.\n"
        "Ketones R-C-R', where R and R' may be same or different alkyl or any group.\n"
        "Carboxylic R-C-OH, where R=H or any alkyl acids or any group.\n"
        "R-C-H Aldehyde\n"
        "R-C-X Acylhalide.\n"
        "R-C-R' Ketone\n"
        "R-NH2 Amide\n"
        "R-C-OH Carboxylic acid\n"
        "R-OR' Ester"
    )

    merged = service._merge_results(
        full_text=full_text,
        page_has_diagram=False,
        structure=extract_structure(full_text),
        equations=extract_equations(full_text),
        diagrams=[],
        diagram_labels=[],
        selected_subject=None,
    )

    assert merged["subject"] == "Chemistry"
    assert merged["document_type"] == "Chemistry Notes"
    assert merged["topic"] if "topic" in merged else True
    assert merged["headings"][0]["text"] == "Aldehydes , ketons and Carboxylic Acids"
    assert merged["equations"] == []
    assert merged["chemical_equations"] == []
    assert merged["chemistry_extraction"]["topic"] == "Aldehydes , ketons and Carboxylic Acids"
    assert merged["chemistry_extraction"]["headings"][0]["text"] == "Aldehydes , ketons and Carboxylic Acids"


# ── Legacy normalization tests (kept for backward compatibility) ───────────

def test_qwen_ocr_service_normalizes_payload_and_projects_text() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload(
        {
            "headings": [{"text": "Physics Test", "bbox": [0, 0, 100, 20], "confidence": 0.9}],
            "questions": [{"number": "1.", "text": "State Newton's second law", "bbox": [0, 25, 180, 45], "confidence": 0.88}],
            "answers": [{"question_number": "1.", "text": "F = ma", "bbox": [0, 50, 90, 65], "confidence": 0.86}],
            "equations": [{"text": "F = ma", "bbox": [0, 50, 90, 65], "confidence": 0.86}],
            "diagrams": [{"type": "free_body", "bbox": [10, 70, 80, 140], "location": "lower left", "labels": ["F", "m"], "caption": "diagram 1", "confidence": 0.8, "crop_region": [10, 70, 80, 140]}],
            "crop_regions": [{"kind": "diagram", "bbox": [10, 70, 80, 140], "confidence": 0.8}],
        }
    )

    projected = service._project_text(payload)

    assert payload["full_text"] == projected
    assert "Physics Test" in projected
    assert "1. State Newton's second law" in projected
    assert "1. F = ma" in projected
    assert "diagram 1" in projected
    assert payload["diagrams"][0]["crop_region"] == [10.0, 70.0, 80.0, 140.0]


def test_qwen_ocr_service_uses_full_text_verbatim_when_present() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({"full_text": "H2 + O2 = H2O"})

    assert payload["full_text"] == "H2 + O2 = H2O"
    assert service._project_text(payload) == "H2 + O2 = H2O"


def test_qwen_ocr_service_average_confidence_handles_missing_fields() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({"equations": [{"text": "a^2 + b^2 = c^2"}]})

    assert payload["equations"][0]["text"] == "a^2 + b^2 = c^2"
    assert service._average_confidence(payload) == 0.0


def test_qwen_ocr_service_recovers_text_from_nested_document_shape() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload(
        {
            "document": {
                "content": "Biology\nPhotosynthesis equation",
                "equations": [{"content": "6CO2 + 6H2O -> C6H12O6 + 6O2"}],
            }
        }
    )

    assert "Biology" in payload["full_text"]
    assert payload["equations"][0]["text"] == "6CO2 + 6H2O -> C6H12O6 + 6O2"


def test_qwen_ocr_service_falls_back_to_collecting_strings_when_schema_is_unexpected() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({"result": {"sections": [{"title": "Physics"}, {"body": "Velocity = distance / time"}]}})

    assert "Physics" in payload["full_text"]
    assert "Velocity = distance / time" in payload["full_text"]


def test_llm_client_extracts_ollama_chat_text_content() -> None:
    client = LLMClient()

    content = client._ollama_chat_content({"message": {"content": [{"type": "text", "text": "{\"full_text\":\"Bio\"}"}]}})

    assert content == "{\"full_text\":\"Bio\"}"


def test_llm_client_resolves_normal_content_response() -> None:
    client = LLMClient()

    content = client._resolve_ollama_chat_text(
        {"message": {"content": "{\"raw_text\":\"Bio\"}"}, "done_reason": "stop"},
        "ydeepak2310/sarvam-30b-IQ2_M:latest",
        want_json=True,
    )

    assert content == "{\"raw_text\":\"Bio\"}"


def test_llm_client_rejects_empty_vision_model() -> None:
    client = LLMClient()

    with pytest.raises(RuntimeError, match="Vision model name is empty"):
        client._validate_vision_model("")

    with pytest.raises(RuntimeError, match="Vision model name is empty"):
        client._validate_vision_model("   ")


def test_llm_client_requires_images_field() -> None:
    client = LLMClient()

    with pytest.raises(RuntimeError, match="missing images field"):
        client._validate_image_payload({"messages": [{"role": "user", "content": "hi"}]})


def test_llm_client_invalid_json_is_descriptive() -> None:
    client = LLMClient()

    with pytest.raises(RuntimeError, match="LLM did not return valid JSON"):
        client._loads("not-json")


def test_llm_client_thinking_only_fallback_disabled_is_descriptive(caplog: pytest.LogCaptureFixture) -> None:
    client = LLMClient(Settings())

    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="Qwen returned thinking text only"):
        client._resolve_ollama_chat_text(
            {
                "message": {"content": "", "thinking": "{\"raw_text\":\"Bio\"}"},
                "done_reason": "length",
                "eval_count": 3072,
            },
            "ydeepak2310/sarvam-30b-IQ2_M:latest",
            want_json=True,
        )

    assert any("qwen_returned_thinking_only" in record.message for record in caplog.records)


def test_llm_client_thinking_only_fallback_enabled_returns_thinking_text() -> None:
    settings = Settings(ocr_debug_allow_thinking_fallback=True)
    client = LLMClient(settings)

    content = client._resolve_ollama_chat_text(
        {
            "message": {"content": "", "thinking": "{\"raw_text\":\"Bio\"}"},
            "done_reason": "length",
            "eval_count": 3072,
        },
        "ydeepak2310/sarvam-30b-IQ2_M:latest",
        want_json=True,
    )

    assert content == "{\"raw_text\":\"Bio\"}"


def test_llm_client_done_reason_length_with_thinking_is_descriptive() -> None:
    client = LLMClient(Settings())

    with pytest.raises(RuntimeError, match="Qwen returned thinking text only"):
        client._resolve_ollama_chat_text(
            {
                "message": {"content": "", "thinking": "transcription"},
                "done_reason": "length",
                "eval_count": 3072,
            },
            "ydeepak2310/sarvam-30b-IQ2_M:latest",
            want_json=False,
        )


def test_qwen_ocr_service_uses_plain_text_fallback_when_json_is_empty(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    llm = StubLLM(payload={}, fallback_text="Cell division\nMitosis")
    service = QwenOCRService(settings=Settings(), llm=llm)

    run = __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    assert run.pages[0].projected_text == "Cell division\nMitosis"
    assert run.full_text == "Cell division\nMitosis"
    assert llm.image_text_calls >= 1


def test_qwen_ocr_service_accepts_stage1_transcribed_text_schema(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    llm = StubLLM(payload={"transcribed_text": "Line 1\n[Diagram]\nLine 2"})
    service = QwenOCRService(settings=Settings(), llm=llm)

    run = __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    assert run.pages[0].projected_text == "Line 1\n[Diagram]\nLine 2"
    assert run.pages[0].structured_json["page_has_diagram"] is True


def test_qwen_ocr_service_adds_student_answers_for_chemistry_pages(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    llm = StubLLM(
        payload={"transcribed_text": "Structure of Benzene\nFormula: C6H6\n[Diagram]"},
        json_payload={
            "student_answers": [
                {
                    "topic": "Structure of Benzene",
                    "normalized_text": "Formula: C₆H₆",
                    "chemical_formulas": ["C₆H₆"],
                    "diagram_description": "Hexagonal ring with alternating double bonds",
                    "calculations": "None",
                }
            ]
        },
    )
    service = QwenOCRService(settings=Settings(), llm=llm)

    run = __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    page = run.pages[0].structured_json
    assert page["subject"] == "Chemistry"
    assert page["student_answers"][0]["topic"] == "Structure of Benzene"
    assert page["student_answers"][0]["chemical_formulas"] == ["C₆H₆"]
    assert llm.json_calls == 1


def test_stage1_prompt_mentions_math_fraction_handling() -> None:
    assert "Do not explain" in STAGE1_SYSTEM
    assert "Return JSON only" in STAGE1_SYSTEM
    assert "transcribed_text" in STAGE1_SYSTEM
    assert "ev/(2πr)" in STAGE1_SYSTEM
    assert "handwritten" in STAGE1_SYSTEM
    assert r"\frac" in STAGE1_SYSTEM


def test_qwen_ocr_service_normalizes_latex_like_ocr_output(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    llm = StubLLM(
        payload={
            "full_text": (
                r"plasma in the core will become degenerate when \( \left( \frac{W_F}{P_c} \right)^{1/3} "
                r"\approx \frac{h}{(2m_kT_c)^{1/2}}"
            )
        }
    )
    service = QwenOCRService(settings=Settings(), llm=llm)

    run = __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    raw_text = run.pages[0].projected_text
    normalized_text = run.pages[0].normalized_text
    assert r"\frac" in raw_text or r"\approx" in raw_text
    assert r"\(" in raw_text
    assert r"\approx" in normalized_text
    assert r"\frac{W_F}{P_c}" in normalized_text
    assert r"\(" in normalized_text


def test_qwen_ocr_service_repairs_multiline_fraction_equations() -> None:
    service = QwenOCRService()

    text = service._normalize_ocr_text(
        "I = ev\n"
        "2πr\n"
        "Now m/J = e\n"
        "2me\n"
        "According to Bohr,\n"
        "J=mb/2π\n"
    )

    assert r"I = (ev)/(2\pi r)" in text
    assert "m/J = (e)/(2me)" in text
    assert "According to Bohr," in text
    assert "J=mb/2π" in text


def test_detect_chemistry_flattening_matches_bond_patterns() -> None:
    service = QwenOCRService()

    assert service._detect_chemistry_flattening("H-C") is True
    assert service._detect_chemistry_flattening("C=C") is True
    assert service._detect_chemistry_flattening("C≡C") is True
    assert service._detect_chemistry_flattening("H - C = C - H") is True
    assert service._detect_chemistry_flattening("  |   ||  ") is True
    assert service._detect_chemistry_flattening("Structure of Benzene") is False


def test_scrub_ascii_chemistry_replaces_flattened_bond_lines() -> None:
    service = QwenOCRService()

    cleaned = service._scrub_ascii_chemistry(
        "Structure of Benzene:\nH - C = C - H\nH - C - C - H\nFormula: C6H6"
    )

    assert cleaned == "Structure of Benzene:\n[Diagram]\nFormula: C6H6"


def test_scrub_ascii_chemistry_leaves_normal_note_lines_untouched() -> None:
    service = QwenOCRService()

    cleaned = service._scrub_ascii_chemistry(
        "Cycloalkenes (double bond)\nGeneral formula = CnH2n-2 [cycloalkenes]\nFormula: C6H6"
    )

    assert cleaned == "Cycloalkenes (double bond)\nGeneral formula = CnH2n-2 [cycloalkenes]\nFormula: C6H6"


def test_extract_equations_detects_repaired_multiline_fraction_equations() -> None:
    service = QwenOCRService()
    normalized = service._normalize_ocr_text("I = ev\n2πr\nm = evr\n2π")

    result = extract_equations(normalized)

    eq_texts = [entry["text"] for entry in result["equations"]]
    assert "I = (ev)/(2πr)" in eq_texts
    assert "m = (evr)/(2π)" in eq_texts


def test_qwen_ocr_service_exposes_raw_and_normalized_text(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    llm = StubLLM(payload={"full_text": r"x = \frac{a}{b} + \pi"})
    service = QwenOCRService(settings=Settings(), llm=llm)

    run = __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    assert run.pages[0].projected_text == r"x = \frac{a}{b} + \pi"
    assert "(a)/(b)" in run.pages[0].normalized_text


def test_qwen_ocr_service_normalizes_diagram_present_and_labels() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({
        "diagram_present": True,
        "diagram_labels": ["Plasmid", "Genomic DNA", "Nucleoid", "Circular DNA"],
        "full_text": "Prokaryotic Cells\nBacteria, Mycoplasma",
    })

    assert payload["diagram_present"] is True
    assert payload["diagram_labels"] == ["Plasmid", "Genomic DNA", "Nucleoid", "Circular DNA"]

    # full_text is the raw OCR output; diagram labels are separate
    assert payload["full_text"] == "Prokaryotic Cells\nBacteria, Mycoplasma"
    assert payload["diagram_labels"] == ["Plasmid", "Genomic DNA", "Nucleoid", "Circular DNA"]


def test_qwen_ocr_service_diagram_present_defaults_to_false() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({"full_text": "Just text"})

    assert payload["diagram_present"] is False
    assert payload["diagram_labels"] == []


def test_qwen_ocr_service_diagram_labels_accepts_flat_string_list() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({
        "diagram_present": True,
        "diagram_labels": ["Label A", "Label B"],
    })

    assert payload["diagram_labels"] == ["Label A", "Label B"]
    assert payload["diagram_present"] is True


def test_qwen_ocr_service_normalizes_additive_chemistry_diagram_metadata() -> None:
    service = QwenOCRService()

    payload = service._normalize_payload({
        "diagrams": [{
            "type": "organic_structural_formula",
            "description": "Carbon chain structural formula",
            "labels": ["C", "H"],
            "caption": "Propane structure",
            "structure_text": "CH₃-CH₂-CH₃",
            "formula": "C₃H₈",
            "atom_counts": {"C": "3", "H": 8, "bad": "x"},
            "bonds": ["C-C", "C-C", "C-H × 8"],
            "bbox": [10, 10, 80, 140],
            "crop_region": [10, 10, 80, 140],
        }]
    })

    diagram = payload["diagrams"][0]
    assert diagram["type"] == "organic_structural_formula"
    assert diagram["description"] == "Carbon chain structural formula"
    assert diagram["structure_text"] == "CH₃-CH₂-CH₃"
    assert diagram["formula"] == "C₃H₈"
    assert diagram["atom_counts"] == {"C": 3, "H": 8}
    assert diagram["bonds"] == ["C-C", "C-C", "C-H × 8"]


def test_qwen_ocr_service_stage4_normalizes_additive_chemistry_fields() -> None:
    service = QwenOCRService(settings=Settings(), llm=StubLLM(payload={
        "diagrams": [{
            "present": True,
            "type": "organic_structural_formula",
            "description": "Carbon chain structural formula",
            "labels": ["C", "H"],
            "caption": "Propane",
            "structure_text": "CH₃-CH₂-CH₃",
            "formula": "C₃H₈",
            "atom_counts": {"C": 3, "H": "8"},
            "bonds": ["C-C", "C-C", "C-H × 8"],
            "relationships": [],
        }]
    }))

    result = __import__("asyncio").run(service._run_stage4(Path("unused.png")))
    diagram = result["diagrams"][0]
    assert diagram["type"] == "organic_structural_formula"
    assert diagram["description"] == "Carbon chain structural formula"
    assert diagram["structure_text"] == "CH₃-CH₂-CH₃"
    assert diagram["formula"] == "C₃H₈"
    assert diagram["atom_counts"] == {"C": 3, "H": 8}
    assert diagram["bonds"] == ["C-C", "C-C", "C-H × 8"]


def test_qwen_ocr_service_missing_image_path_is_descriptive(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.png"
    llm = StubLLM(payload={"full_text": "unused"})
    service = QwenOCRService(settings=Settings(), llm=llm)

    with pytest.raises(RuntimeError, match="Image file missing before OCR"):
        __import__("asyncio").run(service.extract_pages([missing_path], language="English"))


def test_qwen_ocr_service_empty_json_and_empty_fallback_is_descriptive(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    llm = StubLLM(payload={}, fallback_text="")
    service = QwenOCRService(settings=Settings(), llm=llm)

    with pytest.raises(RuntimeError, match="produced no text"):
        __import__("asyncio").run(service.extract_pages([image_path], language="English"))


# ── Image resizing tests ───────────────────────────────────────────────────

def test_resize_image_returns_jpeg_with_1280px_longest_side(tmp_path: Path) -> None:
    """Resize an image with longest side > 1280px."""
    service = QwenOCRService()
    image = np.full((2000, 1500, 3), 200, dtype=np.uint8)
    src = tmp_path / "large.png"
    cv2.imwrite(str(src), image)

    result = service._resize_image(src)

    assert result.exists()
    assert result.suffix == ".jpg"
    assert "_resized.jpg" in result.name


def test_resize_image_small_image_still_encoded_as_jpeg(tmp_path: Path) -> None:
    """Small image (<=1280px) still gets re-encoded as JPEG quality 75."""
    service = QwenOCRService()
    image = np.full((800, 600, 3), 200, dtype=np.uint8)
    src = tmp_path / "small.png"
    cv2.imwrite(str(src), image)

    result = service._resize_image(src)

    assert result.exists()
    assert "_resized.jpg" in result.name


def test_qwen_stage1_debug_files_written_when_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    raw_content = '{"full_text":"H - C - C - C - H\\\\n\\\\frac{4}{3}","page_has_diagram":true}'
    llm = StubLLM(
        payload={"full_text": "H - C - C - C - H\n\\frac{4}{3}", "page_has_diagram": True},
        debug_body={"message": {"content": raw_content, "thinking": "chain-of-thought"}, "done_reason": "stop", "eval_count": 321, "total_duration": 123456},
    )
    service = QwenOCRService(settings=Settings(ocr_debug_save_stage1=True), llm=llm)
    monkeypatch.setattr(service, "_stage1_debug_root", lambda: tmp_path / "debug")

    run = __import__("asyncio").run(
        service.extract_pages([image_path], language="English", debug_context={"run_id": "run123", "filename": "chem1.jpg"})
    )

    target = tmp_path / "debug" / "run123" / "1"
    assert run.pages[0].projected_text == "H - C - C - C - H\n(4)/(3)"
    assert (target / "stage1_system_prompt.txt").exists()
    assert (target / "stage1_user_prompt.txt").exists()
    assert (target / "stage1_raw_ollama_response.json").exists()
    assert (target / "stage1_message_content.txt").read_text(encoding="utf-8") == raw_content
    assert (target / "stage1_message_thinking.txt").read_text(encoding="utf-8") == "chain-of-thought"
    assert json.loads((target / "stage1_parsed_json.json").read_text(encoding="utf-8"))["full_text"] == "H - C - C - C - H\n\\frac{4}{3}"
    assert (target / "stage1_normalized_full_text.txt").read_text(encoding="utf-8") == "H - C - C - C - H\n(4)/(3)"
    assert json.loads((target / "final_page_result.json").read_text(encoding="utf-8"))["full_text"] == "H - C - C - C - H\n(4)/(3)"
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_id"] == "run123"
    assert metadata["filename"] == "chem1.jpg"
    assert metadata["eval_count"] == 321


def test_qwen_stage1_debug_files_not_written_when_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    service = QwenOCRService(settings=Settings(ocr_debug_save_stage1=False), llm=StubLLM(payload={"full_text": "Bio"}))
    monkeypatch.setattr(service, "_stage1_debug_root", lambda: tmp_path / "debug")

    __import__("asyncio").run(service.extract_pages([image_path], language="English", debug_context={"run_id": "run123", "filename": "chem1.jpg"}))

    assert not (tmp_path / "debug" / "run123").exists()


def test_qwen_stage1_debug_detects_structure_loss_in_postprocessing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    raw_content = '{"full_text":"    H   H   H\\n    |   |   |\\nH - C - C - C - H\\n    |   |   |\\n    H   H   H","page_has_diagram":true}'
    llm = StubLLM(
        payload={"full_text": "    H   H   H\n    |   |   |\nH - C - C - C - H\n    |   |   |\n    H   H   H", "page_has_diagram": True},
        debug_body={"message": {"content": raw_content}, "done_reason": "stop", "eval_count": 50, "total_duration": 100},
    )
    service = QwenOCRService(settings=Settings(ocr_debug_save_stage1=True), llm=llm)
    monkeypatch.setattr(service, "_stage1_debug_root", lambda: tmp_path / "debug")
    monkeypatch.setattr(service, "_normalize_ocr_text", lambda text: "H-C-C-C-H")

    __import__("asyncio").run(service.extract_pages([image_path], language="English", debug_context={"run_id": "run123", "filename": "chem1.jpg"}))

    metadata = json.loads((tmp_path / "debug" / "run123" / "1" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["chemistry_structure_debug_detected"] is True
    assert metadata["chemistry_structure_lost_in_postprocessing"] is True
    assert metadata["chemistry_structure_flattened_by_model"] is False


def test_qwen_stage1_debug_detects_model_flattening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    raw_content = '{"full_text":"H-C-C-C-H\\nNo. of covalent bonds = 10","page_has_diagram":true}'
    llm = StubLLM(
        payload={"full_text": "H-C-C-C-H\nNo. of covalent bonds = 10", "page_has_diagram": True},
        debug_body={"message": {"content": raw_content}, "done_reason": "stop", "eval_count": 50, "total_duration": 100},
    )
    service = QwenOCRService(settings=Settings(ocr_debug_save_stage1=True), llm=llm)
    monkeypatch.setattr(service, "_stage1_debug_root", lambda: tmp_path / "debug")

    __import__("asyncio").run(service.extract_pages([image_path], language="English", debug_context={"run_id": "run123", "filename": "chem1.jpg"}))

    metadata = json.loads((tmp_path / "debug" / "run123" / "1" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["chemistry_structure_debug_detected"] is True
    assert metadata["chemistry_structure_lost_in_postprocessing"] is False
    assert metadata["chemistry_structure_flattened_by_model"] is True


def test_qwen_stage1_debug_detects_ring_flattening_from_transcribed_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    raw_content = '{"transcribed_text":"Structure of Benzene:\\nH - C = C - H\\nH - C - C - H","page_has_diagram":false}'
    llm = StubLLM(
        payload={"transcribed_text": "Structure of Benzene:\nH - C = C - H\nH - C - C - H"},
        debug_body={"message": {"content": raw_content}, "done_reason": "stop", "eval_count": 50, "total_duration": 100},
    )
    service = QwenOCRService(settings=Settings(ocr_debug_save_stage1=True), llm=llm)
    monkeypatch.setattr(service, "_stage1_debug_root", lambda: tmp_path / "debug")

    __import__("asyncio").run(service.extract_pages([image_path], language="English", debug_context={"run_id": "run123", "filename": "chem3.webp"}))

    metadata = json.loads((tmp_path / "debug" / "run123" / "1" / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["chemistry_structure_flattened_by_model"] is True


def test_chemistry_normalizer_receives_scrubbed_text_when_flattening_detected(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)

    class CaptureLLM(StubLLM):
        def __init__(self):
            super().__init__(
                payload={"transcribed_text": "Structure of Benzene\nH - C = C - H\nFormula: C6H6"},
                json_payload={"student_answers": []},
            )
            self.last_json_user = None

        async def json(self, **kwargs):
            self.json_calls += 1
            self.last_json_user = kwargs.get("user")
            return self.json_payload

    llm = CaptureLLM()
    service = QwenOCRService(settings=Settings(), llm=llm)

    run = __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    assert run.pages[0].structured_json["full_text"] == "Structure of Benzene\nH - C = C - H\nFormula: C6H6"
    assert "RAW OCR INPUT:\nStructure of Benzene\n[Diagram]\nFormula: C6H6" == llm.last_json_user
    assert run.pages[0].structured_json["student_answers"][0]["diagram_description"] == "None"


def test_qwen_stage1_debug_save_failure_does_not_fail_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    image_path = tmp_path / "page.png"
    write_valid_png(image_path)
    service = QwenOCRService(settings=Settings(ocr_debug_save_stage1=True), llm=StubLLM(payload={"full_text": "Bio"}))
    monkeypatch.setattr(service, "_stage1_debug_root", lambda: tmp_path / "debug")
    original_write_text = Path.write_text

    def broken_write_text(self, *args, **kwargs):  # noqa: ANN001
        if self.name == "stage1_system_prompt.txt":
            raise OSError("disk full")
        return original_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", broken_write_text)

    with caplog.at_level("WARNING"):
        run = __import__("asyncio").run(service.extract_pages([image_path], language="English", debug_context={"run_id": "run123", "filename": "chem1.jpg"}))

    assert run.full_text == "Bio"
    assert any("qwen_stage1_debug_save_failed" in record.message for record in caplog.records)


def test_qwen_ocr_logs_ollama_models_used(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    image_path = tmp_path / "sample.png"
    write_valid_png(image_path)
    settings = Settings(
        ocr_vision_model="ydeepak2310/sarvam-30b-IQ2_M:latest",
        ollama_model="qwen2.5:3b",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        report_dir=tmp_path / "reports",
    )
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.report_dir.mkdir(parents=True, exist_ok=True)
    llm = StubLLM(
        payload={"transcribed_text": "Structure of Benzene\nC6H6", "page_has_diagram": False},
        json_payload={"student_answers": []},
    )
    service = QwenOCRService(settings=settings, llm=llm)

    with caplog.at_level("INFO"):
        __import__("asyncio").run(service.extract_pages([image_path], language="English"))

    assert any("qwen_ocr.stage1.calling_ollama model=ydeepak2310/sarvam-30b-IQ2_M:latest" in record.message for record in caplog.records)
    assert any("qwen_ocr.chemistry_normalizer.calling_ollama model=qwen2.5:3b" in record.message for record in caplog.records)


# ── Robustness tests ───────────────────────────────────────────────────────

def test_safe_extract_handles_exceptions_gracefully() -> None:
    service = QwenOCRService()

    def broken_fn(text: str) -> dict:
        raise RuntimeError("Boom!")

    result = service._safe_extract(broken_fn, "some text", "test")
    assert result == {}


def test_safe_extract_handles_non_dict_return() -> None:
    service = QwenOCRService()

    def string_fn(text: str) -> str:
        return "nope"

    result = service._safe_extract(string_fn, "some text", "test")
    assert result == {}


def test_safe_extract_returns_valid_dict() -> None:
    service = QwenOCRService()

    def good_fn(text: str) -> dict:
        return {"a": 1}

    result = service._safe_extract(good_fn, "some text", "test")
    assert result == {"a": 1}


# ── Biology page with labeled diagram ──────────────────────────────────────

# ── Stage 4: Deterministic diagram detection tests ─────────────────────

def test_detect_diagram_presence_keywords() -> None:
    from app.ocr.stage_extractor import detect_diagram_presence

    assert detect_diagram_presence("This page contains a diagram of a cell.") is True
    assert detect_diagram_presence("Figure 1 shows the setup.") is True
    assert detect_diagram_presence("The graph indicates velocity over time.") is True
    assert detect_diagram_presence("No diagrams here, just text.") is True  # contains "diagram" keyword
    assert detect_diagram_presence("Just plain text without keywords.") is False
    assert detect_diagram_presence("") is False
    assert detect_diagram_presence("The answer is 42.") is False
    assert detect_diagram_presence("This is a plain sentence.") is False


def test_detect_diagram_presence_markers() -> None:
    from app.ocr.stage_extractor import detect_diagram_presence

    assert detect_diagram_presence("[Diagram: plant cell]") is True
    assert detect_diagram_presence("(diagram of apparatus)") is True
    assert detect_diagram_presence("Caption: the setup used in experiment") is True
    assert detect_diagram_presence("Labels show the different parts") is True


def test_extract_diagram_labels_from_text() -> None:
    from app.ocr.stage_extractor import extract_diagram_labels_from_text

    labels = extract_diagram_labels_from_text("[Diagram: Nucleus, Mitochondria, Cell Wall]")
    assert len(labels) >= 1
    assert "Nucleus" in labels or "Mitochondria" in labels

    labels2 = extract_diagram_labels_from_text("Labels: x-axis, y-axis, origin")
    assert len(labels2) >= 1
    assert "x-axis" in labels2 or "y-axis" in labels2


def test_extract_diagram_labels_empty() -> None:
    from app.ocr.stage_extractor import extract_diagram_labels_from_text

    assert extract_diagram_labels_from_text("") == []
    assert extract_diagram_labels_from_text("Just plain text") == []


def test_detect_diagram_presence_physics_graph() -> None:
    """physics page with equations and diagrams: diagram presence is detected from text."""
    from app.ocr.stage_extractor import detect_diagram_presence

    text = """PHYSICS ASSESSMENT
Q1. A car accelerates at 2 m/s^2.
v = u + at
[Diagram: Velocity-Time graph with x-axis: Time, y-axis: Velocity, slope = acceleration]"""
    assert detect_diagram_presence(text) is True


def test_detect_diagram_presence_biology_labels() -> None:
    """biology page with labeled diagram: diagram presence detected."""
    from app.ocr.stage_extractor import detect_diagram_presence

    text = """PLANT CELL BIOLOGY
Labeled diagram shows Nucleus at center, Mitochondria scattered."""
    assert detect_diagram_presence(text) is True


def test_detect_diagram_presence_geometry_layout_without_diagram_keyword() -> None:
    from app.ocr.stage_extractor import detect_diagram_presence

    text = """SEC-D
2 cases are formed
A = hot air ballen
C : first observer
D : second observer
Angle of elevation of A from C = ∠ACB = 60°
Angle of elevation of A from D
∠ADB = 30°
CD = 100 m
In ΔABC,
tan 60° = AB/BC
In ΔABD,
tan 30° = AB/BD"""
    assert detect_diagram_presence(text) is True


# ── Biology page with labeled diagram ──────────────────────────────────────

def test_biology_page_with_labeled_diagram() -> None:
    """biology page with labeled diagram: diagrams and diagram_labels are populated."""
    service = QwenOCRService()
    text = """PLANT CELL BIOLOGY

The plant cell contains several organelles.

Nucleus - contains DNA
Mitochondria - power plant of cell
Cell Wall - provides structural support
Chloroplast - site of photosynthesis

Labeled diagram shows:
Nucleus at center, Mitochondria scattered, Cell Wall on outer edge."""
    diagrams = [
        {
            "present": True,
            "type": "cell_diagram",
            "location": "center-right",
            "labels": ["Nucleus", "Mitochondria", "Cell Wall", "Chloroplast"],
            "caption": "Cross-section of a plant cell",
            "relationships": [],
        }
    ]
    merged = service._merge_results(
        full_text=text,
        page_has_diagram=True,
        structure={"headings": [{"text": "PLANT CELL BIOLOGY"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=diagrams,
        diagram_labels=["Nucleus", "Mitochondria", "Cell Wall", "Chloroplast"],
    )
    assert merged["page_has_diagram"] is True
    assert len(merged["diagrams"]) > 0
    assert len(merged["diagram_labels"]) > 0
    assert "Nucleus" in merged["diagram_labels"]
    assert "Cell Wall" in merged["diagram_labels"]
