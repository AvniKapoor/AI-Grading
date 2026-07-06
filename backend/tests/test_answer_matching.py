from types import SimpleNamespace

from app.grading.matcher import match_answer_blocks, match_answers_to_questions


def test_match_answers_to_numbered_questions() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
    ]
    text = "1. Photosynthesis uses light to make food.\n2. Water changes state when heated."

    result = match_answers_to_questions(text, questions)

    assert result[1] == "Photosynthesis uses light to make food."
    assert result[2] == "Water changes state when heated."


def test_match_answers_does_not_create_missing_answers() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
    ]
    text = "1. Only the first answer is present."

    result = match_answers_to_questions(text, questions)

    assert result[1] == "Only the first answer is present."
    assert result[2] == ""


def test_match_answer_blocks_tracks_page_numbers_and_high_confidence_for_numbered_answers() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
    ]
    pages = [
        {
            "page": 1,
            "text": "1. Photosynthesis is the process by which green plants make food.\n2. Physical changes do not form a new substance.",
        }
    ]

    result = match_answer_blocks(pages, questions)

    assert "green plants make food" in result[1]["answer_text"]
    assert result[1]["page_numbers"] == [1]
    assert result[1]["confidence"] >= 0.95
    assert "new substance" in result[2]["answer_text"]


def test_match_answer_blocks_returns_low_confidence_for_missing_answer() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1)]
    pages = [{"page": 1, "text": ""}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == ""
    assert result[1]["confidence"] <= 0.1


def test_match_by_question_text_when_numbered_anchor_missing() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1, text="What is the capital of France?"),
        SimpleNamespace(id=2, number="2", order_index=2, text="Name two types of clouds."),
    ]
    pages = [
        {
            "page": 1,
            "text": "What is the capital of France?\nParis\nName two types of clouds.\nCumulus and stratus",
        }
    ]
    result = match_answer_blocks(pages, questions)
    assert result[1]["answer_text"] == "Paris"
    assert 0.85 <= result[1]["confidence"] <= 0.95
    assert result[2]["answer_text"] == "Cumulus and stratus"
    assert 0.85 <= result[2]["confidence"] <= 0.95


def test_fuzzy_matching_when_text_differs_slightly() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1, text="What is photosynthesis?"),
        SimpleNamespace(id=2, number="2", order_index=2, text="Explain the water cycle."),
    ]
    pages = [
        {
            "page": 1,
            "text": "What is photosynthesis?\nIt uses sunlight to produce glucose.\nExplain water cycle.\nEvaporation and condensation.",
        }
    ]
    result = match_answer_blocks(pages, questions)
    assert result[1]["answer_text"] == "It uses sunlight to produce glucose."
    assert 0.70 <= result[1]["confidence"] <= 0.90
    assert "Evaporation" in result[2]["answer_text"]


def test_mixed_numbered_and_question_text_mapping() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1, text="Define a noun."),
        SimpleNamespace(id=2, number="2", order_index=2, text="What is a verb?"),
    ]
    pages = [
        {
            "page": 1,
            "text": "1. A person, place, or thing.\nWhat is a verb?\nAn action word.",
        }
    ]
    result = match_answer_blocks(pages, questions)
    assert "person" in result[1]["answer_text"]
    assert result[1]["confidence"] >= 0.95
    assert "action word" in result[2]["answer_text"]
    assert 0.85 <= result[2]["confidence"] <= 0.95


def test_confidence_tier_numbered_anchor() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1, text="Q?")]
    pages = [{"page": 1, "text": "1. Photosynthesis uses sunlight to make food for plants."}]
    result = match_answer_blocks(pages, questions)
    assert result[1]["confidence"] >= 0.95
    assert result[1]["confidence"] <= 0.99


def test_confidence_tier_empty_answer() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1, text="Some question?")]
    pages = [{"page": 1, "text": "nothing relevant here"}]
    result = match_answer_blocks(pages, questions)
    assert result[1]["confidence"] <= 0.10


def test_between_question_extraction_primary_scenario() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1, text="Question 1 text"),
        SimpleNamespace(id=2, number="2", order_index=2, text="Question 2 text"),
        SimpleNamespace(id=3, number="3", order_index=3, text="Question 3 text"),
    ]
    pages = [
        {
            "page": 1,
            "text": "Question 1 text\nStudent answer one\nQuestion 2 text\nStudent answer two\nQuestion 3 text\nStudent answer three",
        }
    ]
    result = match_answer_blocks(pages, questions)
    assert result[1]["answer_text"] == "Student answer one"
    assert result[2]["answer_text"] == "Student answer two"
    assert result[3]["answer_text"] == "Student answer three"


def test_question_word_numbered_prefix_maps_answer() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1, text="What is photosynthesis?")]
    pages = [{"page": 1, "text": "Question 1 Photosynthesis uses sunlight to make food."}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "Photosynthesis uses sunlight to make food."
    assert result[1]["match_tier"] == "numbered"
    assert result[1]["confidence"] >= 0.95


def test_hindi_question_label_maps_answer() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1, text="प्रकाश संश्लेषण क्या है?")]
    pages = [{"page": 1, "text": "प्रश्न 1 पौधे सूर्य के प्रकाश की सहायता से भोजन बनाते हैं।"}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "पौधे सूर्य के प्रकाश की सहायता से भोजन बनाते हैं।"
    assert result[1]["match_tier"] == "numbered"
    assert result[1]["confidence"] >= 0.95


def test_tamil_answer_label_maps_answer() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1, text="ஒளிச்சேர்க்கை என்றால் என்ன?")]
    pages = [{"page": 1, "text": "பதில் 1 தாவரங்கள் ஒளியை பயன்படுத்தி தங்கள் உணவை தயாரிக்கின்றன."}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "தாவரங்கள் ஒளியை பயன்படுத்தி தங்கள் உணவை தயாரிக்கின்றன."
    assert result[1]["match_tier"] == "numbered"
    assert result[1]["confidence"] >= 0.95


def test_mixed_language_labels_map_independently() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1, text="What is diffusion?"),
        SimpleNamespace(id=2, number="2", order_index=2, text="प्रकाश संश्लेषण क्या है?"),
        SimpleNamespace(id=3, number="3", order_index=3, text="ஒளிச்சேர்க்கை என்றால் என்ன?"),
    ]
    pages = [
        {
            "page": 1,
            "text": "Question 1 Movement from high concentration to low concentration.\nउत्तर 2 पौधे भोजन बनाते हैं।\nகேள்வி 3 தாவரங்கள் ஒளியை பயன்படுத்துகின்றன.",
        }
    ]

    result = match_answer_blocks(pages, questions)

    assert "high concentration" in result[1]["answer_text"]
    assert "पौधे भोजन" in result[2]["answer_text"]
    assert "தாவரங்கள்" in result[3]["answer_text"]


def test_question_text_and_answer_on_same_line_maps_remainder() -> None:
    questions = [SimpleNamespace(id=1, number="1", order_index=1, text="What is the capital of France?")]
    pages = [{"page": 1, "text": "What is the capital of France? Paris is the capital city."}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "Paris is the capital city."
    assert result[1]["match_tier"] == "question_anchor"


def test_unanchored_ocr_text_maps_sequentially_with_low_confidence() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1, text="Define photosynthesis."),
        SimpleNamespace(id=2, number="2", order_index=2, text="Define respiration."),
    ]
    pages = [{"page": 1, "text": "Plants use sunlight to make food.\nCells release energy from food."}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "Plants use sunlight to make food."
    assert result[2]["answer_text"] == "Cells release energy from food."
    assert result[1]["match_tier"] == "sequential_fallback"
    assert 0.40 <= result[1]["confidence"] <= 0.55


def test_single_numbered_answer_does_not_fabricate_later_answers() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
    ]
    pages = [{"page": 1, "text": "1. Only the first answer is present."}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "Only the first answer is present."
    assert result[2]["answer_text"] == ""
    assert result[2]["match_tier"] == "missing"


def test_board_style_subquestion_numbers_map_correctly() -> None:
    questions = [
        SimpleNamespace(id=11, number="1(a)", order_index=1),
        SimpleNamespace(id=12, number="1(b)(i)", order_index=2),
    ]
    pages = [{"page": 1, "text": "1(a) Mitochondria release energy.\n1(b)(i) The graph increases first."}]

    result = match_answer_blocks(pages, questions)

    assert result[11]["answer_text"] == "Mitochondria release energy."
    assert result[12]["answer_text"] == "The graph increases first."
    assert result[11]["match_tier"] == "numbered"
    assert result[12]["match_tier"] == "numbered"


def test_multi_page_sequential_fallback_preserves_page_numbers() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
    ]
    pages = [
        {"page": 1, "text": "Plants make food using sunlight."},
        {"page": 2, "text": "Respiration releases energy."},
    ]

    result = match_answer_blocks(pages, questions)

    assert result[1]["answer_text"] == "Plants make food using sunlight."
    assert result[1]["page_numbers"] == [1]
    assert result[2]["answer_text"] == "Respiration releases energy."
    assert result[2]["page_numbers"] == [2]


def test_multi_page_answer_continuation_stays_with_same_question() -> None:
    questions = [
        SimpleNamespace(id=8, number="8", order_index=8),
        SimpleNamespace(id=9, number="9", order_index=9),
    ]
    pages = [
        {"page": 1, "text": "8) Cell membrane controls entry and exit of substances."},
        {"page": 2, "text": "It is selectively permeable and protects the cell.\n9) Nucleus controls cell activities."},
    ]

    result = match_answer_blocks(pages, questions)

    assert "controls entry and exit" in result[8]["answer_text"]
    assert "selectively permeable" in result[8]["answer_text"]
    assert result[8]["page_numbers"] == [1, 2]
    assert result[9]["answer_text"] == "Nucleus controls cell activities."


def test_missing_early_answers_are_flagged_not_silently_shifted() -> None:
    questions = [
        SimpleNamespace(id=1, number="1", order_index=1),
        SimpleNamespace(id=2, number="2", order_index=2),
        SimpleNamespace(id=3, number="3", order_index=3),
    ]
    pages = [{"page": 1, "text": "3) Third answer only."}]

    result = match_answer_blocks(pages, questions)

    assert result[1]["match_tier"] == "missing"
    assert result[2]["match_tier"] == "missing"
    assert result[3]["answer_text"] == "Third answer only."
