from app.utils.language import normalize_language, paddle_language_candidates


def test_hindi_maps_to_hi_for_paddle() -> None:
    assert normalize_language("Hindi") == "hi"
    assert paddle_language_candidates("Hindi") == ["hi"]


def test_devanagari_maps_to_hi_for_paddle() -> None:
    assert normalize_language("devanagari") == "hi"
    assert paddle_language_candidates("devanagari") == ["hi"]


def test_invalid_language_falls_back_to_en() -> None:
    assert normalize_language("klingon") == "en"
    assert paddle_language_candidates("klingon") == ["en"]
