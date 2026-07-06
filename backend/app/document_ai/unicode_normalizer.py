from __future__ import annotations

import re


UNICODE_REPLACEMENTS = {
    "->": "→",
    "<->": "↔",
    "+/-": "±",
    "sqrt": "√",
}

LATEX_REPLACEMENTS = {
    r"\rightarrow": "→",
    r"\leftarrow": "←",
    r"\leftrightarrow": "↔",
    r"\Rightarrow": "⇒",
    r"\Leftarrow": "⇐",
    r"\Leftrightarrow": "⇔",
    r"\approx": "≈",
    r"\times": "×",
    r"\cdot": "·",
    r"\pi": "π",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\theta": "θ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\sigma": "σ",
    r"\phi": "φ",
    r"\omega": "ω",
}


def _strip_latex_delimiters(text: str) -> str:
    text = re.sub(r"\\\((.*?)\\\)", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"\\\[(.*?)\\\]", r"\1", text, flags=re.DOTALL)
    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = text.replace("$", "")
    return text


def _normalize_latex_math(text: str) -> str:
    normalized = text
    frac_pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{((?:[^{}]|\{[^{}]*\})+)\}")
    while True:
        updated = frac_pattern.sub(r"(\1)/(\2)", normalized)
        if updated == normalized:
            break
        normalized = updated

    for latex, plain in LATEX_REPLACEMENTS.items():
        normalized = normalized.replace(latex, plain)

    normalized = normalized.replace(r"\left", "").replace(r"\right", "")
    normalized = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", normalized)
    normalized = re.sub(r"_\{([^{}]+)\}", r"_(\1)", normalized)
    normalized = normalized.replace(r"\{", "{").replace(r"\}", "}")
    normalized = normalized.replace(r"\_", "_").replace(r"\^", "^")
    normalized = re.sub(r"\\([A-Za-z]+)", r"\1", normalized)
    return normalized


def normalize_unicode_text(text: str) -> str:
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    normalized = _strip_latex_delimiters(normalized)
    normalized = _normalize_latex_math(normalized)
    for source, target in UNICODE_REPLACEMENTS.items():
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    return normalized.strip()
