"""English text normalisation for a character-level TTS model.

F5-TTS reads characters, so anything that is not spelled the way it is spoken
(digits, currency, times, ordinals, URLs, acronyms) is expanded to words.
Punctuation is preserved because it drives pausing and intonation.
"""

from __future__ import annotations

import re
import unicodedata

try:
    from num2words import num2words as _n2w
except Exception:  # pragma: no cover
    _n2w = None

_CHAR_MAP = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"', "«": '"', "»": '"',
    "–": "-", "−": "-", "—": ", ", "―": ", ", "…": "...",
    " ": " ", " ": " ", " ": " ", "​": "", "﻿": "", "­": "",
    "\t": " ",
}

_ABBREVIATIONS = [
    (r"\bMr\.", "Mister"), (r"\bMrs\.", "Missus"), (r"\bMs\.", "Miz"), (r"\bDr\.", "Doctor"),
    (r"\bProf\.", "Professor"), (r"\bJr\.", "Junior"), (r"\bSr\.", "Senior"), (r"\bvs\.", "versus"),
    (r"\betc\.", "et cetera"), (r"\be\.g\.", "for example"), (r"\bi\.e\.", "that is"),
    (r"\bapprox\.", "approximately"), (r"\bDept\.", "Department"), (r"\bFig\.", "Figure"),
    (r"\bInc\.", "Incorporated"), (r"\bLtd\.", "Limited"), (r"\bCorp\.", "Corporation"),
    (r"\bMt\.", "Mount"), (r"\bAve\.", "Avenue"), (r"\bSt\.(?=\s+[A-Z])", "Saint"), (r"\bSt\.", "Street"),
    (r"\bNo\.(?=\s*\d)", "number"), (r"\ba\.m\.", "a m"), (r"\bp\.m\.", "p m"),
]

# Acronyms normally pronounced as words (everything else of 2-5 capitals is spelled out).
_PRONOUNCED = {
    "NASA", "NATO", "UNESCO", "UNICEF", "LASER", "RADAR", "SCUBA", "SONAR", "OPEC", "FIFA", "COVID", "AIDS",
    "NAFTA", "GIF", "JPEG", "PIN", "RAM", "ROM", "SIM", "LAN", "WAN", "POTUS", "SCOTUS", "IKEA", "LEGO",
    "OK", "ASAP", "SARS", "NOAA", "CERN", "ISRO", "IIT", "DRDO", "WASP", "YOLO", "LOL", "DOS", "SQL",
}
_CURRENCY = {"$": ("dollar", "dollars", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"),
             "€": ("euro", "euros", "cent", "cents"), "₹": ("rupee", "rupees", "paisa", "paise"),
             "¥": ("yen", "yen", "sen", "sen")}
_SCALES = {"k": "thousand", "m": "million", "mn": "million", "b": "billion", "bn": "billion", "t": "trillion",
           "thousand": "thousand", "million": "million", "billion": "billion", "trillion": "trillion"}


def _words(n: int | float, to: str = "cardinal") -> str:
    if _n2w is not None:
        try:
            return _n2w(n, to=to, lang="en").replace("-", " ").replace(",", "")
        except Exception:
            pass
    return _fallback_cardinal(int(n))


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _fallback_cardinal(n: int) -> str:  # pragma: no cover - num2words normally present
    if n < 0:
        return "minus " + _fallback_cardinal(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + _fallback_cardinal(n % 100))
    for value, name in ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= value:
            rest = n % value
            return _fallback_cardinal(n // value) + " " + name + ("" if rest == 0 else " " + _fallback_cardinal(rest))
    return str(n)


def _number_words(token: str) -> str:
    token = token.replace(",", "")
    if "." in token:
        whole, frac = token.split(".", 1)
        whole_w = _words(int(whole)) if whole else "zero"
        return whole_w + " point " + " ".join(_ONES[int(d)] for d in frac if d.isdigit())
    return _words(int(token))


def _currency(m: re.Match) -> str:
    sym, amount, scale = m.group(1), m.group(2).replace(",", ""), (m.group(3) or "").strip().lower()
    one, many, sub_one, sub_many = _CURRENCY[sym]
    if scale:
        return f"{_number_words(amount)} {_SCALES.get(scale, scale)} {many}"
    if "." in amount:
        whole, frac = amount.split(".", 1)
        frac = (frac + "0")[:2]
        w, c = int(whole or 0), int(frac)
        parts = []
        if w:
            parts.append(f"{_words(w)} {one if w == 1 else many}")
        if c:
            parts.append(f"{_words(c)} {sub_one if c == 1 else sub_many}")
        return " and ".join(parts) if parts else f"zero {many}"
    w = int(amount)
    return f"{_words(w)} {one if w == 1 else many}"


def _time(m: re.Match) -> str:
    h, mi, suffix = int(m.group(1)), int(m.group(2)), (m.group(3) or "")
    if h > 24 or mi > 59:
        return m.group(0)
    if mi == 0:
        spoken = f"{_words(h)}" + (" o'clock" if not suffix else "")
    elif mi < 10:
        spoken = f"{_words(h)} oh {_words(mi)}"
    else:
        spoken = f"{_words(h)} {_words(mi)}"
    if suffix:
        spoken += " " + " ".join(suffix.lower().replace(".", ""))
    return spoken


_FRACTIONS = {"1/2": "one half", "1/3": "one third", "2/3": "two thirds", "1/4": "one quarter", "3/4": "three quarters"}


def _fraction(m: re.Match) -> str:
    key = f"{m.group(1)}/{m.group(2)}"
    if key in _FRACTIONS:
        return _FRACTIONS[key]
    return f"{_words(int(m.group(1)))} over {_words(int(m.group(2)))}"


def _acronym(m: re.Match) -> str:
    word = m.group(0)
    core, plural = (word[:-1], "s") if word.endswith("s") and word[:-1].isupper() else (word, "")
    if core in _PRONOUNCED or len(core) < 2:
        return word
    return " ".join(core) + plural


def _url(m: re.Match) -> str:
    url = re.sub(r"^https?://", "", m.group(0)).rstrip("/.,")
    url = url.replace("www.", "w w w dot ")
    return url.replace(".", " dot ").replace("/", " slash ").replace("-", " dash ").replace("_", " underscore ")


def _email(m: re.Match) -> str:
    user, domain = m.group(0).split("@", 1)
    return f"{user.replace('.', ' dot ')} at {domain.replace('.', ' dot ')}"


def normalize_text(text: str) -> str:
    """Normalise English text into a speakable, character-level-friendly form."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(_CHAR_MAP.get(ch, ch) for ch in text)
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"\s*\n\s*\n\s*", ". ", text.strip())  # paragraph breaks become sentence breaks
    text = re.sub(r"\s+", " ", text)

    # Shouted sentences: lower-case them so the acronym rule does not spell every word.
    def _unshout(seg: str) -> str:
        letters = [c for c in seg if c.isalpha()]
        if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.9:
            return seg.lower().capitalize()
        return seg

    text = "".join(_unshout(s) for s in re.split(r"(?<=[.!?])(\s+)", text))

    text = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", _email, text)
    text = re.sub(r"\b(?:https?://|www\.)\S+", _url, text)
    for pattern, repl in _ABBREVIATIONS:
        text = re.sub(pattern, repl, text)

    scale = r"(\s?(?:thousand|million|billion|trillion|bn|mn|[kKmMbBtT])\b)?"
    text = re.sub(r"([$£€₹¥])\s?(\d[\d,]*(?:\.\d+)?)" + scale, _currency, text)
    text = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s?%", lambda m: _number_words(m.group(1)) + " percent", text)
    text = re.sub(r"\b(\d{1,2}):(\d{2})\s?([ap]\.?m\.?)?(?=\W|$)", _time, text, flags=re.I)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _words(int(m.group(1)), "ordinal"), text)
    text = re.sub(r"\b(\d+)\s?-\s?(\d+)\b", lambda m: f"{_number_words(m.group(1))} to {_number_words(m.group(2))}", text)
    text = re.sub(r"\b(\d{1,3})/(\d{1,3})\b", _fraction, text)
    text = re.sub(r"\b(1[1-9]\d\d|20\d\d)\b(?![.,]\d)", lambda m: _words(int(m.group(1)), "year"), text)
    text = re.sub(r"(?<![\w.])-(\d)", r"minus \1", text)
    text = re.sub(r"\d[\d,]*(?:\.\d+)?", lambda m: _number_words(m.group(0)), text)

    text = re.sub(r"\b[A-Z]{2,5}s?\b", _acronym, text)
    text = text.replace("&", " and ").replace("@", " at ").replace("+", " plus ").replace("=", " equals ")
    text = text.replace("°C", " degrees Celsius").replace("°F", " degrees Fahrenheit").replace("°", " degrees")
    text = re.sub(r"#(?=\s*\w)", "number ", text)
    text = re.sub(r"[*_~^<>{}\[\]|\\]", " ", text)

    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,;:])(?=\w)", r"\1 ", text)
    text = re.sub(r"\.{4,}", "...", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] not in ".!?\"'":
        text += "."
    return text
