import pytest

from mirage.asr.whisper import normalize_for_wer, word_error_rate
from mirage.text.chunking import chunk_text, split_sentences
from mirage.text.normalize import normalize_text


@pytest.mark.parametrize("src,expected", [
    ("It costs $12.50 today", "twelve dollars and fifty cents"),
    ("Only $1 left", "one dollar"),
    ("Revenue hit $3.5 million", "three point five million dollars"),
    ("We grew 12% this year", "twelve percent"),
    ("Meet me at 3:30 pm", "three thirty p m"),
    ("She finished 21st", "twenty first"),
    ("Born in 1999", "nineteen ninety nine"),
    ("The GPU is fast", "G P U"),
    ("NASA launched it", "NASA"),
    ("Dr. Smith arrived", "Doctor Smith"),
    ("Pages 10-20", "ten to twenty"),
    ("Mail me at jane.doe@example.com", "jane dot doe at example dot com"),
    ("It's 1,234 km away", "one thousand two hundred and thirty four"),
])
def test_normalize(src, expected):
    assert expected in normalize_text(src)


def test_normalize_punctuation_and_shouting():
    out = normalize_text("“Hello” — he said… THIS IS A VERY LOUD SENTENCE INDEED")
    assert '"Hello"' in out and "..." in out
    assert "T H I S" not in out and out.endswith(".")


def test_sentence_split_and_chunk_budget():
    text = normalize_text(" ".join(f"Sentence number {i} is here, and it keeps going for a while." for i in range(12)))
    assert len(split_sentences(text)) == 12
    chunks = chunk_text(text, max_bytes=150)
    assert all(len(c.encode()) <= 150 * 1.25 for c in chunks)
    assert " ".join(chunks).replace("  ", " ") == text


def test_long_sentence_is_split_at_clauses():
    s = "This clause is long enough, " * 12 + "and this is the end."
    chunks = chunk_text(s, max_bytes=90)
    assert len(chunks) > 1 and all(len(c.encode()) <= 90 for c in chunks[:-1])
    assert len(chunks[-1].encode()) <= 90 * 1.25  # a short tail may be merged into the last chunk
    assert all(c.rstrip().endswith((",", ".")) for c in chunks)  # split at clause boundaries


def test_wer_normalisation():
    assert normalize_for_wer("It cost $5, didn't it?") == "it cost five dollars didn't it"
    assert word_error_rate("The year is 2024.", "the year is twenty twenty four") == 0.0
    assert word_error_rate("a b c d", "a b x d") == pytest.approx(0.25)


def test_asr_study_content_form_ignores_spelling_and_contractions():
    from mirage.eval.asr_study import content_form

    assert content_form("I'm feeling the colours.") == content_form("I am feeling the colors")
    assert content_form("We'll go") == "we will go" and content_form("plastic snake") != content_form("plastic stake")
