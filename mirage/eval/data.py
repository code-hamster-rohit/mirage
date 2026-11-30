"""Benchmark data: LibriTTS-R test splits (HF parquet), local folders, long passages.

LibriTTS-R test speakers are disjoint from F5-TTS's training data (Emilia), so
every evaluated voice is unseen by the backbone.
"""

from __future__ import annotations

import io
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = "mythicinfinity/libritts_r"


@dataclass(eq=False)
class Utterance:
    uid: str
    speaker: str
    text: str
    audio_bytes: bytes = field(repr=False, default=b"")
    duration: float = 0.0
    accent: str = ""
    _wave: np.ndarray | None = field(default=None, repr=False)
    _sr: int = 0

    def wave(self) -> tuple[np.ndarray, int]:
        if self._wave is None:
            x, sr = sf.read(io.BytesIO(self.audio_bytes), dtype="float32")
            if x.ndim > 1:
                x = x.mean(-1)
            self._wave, self._sr = x, sr
        return self._wave, self._sr


@dataclass
class SpeakerCase:
    speaker: str
    refs: list[Utterance]
    targets: list[Utterance]


def libritts_r_files(split: str = "test.clean") -> list[str]:
    from huggingface_hub import hf_hub_download, list_repo_files

    files = sorted(f for f in list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(f"data/{split}/") and f.endswith(".parquet"))
    return [hf_hub_download(REPO, f, repo_type="dataset") for f in files]


def load_libritts_r(split: str = "test.clean", max_shards: int | None = None) -> list[Utterance]:
    import pyarrow.parquet as pq

    utts: list[Utterance] = []
    for path in libritts_r_files(split)[: max_shards or None]:
        table = pq.read_table(path, columns=["audio", "text_normalized", "speaker_id", "id"])
        for row in table.to_pylist():
            data = row["audio"]["bytes"]
            info = sf.info(io.BytesIO(data))
            utts.append(Utterance(uid=row["id"], speaker=str(row["speaker_id"]), text=row["text_normalized"],
                                  audio_bytes=data, duration=info.frames / info.samplerate))
    return utts


VCTK_REPO = "sanchit-gandhi/vctk"


def load_vctk_parquet(shards: list[int] | None = None) -> list[Utterance]:
    """VCTK (multi-accent British/Irish/North-American/Indian/... English) from a parquet export on the HF Hub."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    files = sorted(f for f in list_repo_files(VCTK_REPO, repo_type="dataset") if f.endswith(".parquet"))
    if shards is not None:
        files = [files[i] for i in shards if i < len(files)]
    utts: list[Utterance] = []
    for f in files:
        table = pq.read_table(hf_hub_download(VCTK_REPO, f, repo_type="dataset"))
        cols = set(table.column_names)
        text_col = next(c for c in ("text", "text_normalized", "transcription", "sentence") if c in cols)
        for row in table.to_pylist():
            data = row["audio"]["bytes"]
            if not data or not row.get(text_col) or "mic2" in str(row.get("file", "")):
                continue  # keep one microphone take per sentence (mic2 duplicates mic1's sentence)
            info = sf.info(io.BytesIO(data))
            utts.append(Utterance(uid=str(row.get("text_id") or row.get("id") or row["audio"].get("path")),
                                  speaker=str(row["speaker_id"]), text=str(row[text_col]).strip(), audio_bytes=data,
                                  duration=info.frames / info.samplerate, accent=str(row.get("accent", "") or "")))
    return utts


def load_folder(root: str | Path) -> list[Utterance]:
    """<root>/<speaker>/<utt>.wav with a sibling <utt>.txt transcript (e.g. a VCTK export)."""
    utts = []
    for wav in sorted(Path(root).glob("*/*.wav")):
        txt = wav.with_suffix(".txt")
        if not txt.exists():
            continue
        info = sf.info(str(wav))
        utts.append(Utterance(uid=wav.stem, speaker=wav.parent.name, text=txt.read_text(encoding="utf-8").strip(),
                              audio_bytes=wav.read_bytes(), duration=info.frames / info.samplerate))
    return utts


def build_cases(utts: list[Utterance], n_speakers: int = 20, n_refs: int = 5, n_targets: int = 2,
                ref_range: tuple[float, float] = (3.0, 8.0), target_range: tuple[float, float] = (2.5, 10.0),
                min_target_words: int = 6, seed: int = 0) -> list[SpeakerCase]:
    """Speaker-disjoint cases: n_refs reference clips + n_targets held-out targets per speaker."""
    rng = random.Random(seed)
    by_spk: dict[str, list[Utterance]] = defaultdict(list)
    for u in utts:
        by_spk[u.speaker].append(u)
    cases = []
    for spk in sorted(by_spk):
        pool = sorted(by_spk[spk], key=lambda u: u.uid)
        rng.shuffle(pool)
        refs = [u for u in pool if ref_range[0] <= u.duration <= ref_range[1]][:n_refs]
        ref_texts = {u.text.strip().lower() for u in refs}
        rest = [u for u in pool if u not in refs and target_range[0] <= u.duration <= target_range[1]
                and len(u.text.split()) >= min_target_words and u.text.strip().lower() not in ref_texts]
        if len(refs) == n_refs and len(rest) >= n_targets:
            cases.append(SpeakerCase(spk, refs, rest[:n_targets]))
    rng.shuffle(cases)
    return sorted(cases[:n_speakers], key=lambda c: c.speaker)


# Original passages (60-120 words) for the long-paragraph identity-stability test.
LONG_PASSAGES = [
    "The lighthouse keeper climbed the spiral stairs every evening, counting each step as his father had taught him. "
    "At the top he trimmed the wick, polished the great lens, and watched the beam sweep across the restless water. "
    "Ships he would never meet passed safely in the dark, guided by a light they took for granted. He liked it that way. "
    "There was a quiet pride in being useful without being seen, and on clear nights he could follow the beam all the "
    "way to the horizon, where the sea and the sky became the same deep shade of blue.",
    "Researchers studying migratory birds have discovered that many species navigate using a combination of cues. "
    "They read the position of the sun during the day and the pattern of the stars at night, and some appear to sense "
    "the magnetic field of the earth itself. Young birds on their first journey make more mistakes than adults, yet "
    "they improve remarkably quickly. By the second season most of them follow routes that are almost identical to "
    "those of experienced flocks, crossing mountains, deserts and open ocean with astonishing precision.",
    "When the old library reopened after the renovation, the town was surprised by how little had changed. The oak "
    "shelves were still there, the reading lamps still glowed green, and the floorboards still creaked in the same "
    "places. What was new was hidden: better heating, safer wiring, and a quiet room where children could listen to "
    "stories. The librarian said the goal had never been to modernize the building, but to make sure it could keep "
    "welcoming readers for another hundred years.",
    "Bread is one of the simplest foods to make and one of the hardest to master. Flour, water, salt and yeast are all "
    "you need, but the result depends on patience. A slow rise develops flavor, a hot oven builds a crisp crust, and "
    "careful shaping gives the loaf its height. Bakers often say that the dough tells you what it needs, if you are "
    "willing to pay attention. After a few attempts most people discover that the waiting is part of the pleasure.",
    "The expedition reached the glacier just after sunrise, when the ice was still hard and the air was perfectly "
    "still. Each member checked the ropes twice before the team began to climb. Progress was slow, and every few "
    "minutes the leader stopped to test the surface ahead with a long pole. By midday they had crossed the most "
    "dangerous section, and they rested on a ridge of dark rock, sharing tea from a battered flask and looking back at "
    "the narrow path they had carved through the white silence.",
    "Good teachers rarely give students the answer straight away. Instead, they ask a question that points in the right "
    "direction and then wait. The silence that follows can feel uncomfortable, but it is where most of the learning "
    "happens. A student who works out an idea for herself remembers it far longer than one who simply copies it down. "
    "That is why the best classrooms often sound like conversations rather than lectures, full of guesses, corrections "
    "and the occasional burst of laughter.",
    "The city market opens long before most people are awake. Farmers arrive in the dark with crates of tomatoes, "
    "apples and fresh herbs, and the first customers are usually cooks from nearby restaurants. By eight o'clock the "
    "aisles are crowded with families, students and tourists, all bargaining, tasting and chatting. When the stalls "
    "close in the early afternoon, the square is swept clean and becomes an ordinary street again, as if the noise and "
    "color of the morning had been a dream.",
    "Engineers designing a bridge must consider forces that most of us never notice. Wind pushes against the deck, "
    "traffic shakes the supports, and changes in temperature make the steel expand and contract. A well designed "
    "structure does not resist these forces rigidly. It bends a little, absorbs the energy and returns to its shape. "
    "That flexibility is what allows a slender bridge to stand for a century, carrying millions of travelers who "
    "cross it without a second thought.",
]
