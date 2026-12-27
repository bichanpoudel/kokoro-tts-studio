"""Subtitles (SRT) for generated speech, timed from the audio with Whisper.

Whisper transcribes the final audio in batches on the GPU and times every word from the
audio itself. The words are then corrected against the original text (misheard names,
numbers, punctuation), keeping Whisper's timings, so the subtitles read exactly as written.

(Aligning the whole text to the audio in one pass was tried first: it is fast on short
clips but loses its place in long recordings, so it is not used.)

The timed words are then grouped into readable subtitles: at most two lines of ~42
characters, broken at sentence ends and commas, shown for 1 to 7 seconds.
"""

from __future__ import annotations

import difflib
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

MODELS = {
    "turbo": "Whisper large-v3-turbo (fast, recommended)",
    "large-v3": "Whisper large-v3 (most accurate, slower)",
}
WHISPER_RATE = 16000

# Subtitle layout
MAX_LINE = 42           # characters per line
MAX_CUE = 2 * MAX_LINE  # two lines
MIN_SPLIT = 28          # don't leave a piece shorter than this when splitting at a comma
MAX_SECONDS = 7.0
MIN_SECONDS = 1.0
PAUSE_BREAK = 0.8       # a silence this long always starts a new subtitle
LEAD = 0.10             # show subtitles slightly before the word is heard
TAIL = 0.25             # and keep them up slightly after
SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*$")
CLAUSE_END = re.compile(r"[,;:—–][\"'”’)\]]*$")


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Cue:
    start: float
    end: float
    text: str


class Subtitler:
    """Batched Whisper transcription with word timings, then words fixed from the original text.

    The audio is cut into chunks of up to CHUNK_MAX seconds at its quietest moments (so no
    word is split), BATCH chunks are decoded together on the GPU, and each word's timing
    within its chunk comes from Whisper's cross-attention alignment. Every chunk is timed
    on its own, so a mistake in one place can never shift the rest of a long recording.

    The model takes ~1.6 GB of GPU memory (turbo), so after IDLE_UNLOAD seconds without a
    job it is unloaded and the memory given back.
    """

    IDLE_UNLOAD = 180
    BATCH = 16
    CHUNK_MIN, CHUNK_MAX = 18.0, 28.0

    def __init__(self) -> None:
        self._models: dict = {}
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def loaded(self, name: str) -> bool:
        return name in self._models

    def _model(self, name: str):
        if name not in self._models:
            import torch
            import whisper  # imported here: it takes a few seconds and isn't always needed
            self._models.clear()  # keep one Whisper model in GPU memory at a time
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._models[name] = whisper.load_model(name, device=device)
        return self._models[name]

    def preload(self, name: str) -> None:
        """Start loading the model in the background (e.g. while speech is still being made)."""
        self._cancel_unload()
        if not self.loaded(name):
            threading.Thread(target=self._preload, args=(name,), daemon=True).start()

    def _preload(self, name: str) -> None:
        try:
            with self._lock:
                self._model(name)
        except Exception as e:  # make() will load it again and report the error properly
            print(f"Whisper preload failed: {e}", file=sys.stderr)

    def _cancel_unload(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def unload_later(self) -> None:
        self._cancel_unload()
        self._timer = threading.Timer(self.IDLE_UNLOAD, self.unload)
        self._timer.daemon = True
        self._timer.start()

    def unload(self) -> None:
        with self._lock:
            if not self._models:
                return
            self._models.clear()
        free_memory()

    def make(self, wav: Path, text: str, srt: Path, model: str = "turbo",
             raw_srt: Path | None = None, progress: Callable[[float], None] | None = None) -> dict:
        """Write ``srt`` for the speech in ``wav``. Returns a few numbers about the result."""
        self._cancel_unload()
        try:
            audio = load_16k(wav)
            with self._lock:
                heard = self.transcribe(self._model(model), audio, progress)
            words, fixed = fix_words(heard, text) if text.strip() else (heard, 0)
            if raw_srt is not None:
                write_srt(raw_srt, make_cues(heard))
            cues = make_cues(words)
            write_srt(srt, cues)
            return {"cues": len(cues), "words": len(words), "fixed_words": fixed,
                    "audio_seconds": round(len(audio) / WHISPER_RATE, 1)}
        finally:
            self.unload_later()

    def transcribe(self, model, audio: np.ndarray, progress: Callable[[float], None] | None = None) -> list[Word]:
        import torch
        import whisper
        from whisper.audio import HOP_LENGTH
        from whisper.timing import find_alignment, merge_punctuations
        from whisper.tokenizer import get_tokenizer

        tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                                  language="en", task="transcribe")
        fp16 = model.device.type == "cuda"
        options = whisper.DecodingOptions(language="en", without_timestamps=True, fp16=fp16)
        chunks = split_chunks(audio, self.CHUNK_MIN, self.CHUNK_MAX)
        words: list[Word] = []
        for b in range(0, len(chunks), self.BATCH):
            batch = chunks[b:b + self.BATCH]
            mels = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(audio[s:e]), model.dims.n_mels)
                                for s, e in batch]).to(model.device)
            if fp16:
                mels = mels.half()
            results = whisper.decode(model, mels, options)
            for (start, end), mel, result in zip(batch, mels, results):
                tokens = [t for t in result.tokens if t < tokenizer.eot]
                if result.compression_ratio > 2.4 or result.avg_logprob < -1.0:
                    tokens = self._retry(model, audio[start:end], tokenizer) or tokens
                if not tokens:
                    continue
                timings = find_alignment(model, tokenizer, tokens, mel, (end - start) // HOP_LENGTH)
                merge_punctuations(timings, "\"'“¿([{-", "\"'.。,，!！?？:：”)]}、")
                offset = start / WHISPER_RATE
                words += [Word(t.word.strip(), round(offset + t.start, 3), round(offset + t.end, 3))
                          for t in timings if t.word.strip()]
            if progress:
                progress(min(1.0, (b + len(batch)) / len(chunks)))
            del mels
        return words

    def _retry(self, model, audio: np.ndarray, tokenizer) -> list[int]:
        """A chunk that came out repetitive or unsure is decoded again, alone, with temperature fallback."""
        result = model.transcribe(audio, language="en", without_timestamps=True, verbose=None,
                                  condition_on_previous_text=False)
        return [t for seg in result["segments"] for t in seg["tokens"] if t < tokenizer.eot]


def split_chunks(audio: np.ndarray, min_s: float, max_s: float) -> list[tuple[int, int]]:
    """Cut points between min_s and max_s seconds apart, each at the quietest 0.1 s found there."""
    frame = WHISPER_RATE // 50  # 20 ms
    n = len(audio) // frame
    if n == 0:
        return [(0, len(audio))] if len(audio) else []
    energy = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    energy = np.convolve(energy, np.ones(5) / 5, mode="same")  # quiet for ~0.1 s, not one click
    chunks, start = [], 0
    while len(audio) - start > max_s * WHISPER_RATE:
        lo = (start + int(min_s * WHISPER_RATE)) // frame
        hi = (start + int(max_s * WHISPER_RATE)) // frame
        cut = (lo + int(np.argmin(energy[lo:hi]))) * frame
        chunks.append((start, cut))
        start = cut
    if len(audio) - start > WHISPER_RATE // 10:
        chunks.append((start, len(audio)))
    return chunks


def free_memory() -> None:
    """Give unused memory back: Python objects, then PyTorch's cached GPU memory."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def load_16k(path: Path) -> np.ndarray:
    """The audio as mono float32 at Whisper's 16 kHz.

    Read and resampled one minute at a time into a single output array, so a long
    recording never sits in memory at full quality as well. Each minute is resampled
    with a second of real audio on both sides, so the joins are seamless.
    """
    import torch
    import torchaudio.functional as AF
    with sf.SoundFile(str(path)) as f:
        rate, frames = f.samplerate, f.frames
        if rate == WHISPER_RATE:
            return f.read(dtype="float32", always_2d=True).mean(axis=1).astype(np.float32)
        out = np.empty(int(frames * WHISPER_RATE / rate) + WHISPER_RATE, dtype=np.float32)
        step, pad, written = rate * 60, rate, 0
        for start in range(0, frames, step):
            lo, hi = max(0, start - pad), min(frames, start + step + pad)
            f.seek(lo)
            block = f.read(hi - lo, dtype="float32", always_2d=True).mean(axis=1)
            res = AF.resample(torch.from_numpy(np.ascontiguousarray(block)), rate, WHISPER_RATE).numpy()
            skip = round((start - lo) * WHISPER_RATE / rate)
            keep = round((min(frames, start + step) - start) * WHISPER_RATE / rate)
            piece = res[skip: skip + keep]
            out[written: written + len(piece)] = piece
            written += len(piece)
    return out[:written]


# ---------------------------------------------------------------- fixing words

def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("’", "'"))


def fix_words(heard: list[Word], text: str) -> tuple[list[Word], int]:
    """Replace Whisper's words with the original text's words, keeping Whisper's timings.

    Words are lined up with a diff. Where Whisper heard something different ("Kale Varan"
    for "Kael Varen", "10,000" for "ten thousand") the original words share the time span
    of what was heard. Words Whisper missed get the gap around them; words it imagined go.
    """
    source = text.split()
    matcher = difflib.SequenceMatcher(a=[_norm(w.text) for w in heard], b=[_norm(w) for w in source],
                                      autojunk=False)
    out: list[Word | None] = []
    fixed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            out += [Word(source[j], heard[i].start, heard[i].end) for i, j in zip(range(i1, i2), range(j1, j2))]
        elif tag == "replace":
            fixed += j2 - j1
            out += _spread(source[j1:j2], heard[i1].start, heard[i2 - 1].end)
        elif tag == "insert":  # in the text, not heard: timed later from its neighbours
            fixed += j2 - j1
            out += [Word(w, -1.0, -1.0) for w in source[j1:j2]]
        # "delete": heard but not in the text, so it's dropped
    _fill_gaps(out)
    return out, fixed


def _spread(words: list[str], start: float, end: float) -> list[Word]:
    """Share [start, end] between words in proportion to their length."""
    weights = [max(1, len(w)) for w in words]
    total, t, out = sum(weights), start, []
    for w, weight in zip(words, weights):
        step = (end - start) * weight / total
        out.append(Word(w, t, t + step))
        t += step
    return out


def _fill_gaps(words: list[Word]) -> None:
    """Give untimed words (start < 0) the space between their timed neighbours."""
    i = 0
    while i < len(words):
        if words[i].start >= 0:
            i += 1
            continue
        j = i
        while j < len(words) and words[j].start < 0:
            j += 1
        before = words[i - 1].end if i > 0 else 0.0
        after = words[j].start if j < len(words) else before + 0.3 * (j - i)
        words[i:j] = _spread([w.text for w in words[i:j]], before, max(after, before))
        i = j


# ---------------------------------------------------------------- subtitles

def _length(words: list[Word]) -> int:
    return len(" ".join(w.text for w in words))


def _sentences(words: list[Word]) -> list[list[Word]]:
    """Cut at sentence ends and at long pauses."""
    out, current = [], []
    for i, word in enumerate(words):
        current.append(word)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or SENTENCE_END.search(word.text) or nxt.start - word.end >= PAUSE_BREAK:
            out.append(current)
            current = []
    return out


def _split(words: list[Word]) -> list[list[Word]]:
    """Split a sentence that is too long or too slow for one subtitle into balanced pieces."""
    duration = words[-1].end - words[0].start
    if len(words) < 2 or (_length(words) <= MAX_CUE and duration <= MAX_SECONDS):
        return [words]
    pieces = max(-(-_length(words) // MAX_CUE), int(duration // MAX_SECONDS) + 1, 2)
    target = _length(words) * (pieces // 2) / pieces  # where the first half should end
    best, best_score = 1, None
    for k in range(1, len(words)):
        left, right = _length(words[:k]), _length(words[k:])
        score = abs(left - target)
        if CLAUSE_END.search(words[k - 1].text):
            score -= 14  # a comma is a natural place to break
        if min(left, right) < MIN_SPLIT:
            score += 40  # avoid leaving a scrap like "the Abyss."
        if best_score is None or score < best_score:
            best, best_score = k, score
    return _split(words[:best]) + _split(words[best:])


def _merge_short(groups: list[list[Word]]) -> list[list[Word]]:
    """Join very short sentences ("Zero mana." "Zero talent.") with their neighbour."""
    out: list[list[Word]] = []
    for group in groups:
        if out:
            prev = out[-1]
            joined = prev + group
            if ((_length(prev) < MIN_SPLIT or _length(group) < MIN_SPLIT // 2)
                    and _length(joined) <= MAX_CUE
                    and group[0].start - prev[-1].end < PAUSE_BREAK / 2
                    and joined[-1].end - joined[0].start <= MAX_SECONDS - 2):
                out[-1] = joined
                continue
        out.append(group)
    return out


def make_cues(words: list[Word]) -> list[Cue]:
    """Group timed words into subtitles that are comfortable to read."""
    groups = _merge_short([piece for sentence in _sentences(words) for piece in _split(sentence)])
    cues = [Cue(g[0].start - LEAD, g[-1].end + TAIL, wrap(" ".join(w.text for w in g))) for g in groups if g]
    # Tidy timings: no overlaps, at least MIN_SECONDS where there is room, never before 0.
    for k, cue in enumerate(cues):
        prev_end = cues[k - 1].end if k else 0.0
        next_start = cues[k + 1].start if k + 1 < len(cues) else cue.end + MIN_SECONDS
        cue.start = max(cue.start, prev_end, 0.0)
        cue.end = min(max(cue.end, cue.start + MIN_SECONDS), next_start - 0.04, cue.start + MAX_SECONDS)
        cue.end = max(cue.end, cue.start + 0.3)
    return cues


def wrap(text: str) -> str:
    """One line, or two lines broken near the middle (each at most MAX_LINE when possible)."""
    if len(text) <= MAX_LINE:
        return text
    words = text.split(" ")
    best, best_score = 1, None
    for k in range(1, len(words)):
        top, bottom = " ".join(words[:k]), " ".join(words[k:])
        over = max(0, len(top) - MAX_LINE) + max(0, len(bottom) - MAX_LINE)
        # Prefer lines that fit, then breaking after punctuation, then balanced lines.
        score = (over, 0 if CLAUSE_END.search(words[k - 1]) or SENTENCE_END.search(words[k - 1]) else 1,
                 abs(len(top) - len(bottom)))
        if best_score is None or score < best_score:
            best, best_score = k, score
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


def srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path: Path, cues: list[Cue]) -> None:
    lines = []
    for n, cue in enumerate(cues, 1):
        lines += [str(n), f"{srt_time(cue.start)} --> {srt_time(cue.end)}", cue.text, ""]
    # UTF-8 with BOM: opens correctly in Windows apps and video editors.
    Path(path).write_text("\n".join(lines), encoding="utf-8-sig")


subtitler = Subtitler()
