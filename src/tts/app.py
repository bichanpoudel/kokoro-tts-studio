"""Kokoro TTS Studio: a local web app for turning long text into speech."""

import json
import queue
import re
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from kokoro import KPipeline

SAMPLE_RATE = 24000
REPO_ID = "hexgrad/Kokoro-82M"
OUTPUT_DIR = Path.cwd() / "outputs"
PREVIEW_DIR = OUTPUT_DIR / ".previews"
# Text is cut into chunks of about this many characters at sentence boundaries,
# so progress can be reported and audio written to disk as it is generated.
MAX_CHUNK_CHARS = 400
PREVIEW_TEXT = "Hello! This is how I sound. I hope you enjoy listening to my voice."
JOB_ID_RE = re.compile(r"^[0-9]{8}_[0-9]{6}_[0-9a-f]{6}$")

_VOICE_TABLE = {
    ("American", "Female"): "heart alloy aoede bella jessica kore nicole nova river sarah sky",
    ("American", "Male"): "adam echo eric fenrir liam michael onyx puck santa",
    ("British", "Female"): "alice emma isabella lily",
    ("British", "Male"): "daniel fable george lewis",
}
VOICES = [
    {"id": f"{accent[0].lower()}{gender[0].lower()}_{name}", "name": name.title(),
     "accent": accent, "gender": gender}
    for (accent, gender), names in _VOICE_TABLE.items()
    for name in names.split()
]
VOICE_IDS = {v["id"] for v in VOICES}
DEFAULT_VOICE = "bm_fable"

def set_output_dir(path: Path) -> None:
    """Save audio (and look for history) in this folder from now on."""
    global OUTPUT_DIR, PREVIEW_DIR
    OUTPUT_DIR = Path(path)
    PREVIEW_DIR = OUTPUT_DIR / ".previews"
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


set_output_dir(OUTPUT_DIR)

app = Flask(__name__)


# ---------------------------------------------------------------- model

class Engine:
    """Owns the Kokoro model. One pipeline per language shares a single model.

    On an NVIDIA GPU (CUDA) Kokoro runs about 20x faster than on the CPU. The pronunciation
    step stays on the CPU but is only ~2% of the work, so the GPU is what sets the speed.
    """

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ready = False
        self.error: str | None = None
        # What the engine is doing, for the status bar: starting, loading, warming, ready or error.
        self.phase = "starting"
        self.phase_since = time.time()
        self._pipelines: dict[str, KPipeline] = {}
        self._lock = threading.Lock()

    @property
    def device_name(self) -> str:
        """A short label for the status bar, e.g. 'GPU · RTX 5070 Laptop GPU'."""
        if self.device == "cuda":
            name = torch.cuda.get_device_name(0).replace("NVIDIA ", "").replace("GeForce ", "")
            return f"GPU · {name}"
        return f"CPU · {torch.get_num_threads()} threads"

    def set_device(self, preference: str) -> None:
        """'auto' (GPU when there is one), 'cuda' or 'cpu'. Call before the model loads."""
        if self._pipelines:
            return
        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda and preference in ("auto", "cuda") else "cpu"

    def _pipeline(self, lang: str) -> KPipeline:
        if lang not in self._pipelines:
            model = next(iter(self._pipelines.values())).model if self._pipelines else True
            self._pipelines[lang] = KPipeline(lang_code=lang, repo_id=REPO_ID, model=model, device=self.device)
        return self._pipelines[lang]

    def warm_up(self, voice: str = "") -> None:
        """Load the model and run one short sentence, so the first real job starts at full speed.

        The first run in a new process is slow (on the GPU, CUDA loads its libraries: ~15 s),
        so it happens here in the background instead of when the user presses Generate.
        """
        voice = voice if voice in VOICE_IDS else DEFAULT_VOICE
        try:
            self._set_phase("loading")
            with self._lock:
                self._pipeline(voice[0])
            self._set_phase("warming")
            self.synthesize("Ready.", voice, 1.0)
            self.ready = True
            self._set_phase("ready")
        except Exception as e:
            self.error = str(e)
            self._set_phase("error")

    def _set_phase(self, phase: str) -> None:
        self.phase = phase
        self.phase_since = time.time()

    def synthesize(self, text: str, voice: str, speed: float) -> np.ndarray:
        with self._lock:
            pipeline = self._pipeline(voice[0])
            pieces = [np.asarray(audio, dtype=np.float32)
                      for _, _, audio in pipeline(text, voice=voice, speed=speed)
                      if audio is not None]
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


engine = Engine()


# ---------------------------------------------------------------- text

# A sentence ends at punctuation followed by a space, so "3.14" and "example.com" stay whole.
_SENTENCE_RE = re.compile(r"\S.*?(?:[.!?…]+[\"'”’)\]]*(?=\s|$)|$)")


def split_text(text: str) -> list[str]:
    """Split text into chunks of whole sentences, each up to ~MAX_CHUNK_CHARS."""
    chunks = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        current = ""
        for sentence in (s.strip() for s in _SENTENCE_RE.findall(line)):
            if not sentence:
                continue
            if current and len(current) + 1 + len(sentence) > MAX_CHUNK_CHARS:
                chunks.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}" if current else sentence
        if current:
            chunks.append(current)
    return chunks


def paragraphs(text: str) -> list[str]:
    """Paragraphs of the text. Files with no blank lines between paragraphs use one per line."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) <= 1:
        parts = [line.strip() for line in text.split("\n") if line.strip()]
    return parts


def split_into_blocks(text: str, words_per_block: int | None = None) -> list[str]:
    """Split text into editor blocks.

    With no word target each paragraph becomes a block. With a target, short paragraphs
    are packed together and long ones are cut between sentences, so each block comes out
    close to that many words.
    """
    paras = paragraphs(text)
    if not words_per_block:
        return paras

    units = []  # (text, word count, starts a new paragraph)
    for para in paras:
        words = len(para.split())
        if words <= words_per_block:
            units.append((para, words, True))
            continue
        sentences = [s.strip() for s in _SENTENCE_RE.findall(" ".join(para.split())) if s.strip()]
        units += [(s, len(s.split()), i == 0) for i, s in enumerate(sentences)]

    blocks, current, count = [], "", 0
    for unit, words, new_para in units:
        if current and count + words > words_per_block:
            blocks.append(current)
            current, count = "", 0
        if current:
            current += ("\n\n" if new_para else " ") + unit
        else:
            current = unit
        count += words
    if current:
        blocks.append(current)
    return blocks


def safe_name(name: str) -> str:
    """A name that works as a Windows file name and can't be mistaken for one of the app's extra files."""
    name = "".join(c for c in name if c.isalnum() or c in "-_ .")[:80].strip(" .")
    name = re.sub(r"(?i)^part_", "part ", name)
    name = re.sub(r"(?i)\.(original|whisper)$", r" \1", name)
    if re.match(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\.|$)", name):
        name = "_" + name
    return name or "audio_" + datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------- jobs

class Cancelled(Exception):
    pass


jobs: dict[str, dict] = {}
job_queue: "queue.Queue[str]" = queue.Queue()
pending: list[str] = []


def public_job(job: dict) -> dict:
    total = job["total_chunks"]
    done = job["done_chunks"]
    eta = None
    if job["timed_chars"] and job["status"] == "running":
        remaining_chars = job["total_chars"] - job["done_chars"]
        eta = round(job["timed_seconds"] / job["timed_chars"] * remaining_chars)
    elapsed = (job.get("finished") or time.time()) - job["started"] if job.get("started") else 0
    audio_end = job.get("audio_done") or job.get("finished") or time.time()
    audio_elapsed = audio_end - job["started"] if job.get("started") else 0
    return {
        "id": job["id"],
        "name": job["name"],
        "status": job["status"],
        "error": job["error"],
        "queue_position": pending.index(job["id"]) + 1 if job["id"] in pending else 0,
        "total_chunks": total,
        "done_chunks": done,
        "progress": done / total if total else 0,
        "elapsed": round(elapsed),
        "eta": eta,
        "audio_seconds": round(job["samples"] / SAMPLE_RATE, 1),
        # Seconds of audio made per second of generating it (60 = 60x faster than real time).
        "speed": round(job["samples"] / SAMPLE_RATE / audio_elapsed, 1)
        if job["samples"] and audio_elapsed > 0.5 and job.get("kind") != "subtitles" else None,
        "current_text": job.get("current_text") if job["status"] == "running" else None,
        # Subtitles: None until that stage starts, then 0..1. "sub_phase" is loading or running.
        "sub_progress": job.get("sub_progress"),
        "sub_phase": job.get("sub_phase"),
        "sub_error": job.get("sub_error"),
        "polish_progress": job.get("polish_progress"),
        "polish_error": job.get("polish_error"),
        "kind": job.get("kind", "speech"),
        "files": job["files"],
        "blocks": [{"status": b["status"], "done_chunks": b["done_chunks"],
                    "total_chunks": len(b["chunks"]), "file": b["file"]} for b in job["blocks"]],
    }


def write_manifest(job: dict) -> None:
    text = "\n\n".join(b["text"] for b in job["blocks"])
    manifest = {
        "id": job["id"],
        "name": job["name"],
        "created": job["created"],
        "status": job["status"],
        "voice": job["voice"],
        "speed": job["speed"],
        "duration": round(job["samples"] / SAMPLE_RATE, 1),
        "words": len(text.split()),
        "blocks": len(job["blocks"]),
        "preview": text[:200],
        "files": job["files"],
    }
    (OUTPUT_DIR / job["id"] / "job.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def polish_audio(job: dict, wav: Path) -> None:
    """Run the voice polish on the finished WAV, in place. If it fails, the plain audio is kept."""
    from tts.polish import polish
    job["status"] = "polishing"
    job["polish_progress"] = 0.0
    original = wav.with_name(f"{wav.stem}.original.wav")
    wav.replace(original)

    def progress(fraction: float) -> None:
        if job["cancel"]:
            raise Cancelled
        job["polish_progress"] = fraction

    try:
        seconds = polish(original, wav, job["polish"], progress)
        job["samples"] = int(seconds * SAMPLE_RATE)  # polishing changes the length
        if job["polish"].get("keep_original"):
            job["files"]["original"] = f"{job['id']}/{original.name}"
        else:
            original.unlink()
    except Exception as e:
        job["polish_error"] = ("Stopped before polishing finished; the plain audio was kept."
                               if isinstance(e, Cancelled) else f"Voice polish failed, plain audio kept: {e}")
        wav.unlink(missing_ok=True)
        original.replace(wav)


def make_subtitles(job: dict, wav: Path, text: str) -> None:
    """Write <name>.srt next to the audio. Failure or Stop here never loses the audio."""
    from tts.subtitles import subtitler
    options = job["subtitles"]
    job["status"] = "subtitles"
    job["sub_progress"] = 0.0
    job["sub_phase"] = "running" if subtitler.loaded(options["model"]) else "loading"

    def progress(fraction: float) -> None:
        if job["cancel"]:
            raise Cancelled
        job["sub_phase"] = "running"
        job["sub_progress"] = fraction

    srt = wav.with_suffix(".srt")
    raw = wav.with_name(f"{wav.stem}.whisper.srt") if options.get("keep_raw") else None
    try:
        job["sub_stats"] = subtitler.make(wav, text, srt, model=options["model"], raw_srt=raw, progress=progress)
        job["files"]["srt"] = f"{job['id']}/{srt.name}"
        if raw is not None:
            job["files"]["whisper_srt"] = f"{job['id']}/{raw.name}"
        job["sub_progress"] = 1.0
    except Cancelled:
        job["sub_error"] = "Stopped before the subtitles were finished."
    except Exception as e:
        job["sub_error"] = f"Subtitles failed: {e}"
    finally:
        job["sub_phase"] = None


def process(job: dict) -> None:
    job_dir = OUTPUT_DIR / job["id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    wav_name = f"{job['name']}.wav"
    gap = np.zeros(int(SAMPLE_RATE * job["pause"]), dtype=np.float32)
    job["status"] = "running"
    job["started"] = time.time()
    if job["subtitles"] is not None:
        from tts.subtitles import subtitler
        subtitler.preload(job["subtitles"]["model"])
    text = "\n\n".join(b["text"] for b in job["blocks"])
    # The text goes next to the audio: handy, and needed to fix subtitles made later.
    (job_dir / f"{job['name']}.txt").write_text(text, encoding="utf-8")
    job["files"]["txt"] = f"{job['id']}/{job['name']}.txt"

    try:
        with sf.SoundFile(job_dir / wav_name, "w", SAMPLE_RATE, 1, "PCM_16") as out:
            for i, block in enumerate(job["blocks"]):
                if i > 0 and len(gap):
                    out.write(gap)
                    job["samples"] += len(gap)
                block["status"] = "running"
                part_name = f"part_{i + 1:02d}.wav"
                with sf.SoundFile(job_dir / part_name, "w", SAMPLE_RATE, 1, "PCM_16") as part:
                    for chunk in block["chunks"]:
                        if job["cancel"]:
                            raise Cancelled
                        t0 = time.time()
                        job["current_text"] = chunk
                        audio = engine.synthesize(chunk, job["voice"], job["speed"])
                        # The first chunk includes model and voice loading, so it is
                        # left out of the speed estimate used for the time remaining.
                        if job["done_chunks"] > 0:
                            job["timed_seconds"] += time.time() - t0
                            job["timed_chars"] += len(chunk)
                        out.write(audio)
                        part.write(audio)
                        job["samples"] += len(audio)
                        job["done_chunks"] += 1
                        job["done_chars"] += len(chunk)
                        block["done_chunks"] += 1
                block["status"] = "done"
                block["file"] = f"{job['id']}/{part_name}"
        job["files"]["wav"] = f"{job['id']}/{wav_name}"
        job["audio_done"] = time.time()

        # Order matters: polishing changes timing, so the MP3 and subtitles come from its result.
        if job["polish"] is not None and not job["cancel"]:
            polish_audio(job, job_dir / wav_name)
        if job["mp3"]:
            job["status"] = "encoding"
            mp3_name = f"{job['name']}.mp3"
            with sf.SoundFile(job_dir / wav_name) as src, \
                    sf.SoundFile(job_dir / mp3_name, "w", src.samplerate, 1, format="MP3",
                                 subtype="MPEG_LAYER_III") as dst:
                for data in src.blocks(blocksize=src.samplerate * 30):
                    dst.write(data)
            job["files"]["mp3"] = f"{job['id']}/{mp3_name}"
        if job["subtitles"] is not None:
            make_subtitles(job, job_dir / wav_name, text)
        if not job["keep_wav"] and job["files"].get("mp3"):
            (job_dir / wav_name).unlink(missing_ok=True)
            del job["files"]["wav"]
        job["status"] = "done"
    except Cancelled:
        job["status"] = "cancelled"
        if job["samples"]:
            job["files"]["wav"] = f"{job['id']}/{wav_name}"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
    finally:
        job["finished"] = time.time()
        for block in job["blocks"]:
            if block["status"] == "running":
                block["status"] = job["status"]
        if not job["samples"]:
            shutil.rmtree(job_dir, ignore_errors=True)
        else:
            if not job["keep_parts"]:
                for block in job["blocks"]:
                    block["file"] = None
                for i in range(len(job["blocks"])):
                    (job_dir / f"part_{i + 1:02d}.wav").unlink(missing_ok=True)
            write_manifest(job)


def process_subtitles_only(job: dict) -> None:
    """Make subtitles for a recording from an earlier job."""
    job["started"] = time.time()
    try:
        audio = job["files"].get("wav") or job["files"]["mp3"]
        make_subtitles(job, OUTPUT_DIR / audio, job["text"])
        job["status"] = "error" if job.get("sub_error") else "done"
        job["error"] = job.get("sub_error")
    finally:
        job["finished"] = time.time()
        folder = OUTPUT_DIR / job["id"]
        data = read_manifest(folder)
        if data:
            data["files"] = job["files"]
            (folder / "job.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def worker() -> None:
    from tts.subtitles import free_memory
    while True:
        job_id = job_queue.get()
        if job_id in pending:
            pending.remove(job_id)
        job = jobs[job_id]
        if job["cancel"]:
            job["status"] = "cancelled"
            continue
        try:
            if job.get("kind") == "subtitles":
                process_subtitles_only(job)
            else:
                process(job)
        except Exception as e:  # e.g. the disk is full: this job fails, but the next ones still run
            job["status"] = "error"
            job["error"] = str(e)
            job["finished"] = time.time()
        free_memory()  # cached GPU memory and leftover arrays from a long job


class JobError(ValueError):
    pass


ACTIVE = ("queued", "running", "polishing", "encoding", "subtitles")
DEFAULT_SUBTITLES = {"model": "turbo", "keep_raw": False}


def create_job(texts: list[str], voice: str = DEFAULT_VOICE, speed: float = 1.0,
               pause: float = 0.5, mp3: bool = False, name: str = "", keep_parts: bool = True,
               subtitles: dict | None = None, polish: dict | None = None, keep_wav: bool = True) -> dict:
    """Validate the request, queue a job for the worker and return it.

    ``subtitles`` / ``polish`` are None to skip that step, or their options
    (see DEFAULT_SUBTITLES and tts.polish.DEFAULTS; polish also takes keep_original).
    """
    blocks = []
    for text in texts:
        chunks = split_text(text or "")
        if chunks:
            blocks.append({"text": text.strip(), "chunks": chunks, "status": "pending",
                           "done_chunks": 0, "file": None})
    if not blocks:
        raise JobError("Enter some text in at least one block.")
    if voice not in VOICE_IDS:
        raise JobError(f"Unknown voice: {voice}")
    try:
        speed = min(2.0, max(0.5, float(speed)))
        pause = min(10.0, max(0.0, float(pause)))
    except (TypeError, ValueError):
        raise JobError("Speed and pause must be numbers.") from None

    now = datetime.now()
    job_id = now.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    jobs[job_id] = {
        "id": job_id,
        "name": safe_name(name or ""),
        "created": now.isoformat(timespec="seconds"),
        "voice": voice,
        "speed": speed,
        "pause": pause,
        "mp3": bool(mp3),
        "keep_parts": bool(keep_parts),
        "subtitles": dict(DEFAULT_SUBTITLES, **subtitles) if subtitles is not None else None,
        "polish": dict(polish) if polish is not None else None,
        "keep_wav": bool(keep_wav),
        "blocks": blocks,
        "status": "queued",
        "error": None,
        "cancel": False,
        "total_chunks": sum(len(b["chunks"]) for b in blocks),
        "total_chars": sum(len(c) for b in blocks for c in b["chunks"]),
        "done_chunks": 0,
        "done_chars": 0,
        "timed_seconds": 0.0,
        "timed_chars": 0,
        "samples": 0,
        "files": {},
    }
    pending.append(job_id)
    job_queue.put(job_id)
    return jobs[job_id]


def create_subtitle_job(job_id: str, subtitles: dict | None = None) -> dict:
    """Queue subtitles for a finished recording (from History)."""
    if not JOB_ID_RE.fullmatch(job_id):
        raise JobError("Unknown recording.")
    if job_id in jobs and jobs[job_id]["status"] in ACTIVE:
        raise JobError("This recording is still being worked on.")
    item = next((h for h in list_history() if h["id"] == job_id), None)
    if not item or not (item.get("files", {}).get("wav") or item.get("files", {}).get("mp3")):
        raise JobError("This recording has no audio file to make subtitles from.")
    files = dict(item["files"])
    txt = OUTPUT_DIR / files["txt"] if files.get("txt") else None
    text = txt.read_text(encoding="utf-8") if txt and txt.exists() else ""
    options = dict(DEFAULT_SUBTITLES, **(subtitles or {}))  # without the text, words are as Whisper heard them
    duration = float(item.get("duration") or 0)
    jobs[job_id] = {
        "id": job_id, "kind": "subtitles", "name": item.get("name", job_id), "text": text,
        "subtitles": options, "status": "queued", "error": None, "cancel": False,
        "created": item.get("created"), "files": files, "blocks": [],
        "total_chunks": 0, "total_chars": 0, "done_chunks": 0, "done_chars": 0,
        "timed_seconds": 0.0, "timed_chars": 0, "samples": int(duration * SAMPLE_RATE),
    }
    pending.append(job_id)
    job_queue.put(job_id)
    return jobs[job_id]


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.iterdir() if f.is_file())


def finished_folders() -> list[Path]:
    """The folder of every recording that isn't being worked on (none when the output folder is gone)."""
    if not OUTPUT_DIR.is_dir():
        return []
    return [d for d in OUTPUT_DIR.iterdir() if d.is_dir() and JOB_ID_RE.fullmatch(d.name)
            and not (d.name in jobs and jobs[d.name]["status"] in ACTIVE)]


def extra_files() -> list[Path]:
    """Files that only duplicate a recording: per-block parts and unpolished originals.

    Recordings that are being worked on are left out, and so is any recording's main audio
    (older versions allowed names such as "part_two", which look like an extra file).
    """
    found = []
    for d in finished_folders():
        main = Path((read_manifest(d) or {}).get("files", {}).get("wav") or "").name
        found += [f for f in d.glob("*.wav") if f.name != main and
                  (re.fullmatch(r"part_\d+\.wav", f.name) or f.name.endswith(".original.wav"))]
    return found


def read_manifest(folder: Path) -> dict | None:
    """The recording's job.json, or None when it is missing or damaged."""
    try:
        data = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("id") == folder.name else None


def free_space() -> int:
    """Delete the extra files. Returns the number of bytes freed."""
    freed = 0
    for f in extra_files():
        freed += f.stat().st_size
        f.unlink()
        data = read_manifest(f.parent)
        if data and f.name.endswith(".original.wav") and data.get("files", {}).pop("original", None):
            (f.parent / "job.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return freed


def list_history() -> list[dict]:
    """Finished jobs found under OUTPUT_DIR, newest first."""
    items = []
    for d in finished_folders():
        manifest = read_manifest(d)
        if manifest:
            items.append(dict(manifest, size=folder_size(d)))
            continue
        # Folders made before manifests existed (or with a damaged one): show the combined file if there is one.
        wavs = [f for f in d.glob("*.wav") if not f.name.startswith("part_")]
        if wavs:
            items.append({
                "id": d.name, "name": wavs[0].stem, "status": "done",
                "created": datetime.fromtimestamp(wavs[0].stat().st_mtime).isoformat(timespec="seconds"),
                "duration": round(sf.info(wavs[0]).duration, 1),
                "files": {"wav": f"{d.name}/{wavs[0].name}"},
                "size": folder_size(d),
            })
    items.sort(key=lambda m: m.get("created") or "", reverse=True)
    return items


def delete_job(job_id: str) -> None:
    if job_id in jobs and jobs[job_id]["status"] in ACTIVE:
        raise JobError("This job is still running.")
    shutil.rmtree(OUTPUT_DIR / job_id, ignore_errors=True)
    jobs.pop(job_id, None)


def preview_file(voice: str) -> Path:
    """Path to a short sample of the voice, generating it the first time."""
    path = PREVIEW_DIR / f"{voice}.wav"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, engine.synthesize(PREVIEW_TEXT, voice, 1.0), SAMPLE_RATE)
    return path


_started = False


def start_background(voice: str = "", device: str = "auto") -> None:
    """Start the job worker and begin loading the model (once per process).

    ``voice`` is warmed up first, so it is ready in memory; ``device`` is 'auto', 'cuda' or 'cpu'.
    """
    global _started
    if _started:
        return
    _started = True
    engine.set_device(device)
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=engine.warm_up, args=(voice,), daemon=True).start()


# ---------------------------------------------------------------- routes

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


@app.before_request
def only_this_computer():
    """Refuse requests that other websites make through the user's browser.

    The server listens on this PC only, but any page open in the browser can still send requests
    to it. Those carry the other site's Origin, or its host name if it points a domain at 127.0.0.1.
    """
    origin = request.headers.get("Origin")
    if urlsplit(f"//{request.host}").hostname not in LOCAL_HOSTS or (origin and urlsplit(origin).netloc != request.host):
        abort(403)


def json_body() -> dict:
    data = request.get_json(force=True)
    return data if isinstance(data, dict) else abort(400)

@app.get("/")
def index():
    return render_template("index.html", voices=VOICES, default_voice=DEFAULT_VOICE)


@app.get("/api/info")
def info():
    active = [j["id"] for j in list(jobs.values()) if j["status"] in ACTIVE]
    return jsonify(device=engine.device_name, phase=engine.phase, ready=engine.ready, error=engine.error, active=active)


@app.post("/api/generate")
def generate():
    data = json_body()
    blocks = data.get("blocks")
    if not isinstance(blocks, list) or not all(isinstance(b, str) for b in blocks):
        return jsonify(error="Blocks must be a list of texts."), 400
    try:
        job = create_job(blocks, data.get("voice", DEFAULT_VOICE),
                         data.get("speed", 1.0), data.get("pause", 0.5),
                         bool(data.get("mp3")), str(data.get("name") or ""),
                         subtitles={} if data.get("subtitles") else None,
                         polish={} if data.get("polish") else None)
    except JobError as e:
        return jsonify(error=str(e)), 400
    return jsonify(public_job(job))


@app.post("/api/history/<job_id>/subtitles")
def history_subtitles(job_id: str):
    try:
        job = create_subtitle_job(job_id)
    except JobError as e:
        return jsonify(error=str(e)), 400
    return jsonify(public_job(job))


@app.post("/api/split")
def split():
    data = json_body()
    words = data.get("words_per_block")
    try:
        words = max(20, int(words)) if words else None
    except (TypeError, ValueError):
        return jsonify(error="Words per block must be a number."), 400
    return jsonify(blocks=split_into_blocks(str(data.get("text") or ""), words))


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    job = jobs.get(job_id) or abort(404)
    return jsonify(public_job(job))


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id: str):
    job = jobs.get(job_id) or abort(404)
    job["cancel"] = True
    return jsonify(public_job(job))


@app.get("/api/history")
def history():
    return jsonify(list_history())


@app.delete("/api/history/<job_id>")
def delete_history(job_id: str):
    if not JOB_ID_RE.fullmatch(job_id):
        abort(404)
    try:
        delete_job(job_id)
    except JobError as e:
        return jsonify(error=str(e)), 409
    return jsonify(ok=True)


@app.get("/api/preview/<voice>")
def preview(voice: str):
    if voice not in VOICE_IDS:
        abort(404)
    return send_from_directory(PREVIEW_DIR, preview_file(voice).name)


@app.get("/audio/<path:filename>")
def audio(filename: str):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=request.args.get("download") == "1")


def run(host: str = "127.0.0.1", port: int = 5000) -> None:
    start_background()
    print(f"Kokoro TTS Studio running on {engine.device.upper()}")
    print(f"Audio is saved to {OUTPUT_DIR}")
    print(f"Open http://{host}:{port} in your browser")
    app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    run()
