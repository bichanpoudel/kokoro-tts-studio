"""Voice polish: an ffmpeg chain tuned for manhwa-recap narration.

Clean resample > trim pauses > speed > high-pass 88 Hz > denoise > chest warmth 250 Hz
> cut boxiness 450 Hz > clarity 3 kHz > tame metallic 4.3 kHz > fast peak compressor
> slow leveling compressor > soft saturation > exciter + air shelf > de-esser
> loudness -14 LUFS > limiter. Output: 48 kHz, 24-bit mono WAV.

It changes timing (speed and shorter pauses), so subtitles are made from the polished audio.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import soundfile as sf

DEFAULTS = {
    "speed": 1.10,    # recap sweet spot is 1.05 - 1.15
    "pause": 0.25,    # longest pause kept, in seconds (recaps: 0.2 - 0.4)
    "denoise": 10,    # 0 = off, 6 = light, 10 = medium, 15 = strong
    "sharp": 1.2,     # added brightness/air (0.5 = subtle, 1.2 = normal, 2.5 = bright)
    "chest": 1.5,     # low "deep voice" warmth in dB (0 = off, 1.5 = normal, 3 = heavy)
}
LIMITS = {"speed": (0.5, 2.0), "pause": (0.05, 2.0), "denoise": (0, 40), "sharp": (0.0, 4.0), "chest": (0.0, 6.0)}


class PolishError(RuntimeError):
    pass


def clean(options: dict | None) -> dict:
    """Settings with defaults filled in and every value kept in a safe range."""
    out = dict(DEFAULTS)
    for key, value in (options or {}).items():
        if key in LIMITS:
            lo, hi = LIMITS[key]
            out[key] = min(hi, max(lo, float(value)))
    return out


def filter_chain(options: dict | None = None) -> str:
    o = clean(options)
    return ",".join([
        "aresample=48000:resampler=soxr",
        "silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_duration=0.35"
        f":stop_threshold=-45dB:stop_silence={o['pause']:g}",
        f"atempo={o['speed']:g}",
        "highpass=f=88:poles=2",
        "lowpass=f=16000",
        *([f"afftdn=nr={o['denoise']:g}:nf=-50:tn=1"] if o["denoise"] > 0 else []),
        f"equalizer=f=250:t=q:w=1.4:g={o['chest']:g}",
        "equalizer=f=450:t=q:w=1.2:g=-2.5",
        "equalizer=f=3000:t=q:w=0.9:g=2",
        "equalizer=f=4300:t=q:w=4:g=-1.5",
        "acompressor=threshold=-12dB:ratio=4:attack=2:release=60:makeup=1",
        "acompressor=threshold=-22dB:ratio=2:attack=30:release=400:makeup=2",
        "asoftclip=type=tanh:threshold=0.95:output=1:param=1",
        f"aexciter=amount={o['sharp']:g}:drive=6:blend=0:freq=7000:ceil=16000",
        "highshelf=f=11000:g=1.5",
        "deesser=i=0.5:m=0.5:f=0.5",
        "loudnorm=I=-14:TP=-1.5:LRA=9",
        "alimiter=limit=0.89:attack=5:release=50",
        "aresample=48000:resampler=soxr",
    ])


def find_ffmpeg() -> str | None:
    """ffmpeg bundled next to the app first, then the one on PATH."""
    here = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    for candidate in (here / "ffmpeg.exe", here / "ffmpeg" / "ffmpeg.exe"):
        if candidate.exists():
            return str(candidate)
    return shutil.which("ffmpeg")


def polish(src: Path, dst: Path, options: dict | None = None,
           progress: Callable[[float], None] | None = None) -> float:
    """Polish ``src`` into ``dst``. Returns the new length in seconds.

    ``progress`` gets 0..1 and may raise to stop; ffmpeg is then stopped too.
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise PolishError("ffmpeg was not found. Install it (for example: winget install ffmpeg) "
                          "or turn off voice polish.")
    o = clean(options)
    # Pauses get shorter too, so this is only an estimate; progress is capped below 100%.
    expected = sf.info(str(src)).duration / o["speed"]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y", "-i", str(src),
               "-af", filter_chain(o), "-ac", "1", "-ar", "48000", "-c:a", "pcm_s24le",
               "-progress", "pipe:1", str(dst)]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0  # no console flashing up in the app
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", errors="replace", creationflags=flags)
    try:
        for line in proc.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit() and progress and expected > 0:
                progress(min(0.99, int(value) / 1e6 / expected))
        proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        dst.unlink(missing_ok=True)
        raise
    if proc.returncode != 0:
        error = proc.stderr.read().strip().splitlines()
        dst.unlink(missing_ok=True)
        raise PolishError(f"ffmpeg failed: {error[-1] if error else proc.returncode}")
    if progress:
        progress(1.0)
    return sf.info(str(dst)).duration
