<p align="center"><img src="docs/icon.png" width="96" alt=""></p>
<h1 align="center">Kokoro TTS Studio</h1>
<p align="center">Turns text, including very long text, into natural speech with subtitles, on your own PC.</p>
<p align="center"><a href="#run">Run</a> · <a href="#desktop-app-windows">Desktop app</a> · <a href="#privacy">Privacy</a></p>

<img src="docs/screenshot.png" alt="The web page of Kokoro TTS Studio with two blocks of text and the voice settings" width="100%">

It uses [Kokoro](https://github.com/hexgrad/kokoro) for the voice and [Whisper](https://github.com/openai/whisper) for the subtitles, as a web page on your PC or as a Windows desktop app.

## Features

- **Text blocks**: type, paste, or drop a `.txt` file into as many blocks as you like, and reorder them
- **Import .txt**: load a whole file and split it into blocks of about 150, 300 or 600 words,
  one block per paragraph, or one single block. Blocks never cut a sentence in half, and files
  with no blank lines (or no line breaks at all) are split correctly too
- **Split all**: re-cut text you pasted into one big block
- **Long text**: text is split at sentence boundaries and written to disk as it is generated,
  so books and long scripts work with steady memory use
- **Live progress**: chunk-by-chunk progress, audio length so far, and time remaining
- **Stop anytime**: stopping keeps everything generated up to that point
- **Output**: one combined WAV (plus optional MP3), with a pause you choose between blocks;
  each block is also saved as its own file
- **28 voices** in American and British English, with a preview button
- **History** of everything you've generated, with playback, download and delete
- Your text and settings are kept in the browser if you reload the page

## Run

You need [uv](https://docs.astral.sh/uv/), which also installs Python 3.14. It was tested on Windows 11 with an NVIDIA
card. The install is several GB, because PyTorch comes with its CUDA libraries.

```
git clone https://github.com/bichanpoudel/kokoro-tts-studio
cd kokoro-tts-studio
uv sync
uv run tts
```

Then open http://127.0.0.1:5000. Audio is saved under `outputs/<job-id>/`.
The first start downloads the voice model. Tests: `uv run python -m unittest discover tests`.

## Voice polish

With **Polish the voice** switched on (it needs ffmpeg, which the built app includes), each recording
goes through an ffmpeg chain tuned for manhwa-recap narration, before the MP3 and subtitles are made:

clean resample → trim pauses → speed → high-pass 88 Hz → denoise → chest warmth 250 Hz →
cut boxiness 450 Hz → clarity 3 kHz → tame metallic 4.3 kHz → fast peak compressor →
slow leveling compressor → soft saturation → exciter + air shelf → de-esser →
loudness −14 LUFS → limiter, saved as 48 kHz 24-bit WAV.

Speed (1.10), longest pause (0.25 s), denoise (10), sharpness (1.2) and chest warmth (1.5 dB) are in
Settings → Voice polish. Because it changes timing, the subtitles are always made from the polished audio.

## Storage and memory

- **One copy of the audio.** In the desktop app, per-block part files are off by default: they repeat the whole
  recording and doubled the space it used. *History → Free up space…* removes them (and unpolished
  originals) from older recordings. Settings → Files can also keep **MP3 only** (about 8× smaller).
- **History shows sizes**, per recording and in total.
- **Long recordings stay light.** Audio for Whisper is read and converted one minute at a time:
  for a 2 h 12 min recording that is about 0.5 GB of RAM instead of about 3.9 GB, with identical audio.
- **The GPU is given back.** Whisper loads in the background while the speech is being made and is
  unloaded after 3 idle minutes; cached GPU memory is released after every job.

## Subtitles (SRT)

With **Make subtitles (SRT)** switched on, every recording also gets `<name>.srt` in its folder,
next to the WAV, MP3 and the original text (`<name>.txt`):

1. **Timing from the audio.** OpenAI Whisper (large-v3-turbo by default) transcribes the final,
   polished audio on the GPU. The audio is cut into 18–28 s pieces at its quietest moments and 16
   pieces are decoded at once; every piece is timed on its own, so a long recording can't drift.
2. **Correct words.** Whisper's words are lined up with your text and corrected: names
   ("Kale Varan" → "Kael Varen"), numbers ("10,000" → "ten thousand"), spelling and punctuation,
   keeping Whisper's timings.
3. **Readable layout.** At most two lines of 42 characters, broken at sentence ends and commas,
   shown for 1–7 seconds, slightly before the words are heard, never overlapping.

On an RTX 5070 Laptop GPU this runs at about 58× real time: 1 h 30 min of audio in about 1.5 minutes. The first use downloads the Whisper model once (about 1.6 GB). Older recordings can
be given subtitles from **History → Make subtitles**.

## Speed

Speech is generated on the NVIDIA GPU when there is one (PyTorch with CUDA 13), and on the CPU
otherwise. Measured on an RTX 5070 Laptop GPU with the `bm_fable` voice:

| Runs on | Speed | One hour of audio takes |
| --- | --- | --- |
| NVIDIA GPU (CUDA) | about 60–70× real time | about 1 minute |
| CPU (Core Ultra 7, 20 threads) | about 2.5–3× real time | about 20–25 minutes |

The model loads, and one short sentence is generated, in the background when the app starts:
the first run of a new process is slow (CUDA loads its libraries, about 15 seconds), so it
happens before you press Generate. Settings → Generation chooses GPU or CPU.

Things that were measured and left out: the pronunciation step runs on the CPU but is only
about 2% of the time, so overlapping it with the GPU gains nothing; half-precision (fp16) was
only 12% faster and changed the audio noticeably. The Intel NPU isn't used: Kokoro's model
works on variable-length text, which NPUs (needing fixed shapes) handle poorly, and the GPU is
already far faster.

## Desktop app (Windows)

The same studio is also a native desktop window that runs the engine itself, so no
browser or server is involved.

**Build the app** (bundles Python and everything else into one folder with an `.exe`, and
creates Desktop and Start menu shortcuts):

```
build_app.bat
```

Then start it from the **Kokoro TTS Studio** icon. Run `build_app.bat` again after changing
the code. While developing you can also run it straight from source with `uv run tts-gui`.

### How it's built

| Part | What it does |
| --- | --- |
| Python + Tkinter | The window, lists, tabs and text editor (Tkinter comes with Python) |
| ttk "clam" theme | The base widget style, recoloured from the dark and light palettes in `THEMES` |
| `px()` | Multiplies every size by the screen scaling, so the app is sharp at 150% or 200% |
| Segoe UI | The Windows font; text size is adjustable in Settings |
| Windows DWM call | Turns the title bar dark in the dark theme |
| Kokoro + PyTorch | The speech engine, running on your PC (CPU, or GPU if available) |
| OpenAI Whisper | Subtitles timed from the audio, batched on the same GPU |
| PyInstaller | Bundles everything into `dist\Kokoro TTS Studio\` |

| File | What it does |
| --- | --- |
| `src/tts/gui.py` | The window: layout, theme, Settings and About |
| `src/tts/app.py` | The engine: splits text, generates speech, saves WAV/MP3 (also serves the web page) |
| `src/tts/polish.py` | Voice polish: the ffmpeg chain, run with progress |
| `src/tts/subtitles.py` | Subtitles: Whisper timing from the audio, word fixing, SRT layout |
| `src/tts/icon.py` | Draws the app icon |
| `build_app.bat` | Rebuilds the `.exe` and the shortcuts |
| `%APPDATA%\Kokoro TTS Studio\settings.json` | Your saved settings, text and window position |
| `%APPDATA%\Kokoro TTS Studio\app.log` | Log messages (useful if something goes wrong) |

### Settings

Open **⚙ Settings** (or press Ctrl+,) to change the theme (same as Windows, dark or light),
text size, the folder audio is saved in, whether each block is also kept as its own file,
whether to open the folder or play a sound when audio is ready, and the suggested block size
for imports. **About** (F1) shows the version, where files are kept, and keyboard shortcuts.

## Privacy

Your text and audio stay on your PC. The app goes online to download the Kokoro model and voices from Hugging Face and
the Whisper model from OpenAI; the Hugging Face library may also check for a newer version when the app starts.
The web server listens on 127.0.0.1 only and refuses requests made by other websites.

## License

MIT, see [LICENSE](LICENSE). Some of the packages it installs are GPL, which matters if you share a built app:
see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
