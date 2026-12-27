# Third-party notices

The code in this repository is under the MIT license (see `LICENSE`). It contains no third-party code. `uv sync` and the first run download the software and models below, each under its own license.

| Part | License |
| --- | --- |
| Kokoro-82M model and voices, `kokoro`, `misaki` | Apache-2.0 |
| `phonemizer-fork` | **GPL-3.0-or-later** |
| eSpeak NG (inside `espeakng-loader`) | **GPL-3.0** (the loader itself: MIT) |
| OpenAI Whisper and its models | MIT |
| spaCy and `en_core_web_sm` | MIT |
| Flask, NumPy, SoundFile | BSD-3-Clause |
| `num2words` | LGPL |
| PyTorch | Apache-2.0, BSD and others |
| CUDA libraries inside PyTorch's GPU build | NVIDIA's own terms (not open source) |
| ffmpeg (installed separately) | LGPL or GPL, depending on the build |

`uv.lock` lists every package.

## If you give someone the built app

`build_app.bat` puts all of this in one folder, including the GPL parts, NVIDIA's libraries and the `ffmpeg.exe` found on your PATH. Distributing that folder is different from sharing this source: the GPL asks for the corresponding source and for GPL terms on the combined app, and NVIDIA's terms may not fit with that. Sort this out before publishing a build. Building it for your own use is fine.
