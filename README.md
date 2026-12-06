# OmniSinger: Transferring Omnilingual Speech Synthesis Capability to Singing Voice Synthesis with Melody Control

<p align="center">
  <a href="https://mindvu.github.io/OmniSinger/"><strong>Demo page</strong></a> ·
  <a href="https://huggingface.co/mindvu/OmniSinger"><strong>Hugging Face</strong></a> ·
  <a href="docs/assets/OmniSinger.pdf"><strong>Paper (PDF)</strong></a>
</p>

<p align="center">
  <img src="docs/assets/img/omnisinger.jpg" alt="OmniSinger" width="95%">
</p>

Inference codebase and interactive audio demo for **OmniSinger**, which adapts [OmniVoice](https://github.com/k2-fsa/OmniVoice) to score-conditioned singing voice synthesis using word-level `{MIDI:duration}` tags and optional SNT-gradient guided inference-time pitch refinement.

> If you find **OmniSinger** helpful, please give this repository a **star** on GitHub and **like** the [Hugging Face model](https://huggingface.co/mindvu/OmniSinger)!

---

## Repository Layout

```text
OmniSinger/
├── omnivoice/                  # Inference package (model, SNT refinement, audio/text utils, CLI)
│   ├── __init__.py
│   ├── models/
│   │   ├── omnivoice.py        # OmniVoice/OmniSinger model & SNT-gradient refinement
│   │   └── svt_model.py        # Discrete-token SNT model & score tag parser
│   ├── utils/                  # Audio, duration, language map, text, voice design helpers
│   └── cli/                    # CLI entry points (infer, infer_batch, demo)
├── example_run.py              # Minimal inference example (mindvu/OmniSinger)
├── run_one.py                  # Single-sample inference + SNT refinement & diagnostic plots
├── pyproject.toml              # Package installation metadata
└── docs/                       # GitHub Pages demo website (https://mindvu.github.io/OmniSinger/)
```

---

## Installation

```bash
conda create -n omnivoice python=3.12 -y
conda activate omnivoice
pip install -e .
```

---

## Input Format

Lyrics and melody are formatted as word-level `{pitch:duration}` tags, where `pitch` is the MIDI note number (`0` for `<silence>`/`<breath>`) and `duration` is in centiseconds (`1/100 s`). Multiple comma-separated pairs on a single word represent a melisma.

**Example Input:**
```text
[singing] <silence>{0:28} hold{68:144} me{67:33} close{65:73} and{63:50} hold{59:30} me{69:36} fast{68:114} <silence>{0:45} the{65:24} magic{63:92} spell{56:45} you{66:40} cast{63:110} <silence>{0:45}
```

---

## Inference

### Minimal Example (`example_run.py`)

```python
import re
import soundfile as sf
import torch
from omnivoice import OmniVoice


def compute_duration_from_text(text: str) -> float:
    matches = re.findall(r"-?\d+:(\d+)", text)
    if not matches:
        raise ValueError("No {pitch:duration} tags found in text.")
    return sum(int(d) for d in matches) / 100.0


model = OmniVoice.from_pretrained(
    "mindvu/OmniSinger",
    device_map="cuda:0",
    dtype=torch.float16,
)

text = (
    "[singing] <silence>{0:28} hold{68:144} me{67:33} close{65:73} and{63:50} "
    "hold{59:30} me{69:36} fast{68:114} <silence>{0:45} the{65:24} magic{63:92} "
    "spell{56:45} you{66:40} cast{63:110} <silence>{0:45}"
)
duration = compute_duration_from_text(text)

audio = model.generate(
    text=text,
    duration=duration,
    postprocess_output=False,
)
sf.write("out.wav", audio[0], 24000)
```

### With SNT-Gradient Guided Inference Refinement (`run_one.py`)

Pass `svt_refine=True` and `svt_checkpoint_path` to `model.generate(...)` to re-mask and regenerate off-pitch note segments (`|m̂_t − m̄_t| > τ`) using the frozen SNT module:

```python
audio = model.generate(
    text=text,
    duration=duration,
    svt_refine=True,
    svt_checkpoint_path="path/to/svt_step8000.pt",
    svt_pitch_distance_threshold=2.0,
    svt_refine_steps=32,
    svt_guidance_scale=1.0,
    postprocess_output=False,
)
```

You can also run the installed CLI (`omnivoice-infer`) after `pip install -e .`:

```bash
omnivoice-infer --model mindvu/OmniSinger --text "[singing] <silence>{0:28} hold{68:144} ..." --duration 8.85 --output out.wav
```

---

## Citation

```bibtex
@article{vu2026omnisinger,
  title={OmniSinger: Transferring Omnilingual Speech Synthesis Capability to Singing Voice Synthesis with Melody Control},
  author={Vu, Minh and Pham, Phuoc and To, Duy An and Vu, Thao and Nguyen, Thi Thu Trang},
  year={2026}
}
```
