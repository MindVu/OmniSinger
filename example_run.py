import re

import soundfile as sf
import torch
from omnivoice import OmniVoice


def compute_duration_from_text(text: str) -> float:
    """Sum every `pitch:duration` pair in the text (centiseconds) -> seconds."""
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
print(f"Target duration: {duration:.2f}s")

audio = model.generate(
    text=text,
    duration=duration,
    postprocess_output=False,
)

sf.write("out.wav", audio[0], 24000)
