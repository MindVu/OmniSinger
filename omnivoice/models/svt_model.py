"""
Portable copy of the SVT (Singing Voice Transcription) model for use
within the OmniVoice package.

This is a self-contained copy of the core SVT architecture from
``svt/model.py`` and its config from ``svt/config.py``, so that
OmniVoice's training pipeline can load a frozen SVT checkpoint without
depending on the separate ``svt/`` directory or fragile sys.path hacks.

Architecture: encoder-only Transformer (4 layers, 512 hidden, 8 heads)
with an 8-codebook input projection for HiggsAudioV2 acoustic tokens
and a per-frame 128-class MIDI pitch classifier.
"""
import math
import re
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SVTModelConfig:
    """Mirror of svt/config.py's ModelConfig, kept in sync manually."""
    num_codebooks: int = 8
    codebook_size: int = 1024
    codebook_embed_dim: int = 64
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    ffn_dim: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 20000
    num_pitch_classes: int = 128
    smooth_kernel_size: int = 5


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 20000):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class AcousticInputProjection(nn.Module):
    """
    Embeds each of the `num_codebooks` discrete code streams per frame,
    concatenates along the channel axis, and projects to `hidden_dim`.
    Input:  (B, T, num_codebooks) long tensor of code indices in [0, codebook_size)
    Output: (B, T, hidden_dim)
    """
    def __init__(self, cfg: SVTModelConfig):
        super().__init__()
        self.num_codebooks = cfg.num_codebooks
        self.embeddings = nn.ModuleList([
            nn.Embedding(cfg.codebook_size, cfg.codebook_embed_dim)
            for _ in range(cfg.num_codebooks)
        ])
        self.proj = nn.Linear(cfg.num_codebooks * cfg.codebook_embed_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, acoustic_tokens: torch.Tensor) -> torch.Tensor:
        assert acoustic_tokens.size(-1) == self.num_codebooks, (
            f"expected {self.num_codebooks} codebooks, got {acoustic_tokens.size(-1)}"
        )
        embedded = [
            emb(acoustic_tokens[..., i]) for i, emb in enumerate(self.embeddings)
        ]
        concat = torch.cat(embedded, dim=-1)
        return self.norm(self.proj(concat))


class TemporalSmoothConv(nn.Module):
    """
    Residual 1D conv over the time axis: y = x + GELU(Conv1d(x)), normed.
    """
    def __init__(self, hidden_dim: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        # x: (B, T, hidden_dim)
        # padding_mask: (B, T) bool, True = valid frame (optional)
        residual = x
        if padding_mask is not None:
            x = x * padding_mask.unsqueeze(-1)
        x_t = x.transpose(1, 2)       # (B, hidden_dim, T)
        x_t = self.act(self.conv(x_t))
        x_t = x_t.transpose(1, 2)     # (B, T, hidden_dim)
        return self.norm(residual + x_t)


class SVTModel(nn.Module):
    """
    Encoder-only Transformer for Singing Voice Transcription.
    Takes HiggsAudioV2 acoustic tokens (B, T, 8) and predicts per-frame
    MIDI pitch logits (B, T, 128) + onset/offset logits (B, T).
    """
    def __init__(self, cfg: SVTModelConfig):
        super().__init__()
        self.cfg = cfg
        self.input_proj = AcousticInputProjection(cfg)
        self.pos_enc = PositionalEncoding(cfg.hidden_dim, cfg.max_seq_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.ffn_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
        self.temporal_smooth = TemporalSmoothConv(cfg.hidden_dim, kernel_size=cfg.smooth_kernel_size)
        # Shared head: [pitch_classes | onset | offset]
        self._num_pitch = cfg.num_pitch_classes
        self.head = nn.Linear(cfg.hidden_dim, cfg.num_pitch_classes + 2)

    def forward(self, acoustic_tokens: torch.Tensor, key_padding_mask: torch.Tensor = None):
        """
        acoustic_tokens: (B, T, num_codebooks) long
        key_padding_mask: (B, T) bool, True at PAD positions (optional)
        Returns:
            pitch_logits:  (B, T, num_pitch_classes)
            onset_logits:  (B, T)
            offset_logits: (B, T)
        """
        x = self.input_proj(acoustic_tokens)
        x = self.pos_enc(x)
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        # key_padding_mask: True=PAD; TemporalSmoothConv wants True=valid
        valid_mask = ~key_padding_mask if key_padding_mask is not None else None
        x = self.temporal_smooth(x, padding_mask=valid_mask)
        out = self.head(x)                                        # (B, T, 130)
        pitch_logits = out[..., :self._num_pitch]                 # (B, T, 128)
        onset_logits = out[..., self._num_pitch]                  # (B, T)
        offset_logits = out[..., self._num_pitch + 1]             # (B, T)
        return pitch_logits, onset_logits, offset_logits


_TAG_RE = re.compile(r"\{([^}]+)\}")
_FRAME_RATE_HZ = 25.0


def parse_midi_targets_from_text(
    text: str,
    num_audio_frames: int,
    frame_rate_hz: float = _FRAME_RATE_HZ,
) -> torch.Tensor:
    """Parse ``{pitch:dur,...}`` tags from a ``[singing]`` text prompt and
    build a frame-level MIDI pitch target tensor.

    Args:
        text: The full text including ``[singing]`` prefix and inline tags.
        num_audio_frames: Number of acoustic token frames (T) in this sample.
            The returned tensor will be exactly this length.
        frame_rate_hz: Frame rate of the acoustic tokenizer.

    Returns:
        (T,) long tensor of MIDI pitch class IDs (0 = unvoiced/silence,
        1–127 = MIDI pitch). Frames beyond the last note default to 0.
    """
    targets = torch.zeros(num_audio_frames, dtype=torch.long)
    if "[singing]" not in text:
        return targets

    current_time = 0.0
    for match in _TAG_RE.finditer(text):
        pairs = match.group(1).split(",")
        for pair in pairs:
            parts = pair.strip().split(":")
            if len(parts) != 2:
                continue
            try:
                pitch = int(parts[0])
                dur_cs = int(parts[1])
            except ValueError:
                continue
            dur_sec = dur_cs / 100.0
            start_frame = int(round(current_time * frame_rate_hz))
            end_frame = int(round((current_time + dur_sec) * frame_rate_hz))
            start_frame = max(0, min(start_frame, num_audio_frames))
            end_frame = max(start_frame, min(end_frame, num_audio_frames))
            if pitch > 0:
                targets[start_frame:end_frame] = pitch
            current_time += dur_sec
    return targets

