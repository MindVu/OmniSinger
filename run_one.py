import re

import matplotlib
import numpy as np
import soundfile as sf
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from omnivoice import OmniVoice, plot_svt_refinement


def compute_duration_from_text(text: str) -> float:
    """Auto-compute the target audio duration (seconds) from the note/silence
    tags embedded in the input text.

    Each word or <silence> token is followed by `{pitch:duration_cs}`, e.g.
    `hold{68:144}` or `<silence>{0:28}`, where `duration_cs` is the tag's
    duration in centiseconds (1/100 s). A word may also carry a melisma —
    multiple comma-separated pitch:duration pairs in one tag, e.g.
    `baby{60:104,65:104}` — each pair contributing its own duration. This
    sums every pitch:duration pair anywhere in the text (voiced, silent,
    and multi-note alike) and converts the total to seconds.
    """
    matches = re.findall(r"-?\d+:(\d+)", text)
    if not matches:
        raise ValueError(
            "No {pitch:duration} tags found in text; cannot auto-compute duration."
        )
    total_centiseconds = sum(int(d) for d in matches)
    return total_centiseconds / 100.0


# ---------------------------------------------------------------------------
# Mel spectrogram before/after visualisation (NumPy + matplotlib only)
# ---------------------------------------------------------------------------


def _mel_power_spec(wav, sr, n_fft, hop, n_mels, fmax):
    """Power mel spectrogram, (n_mels, frames). NumPy only (HTK mel scale)."""
    wav = np.asarray(wav, dtype=np.float32)
    pad = n_fft // 2
    wav = np.pad(wav, (pad, pad), mode="reflect")
    n_frames = 1 + (len(wav) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(wav[idx] * np.hanning(n_fft + 1)[:-1], axis=1)) ** 2

    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = mel2hz(np.linspace(0, hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        lo, ce, hi = mel_pts[i], mel_pts[i + 1], mel_pts[i + 2]
        up = (bins - lo) / max(ce - lo, 1e-9)
        down = (hi - bins) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb @ spec.T


def _spans(mask, frame_rate_hz, offset_s=0.0):
    """Bool mask over token frames -> list of (start_s, end_s) spans."""
    spans, start = [], None
    for t, m in enumerate(mask):
        if m and start is None:
            start = t
        elif not m and start is not None:
            spans.append((start / frame_rate_hz + offset_s, t / frame_rate_hz + offset_s))
            start = None
    if start is not None:
        spans.append((start / frame_rate_hz + offset_s, len(mask) / frame_rate_hz + offset_s))
    return spans


def plot_mel_before_after(
    before, after, remasked_frames,
    sr=24000, frame_rate_hz=25.0, out_path="mel_before_after.png",
    n_fft=1024, hop=256, n_mels=80, fmax=12000.0,
    dynamic_range_db=70.0, diff_clip_db=12.0, contour_db=6.0,
    time_offset_s=0.0, title=None,
):
    """Before/after mel spectrograms + difference, highlighting what changed.

    Red spans  = token frames SVT re-masked and regenerated.
    Cyan lines = time-frequency regions where |after - before| > contour_db.
    time_offset_s = edge padding (s) added before token frame 0 by post-processing.
    """
    n = min(len(before), len(after))
    mel_b = _mel_power_spec(before[:n], sr, n_fft, hop, n_mels, fmax)
    mel_a = _mel_power_spec(after[:n], sr, n_fft, hop, n_mels, fmax)

    ref = max(mel_b.max(), mel_a.max(), 1e-10)  # shared reference -> comparable
    to_db = lambda m: np.maximum(10 * np.log10(np.maximum(m, 1e-10) / ref), -dynamic_range_db)
    db_b, db_a = to_db(mel_b), to_db(mel_a)
    diff = db_a - db_b

    n_frames = db_b.shape[1]
    dur = n_frames * hop / sr
    t_centers = (np.arange(n_frames) * hop + n_fft / 2) / sr
    extent = [0, dur, 0, n_mels]
    remasked = np.asarray(remasked_frames, dtype=bool)
    spans = _spans(remasked, frame_rate_hz, time_offset_s)

    # mean |diff| inside vs outside the re-masked frames (sanity check)
    tok_idx = np.clip(((t_centers - time_offset_s) * frame_rate_hz).astype(int), 0, len(remasked) - 1)
    inside = remasked[tok_idx] & (t_centers >= time_offset_s)
    stats = ""
    if inside.any() and (~inside).any():
        stats = (f"mean |Δ| re-masked: {np.abs(diff[:, inside]).mean():.2f} dB"
                 f"  |  elsewhere: {np.abs(diff[:, ~inside]).mean():.2f} dB")

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True, gridspec_kw={"hspace": 0.12})
    mel_kw = dict(origin="lower", aspect="auto", extent=extent,
                  vmin=-dynamic_range_db, vmax=0.0, cmap="magma")
    im0 = axes[0].imshow(db_b, **mel_kw)
    axes[1].imshow(db_a, **mel_kw)
    im2 = axes[2].imshow(diff, origin="lower", aspect="auto", extent=extent,
                         vmin=-diff_clip_db, vmax=diff_clip_db, cmap="coolwarm")
    axes[0].set_title("Before refinement")
    axes[1].set_title("After refinement")
    axes[2].set_title("Difference (after − before, dB)")

    changed = (np.abs(diff) > contour_db).astype(float)
    if changed.any():
        xs = (np.arange(n_frames) * hop + hop / 2) / sr
        ys = np.arange(n_mels) + 0.5
        for ax in axes[:2]:
            ax.contour(xs, ys, changed, levels=[0.5], colors="cyan", linewidths=0.7)

    for ax in axes:
        for s, e in spans:
            ax.axvspan(s, e, facecolor="red", alpha=0.18, edgecolor="red", linewidth=0.8)
        ax.set_ylabel(f"Mel bin ({n_mels})")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_xlim(0, dur)

    fig.colorbar(im0, ax=axes[:2], pad=0.01, label="dB (rel. peak)")
    fig.colorbar(im2, ax=axes[2], pad=0.01, label="Δ dB")
    fig.suptitle((title or "SVT refinement: mel spectrogram before vs. after")
                 + (f"\n{stats}" if stats else "")
                 + "   [red = re-masked frames, cyan = |Δ| > %.0f dB]" % contour_db,
                 fontsize=11)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

model = OmniVoice.from_pretrained(
    "./exp/omnivoice_finetune_fulldata/checkpoint-92500",
    device_map="cuda:0",
    dtype=torch.float16,
)

text = "[singing] <silence>{0:28} hold{68:144} me{67:33} close{65:73} and{63:50} hold{59:30} me{69:36} fast{68:114} <silence>{0:45} the{65:24} magic{63:92} spell{56:45} you{66:40} cast{63:110} <silence>{0:45}"

duration = compute_duration_from_text(text)
print(f"Auto-computed duration: {duration:.2f}s")

audio = model.generate(
    text=text,
    duration=duration,
    svt_refine=True,
    svt_checkpoint_path="../svt/checkpoints_svt_gtsinger/svt_step8000.pt",  # or your SVT ckpt path
    svt_pitch_distance_threshold=2.0,
    svt_refine_steps=32,  # now an UPPER BOUND; actual steps scale with #masked tokens
    svt_guidance_scale=1.0,                 # SVT gradient guidance on the refill; 0 = off, sweep 1-4
    postprocess_output=False,
)  # audio is a list of `np.ndarray` with shape (T,) at 24 kHz.

if model.pre_refinement_audios is not None:
    sf.write("out_before.wav", model.pre_refinement_audios[0], 24000)
    print("Saved pre-refinement audio to out_before.wav")

if model.svt_refine_diagnostics is not None:
    diag = model.svt_refine_diagnostics[0]  # None for long/chunked items
    if diag is not None:
        plot_svt_refinement(diag, out_path="diag.png")
        print("Saved SVT refinement diagnostic plot to diag.png")

        if model.pre_refinement_audios is not None:
            # Edge padding added by post-processing (assumed symmetric). If the
            # red spans look shifted relative to the cyan changes, set by hand.
            offset_s = max(0.0, len(audio[0]) / 24000 - diag.t_len / 25.0) / 2
            stats = plot_mel_before_after(
                model.pre_refinement_audios[0], audio[0],
                diag.remasked_frames.numpy(),
                sr=24000, frame_rate_hz=25.0,
                time_offset_s=offset_s,
                out_path="mel_before_after.png",
            )
            print("Saved mel before/after plot to mel_before_after.png", stats)

sf.write("out.wav", audio[0], 24000)
print("Saved post-refinement audio to out.wav")

