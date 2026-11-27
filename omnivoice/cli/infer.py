"""Single-item inference CLI for OmniVoice.

Generates audio from a single text input using auto voice or voice design.

Usage:
    # Voice design
    omnivoice-infer --model mindvu/OmniSinger \
        --text "[singing] <silence>{0:28} hold{68:144} ..." \
        --instruct "female" --duration 8.85 --output out.wav

    # Auto voice
    omnivoice-infer --model mindvu/OmniSinger \
        --text "[singing] <silence>{0:28} hold{68:144} ..." \
        --duration 8.85 --output out.wav

    # With SVT pitch refinement (saves before/after audio + diagnostic plot)
    omnivoice-infer --model mindvu/OmniSinger \
        --text "[singing] <silence>{0:28} hold{68:144} ..." \
        --duration 8.85 --output out.wav \
        --svt_refine True --svt_checkpoint ../svt/checkpoints_svt_gtsinger/svt_step8000.pt
"""

import argparse
import logging
import os

import torch

import soundfile as sf

from omnivoice.models.omnivoice import OmniVoice, plot_svt_refinement
from omnivoice.utils.common import get_best_device, str2bool


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OmniVoice single-item inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="k2-fsa/OmniVoice",
        help="Model checkpoint path or HuggingFace repo id.",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text to synthesize.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output WAV file path.",
    )
    # Voice cloning
    parser.add_argument(
        "--ref_audio",
        type=str,
        default=None,
        help="Reference audio file path for voice cloning.",
    )
    parser.add_argument(
        "--ref_text",
        type=str,
        default=None,
        help="Reference text describing the reference audio.",
    )
    # Voice design
    parser.add_argument(
        "--instruct",
        type=str,
        default=None,
        help="Style instruction for voice design mode.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language name (e.g. 'English') or code (e.g. 'en').",
    )
    # Generation parameters
    parser.add_argument("--num_step", type=int, default=32)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Fixed output duration in seconds. If set, overrides the "
        "model's duration estimation. The speed factor is automatically "
        "adjusted to match while preserving language-aware pacing.",
    )
    parser.add_argument("--t_shift", type=float, default=0.1)
    parser.add_argument("--denoise", type=str2bool, default=True)
    parser.add_argument(
        "--postprocess_output",
        type=str2bool,
        default=True,
    )
    parser.add_argument("--layer_penalty_factor", type=float, default=5.0)
    parser.add_argument("--position_temperature", type=float, default=5.0)
    parser.add_argument("--class_temperature", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use for inference. Auto-detected if not specified.",
    )
    # SVT pitch refinement
    parser.add_argument(
        "--svt_refine",
        type=str2bool,
        default=False,
        help="Enable SVT-guided pitch refinement after decoding.",
    )
    parser.add_argument(
        "--svt_checkpoint",
        type=str,
        default="",
        help="Path to frozen SVT checkpoint for pitch refinement.",
    )
    parser.add_argument(
        "--svt_pitch_distance_threshold",
        type=float,
        default=2.0,
        help="Pitch distance threshold (semitones) above which frames are re-masked.",
    )
    parser.add_argument(
        "--svt_refine_steps",
        type=int,
        default=4,
        help="Number of scheduled sub-steps used to refill re-masked frames.",
    )
    return parser


def main():
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(format=formatter, level=logging.INFO, force=True)

    args = get_parser().parse_args()

    device = args.device or get_best_device()
    logging.info(f"Loading model from {args.model} on {device} ...")
    model = OmniVoice.from_pretrained(
        args.model, device_map=device, dtype=torch.float16
    )

    logging.info(f"Generating audio for: {args.text[:80]}...")
    audios = model.generate(
        text=args.text,
        language=args.language,
        ref_audio=args.ref_audio,
        ref_text=args.ref_text,
        instruct=args.instruct,
        duration=args.duration,
        num_step=args.num_step,
        guidance_scale=args.guidance_scale,
        speed=args.speed,
        t_shift=args.t_shift,
        denoise=args.denoise,
        postprocess_output=args.postprocess_output,
        layer_penalty_factor=args.layer_penalty_factor,
        position_temperature=args.position_temperature,
        class_temperature=args.class_temperature,
        svt_refine=args.svt_refine,
        svt_checkpoint_path=args.svt_checkpoint,
        svt_pitch_distance_threshold=args.svt_pitch_distance_threshold,
        svt_refine_steps=args.svt_refine_steps,
    )

    # Save output(s)
    base, ext = os.path.splitext(args.output)

    if model.pre_refinement_audios is not None:
        # SVT refinement was used — save both before and after
        before_path = f"{base}_before{ext}"
        after_path = args.output

        sf.write(before_path, model.pre_refinement_audios[0], model.sampling_rate)
        sf.write(after_path, audios[0], model.sampling_rate)

        logging.info(f"Saved pre-refinement audio to {before_path}")
        logging.info(f"Saved post-refinement audio to {after_path}")

        # Save diagnostic plot
        if model.svt_refine_diagnostics:
            plot_path = f"{base}_svt_refinement.png"
            plot_svt_refinement(
                model.svt_refine_diagnostics[0],
                out_path=plot_path,
            )
    else:
        sf.write(args.output, audios[0], model.sampling_rate)
        logging.info(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
