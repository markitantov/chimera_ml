"""Reproduce the example Whisper calls on CPU and Apple MPS without running fusion."""

import argparse
import platform
import sys
import traceback
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch


def main() -> int:
    """Run each requested example and device and keep full exception traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path, help="Local speech recording or video that reproduced the issue.")
    parser.add_argument("--device", choices=("cpu", "mps", "both"), default="both")
    parser.add_argument("--inspect", action="store_true", help="Repeat with token ID and raw-logit diagnostics.")
    parser.add_argument("--attention", choices=("default", "eager", "sdpa"), default="default")
    args = parser.parse_args()
    if not args.media.is_file():
        parser.error(f"Media file not found: {args.media}")

    print(f"OS={platform.platform()} macOS={platform.mac_ver()[0]} arch={platform.machine()}", flush=True)
    print(f"Python={sys.version}", flush=True)
    for package in ("torch", "transformers", "tokenizers"):
        print(f"{package}={version(package)}", flush=True)

    mps_available = torch.backends.mps.is_available()
    print(f"MPS built={torch.backends.mps.is_built()} available={mps_available}", flush=True)
    if args.device != "cpu" and not mps_available:
        parser.error("MPS unavailable. Run on Apple Silicon or pass --device cpu for the CPU control.")

    from affective_states_recognition.inference import preprocessing as affective
    from ambivalence_recognition.inference import preprocessing as ambivalence
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    from chimera_ml.inference import InferenceContext

    model_name = "openai/whisper-large-v3-turbo"
    devices = ("cpu", "mps") if args.device == "both" else (args.device,)
    failures = 0
    for device in devices:
        for variant in ("affective-audio", "affective-segments", "ambivalence-audio"):
            if variant == "affective-audio":
                step = affective.TranscribeAudioStep(model_name=model_name)
            elif variant == "affective-segments":
                step = affective.TranscribeSegmentsStep(model_name=model_name, respect_vad=False)
            else:
                step = ambivalence.TranscribeAudioStep()

            print(f"\n{device} {variant}: {step!r}", flush=True)
            try:
                with TemporaryDirectory(prefix="whisper-mps-") as directory, ExitStack() as cleanup:
                    ctx = InferenceContext(
                        input_path=args.media.resolve(), work_dir=Path(directory), device=device, config={}
                    )
                    decoder = ambivalence if variant == "ambivalence-audio" else affective
                    ctx = decoder.ExtractAudioStep().run(ctx)
                    waveform = ctx.artifacts["audio_waveform"]
                    sample_rate = ctx.artifacts["audio_sample_rate"]
                    if not torch.any(waveform):
                        raise ValueError("Choose a recording with a non-silent audio track.")

                    # The diagnostic supplies one short interval and keeps the full waveform.
                    # This exercises both calls without running VAD or building a video DAG.
                    end = min(waveform.numel(), 3 * sample_rate)
                    ctx.set_artifact("segments", [{"start": 0, "end": end}])
                    ctx.set_artifact(SEGMENTS, (Segment("probe", 0, end / sample_rate, 0, 0),))
                    if args.inspect or args.attention != "default":
                        pipe = step._load_pipeline(device)
                        model = pipe.model
                        if args.attention != "default":
                            model.set_attn_implementation(args.attention)

                        print(f"Attention={model.config._attn_implementation} dtype={model.dtype}", flush=True)

                    if args.inspect:
                        generate = model.generate
                        nan_count = inf_count = 0

                        def inspect_logits(_model, _inputs, output):
                            nonlocal nan_count, inf_count
                            logits = output.logits.detach()
                            nan_count += int(logits.isnan().sum().cpu())
                            inf_count += int(logits.isinf().sum().cpu())

                        def inspect_generate(*inputs, generate=generate, pipe=pipe, model=model, **options):
                            nonlocal nan_count, inf_count
                            nan_count = inf_count = 0
                            try:
                                output = generate(*inputs, **options)
                                ids = getattr(output, "sequences", output)
                                if isinstance(ids, torch.Tensor) and ids.numel():
                                    ids = ids.detach().cpu()
                                    print(
                                        f"IDs dtype={ids.dtype} shape={tuple(ids.shape)} "
                                        f"range=[{ids.min().item()}, {ids.max().item()}] "
                                        f"tokenizer_size={len(pipe.tokenizer)} model_vocab={model.config.vocab_size}",
                                        flush=True,
                                    )

                                return output
                            finally:
                                print(f"Raw forward logits: NaN={nan_count}, Inf={inf_count}", flush=True)

                        cleanup.callback(model.register_forward_hook(inspect_logits).remove)
                        cleanup.enter_context(patch.object(model, "generate", inspect_generate))

                    ctx = step.run(ctx)
                    print(f"Full transcript: {ctx.artifacts['transcription']!r}", flush=True)
                    if variant == "affective-segments":
                        print(f"Segment transcript: {ctx.artifacts['segments'][0]['text']!r}", flush=True)
                    elif variant == "ambivalence-audio":
                        print(
                            f"Segment transcript: {ctx.artifacts['ambivalence_recognition_segment_text']!r}", flush=True
                        )
            except Exception:
                failures += 1
                traceback.print_exc()
            finally:
                step.release_resources()

    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
