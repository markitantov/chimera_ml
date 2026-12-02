"""Isolate reference model loading from Transformers' process-global patches.

Chimera schedules the DAG. Each concurrent feature step runs in one child process;
this module neither schedules dependencies nor changes model computations.
"""

import copy
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from chimera_ml.inference import InferenceContext


def run_in_subprocess(step: Any, ctx: InferenceContext) -> InferenceContext:
    """Run one trusted local step without sharing third-party initialization state."""
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ambivalence_recognition_", dir=ctx.work_dir) as directory:
        input_path = Path(directory) / "input.pkl"
        output_path = Path(directory) / "output.pkl"
        # Files contain only this process's context, never user-supplied pickle data.
        with input_path.open("wb") as stream:
            pickle.dump((step, ctx), stream)

        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "ambivalence_recognition.inference.feature_worker",
                str(input_path),
                str(output_path),
            ],
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.stderr:
            print(completed.stderr, file=sys.stderr, end="")

        if completed.returncode:
            raise RuntimeError(f"{type(step).__name__} failed in its isolated process: {completed.stderr.strip()}")

        with output_path.open("rb") as stream:
            result = pickle.load(stream)

        for key, value in result.items():
            ctx.set_artifact(key, value)

    return ctx


if __name__ == "__main__":
    with Path(sys.argv[1]).open("rb") as stream:
        step, context = pickle.load(stream)

    context.config = copy.deepcopy(context.config)
    context.config.setdefault("pipeline", {})["parallel"] = False
    context = step.run(context)
    with Path(sys.argv[2]).open("wb") as stream:
        pickle.dump({key: context.artifacts[key] for key in context.written_artifact_keys}, stream)
