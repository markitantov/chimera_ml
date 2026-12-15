"""Progress observes actual execution and successful artifact merges."""

from threading import Event

import pytest

from chimera_ml.inference import InferenceContext, InferencePipeline, InferenceProgress
from chimera_ml.inference.pipeline import InferenceGraphNode


class ProgressStep:
    def __init__(self, key, gate=None, fail=False):
        self.key = key
        self.gate = gate
        self.fail = fail

    def run(self, context):
        if self.gate is not None:
            assert self.gate.wait(timeout=5)

        if self.fail:
            raise RuntimeError("model failed")

        context.set_artifact(self.key, 42)
        return context


@pytest.mark.parametrize("parallel", [False, True])
def test_progress_observes_dependencies_and_preserves_results(tmp_path, parallel):
    gate = Event()
    snapshots = []
    pipeline = InferencePipeline(
        [
            InferenceGraphNode("one", ProgressStep("a", gate if parallel else None)),
            InferenceGraphNode("two", ProgressStep("b", gate if parallel else None), () if parallel else ("one",)),
            InferenceGraphNode("combine", ProgressStep("c"), ("one", "two")),
            InferenceGraphNode("write", ProgressStep("d"), ("combine",)),
        ],
        parallel_mode=parallel,
    )

    def observe(snapshot):
        snapshots.append(snapshot)
        if snapshot.active_steps == ("one", "two"):
            gate.set()

    ctx = InferenceContext(input_path=tmp_path / "input", work_dir=tmp_path, device="cpu", config={})
    result = pipeline.run(ctx, progress_callback=observe)
    expected = InferenceContext(input_path=ctx.input_path, work_dir=tmp_path, device="cpu", config={})
    assert result.artifacts == pipeline.run(expected).artifacts == dict.fromkeys("abcd", 42)
    assert snapshots[0] == InferenceProgress(4, 0, ())
    assert snapshots[-1] == InferenceProgress(4, 4, ())
    assert [item.completed for item in snapshots] == sorted(item.completed for item in snapshots)
    assert all(item.completed >= 2 for item in snapshots if "combine" in item.active_steps)
    assert all(item.completed == 3 for item in snapshots if "write" in item.active_steps)
    assert any(item.active_steps == ("one", "two") for item in snapshots) == parallel


@pytest.mark.parametrize("fail", [False, True])
def test_progress_errors_never_report_success(tmp_path, capsys, fail):
    pipeline = InferencePipeline(
        [
            InferenceGraphNode("first", ProgressStep("same")),
            InferenceGraphNode("second", ProgressStep("same", fail=fail)),
        ],
        parallel_mode=True,
    )
    snapshots = []

    def observe(snapshot):
        snapshots.append(snapshot)
        raise ValueError("observer failed")

    ctx = InferenceContext(input_path=tmp_path / "input", work_dir=tmp_path, device="cpu", config={})
    with pytest.raises(RuntimeError if fail else ValueError, match="model failed" if fail else "already written"):
        pipeline.run(ctx, progress_callback=observe)

    assert all(item.completed < item.total for item in snapshots)
    assert snapshots[-1].active_steps == ()
    assert "[inference] Inference progress observer failed" in capsys.readouterr().err
