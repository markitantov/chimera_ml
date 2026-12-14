import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass
from threading import Event, Lock

from chimera_ml.inference.context import InferenceContext
from chimera_ml.inference.steps.base import BaseInferenceStep


def _prepare_nodes(nodes: list["InferenceGraphNode"]) -> dict[str, "InferenceGraphNode"]:
    # validates and indexes nodes
    known_ids = {node.node_id for node in nodes}
    if len(known_ids) != len(nodes):
        counts: dict[str, int] = {}
        for node in nodes:
            counts[node.node_id] = counts.get(node.node_id, 0) + 1

        duplicates = [step_id for step_id, count in counts.items() if count > 1]
        raise ValueError(
            "Inference step ids must be unique. "
            f"Duplicate node ids: {sorted(set(duplicates))}. "
            "If you reuse the same step name multiple times, set explicit 'id' values."
        )

    for node in nodes:
        if node.node_id in node.after:
            raise ValueError(f"Inference step '{node.node_id}' cannot depend on itself.")

        for dependency_id in node.after:
            if dependency_id not in known_ids:
                raise ValueError(f"Inference step '{node.node_id}' depends on unknown step '{dependency_id}'.")

    status: dict[str, int] = {node.node_id: 0 for node in nodes}
    node_map = {node.node_id: node for node in nodes}

    def _visit(node_id: str) -> None:
        if status[node_id] == 1:
            raise ValueError(f"Inference pipeline dependency cycle detected at step '{node_id}'.")

        if status[node_id] == 2:
            return

        status[node_id] = 1
        for dependency_id in node_map[node_id].after:
            _visit(dependency_id)

        status[node_id] = 2

    for node in nodes:
        _visit(node.node_id)

    return node_map


@dataclass(frozen=True)
class InferenceProgress:
    """Immutable snapshot of successfully merged and actively executing nodes."""

    total: int
    completed: int
    active_steps: tuple[str, ...]


class InferenceCancelledError(RuntimeError):
    """Inference stopped without committing its artifacts."""


@dataclass(frozen=True)
class InferenceGraphNode:
    """One inference step and the node identifiers it depends on.

    Attributes:
        node_id: Unique identifier used by after references.
        step: Object implementing run(ctx) -> ctx.
        after: Dependencies that must complete before this node runs.
    """

    node_id: str
    step: BaseInferenceStep
    after: tuple[str, ...] = ()


class InferencePipeline:
    """Execute inference steps as a validated sequential or parallel DAG.

    The constructor rejects duplicate IDs, self-dependencies, unknown
    dependencies, and cycles. run copies the initial artifact mapping into
    step contexts and merges only artifacts explicitly written by each step.
    In parallel mode, unordered writes to the same artifact are rejected.

    Attributes:
        nodes: Original graph nodes in configuration order.
        name: Human-readable pipeline name.
        parallel_mode: Whether explicit after dependencies control concurrency.
    """

    def __init__(
        self,
        nodes: list[InferenceGraphNode],
        *,
        name: str = "inference_pipeline",
        parallel_mode: bool = False,
    ) -> None:
        """Validate and initialize a pipeline.

        Args:
            nodes: Graph nodes with unique IDs and valid dependencies.
            name: Human-readable pipeline name.
            parallel_mode: Allow independent nodes to run concurrently and
                enforce artifact ownership rules.
        Raises:
            ValueError: If node IDs or dependencies are invalid.
        """
        self._node_map = _prepare_nodes(nodes)
        self.nodes = nodes
        self.name = name
        self.parallel_mode = parallel_mode
        self._dependency_cache: dict[tuple[str, str], bool] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._executor_lock = Lock()

    def run(
        self,
        ctx: InferenceContext,
        *,
        progress_callback: Callable[[InferenceProgress], None] | None = None,
        cancel_event: Event | None = None,
        retain_resources: bool = False,
    ) -> InferenceContext:
        """Run all nodes and update the supplied context's artifacts.

        Args:
            ctx: Initial context containing input, runtime, config, and seed
                artifacts.
            progress_callback: Optional serialized observer invoked from scheduler
                and worker threads. Keep it brief. Observer exceptions are reported to stderr.
            cancel_event: Optional signal to stop scheduling and let active steps finish.
            retain_resources: Keep opt-in step resources for another run. The caller
                must serialize runs and call close() before discarding the pipeline.
        Returns:
            The same context object with merged artifacts.
        Raises:
            ValueError: If dependencies cannot be resolved or parallel
                artifact writes conflict.
            InferenceCancelledError: If cancellation is requested before artifacts are committed.
        """

        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                for future in running:
                    future.cancel()

                # Preserve failures from active steps even after cancellation.
                for future in running:
                    if not future.cancelled():
                        error = future.exception()
                        if error is not None and not isinstance(error, InferenceCancelledError):
                            raise error

                raise InferenceCancelledError("Inference was cancelled.")

        running: dict[Future[InferenceContext], InferenceGraphNode] = {}
        check_cancelled()
        working_ctx = InferenceContext(
            input_path=ctx.input_path,
            work_dir=ctx.work_dir,
            device=ctx.device,
            config=ctx.config,
            artifacts=deepcopy(ctx.artifacts),
        )
        pending = {node.node_id: node for node in self.nodes}
        completed: set[str] = set()
        artifact_owners: dict[str, str] = {}

        if progress_callback is not None:
            progress_lock = Lock()
            active: set[str] = set()

            def publish() -> None:
                snapshot = InferenceProgress(
                    len(self.nodes), len(completed), tuple(key for key in self._node_map if key in active)
                )
                try:
                    progress_callback(snapshot)
                except Exception as exc:
                    print(f"[inference] Inference progress observer failed: {exc!r}", file=sys.stderr)

            publish()

        def run_node(node: InferenceGraphNode, step_ctx: InferenceContext) -> InferenceContext:
            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelledError("Inference was cancelled.")

            if progress_callback is None:
                return self._run_step(node.step, step_ctx, retain_resources)

            with progress_lock:
                active.add(node.node_id)
                publish()

            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise InferenceCancelledError("Inference was cancelled.")

                return self._run_step(node.step, step_ctx, retain_resources)
            finally:
                with progress_lock:
                    active.remove(node.node_id)
                    publish()

        with self._executor_lock:
            if retain_resources:
                if self._executor is None:
                    self._executor = ThreadPoolExecutor(max_workers=max(len(self.nodes), 1))

                executor = self._executor
                owns_executor = False
            else:
                executor = ThreadPoolExecutor(max_workers=max(len(self.nodes), 1))
                owns_executor = True

        try:
            while pending or running:
                check_cancelled()
                ready_ids = [
                    node_id
                    for node_id, node in pending.items()
                    if all(dependency_id in completed for dependency_id in node.after)
                ]

                for node_id in ready_ids:
                    check_cancelled()
                    node = pending.pop(node_id)
                    step_ctx = InferenceContext(
                        input_path=working_ctx.input_path,
                        work_dir=working_ctx.work_dir,
                        device=working_ctx.device,
                        config=working_ctx.config,
                        artifacts=deepcopy(working_ctx.artifacts),
                    )
                    print(f"[inference] Starting step '{node.node_id}' ({node.step.__class__.__name__})")

                    check_cancelled()
                    running[executor.submit(run_node, node, step_ctx)] = node

                if not running:
                    unresolved = {node.node_id: list(node.after) for node in pending.values()}
                    raise ValueError(
                        f"Inference pipeline has unresolved step dependencies or a dependency cycle: {unresolved}"
                    )

                # An optional Event cannot wake wait(). Check it while workers
                # are busy so queued futures can be cancelled before they start.
                completed_futures, _ = wait(
                    running, timeout=0.1 if cancel_event is not None else None, return_when=FIRST_COMPLETED
                )
                for future in completed_futures:
                    check_cancelled()
                    node = running.pop(future)
                    step_ctx = future.result()
                    self._merge_step_result(
                        target=working_ctx,
                        source=step_ctx,
                        node=node,
                        artifact_owners=artifact_owners,
                    )

                    if progress_callback is None:
                        completed.add(node.node_id)
                    else:
                        with progress_lock:
                            completed.add(node.node_id)
                            publish()

        finally:
            if running:
                wait(running)

            if owns_executor:
                executor.shutdown(wait=True)

        check_cancelled()

        ctx.artifacts = working_ctx.artifacts
        return ctx

    @staticmethod
    def _run_step(step: BaseInferenceStep, ctx: InferenceContext, retain_resources: bool) -> InferenceContext:
        release = None if retain_resources else getattr(step, "release_resources", None)
        try:
            result = step.run(ctx)
        except BaseException:
            if release is not None:
                try:
                    release()
                except Exception as exc:
                    print(f"[inference] Inference resource cleanup failed after step error: {exc!r}", file=sys.stderr)

            raise

        if release is not None:
            release()

        return result

    def close(self) -> None:
        """Release retained resources once all runs have finished."""
        with self._executor_lock:
            executor = self._executor
            self._executor = None

        if executor is not None:
            executor.shutdown(wait=True)

        errors: list[Exception] = []
        for node in reversed(self.nodes):
            release = getattr(node.step, "release_resources", None)
            if release is not None:
                try:
                    release()
                except Exception as exc:
                    errors.append(exc)

        if errors:
            raise ExceptionGroup("Inference resource cleanup failed", errors)

    def _merge_step_result(
        self,
        *,
        target: InferenceContext,
        source: InferenceContext,
        node: InferenceGraphNode,
        artifact_owners: dict[str, str],
    ) -> None:
        for key in source.written_artifact_keys:
            owner = artifact_owners.get(key)
            if (
                self.parallel_mode
                and owner is not None
                and owner != node.node_id
                and not self._depends_on_node(node.node_id, owner)
            ):
                raise ValueError(
                    f"Artifact '{key}' was already written by step '{owner}' and "
                    f"cannot be overwritten by '{node.node_id}'."
                )

            target.set_artifact(key, source.artifacts[key])
            artifact_owners[key] = node.node_id

    def _depends_on_node(self, node_id: str, dependency_id: str) -> bool:
        key = (node_id, dependency_id)
        if key in self._dependency_cache:
            return self._dependency_cache[key]

        if node_id == dependency_id:
            self._dependency_cache[key] = True
            return True

        node = self._node_map[node_id]
        result = any(self._depends_on_node(parent_id, dependency_id) for parent_id in node.after)
        self._dependency_cache[key] = result
        return result
