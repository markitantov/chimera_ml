from typing import Protocol

from chimera_ml.inference.context import InferenceContext


class BaseInferenceStep(Protocol):
    """Protocol implemented by every inference step.

    A step receives an InferenceContext, may read existing artifacts, and
    returns the context after adding or updating artifacts. Steps should keep
    configuration in the object instance and avoid hidden global state.
    Steps with reusable resources may optionally implement an idempotent
    release_resources() method that leaves returned artifacts usable.
    """

    def run(self, ctx: InferenceContext) -> InferenceContext: ...
