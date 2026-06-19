"""Public API for the ToyBench SAE benchmark.

This package surfaces the benchmark used to produce the paper's per-distribution
results. The canonical implementation ships with the ``occhio`` library; the
sibling modules here (``configs``, ``utils``, ``_evaluate``) mirror that module
so the exact distribution set, SAE configurations and evaluation loop can be
inspected alongside the experiments in this repository.
"""

from occhio.benchmark._evaluate import EvaluationResult, evaluate

__all__ = [
    "EvaluationResult",
    "evaluate",
]
