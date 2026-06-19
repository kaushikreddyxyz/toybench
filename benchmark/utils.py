"""Helpers for loading benchmark toy models from Hugging Face."""

import torch

from occhio import ToyModel
from occhio.autoencoders.hugging_face import HuggingFaceAutoEncoder
from occhio.benchmark.configs import (
    OCCHIO_HF_DISTRIBUTIONS_REPO,
    OCCHIO_HF_MODELS_REPO,
    BenchmarkDistributionName,
)
from occhio.distributions.hugging_face import HuggingFaceDistribution


def toy_model_from_benchmark(
    name: BenchmarkDistributionName,
    revision: str | None = None,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
):
    """Build a ToyModel for a benchmark distribution from the published HF repos.

    Pairs the distribution's samples with its trained autoencoder weights. The
    ``revision`` is shared across both downloads, so it assumes the distribution
    and model repos use the same revision/layout convention.
    """
    return ToyModel(
        distribution=HuggingFaceDistribution(
            repo_id=OCCHIO_HF_DISTRIBUTIONS_REPO,
            filename=f"{name}/samples/samples.safetensors",
            revision=revision,
            device=device,
            generator=generator,
        ),
        ae=HuggingFaceAutoEncoder(
            repo_id=OCCHIO_HF_MODELS_REPO,
            filename=f"{name}/weights/weights.safetensors",
            revision=revision,
            device=device,
        ),
        device=device,
    )
