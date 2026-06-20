# ToyBench

Code accompanying the paper *ToyBench: Per-Distribution Evaluations for Sparse Autoencoders*.

ToyBench is a synthetic benchmark for sparse autoencoders (SAEs). It constructs a family of
stylized feature distributions, trains a small autoencoder to compress each into a
low-dimensional embedding (a toy model of an LLM residual stream), and measures how well
different SAE architectures recover the underlying features. Because the ground-truth features
are known by construction, ToyBench reports *per-distribution* diagnostics (F1, MCC, R², …) that
isolate failure modes invisible to aggregate metrics.

The benchmark is built on the [occhio](https://github.com/OliverSieweke/occhio) library.

## Installation and Setup

```bash
git clone http://github.com/kaushikreddyxyz/toybench.git
cd toy toybench
uv sync
source .venv/bin/activate
```

Requires Python ≥ 3.10 (developed on 3.12). This installs `occhio` and the other dependencies.

## Data & models
The generated distributions and the trained autoencoders are published on the Hugging Face Hub:

- Distributions — <https://huggingface.co/datasets/kaushikreddyxyz/toybench-distributions>
- Autoencoders — <https://huggingface.co/kaushikreddyxyz/toybench-models>

The scripts in `dataset/` regenerate and (re)upload both.

## Layout

```
benchmark/      the SAE benchmark module — distribution set, SAE configurations, evaluation loop
dataset/        build the feature distributions, train the autoencoders, inspect/validate, upload to HF
experiments/    experiments reported in the paper
  distributions/    per-distribution definitions and analyses
  sae_training/     autoencoder / SAE training and trained-vs-constructed studies
  benchmark/        SAE sweeps across the distributions and their analysis
  figures/          scripts that render the paper's figures from result tables
misc/           exploratory experiments not part of the paper (see misc/README.md)
```

All scripts use the `# %%` cell format — run them cell-by-cell in an editor (VS Code, Jupyter) or
as plain Python files.

## Reproducing

At a high level: generate the distributions and train the autoencoders (`dataset/`), run the SAE
benchmark (`benchmark/` together with `experiments/benchmark/`), then analyse and plot the results
(`experiments/`). See the paper for full experimental details. Correspondence to: `kaushikreddyxyz@gmail.com`
or `niclas@kupper.co`.
