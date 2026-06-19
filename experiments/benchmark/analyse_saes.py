"""Analyse the SAE benchmark sweep for a given feature distribution.

Loads a precomputed model grid of sparse autoencoders trained across a range of
hyperparameters, evaluates them, and produces the benchmark plots and metric
tables (classification metrics, sparsity/core metrics, F1 vs L0, feature
similarity, and per-feature F1 distributions).
"""

# %%
from pathlib import Path
from experiments.sae_training.utils import name_sae_evaluation
from occhio import ModelGrid
from occhio.visualization_2 import (
    plot_sae_f1_vs_l0,
    plot_sae_sparsity_metrics_table,
    plot_sae_core_metrics_table,
    plot_sae_metrics_summary,
    plot_sae_feature_similarity,
    plot_sae_per_feature_f1,
    plot_sae_per_feature_f1_distribution,
)
from occhio.visualization_2.plots.experimental.sae_classification_metric import (
    plot_sae_classification_metrics,
)

# %%
NAME = "uniform"
N_HIDDEN = 64
N_FEATURES = [500]
SAE_LABELS = [
    "Std_0.1",
    "Std_0.2",
    "Std_0.3",
    "Std_0.4",
    "Std_0.5",
    "Std_0.6",
    "Std_0.7",
    "Std_0.8",
    "Std_0.9",
    "Std_1",
]

# %%
name_sae_evaluation(
    NAME,
    n_hidden=N_HIDDEN,
    n_features=N_FEATURES,
    sae_labels=SAE_LABELS,
)

# %%
grid = ModelGrid.load(
    Path("grids")
    / name_sae_evaluation(
        NAME,
        n_hidden=N_HIDDEN,
        n_features=N_FEATURES,
        sae_labels=SAE_LABELS,
    )
)

# %%
grid.evaluate_saes()

# %%
plot_sae_classification_metrics(grid, slider_axes=(1,), height=1000)

# %%
plot_sae_core_metrics_table(grid, slider_axes=(1,))

# %%
plot_sae_sparsity_metrics_table(grid, slider_axes=(1,))

# %%
plot_sae_f1_vs_l0(grid, slider_axes=(1,))

# %%
plot_sae_metrics_summary(grid, slider_axes=(1,), height=800)

# %%
plot_sae_feature_similarity(grid)

# %%
plot_sae_per_feature_f1(grid)

# %%
plot_sae_per_feature_f1_distribution(grid)
