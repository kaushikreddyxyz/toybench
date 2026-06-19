"""Explore phase-change behavior in toy models by sweeping feature density and
importance decay, then visualize the resulting phase diagram."""

# %%
import torch
from torch import Generator
from occhio import ToyModel
from occhio.model_grid import ModelGrid, Axis
from occhio.autoencoder import TiedLinearRelu
from occhio.distributions import CorrelatedPairs, HierarchicalPairs, SparseUniform
from occhio.visualization.phase_change import plot_phase_change
from occhio.visualization.export import export_figure

# %%
generator = torch.Generator("cpu").manual_seed(42)

# %%
N_FEATURES = 6
N_HIDDEN = 2
P_INDIVIDUAL = 1
P_FOLLOW = 1
DATA = "correlated_pairs"
EXPERIMENT_SIZE = 20

# %%
densities = torch.logspace(0, -2, EXPERIMENT_SIZE)
importances = torch.logspace(-1, 1, EXPERIMENT_SIZE)

# %%
def create_model(params):
    device = "mps"
    generator = Generator(device=device).manual_seed(42)

    return ToyModel(
        distribution=SparseUniform(
            N_FEATURES,
            p_active=params["Density"],
            # p_individual=P_INDIVIDUAL,
            generator=generator,
            device=device,
        ),
        ae=TiedLinearRelu(N_FEATURES, N_HIDDEN, generator=generator, device=device),
        importances=params["Importance Decay"] ** torch.arange(N_FEATURES),
    )


model_grid = ModelGrid(
    create_model,
    axes=[
        Axis("Importance Decay", importances),
        Axis("Density", densities),
    ],
)

# %%
model_grid.fit(n_epochs=100)

# %%
fig = plot_phase_change(model_grid, tracked_feature=0)
fig.show()

# %%
export_figure(
    fig,
    {"data": DATA, "p_individual": P_INDIVIDUAL},
    # {"data": DATA, "p_follow": P_FOLLOW},
    subdir="phase-changes",
)
