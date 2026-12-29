"""Trajectory sensitivity estimation, Section V-A."""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .query_response import DTState

# plan(mean_traj (..., J, T_f + 1, 2), box (..., J, 3)) -> plans (..., N, T_f, 2)
Planner = Callable[[Tensor, Tensor], Tensor]


class SensitivityEstimator(nn.Module):
    """Q_psi of Section V-A.

    Maps every tracked obstacle's prior state, its staleness and the prior fleet
    belief to a non-negative fleet sensitivity in one batched forward pass. The
    fleet belief enters as the mean of the per-obstacle embeddings, so the
    output does not depend on the order in which obstacles are tracked.
    """

    def __init__(self, horizon: int = 12, num_modes: int = 6, dim_latent: int = 32,
                 dim_hidden: int = 128, position_scale: float = 10.0,
                 staleness_scale: float = 10.0):
        super().__init__()
        self.position_scale = position_scale
        self.staleness_scale = staleness_scale
        dim_in = 2 + (horizon + 1) * num_modes * 2 + num_modes + 4 + dim_latent + 1
        self.embed = nn.Sequential(
            nn.Linear(dim_in, dim_hidden), nn.GELU(), nn.Linear(dim_hidden, dim_hidden), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(2 * dim_hidden, dim_hidden), nn.GELU(), nn.Linear(dim_hidden, 1)
        )

    def forward(self, prior: DTState, staleness: Tensor) -> Tensor:
        """Predicted sensitivity of all J obstacles in ``prior``, shape (J,)."""
        fleet_center = prior.center.mean(dim=0, keepdim=True)
        heading, size = prior.box[:, :1], prior.box[:, 1:]
        features = torch.cat(
            [
                (prior.center - fleet_center) / self.position_scale,
                (prior.traj - prior.center[:, None, None]).flatten(1) / self.position_scale,
                prior.prob,
                torch.cos(heading),
                torch.sin(heading),
                size / self.position_scale,
                prior.latent,
                staleness[:, None] / self.staleness_scale,
            ],
            dim=1,
        )
        embedding = self.embed(features)
        fleet_belief = embedding.mean(dim=0, keepdim=True).expand_as(embedding)
        return F.softplus(self.head(torch.cat([embedding, fleet_belief], dim=1))).squeeze(1)


def sensitivity_loss(predicted: Tensor, target: Tensor) -> Tensor:
    """L_Q of Section V-A: mean squared error against the offline target."""
    return (predicted - target).square().mean()


def fleet_sensitivity(planner: Planner, state: DTState) -> Tensor:
    """Offline target alpha_{j,t} (Section V-A) from counterfactual plans.

    Each counterfactual fixes obstacle j to its candidate p and keeps every
    other obstacle at its mean trajectory. Only offline training calls this
    function. Online scheduling uses ``SensitivityEstimator`` instead.
    """
    mean_traj = state.mean_traj()
    num_obstacles, num_modes = state.prob.shape
    nominal = planner(mean_traj, state.box)
    counterfactual = mean_traj.expand(num_obstacles, num_modes, *mean_traj.shape).clone()
    obstacle = torch.arange(num_obstacles)
    counterfactual[obstacle, :, obstacle] = state.traj.transpose(1, 2)
    box = state.box.expand(num_obstacles, num_modes, *state.box.shape)
    deviation = (planner(counterfactual, box) - nominal).square().sum(dim=(-3, -2, -1))
    return (state.prob * deviation).sum(dim=1)
