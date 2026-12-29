"""Query-response DT state synchronization, Sections III-B and V-B.

One round on obstacle j runs

    s_{j,t-1}  --advance_state-->  s'_{j,t-1}  --refresh-->  s_{j,t}

where the refresh fuses the response of a queried vehicle. Without a valid
response the DT keeps the advanced prior s'_{j,t-1}, the second case of
the state update in Section III-B. All tensors carry a leading batch dimension over obstacles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn


@dataclass
class DTState:
    """Five-tuple state s_{j,t} of a batch of B obstacles in the world frame."""

    center: Tensor  # (B, 2)
    traj: Tensor  # (B, T_f + 1, P, 2)
    prob: Tensor  # (B, P)
    box: Tensor  # (B, 3): heading, length, width
    latent: Tensor  # (B, D_v)

    def select(self, index) -> "DTState":
        """States of the given obstacles."""
        return DTState(*(getattr(self, field.name)[index] for field in fields(self)))

    def replace_at(self, index, new: "DTState") -> "DTState":
        """Copy of the batch with the given obstacles overwritten by ``new``."""
        merged = []
        for field in fields(self):
            value = getattr(self, field.name).clone()
            value[index] = getattr(new, field.name)
            merged.append(value)
        return DTState(*merged)

    def mean_traj(self) -> Tensor:
        """Posterior-mean trajectory, shape (B, T_f + 1, 2)."""
        return (self.prob[:, None, :, None] * self.traj).sum(dim=2)


def advance_state(state: DTState) -> DTState:
    """One-step simulation s_{j,t-1} -> s'_{j,t-1}.

    [Y']_{k,p} = [Y]_{min(k+1, T_f), p}, and the center is the
    probability-weighted step-0 position. The rest of the state is retained.
    """
    traj = torch.cat([state.traj[:, 1:], state.traj[:, -1:]], dim=1)
    center = (state.prob[..., None] * traj[:, 0]).sum(dim=1)
    return DTState(center, traj, state.prob, state.box, state.latent)


def predicted_center(prior: DTState, horizon: int) -> Tensor:
    """Predicted position at frame t + h (Section V-B), shape (B, 2)."""
    return (prior.prob[..., None] * prior.traj[:, horizon]).sum(dim=1)


def rotation_matrix(heading: Tensor) -> Tensor:
    """Body-to-world rotation of shape (..., 2, 2)."""
    cos, sin = torch.cos(heading), torch.sin(heading)
    return torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)


def world_to_body(points: Tensor, vehicle_xy: Tensor, rotation: Tensor) -> Tensor:
    """Inverse transform Theta^T (u - v) for points of shape (B, ..., 2)."""
    extra_dims = points.dim() - 2
    origin = vehicle_xy.reshape(vehicle_xy.shape[0], *([1] * extra_dims), 2)
    offset = points - origin
    return torch.einsum("bji,b...j->b...i", rotation, offset)


class SkipMLP(nn.Module):
    """Two-layer perceptron with a parallel linear path."""

    def __init__(self, dim_in: int, dim_out: int, dim_hidden: int):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.mlp = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim_out),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features) + self.mlp(features)


class QueryEncoder(nn.Module):
    """g_phi of Section III-B: prior belief in the vehicle frame -> query vector."""

    def __init__(self, horizon: int, num_modes: int, dim_query: int, dim_hidden: int = 128,
                 position_scale: float = 10.0, staleness_scale: float = 10.0):
        super().__init__()
        self.position_scale = position_scale
        self.staleness_scale = staleness_scale
        dim_in = 1 + 2 + (horizon + 1) * num_modes * 2 + num_modes
        self.net = SkipMLP(dim_in, dim_query, dim_hidden)

    def forward(self, staleness: Tensor, center_body: Tensor, traj_body: Tensor,
                prob: Tensor) -> Tensor:
        features = torch.cat(
            [
                staleness[:, None] / self.staleness_scale,
                center_body / self.position_scale,
                traj_body.flatten(1) / self.position_scale,
                prob,
            ],
            dim=1,
        )
        return self.net(features)


class CrossAttentionReadout(nn.Module):
    """Vehicle-side response of Section III-B.

    The query attends to the M = 2 + P feature tokens of the matched detection,
    ordered as [box, tracking, motion_1, ..., motion_P].
    """

    def __init__(self, dim_token: int, dim_query: int, dim_response: int):
        super().__init__()
        self.w_k = nn.Linear(dim_token, dim_query, bias=False)
        self.w_v = nn.Linear(dim_token, dim_response, bias=False)
        self.dim_query = dim_query

    def attention(self, query: Tensor, tokens: Tensor) -> Tensor:
        """Attention weights over the M tokens, shape (B, M)."""
        scores = torch.einsum("bd,bmd->bm", query, self.w_k(tokens)) / math.sqrt(self.dim_query)
        return torch.softmax(scores, dim=1)

    def forward(self, query: Tensor, tokens: Tensor) -> Tensor:
        return torch.einsum("bm,bmd->bd", self.attention(query, tokens), self.w_v(tokens))


class LatentFusion(nn.Module):
    """g_fuse of Section III-B."""

    def __init__(self, dim_latent: int, dim_query: int, dim_hidden: int = 128):
        super().__init__()
        self.net = SkipMLP(2 * dim_latent + dim_query, dim_latent, dim_hidden)

    def forward(self, latent_prior: Tensor, response: Tensor, query: Tensor) -> Tensor:
        return self.net(torch.cat([latent_prior, response, query], dim=1))


class BayesianModeUpdater(nn.Module):
    """Bayesian mode-probability update of Section III-B.

    g_beta scores each mode with a log-likelihood, and the learned temperature
    gamma_temp > 0 is stored through its logarithm.
    """

    def __init__(self, dim_latent: int, dim_query: int, num_modes: int, dim_hidden: int = 128):
        super().__init__()
        self.g_beta = SkipMLP(dim_latent + dim_query, num_modes, dim_hidden)
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def forward(self, prob_prior: Tensor, latent: Tensor, query: Tensor) -> Tensor:
        log_likelihood = self.g_beta(torch.cat([latent, query], dim=1))
        log_prior = torch.log(prob_prior.clamp_min(torch.finfo(prob_prior.dtype).tiny))
        return torch.softmax(log_prior + log_likelihood / self.log_temperature.exp(), dim=1)


class MotionRefinementDecoder(nn.Module):
    """g_mot: center and per-step trajectory residuals (Section III-B).

    The prior trajectories enter relative to their mean step-0 position, which
    makes the residuals independent of the world-frame origin.
    """

    def __init__(self, horizon: int, num_modes: int, dim_latent: int, dim_query: int,
                 dim_hidden: int = 256, position_scale: float = 10.0):
        super().__init__()
        self.horizon = horizon
        self.num_modes = num_modes
        self.position_scale = position_scale
        num_coords = (horizon + 1) * num_modes * 2
        self.net = SkipMLP(dim_latent + dim_query + num_coords + num_modes, 2 + num_coords,
                           dim_hidden)

    def forward(self, latent: Tensor, query: Tensor, traj_prior: Tensor, prob: Tensor):
        relative = traj_prior - traj_prior[:, :1].mean(dim=2, keepdim=True)
        features = torch.cat(
            [latent, query, relative.flatten(1) / self.position_scale, prob], dim=1
        )
        residual = self.net(features) * self.position_scale
        delta_traj = residual[:, 2:].reshape(-1, self.horizon + 1, self.num_modes, 2)
        return residual[:, :2], delta_traj


class QueryResponseModule(nn.Module):
    """Trainable query-response parameters
    {g_phi, W_k, W_v, g_fuse, g_beta, gamma_temp, g_mot}."""

    def __init__(self, horizon: int = 12, num_modes: int = 6, dim_token: int = 64,
                 dim_query: int = 32, dim_latent: int = 32):
        super().__init__()
        self.query_encoder = QueryEncoder(horizon, num_modes, dim_query)
        self.readout = CrossAttentionReadout(dim_token, dim_query, dim_latent)
        self.fusion = LatentFusion(dim_latent, dim_query)
        self.mode_updater = BayesianModeUpdater(dim_latent, dim_query, num_modes)
        self.motion_decoder = MotionRefinementDecoder(horizon, num_modes, dim_latent, dim_query)

    def make_query(self, prior: DTState, staleness: Tensor, vehicle_xy: Tensor,
                   rotation: Tensor, horizon: int = 0) -> Tensor:
        """DT side, frame t: query q_{i,j,t} of Section III-B.

        For a cross-timestep query, ``vehicle_xy`` and ``rotation`` are the
        predicted pose at frame t + h. The encoder then sees the total staleness
        Delta + h and the predicted center of Section V-B. h = 0 is the same-frame
        query.
        """
        center = predicted_center(prior, horizon)
        return self.query_encoder(
            staleness + horizon,
            world_to_body(center, vehicle_xy, rotation),
            world_to_body(prior.traj, vehicle_xy, rotation),
            prior.prob,
        )

    def respond(self, query: Tensor, tokens: Tensor) -> Tensor:
        """Vehicle side, frame t + h: response z_{i,j,t} of Section III-B."""
        return self.readout(query, tokens)

    def refresh(self, prior: DTState, query: Tensor, response: Tensor) -> DTState:
        """DT side, response arrival: s' -> s by the update steps of Section III-B.

        With K_v > 1 responses in one frame, call this once per response and
        pass the previous result as ``prior``.
        """
        latent = self.fusion(prior.latent, response, query)
        prob = self.mode_updater(prior.prob, latent, query)
        delta_center, delta_traj = self.motion_decoder(latent, query, prior.traj, prob)
        return DTState(prior.center + delta_center, prior.traj + delta_traj, prob, prior.box,
                       latent)


def coarse_loss(prior: DTState, gt_future: Tensor, horizon: int) -> Tensor:
    """L_coarse at one horizon: squared error of the predicted center.

    ``gt_future[:, k]`` is the true position k frames after the prior's frame.
    """
    return (gt_future[:, horizon] - predicted_center(prior, horizon)).square().sum(-1).mean()


def fine_loss(state: DTState, gt_future: Tensor, true_mode: Tensor, sensitivity: Tensor,
              weight_traj: float, weight_sens: float) -> Tensor:
    """L_fine of Section V-B.

    ``sensitivity`` is the post-query plan sensitivity of each obstacle, summed
    over vehicles and modes (see ``sensitivity.fleet_sensitivity``).
    """
    batch = torch.arange(true_mode.shape[0], device=true_mode.device)
    tiny = torch.finfo(state.prob.dtype).tiny
    loss_mode = -torch.log(state.prob[batch, true_mode].clamp_min(tiny))
    loss_traj = (state.traj[batch, :, true_mode] - gt_future).square().sum(-1).mean(-1)
    return (loss_mode + weight_traj * loss_traj + weight_sens * sensitivity).mean()
