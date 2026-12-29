"""Wireless channel and resource-block (RB) model, Section III-C.

Path loss follows the 3GPP TR 38.901 UMi-Street Canyon model as written in the
paper. Distances are in meters, the carrier frequency is in GHz.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def los_probability(d_2d):
    """P_LOS(d_2D) = min(18/d, 1) (1 - exp(-d/36)) + exp(-d/36)."""
    d_2d = np.asarray(d_2d, dtype=float)
    decay = np.exp(-d_2d / 36.0)
    return 18.0 / np.maximum(d_2d, 18.0) * (1.0 - decay) + decay


def path_loss_los(d_3d, fc_ghz):
    """PL_L(d_3D) = 32.4 + 21 log10(d_3D) + 20 log10(f_c), in dB."""
    return 32.4 + 21.0 * np.log10(d_3d) + 20.0 * np.log10(fc_ghz)


def path_loss_nlos(d_3d, fc_ghz):
    """PL_N(d_3D) = 22.4 + 35.3 log10(d_3D) + 21.3 log10(f_c), in dB."""
    return 22.4 + 35.3 * np.log10(d_3d) + 21.3 * np.log10(fc_ghz)


def effective_path_loss(d_2d, d_3d, fc_ghz):
    """LOS-probability-weighted path loss PL_{i,t}, averaged in dB."""
    p_los = los_probability(d_2d)
    return p_los * path_loss_los(d_3d, fc_ghz) + (1.0 - p_los) * path_loss_nlos(d_3d, fc_ghz)


@dataclass(frozen=True)
class UMiChannel:
    """Vehicle-to-server link.

    Carrier frequency, transmit power and RB bandwidth take the values of the
    paper's parameter table. The noise density, antenna heights and server
    position are defaults of this release. ``n0_dbm_hz`` is the effective noise
    density, so a receiver noise figure can be added to it directly.
    """

    fc_ghz: float = 28.0
    p_tx_dbm: float = 23.0
    rb_bandwidth_hz: float = 90e3
    n0_dbm_hz: float = -174.0
    server_xy: Tuple[float, float] = (0.0, 0.0)
    h_server_m: float = 10.0
    h_vehicle_m: float = 1.5

    def rb_rate(self, vehicle_xy) -> np.ndarray:
        """Rate of one RB in bit/s (Section III-C) for positions of shape (..., 2)."""
        offset = np.asarray(vehicle_xy, dtype=float) - np.asarray(self.server_xy, dtype=float)
        d_2d = np.linalg.norm(offset, axis=-1)
        d_3d = np.sqrt(d_2d**2 + (self.h_server_m - self.h_vehicle_m) ** 2)
        path_loss_db = effective_path_loss(d_2d, d_3d, self.fc_ghz)
        noise_dbm = self.n0_dbm_hz + 10.0 * np.log10(self.rb_bandwidth_hz)
        snr = 10.0 ** ((self.p_tx_dbm - path_loss_db - noise_dbm) / 10.0)
        return self.rb_bandwidth_hz * np.log2(1.0 + snr)


def min_rbs(
    num_obstacles: int,
    payload_bytes: float,
    rb_rate_bps: float,
    t_max_s: float,
    r_pool: int,
) -> Optional[int]:
    """Minimum RBs of one vehicle in one direction (Section V-C).

    Returns the smallest n in {1, ..., R} with 8 |J| C / (n r) <= T_max. The
    downlink and the uplink call this function separately, so each direction
    meets its own latency bound T_max. An empty payload needs 0 RBs, and
    ``None`` means that even the full pool R misses the bound.
    """
    if num_obstacles == 0:
        return 0
    payload_bits = 8.0 * num_obstacles * payload_bytes
    for num_rbs in range(1, r_pool + 1):
        if payload_bits / (num_rbs * rb_rate_bps) <= t_max_s:
            return num_rbs
    return None
