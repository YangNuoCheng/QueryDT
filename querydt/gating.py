"""Coarse polar query region and detection association, Section V-B."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def wrap(angle):
    """Fold an angle difference in radians into [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class PolarGate:
    """Annular sector around a predicted obstacle position (Section V-B).

    The pole is the vehicle's predicted position. ``eta_rho`` is the radial
    tolerance in meters and ``eta_theta`` the azimuth tolerance in radians.
    """

    eta_rho: float
    eta_theta: float

    def contains(self, points, predicted_xy, vehicle_xy) -> np.ndarray:
        """Boolean mask of the world-frame ``points`` (..., 2) inside the gate."""
        vehicle_xy = np.asarray(vehicle_xy, dtype=float)
        point_offset = np.asarray(points, dtype=float) - vehicle_xy
        center_offset = np.asarray(predicted_xy, dtype=float) - vehicle_xy
        radial_error = np.linalg.norm(point_offset, axis=-1) - np.linalg.norm(center_offset)
        azimuth_error = wrap(
            np.arctan2(point_offset[..., 1], point_offset[..., 0])
            - np.arctan2(center_offset[1], center_offset[0])
        )
        return (np.abs(radial_error) <= self.eta_rho) & (np.abs(azimuth_error) <= self.eta_theta)


def associate_nearest(detections, predicted_xy, vehicle_xy, gate: PolarGate) -> Optional[int]:
    """Index of the in-gate detection nearest to the predicted position.

    ``detections`` has shape (L, 2) in world coordinates. ``None`` means that no
    detection falls inside the gate, so the vehicle has no valid response.
    """
    detections = np.asarray(detections, dtype=float).reshape(-1, 2)
    inside = np.flatnonzero(gate.contains(detections, predicted_xy, vehicle_xy))
    if inside.size == 0:
        return None
    distance = np.linalg.norm(detections[inside] - np.asarray(predicted_xy, dtype=float), axis=-1)
    return int(inside[np.argmin(distance)])
