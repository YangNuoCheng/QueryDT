"""Joint obstacle-vehicle-horizon scheduling, Section V-C and Algorithm 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .channel import min_rbs


def drift_bound(staleness, c1: float, c2: float):
    """Staleness drift term eps_t(Delta) = c1 + c2 Delta^2 of Theorem 1."""
    return c1 + c2 * np.asarray(staleness, dtype=float) ** 2


@dataclass(frozen=True)
class SchedulerConfig:
    """Scheduler constants. ``r_pool`` is R, available once per direction."""

    r_pool: int
    t_max_s: float
    query_bytes: float
    response_bytes: float
    d_det_m: float
    h_max: int
    k_v: int
    c1: float
    c2: float
    frame_s: float
    deadline_s: float
    vehicle_proc_s: float = 0.0
    dt_proc_s: float = 0.0


@dataclass(frozen=True)
class Dispatch:
    """One admitted query (upsilon_{i,j,t} = 1)."""

    obstacle: int
    vehicle: int
    horizon: int
    arrival_frame: int


@dataclass
class Schedule:
    """Decisions of one frame."""

    dispatches: List[Dispatch]
    priority: np.ndarray  # (J,) online priority score
    query_rb: np.ndarray  # (N,) downlink query RBs charged at this frame


@dataclass
class _UplinkLedger:
    """Responses reserved for one arrival frame."""

    count: np.ndarray
    rb: np.ndarray = field(init=False)

    def __post_init__(self):
        self.rb = np.zeros_like(self.count)


class QueryDrivenScheduler:
    """Priority-aware greedy scheduler of Algorithm 1.

    A query is charged to the downlink pool of the dispatch frame t and its
    response to the uplink pool of the arrival frame t + h. The uplink ledger
    therefore persists across calls: a response reserved by an earlier dispatch
    still occupies its RBs when a later frame schedules the same arrival frame.
    This keeps the RB budget constraint of Section III-D valid on every real frame.
    """

    def __init__(self, config: SchedulerConfig, num_vehicles: int):
        self.config = config
        self.num_vehicles = num_vehicles
        self._uplink: Dict[int, _UplinkLedger] = {}

    def response_rb(self, frame: int) -> np.ndarray:
        """Uplink response RBs of each vehicle reserved for ``frame``."""
        if frame in self._uplink:
            return self._uplink[frame].rb.copy()
        return np.zeros(self.num_vehicles, dtype=int)

    def full_upload_feasible(self, detections_per_vehicle, report_bytes: float, rb_rate,
                             reserved_ul_rb: int = 0) -> bool:
        """Line 1 of Algorithm 1: can this frame carry every detection?"""
        needed = [
            min_rbs(int(count), report_bytes, rate, self.config.t_max_s, self.config.r_pool)
            for count, rate in zip(detections_per_vehicle, rb_rate)
        ]
        if any(rbs is None for rbs in needed):
            return False
        return sum(needed) + reserved_ul_rb <= self.config.r_pool

    def meets_deadline(self, horizon: int) -> bool:
        """Control deadline (Section III-D) on the reception time (Section III-C).

        Both transmission times are bounded by T_max (Section III-D), so the
        bound also covers queries that later share the same allocation. Radio
        scheduling waits are zero in this reference model.
        """
        config = self.config
        query_arrival = max(0.0, config.t_max_s - horizon * config.frame_s)
        response_arrival = query_arrival + config.vehicle_proc_s + config.t_max_s
        return response_arrival + config.dt_proc_s <= config.deadline_s

    def schedule(self, frame: int, alpha_hat, staleness, obstacle_xy, vehicle_xy, rb_rate,
                 reserved_dl_rb: int = 0, reserved_ul_rb=None) -> Schedule:
        """Schedule the queries of one frame.

        Args:
            frame: current frame t.
            alpha_hat: (J,) predicted sensitivities from Q_psi.
            staleness: (J,) staleness Delta_{j,t} in frames.
            obstacle_xy: (J, h_max + 1, 2) predicted positions (Section V-B).
            vehicle_xy: (N, h_max + 1, 2) predicted vehicle positions.
            rb_rate: (N, h_max + 1) predicted one-RB rates in bit/s (Section III-C).
            reserved_dl_rb: downlink RBs taken by control and initial
                synchronization at frame t.
            reserved_ul_rb: (h_max + 1,) uplink RBs already known to be taken by
                first reports at frames t, ..., t + h_max.
        """
        config = self.config
        if reserved_ul_rb is None:
            reserved_ul_rb = np.zeros(config.h_max + 1, dtype=int)
        self._uplink = {key: value for key, value in self._uplink.items() if key >= frame}

        downlink_budget = config.r_pool - reserved_dl_rb
        uplink_budget = config.r_pool - np.asarray(reserved_ul_rb)
        query_count = np.zeros(self.num_vehicles, dtype=int)
        query_rb = np.zeros(self.num_vehicles, dtype=int)

        # Section V-C: vehicles expected to observe obstacle j at frame t + h.
        distance = np.linalg.norm(vehicle_xy[:, None] - obstacle_xy[None], axis=-1)
        visible = distance <= config.d_det_m  # (N, J, h_max + 1)

        priority = np.asarray(alpha_hat, dtype=float) + drift_bound(
            staleness, config.c1, config.c2
        )
        dispatches: List[Dispatch] = []
        for obstacle in np.argsort(-priority, kind="stable"):
            admitted: List[int] = []
            for horizon in range(config.h_max + 1):
                if not self.meets_deadline(horizon):
                    continue
                # The first horizon that admits an observer is committed
                # (Algorithm 1), then up to K_v observers join at that horizon.
                while len(admitted) < config.k_v:
                    candidates = [
                        vehicle
                        for vehicle in np.flatnonzero(visible[:, obstacle, horizon])
                        if vehicle not in admitted
                    ]
                    best = self._best_observer(
                        candidates, frame + horizon, query_count, query_rb,
                        rb_rate[:, 0], rb_rate[:, horizon],
                    )
                    if best is None:
                        break
                    vehicle, cost_query, cost_response = best
                    ledger = self._ledger(frame + horizon)
                    if query_rb.sum() + cost_query > downlink_budget:
                        break
                    if ledger.rb.sum() + cost_response > uplink_budget[horizon]:
                        break
                    query_count[vehicle] += 1
                    query_rb[vehicle] += cost_query
                    ledger.count[vehicle] += 1
                    ledger.rb[vehicle] += cost_response
                    admitted.append(vehicle)
                    dispatches.append(
                        Dispatch(int(obstacle), int(vehicle), horizon, frame + horizon)
                    )
                if admitted:
                    break
        return Schedule(dispatches, priority, query_rb)

    def _ledger(self, arrival_frame: int) -> _UplinkLedger:
        if arrival_frame not in self._uplink:
            self._uplink[arrival_frame] = _UplinkLedger(np.zeros(self.num_vehicles, dtype=int))
        return self._uplink[arrival_frame]

    def _best_observer(self, candidates, arrival_frame, query_count, query_rb, rate_dispatch,
                       rate_arrival) -> Optional[Tuple[int, int, int]]:
        """Observer with the smallest marginal RB cost (Section V-C).

        Vehicles that miss T_max even with the full pool violate the latency bound and
        are left out. RBs already reserved for a response are never released.
        """
        config = self.config
        ledger = self._ledger(arrival_frame)
        best = None
        for vehicle in candidates:
            need_query = min_rbs(int(query_count[vehicle]) + 1, config.query_bytes,
                                 rate_dispatch[vehicle], config.t_max_s, config.r_pool)
            need_response = min_rbs(int(ledger.count[vehicle]) + 1, config.response_bytes,
                                    rate_arrival[vehicle], config.t_max_s, config.r_pool)
            if need_query is None or need_response is None:
                continue
            cost_query = need_query - int(query_rb[vehicle])  # marginal downlink RBs
            cost_response = max(need_response - int(ledger.rb[vehicle]), 0)  # marginal uplink RBs
            if best is None or cost_query + cost_response < best[1] + best[2]:
                best = (int(vehicle), cost_query, cost_response)
        return best
