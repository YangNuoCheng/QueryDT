"""Synthetic closed-loop demo of the query-driven digital twin.

The demo needs no dataset and no pretrained weights. It
  1. trains small query-response and sensitivity networks on synthetic tracks,
  2. runs the online loop on held-out scenes: RB rates, one-step simulation,
     Q_psi priorities, Algorithm 1, gating, cross-attention response, refresh,
  3. sweeps the RB pool R and checks that answered queries rise and mean
     staleness falls as R grows.

Every scene parameter and every constant marked "demo default" is chosen for
this toy world. The printed numbers are not results of the paper.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch import Tensor

from querydt import (
    DTState,
    PolarGate,
    QueryDrivenScheduler,
    QueryResponseModule,
    SchedulerConfig,
    SensitivityEstimator,
    UMiChannel,
    advance_state,
    associate_nearest,
    fleet_sensitivity,
    min_rbs,
    predicted_center,
    sensitivity_loss,
)
from querydt.query_response import coarse_loss, fine_loss, rotation_matrix

# Values of the paper's parameter table.
FRAME_S = 0.2
HORIZON = 12  # T_f
NUM_MODES = 6  # P
DIM_QUERY = 32
DIM_LATENT = 32
QUERY_BYTES = DIM_QUERY * 16 / 8 + 20  # C_q with q_b = 16 bits and C_env = 20 bytes
RESPONSE_BYTES = DIM_LATENT * 16 / 8  # C_z

# Demo defaults.
DIM_TOKEN = 64
NUM_VEHICLES = 4
NUM_OBSTACLES = 12
NUM_FRAMES = 30
NUM_SCENES = 3
RB_BUDGETS = (4, 6, 8, 12)
T_MAX_S = 1e-3
D_DET_M = 60.0
H_MAX = 2
K_V = 1
C1, C2 = 0.0, 0.02
CONTROL_CYCLE = 5  # frames between two control messages of one vehicle
CONTROL_BYTES = HORIZON * 2 * 2  # T_f planned waypoints, two 16-bit coordinates each
GATE = PolarGate(eta_rho=5.0, eta_theta=0.2)
CHANNEL = UMiChannel(server_xy=(25.0, 120.0))
VEHICLE_SPEED = 8.0
VEHICLE_START = torch.tensor([[-20.0, -5.25], [-5.0, 1.75], [10.0, -1.75], [25.0, 5.25]])

# Maneuver p sets (longitudinal acceleration in m/s^2, yaw rate in rad/s):
# keep, brake, accelerate, turn left, turn right, hard brake.
MANEUVERS = torch.tensor(
    [[0.0, 0.0], [-1.5, 0.0], [1.5, 0.0], [0.0, 0.15], [0.0, -0.15], [-4.0, 0.0]]
)


# --------------------------------------------------------------------------- #
# Synthetic world and perception
# --------------------------------------------------------------------------- #


def move(motion: Tensor, control: Tensor) -> Tensor:
    """One frame of unicycle motion. ``motion`` is (..., [x, y, heading, speed])."""
    x, y, heading, speed = motion.unbind(-1)
    speed = (speed + control[..., 0] * FRAME_S).clamp(0.0, 15.0)
    heading = heading + control[..., 1] * FRAME_S
    return torch.stack(
        [
            x + speed * torch.cos(heading) * FRAME_S,
            y + speed * torch.sin(heading) * FRAME_S,
            heading,
            speed,
        ],
        dim=-1,
    )


@dataclass
class Tracks:
    """Ground truth of S scenes: motion (S, T, J, 4) and maneuver (S, T, J)."""

    motion: Tensor
    maneuver: Tensor
    size: Tensor  # (S, J, 2): length, width


def simulate_tracks(num_scenes: int, num_frames: int, rng: torch.Generator) -> Tracks:
    """Obstacles that switch between the six maneuvers at random frames."""
    shape = (num_scenes, NUM_OBSTACLES)

    def uniform(low, high):
        return low + (high - low) * torch.rand(shape, generator=rng)

    motion = torch.stack(
        [uniform(-40, 50), uniform(-14, 14), uniform(-0.15, 0.15), uniform(5, 11)], dim=-1
    )
    maneuver = torch.randint(NUM_MODES, shape, generator=rng)
    motions, maneuvers = [], []
    for _ in range(num_frames):
        motions.append(motion)
        maneuvers.append(maneuver)
        motion = move(motion, MANEUVERS[maneuver])
        switch = torch.rand(shape, generator=rng) < 0.08
        maneuver = torch.where(switch, torch.randint(NUM_MODES, shape, generator=rng), maneuver)
    size = torch.stack([uniform(4.0, 5.5), uniform(1.7, 2.1)], dim=-1)
    return Tracks(torch.stack(motions, 1), torch.stack(maneuvers, 1), size)


def vehicle_positions(frame: int) -> Tensor:
    """Vehicles drive along +x with zero heading, shape (N, 2)."""
    return VEHICLE_START + torch.tensor([VEHICLE_SPEED * FRAME_S * frame, 0.0])


@dataclass
class Detections:
    """Perception output of one vehicle for a batch of B obstacles."""

    report: DTState  # initial state summary, world frame
    tokens: Tensor  # (B, 2 + P, D): [box, tracking, P motion tokens]


class SyntheticPerception:
    """Stand-in for a perception stack.

    It perturbs the true motion and lifts the box, tracking and per-mode motion
    features of each detection to tokens with frozen random projections. All
    tokens of a detection share its position embedding, so the position in a
    response does not depend on how the attention splits over the tokens. Motion
    token p carries the predicted probability of mode p in a channel of its own.
    """

    def __init__(self, rng: torch.Generator):
        self.box_proj = torch.randn(4, DIM_TOKEN, generator=rng) / 2.0
        self.track_proj = torch.randn(2, DIM_TOKEN, generator=rng) / 2.0
        self.position_proj = torch.randn(2, DIM_TOKEN, generator=rng) / 2.0
        dim_motion = 2 * NUM_MODES + (HORIZON + 1) * 2
        self.motion_proj = torch.randn(dim_motion, DIM_TOKEN, generator=rng) / math.sqrt(8.0)
        self.latent_proj = torch.randn(DIM_TOKEN, DIM_LATENT, generator=rng) / 8.0

    def detect(self, motion: Tensor, maneuver: Tensor, size: Tensor, vehicle_xy: Tensor,
               rng: torch.Generator) -> Detections:
        """Observe B obstacles from vehicles at ``vehicle_xy`` (B, 2) with zero heading."""
        batch = motion.shape[0]
        noise = torch.randn(batch, 4, generator=rng) * torch.tensor([0.2, 0.2, 0.02, 0.2])
        observed = motion + noise
        modes = observed[:, None].expand(batch, NUM_MODES, 4)
        steps = [modes]
        for _ in range(HORIZON):
            steps.append(move(steps[-1], MANEUVERS))
        traj = torch.stack(steps, dim=1)[..., :2]  # (B, T_f + 1, P, 2)
        one_hot = torch.eye(NUM_MODES)[maneuver]
        logits = 4.0 * one_hot + 0.7 * torch.randn(batch, NUM_MODES, generator=rng)
        prob = torch.softmax(logits, dim=1)

        center, heading, speed = observed[:, :2], observed[:, 2:3], observed[:, 3:]
        direction = torch.cat([torch.cos(heading), torch.sin(heading)], dim=1)
        box_feature = torch.cat([direction, size / 5.0], dim=1)
        track_feature = speed * direction / 10.0
        position = (center - vehicle_xy) / 10.0
        displacement = (traj - center[:, None, None]).transpose(1, 2).flatten(2) / 10.0
        motion_feature = torch.cat(
            [
                torch.eye(NUM_MODES).expand(batch, -1, -1),
                NUM_MODES * torch.diag_embed(prob),
                displacement,
            ],
            dim=2,
        )
        motion_tokens = motion_feature @ self.motion_proj
        tokens = torch.cat(
            [
                (box_feature @ self.box_proj)[:, None],
                (track_feature @ self.track_proj)[:, None],
                motion_tokens,
            ],
            dim=1,
        ) + (position @ self.position_proj)[:, None]
        latent = motion_tokens.mean(dim=1) @ self.latent_proj
        report = DTState(center, traj, prob, torch.cat([heading, size], dim=1), latent)
        return Detections(report, tokens)


class RepulsionPlanner:
    """Toy differentiable planner: reference path pushed away from obstacles."""

    def __init__(self, frame: int):
        steps = torch.arange(1, HORIZON + 1) * VEHICLE_SPEED * FRAME_S
        offset = torch.stack([steps, torch.zeros(HORIZON)], dim=-1)
        self.reference = vehicle_positions(frame)[:, None] + offset  # (N, T_f, 2)

    def __call__(self, mean_traj: Tensor, box: Tensor) -> Tensor:
        obstacle = mean_traj[..., None, 1:, :]  # (..., J, 1, T_f, 2)
        offset = self.reference - obstacle
        reach = 1.0 + 0.5 * box[..., 1][..., None, None]  # grows with the obstacle length
        weight = torch.exp(-0.5 * offset.square().sum(-1) / reach.square())
        return self.reference + (weight[..., None] * offset).sum(dim=-4)


# --------------------------------------------------------------------------- #
# Offline training on synthetic tracks
# --------------------------------------------------------------------------- #


def body_rotation(batch: int) -> Tensor:
    return rotation_matrix(torch.zeros(batch))


@dataclass
class Rollout:
    """One training stream: a batch of obstacles and their running DT belief."""

    motion: Tensor  # (B, T, 4)
    maneuver: Tensor  # (B, T)
    size: Tensor  # (B, 2)
    frame: int
    state: DTState


def train_query_response(perception: SyntheticPerception, rng: torch.Generator,
                         steps: int = 1500, scenes_per_step: int = 12,
                         num_streams: int = 4) -> QueryResponseModule:
    """Coarse and fine losses along long belief rollouts.

    Online, a belief is refreshed many times in a row. Each step therefore
    continues the belief of an earlier step, with gradients cut between steps,
    until the rollout ends. The updated center enters neither loss, because both
    read the position from the trajectories, so the demo adds a center error term.
    """
    module = QueryResponseModule(HORIZON, NUM_MODES, DIM_TOKEN, DIM_QUERY, DIM_LATENT)
    optimizer = torch.optim.Adam(module.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 4e-3, total_steps=steps)
    rounds, max_gap, rollout_frames = 3, 8, 40
    longest_step = rounds * (max_gap + H_MAX)
    pool = simulate_tracks(192, rollout_frames + longest_step + HORIZON + 1, rng)
    batch = scenes_per_step * NUM_OBSTACLES
    rotation = body_rotation(batch)

    def observe(rollout, frame):
        vehicle = torch.randint(NUM_VEHICLES, (batch,), generator=rng)
        vehicle_xy = vehicle_positions(frame)[vehicle]
        found = perception.detect(rollout.motion[:, frame], rollout.maneuver[:, frame],
                                  rollout.size, vehicle_xy, rng)
        return vehicle_xy, found

    def new_rollout():
        scenes = torch.randint(pool.motion.shape[0], (scenes_per_step,), generator=rng)
        rollout = Rollout(
            pool.motion[scenes].transpose(1, 2).flatten(0, 1),
            pool.maneuver[scenes].transpose(1, 2).flatten(0, 1),
            pool.size[scenes].flatten(0, 1), frame=0, state=None,
        )
        rollout.state = observe(rollout, 0)[1].report
        return rollout

    streams = [new_rollout() for _ in range(num_streams)]
    for step in range(steps):
        rollout = streams[step % num_streams]
        if rollout.frame >= rollout_frames:
            rollout = streams[step % num_streams] = new_rollout()
        state, frame = rollout.state, rollout.frame
        loss = torch.zeros(())
        for _ in range(rounds):
            # Half of the refreshes follow each other in consecutive frames.
            gap = int(torch.randint(1, max_gap + 1, (1,), generator=rng))
            if torch.rand(1, generator=rng) < 0.5:
                gap = 1
            horizon = int(torch.randint(0, H_MAX + 1, (1,), generator=rng))
            for _ in range(gap):
                state = advance_state(state)
            loss = loss + 0.1 * coarse_loss(
                state, rollout.motion[:, frame + gap:, :2], horizon
            )
            arrival = frame + gap + horizon
            vehicle_xy, found = observe(rollout, arrival)
            staleness = torch.full((batch,), float(gap))
            query = module.make_query(state, staleness, vehicle_xy, rotation, horizon)
            for _ in range(horizon):
                state = advance_state(state)
            state = module.refresh(state, query, module.respond(query, found.tokens))

            future = rollout.motion[:, arrival:arrival + HORIZON + 1, :2]
            sensitivity = torch.zeros(batch)
            first_scene = slice(0, NUM_OBSTACLES)
            sensitivity[first_scene] = fleet_sensitivity(
                RepulsionPlanner(arrival), state.select(first_scene)
            )
            center_error = (state.center - future[:, 0]).square().sum(-1).mean()
            loss = loss + center_error + fine_loss(
                state, future, rollout.maneuver[:, arrival], sensitivity, weight_traj=1.0,
                weight_sens=0.05,
            )
            frame = arrival
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        rollout.frame = frame
        rollout.state = DTState(*(value.detach() for value in vars(state).values()))
    return module.eval()


@torch.no_grad()
def collect_beliefs(module: QueryResponseModule, perception: SyntheticPerception,
                    rng: torch.Generator, num_scenes: int, num_frames: int = 20) -> List:
    """(prior belief, staleness, offline target) under random refreshes."""
    tracks = simulate_tracks(num_scenes, num_frames, rng)
    rotation = body_rotation(NUM_OBSTACLES)
    samples = []
    for scene in range(num_scenes):
        motion, maneuver = tracks.motion[scene], tracks.maneuver[scene]
        refresh_rate = 0.1 + 0.8 * float(torch.rand(1, generator=rng))
        state, staleness = None, torch.zeros(NUM_OBSTACLES)
        for frame in range(num_frames):
            vehicle = torch.randint(NUM_VEHICLES, (NUM_OBSTACLES,), generator=rng)
            vehicle_xy = vehicle_positions(frame)[vehicle]
            found = perception.detect(motion[frame], maneuver[frame], tracks.size[scene],
                                      vehicle_xy, rng)
            if state is None:
                state = found.report
                continue
            state, staleness = advance_state(state), staleness + 1
            samples.append((state, staleness, fleet_sensitivity(RepulsionPlanner(frame), state)))
            query = module.make_query(state, staleness, vehicle_xy, rotation)
            updated = module.refresh(state, query, module.respond(query, found.tokens))
            index = torch.nonzero(torch.rand(NUM_OBSTACLES, generator=rng) < refresh_rate)[:, 0]
            state = state.replace_at(index, updated.select(index))
            staleness = staleness.index_fill(0, index, 0.0)
    return samples


def train_sensitivity(samples: List, rng: torch.Generator, steps: int = 500,
                      fleets_per_step: int = 8) -> SensitivityEstimator:
    """Fit Q_psi to the offline targets with the loss of Section V-A."""
    estimator = SensitivityEstimator(HORIZON, NUM_MODES, DIM_LATENT)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=1e-3)
    for _ in range(steps):
        picks = torch.randint(len(samples), (fleets_per_step,), generator=rng).tolist()
        loss = torch.stack(
            [sensitivity_loss(estimator(samples[i][0], samples[i][1]), samples[i][2])
             for i in picks]
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return estimator.eval()


# --------------------------------------------------------------------------- #
# Online closed loop
# --------------------------------------------------------------------------- #


@dataclass
class Scene:
    """Ground truth and pre-drawn detections, shared by every RB budget."""

    motion: Tensor  # (T + T_f, J, 4)
    detections: List[List[Detections]]  # [frame][vehicle], obstacles in shuffled order


def make_scene(perception: SyntheticPerception, rng: torch.Generator) -> Scene:
    tracks = simulate_tracks(1, NUM_FRAMES + HORIZON, rng)
    motion, maneuver, size = tracks.motion[0], tracks.maneuver[0], tracks.size[0]
    detections = []
    for frame in range(NUM_FRAMES):
        per_vehicle = []
        for vehicle_xy in vehicle_positions(frame):
            in_range = (motion[frame, :, :2] - vehicle_xy).norm(dim=-1) <= D_DET_M
            # Detections carry no obstacle identity, so their order is shuffled.
            order = torch.randperm(NUM_OBSTACLES, generator=rng)
            order = order[in_range[order]]
            per_vehicle.append(
                perception.detect(motion[frame, order], maneuver[frame, order], size[order],
                                  vehicle_xy.expand(len(order), 2), rng)
            )
        detections.append(per_vehicle)
    return Scene(motion, detections)


def initial_state(scene: Scene) -> DTState:
    """Frame-0 synchronization: one first report per obstacle.

    Reports are matched to the ground truth here, so that row j of the DT state
    can later be compared with obstacle j.
    """
    reports = []
    for truth in scene.motion[0, :, :2]:
        errors = [(found.report.center - truth).norm(dim=-1) for found in scene.detections[0]]
        vehicle = int(torch.stack([error.min() for error in errors]).argmin())
        index = int(errors[vehicle].argmin())
        reports.append(scene.detections[0][vehicle].report.select(slice(index, index + 1)))
    return DTState(*(torch.cat(parts) for parts in zip(*(vars(r).values() for r in reports))))


@torch.no_grad()
def run_scene(scene: Scene, module: QueryResponseModule, estimator: SensitivityEstimator,
              r_pool: int, verbose: bool = False) -> Dict[str, float]:
    """Online loop of Algorithm 1 for one scene and one RB pool."""
    config = SchedulerConfig(
        r_pool=r_pool, t_max_s=T_MAX_S, query_bytes=QUERY_BYTES, response_bytes=RESPONSE_BYTES,
        d_det_m=D_DET_M, h_max=H_MAX, k_v=K_V, c1=C1, c2=C2, frame_s=FRAME_S, deadline_s=0.1,
        vehicle_proc_s=0.02, dt_proc_s=0.02,
    )
    scheduler = QueryDrivenScheduler(config, NUM_VEHICLES)
    rotation = body_rotation(1)
    state = initial_state(scene)
    last_sync = np.zeros(NUM_OBSTACLES, dtype=int)
    in_flight: Dict[int, List] = {}
    totals = dict(sent=0, answered=0, staleness=0.0, dl=0, ul=0)

    for frame in range(1, NUM_FRAMES):
        # Predicted vehicle positions and one-RB rates for h = 0, ..., h_max.
        vehicle_xy = torch.stack([vehicle_positions(frame + h) for h in range(H_MAX + 1)], 1)
        rb_rate = CHANNEL.rb_rate(vehicle_xy.numpy())

        # One-step simulation, then the predicted sensitivity of every obstacle.
        state = advance_state(state)
        staleness = torch.as_tensor(frame - last_sync, dtype=torch.float32)
        alpha_hat = estimator(state, staleness)

        # Vehicles take turns receiving their planned trajectory.
        slot = frame % CONTROL_CYCLE
        control_rb = 0
        if slot < NUM_VEHICLES:
            control_rb = min_rbs(1, CONTROL_BYTES, rb_rate[slot, 0], T_MAX_S, r_pool)

        # Algorithm 1, then one query per dispatch.
        obstacle_xy = torch.stack([predicted_center(state, h) for h in range(H_MAX + 1)], 1)
        plan = scheduler.schedule(
            frame, alpha_hat.numpy(), staleness.numpy(), obstacle_xy.numpy(), vehicle_xy.numpy(),
            rb_rate, reserved_dl_rb=control_rb,
        )
        for item in plan.dispatches:
            row = slice(item.obstacle, item.obstacle + 1)
            query = module.make_query(state.select(row), staleness[row],
                                      vehicle_xy[item.vehicle, item.horizon][None], rotation,
                                      item.horizon)
            gate_center = obstacle_xy[item.obstacle, item.horizon].numpy()
            in_flight.setdefault(item.arrival_frame, []).append((item, query, gate_center))

        # Queries due at this frame: gate, associate, attend, refresh.
        answered = 0
        for item, query, gate_center in in_flight.pop(frame, []):
            found = scene.detections[frame][item.vehicle]
            match = associate_nearest(found.report.center.numpy(), gate_center,
                                      vehicle_xy[item.vehicle, 0].numpy(), GATE)
            if match is None:
                continue  # No valid response: the prior s' is kept (Section III-B).
            response = module.respond(query, found.tokens[match:match + 1])
            row = slice(item.obstacle, item.obstacle + 1)
            state = state.replace_at(row, module.refresh(state.select(row), query, response))
            last_sync[item.obstacle] = frame
            answered += 1

        downlink = int(plan.query_rb.sum()) + control_rb
        uplink = int(scheduler.response_rb(frame).sum())
        if max(downlink, uplink) > r_pool:
            raise RuntimeError(f"RB pool exceeded at frame {frame}: DL {downlink}, UL {uplink}")

        future = scene.motion[frame:frame + HORIZON + 1, :, :2].transpose(0, 1)
        ade = float((state.mean_traj() - future).norm(dim=-1).mean())
        mean_staleness = float((frame - last_sync).mean())
        for key, value in dict(sent=len(plan.dispatches), answered=answered,
                               staleness=mean_staleness, dl=downlink, ul=uplink).items():
            totals[key] += value
        if verbose and (frame <= 4 or frame % 5 == 0):
            horizons = np.bincount([d.horizon for d in plan.dispatches], minlength=H_MAX + 1)
            top = int(np.argmax(plan.priority))
            print(f"{frame:5d}  {top:3d} ({plan.priority[top]:5.2f})  "
                  f"{len(plan.dispatches):4d}  {'/'.join(map(str, horizons)):>7s}  "
                  f"{answered:8d}  {downlink:3d}/{r_pool:<3d} {uplink:3d}/{r_pool:<3d}  "
                  f"{mean_staleness:9.2f}  {ade:6.2f}")

    for key in ("staleness", "dl", "ul"):
        totals[key] /= NUM_FRAMES - 1
    return totals


def rank_correlation(first: Tensor, second: Tensor) -> float:
    ranks = torch.stack([first.argsort().argsort(), second.argsort().argsort()]).float()
    return float(torch.corrcoef(ranks)[0, 1])


def main() -> int:
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    perception = SyntheticPerception(rng)

    print("[1/3] Training on synthetic tracks (CPU)")
    module = train_query_response(perception, rng)
    estimator = train_sensitivity(collect_beliefs(module, perception, rng, 48), rng)
    held_out = collect_beliefs(module, perception, rng, 6)
    with torch.no_grad():
        correlation = np.mean([rank_correlation(estimator(b, s), a) for b, s, a in held_out])
    print(f"      done in {time.perf_counter() - start:.0f} s, held-out rank correlation of "
          f"Q_psi with the offline sensitivity: {correlation:.2f}")

    scenes = [make_scene(perception, rng) for _ in range(NUM_SCENES)]
    shown = RB_BUDGETS[1]
    print(f"\n[2/3] Closed loop, scene 0, R = {shown} RBs per direction, "
          f"{NUM_VEHICLES} vehicles, {NUM_OBSTACLES} obstacles")
    print("frame  top (score)  sent  h=0/1/2  answered  DL RB   UL RB    staleness  ADE[m]")
    run_scene(scenes[0], module, estimator, shown, verbose=True)

    print(f"\n[3/3] RB sweep, {NUM_SCENES} scenes x {NUM_FRAMES - 1} frames "
          "(sent, answered: totals per scene; others: means per frame)")
    print("  R  sent  answered  staleness[frames]  DL RB  UL RB")
    answered, staleness = [], []
    for r_pool in RB_BUDGETS:
        runs = [run_scene(scene, module, estimator, r_pool) for scene in scenes]
        mean = {key: float(np.mean([run[key] for run in runs])) for key in runs[0]}
        answered.append(mean["answered"])
        staleness.append(mean["staleness"])
        print(f"{r_pool:3d}  {mean['sent']:4.0f}  {mean['answered']:8.0f}  "
              f"{mean['staleness']:17.2f}  {mean['dl']:5.1f}  {mean['ul']:5.1f}")

    rises = all(later > earlier for earlier, later in zip(answered, answered[1:]))
    falls = all(later < earlier for earlier, later in zip(staleness, staleness[1:]))
    print(f"\nCHECK answered queries rise with R: {'PASS' if rises else 'FAIL'}")
    print(f"CHECK mean staleness falls with R:  {'PASS' if falls else 'FAIL'}")
    return 0 if rises and falls else 1


if __name__ == "__main__":
    sys.exit(main())
