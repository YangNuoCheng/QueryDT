"""Unit tests of the core reference release."""

import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from querydt import (  # noqa: E402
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
from querydt.channel import (  # noqa: E402
    effective_path_loss,
    los_probability,
    path_loss_los,
    path_loss_nlos,
)
from querydt.gating import wrap  # noqa: E402

HORIZON, NUM_MODES, DIM_TOKEN, DIM_LATENT = 12, 6, 64, 32


def random_state(batch: int, seed: int = 0) -> DTState:
    rng = torch.Generator().manual_seed(seed)
    return DTState(
        center=10.0 * torch.randn(batch, 2, generator=rng),
        traj=10.0 * torch.randn(batch, HORIZON + 1, NUM_MODES, 2, generator=rng),
        prob=torch.softmax(torch.randn(batch, NUM_MODES, generator=rng), dim=1),
        box=torch.rand(batch, 3, generator=rng),
        latent=torch.randn(batch, DIM_LATENT, generator=rng),
    )


class ChannelTest(unittest.TestCase):
    def test_los_probability_bounds(self):
        np.testing.assert_allclose(los_probability([0.0, 5.0, 18.0]), 1.0)
        distance = np.linspace(18.0, 2000.0, 500)
        probability = los_probability(distance)
        self.assertTrue(np.all((probability > 0.0) & (probability <= 1.0)))
        self.assertTrue(np.all(np.diff(probability) < 0.0))

    def test_path_loss_values(self):
        log_fc = math.log10(28.0)
        self.assertAlmostEqual(float(path_loss_los(100.0, 28.0)), 74.4 + 20.0 * log_fc)
        self.assertAlmostEqual(float(path_loss_nlos(100.0, 28.0)), 93.0 + 21.3 * log_fc)

    def test_effective_path_loss_lies_between_los_and_nlos(self):
        d_2d = np.linspace(20.0, 500.0, 100)
        d_3d = np.hypot(d_2d, 8.5)
        loss = effective_path_loss(d_2d, d_3d, 28.0)
        self.assertTrue(np.all(loss > path_loss_los(d_3d, 28.0)))
        self.assertTrue(np.all(loss < path_loss_nlos(d_3d, 28.0)))

    def test_rate_falls_with_distance(self):
        positions = np.stack([np.linspace(5.0, 500.0, 50), np.zeros(50)], axis=1)
        rate = UMiChannel().rb_rate(positions)
        self.assertTrue(np.all(rate > 0.0))
        self.assertTrue(np.all(np.diff(rate) < 0.0))

    def test_min_rbs_matches_the_ceiling(self):
        for count in range(1, 8):
            for rate in (3.1e5, 7.7e5, 1.3e6):
                expected = math.ceil(8 * count * 84 / (rate * 1e-3))
                self.assertEqual(min_rbs(count, 84, rate, 1e-3, 100), expected)

    def test_min_rbs_edge_cases(self):
        self.assertEqual(min_rbs(0, 84, 1e6, 1e-3, 4), 0)
        self.assertEqual(min_rbs(4, 125, 1e6, 1e-3, 4), 4)
        self.assertIsNone(min_rbs(5, 125, 1e6, 1e-3, 4))


class GatingTest(unittest.TestCase):
    gate = PolarGate(eta_rho=3.0, eta_theta=0.1)

    def test_wrap(self):
        np.testing.assert_allclose(wrap([0.0, 2 * np.pi - 0.1, 0.1 - 2 * np.pi]), [0.0, -0.1, 0.1])

    def test_gate_across_the_pi_boundary(self):
        vehicle = np.array([5.0, -2.0])
        predicted = vehicle + [-20.0, -0.5]  # azimuth just above -pi
        points = vehicle + np.array([[-20.0, 0.5], [-20.0, 4.0], [-25.0, 0.5], [20.0, 0.5]])
        inside = self.gate.contains(points, predicted, vehicle)
        self.assertEqual(inside.tolist(), [True, False, False, False])

    def test_associate_nearest(self):
        vehicle, predicted = np.zeros(2), np.array([-20.0, -0.2])
        # Detection 0 is the closest one but lies outside the azimuth tolerance.
        detections = np.array([[-19.8, 2.0], [-22.8, 0.0], [-20.0, 1.2]])
        gate = PolarGate(eta_rho=3.0, eta_theta=0.08)
        self.assertEqual(associate_nearest(detections, predicted, vehicle, gate), 2)

    def test_no_match(self):
        vehicle, predicted = np.zeros(2), np.array([20.0, 0.0])
        self.assertIsNone(associate_nearest([[0.0, 20.0]], predicted, vehicle, self.gate))
        self.assertIsNone(associate_nearest(np.zeros((0, 2)), predicted, vehicle, self.gate))


class QueryResponseTest(unittest.TestCase):
    batch = 5

    def setUp(self):
        torch.manual_seed(0)
        self.module = QueryResponseModule(HORIZON, NUM_MODES, DIM_TOKEN, 32, DIM_LATENT)
        self.prior = random_state(self.batch)
        self.tokens = torch.randn(self.batch, 2 + NUM_MODES, DIM_TOKEN)
        self.rotation = torch.eye(2).expand(self.batch, 2, 2)

    def query(self, staleness=1.0):
        return self.module.make_query(
            self.prior, torch.full((self.batch,), staleness), torch.zeros(self.batch, 2),
            self.rotation,
        )

    def response_gradients(self, tokens):
        """Gradients of a loss on the response alone, so only attention carries them."""
        self.module.zero_grad()
        self.module.respond(self.query(), tokens).square().sum().backward()
        encoder = max(float(p.grad.abs().max()) for p in self.module.query_encoder.parameters())
        readout = self.module.readout
        return float(readout.w_k.weight.grad.abs().max()), \
            float(readout.w_v.weight.grad.abs().max()), encoder

    def test_attention_passes_gradients(self):
        for gradient in self.response_gradients(self.tokens):
            self.assertGreater(gradient, 1e-4)

    def test_single_token_attention_is_degenerate(self):
        key, value, encoder = self.response_gradients(self.tokens[:, :1])
        self.assertEqual(key, 0.0)
        self.assertEqual(encoder, 0.0)
        self.assertGreater(value, 1e-4)

    def test_readout_matches_the_definition(self):
        query, readout = self.query(), self.module.readout
        response = self.module.respond(query, self.tokens)
        for b in range(self.batch):
            scores = torch.stack([query[b] @ readout.w_k(h) for h in self.tokens[b]]) / 32**0.5
            weight = scores.exp() / scores.exp().sum()
            expected = sum(w * readout.w_v(h) for w, h in zip(weight, self.tokens[b]))
            torch.testing.assert_close(response[b], expected, rtol=1e-4, atol=1e-5)

    def test_response_depends_on_the_query(self):
        first = self.module.respond(self.query(1.0), self.tokens)
        second = self.module.respond(self.query(9.0), self.tokens)
        self.assertGreater(float((first - second).detach().abs().max()), 1e-4)

    def test_bayes_update_matches_the_definition(self):
        updater, query = self.module.mode_updater, self.query()
        updater.log_temperature.data.fill_(math.log(2.0))
        posterior = updater(self.prior.prob, self.prior.latent, query)
        score = updater.g_beta(torch.cat([self.prior.latent, query], dim=1))
        weight = self.prior.prob * torch.exp(score / 2.0)
        torch.testing.assert_close(posterior, weight / weight.sum(dim=1, keepdim=True))

    def test_refresh_adds_the_decoded_residuals(self):
        query = self.query()
        new = self.module.refresh(self.prior, query, self.module.respond(query, self.tokens))
        delta_center, delta_traj = self.module.motion_decoder(
            new.latent, query, self.prior.traj, new.prob
        )
        torch.testing.assert_close(new.center, self.prior.center + delta_center)
        torch.testing.assert_close(new.traj, self.prior.traj + delta_traj)
        torch.testing.assert_close(new.prob.sum(dim=1), torch.ones(self.batch))

    def test_advance_state(self):
        advanced = advance_state(self.prior)
        torch.testing.assert_close(advanced.traj[:, :-1], self.prior.traj[:, 1:])
        torch.testing.assert_close(advanced.traj[:, -1], self.prior.traj[:, -1])
        torch.testing.assert_close(advanced.center, predicted_center(self.prior, 1))
        torch.testing.assert_close(advanced.prob, self.prior.prob)


class SensitivityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.estimator = SensitivityEstimator(HORIZON, NUM_MODES, DIM_LATENT)
        self.prior = random_state(8)
        self.staleness = torch.arange(8.0)

    def test_output_is_non_negative_and_order_free(self):
        output = self.estimator(self.prior, self.staleness)
        self.assertEqual(tuple(output.shape), (8,))
        self.assertTrue(bool((output >= 0).all()))
        order = torch.randperm(8)
        permuted = self.estimator(self.prior.select(order), self.staleness[order])
        torch.testing.assert_close(permuted, output[order], rtol=1e-4, atol=1e-5)

    def test_loss_trains_the_estimator(self):
        target = torch.linspace(0.0, 3.0, 8)
        optimizer = torch.optim.Adam(self.estimator.parameters(), lr=1e-3)
        losses = []
        for _ in range(100):
            loss = sensitivity_loss(self.estimator(self.prior, self.staleness), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], 0.1 * losses[0])

    def test_offline_target_against_a_loop(self):
        def planner(mean_traj, box):
            return mean_traj[..., 1:, :].square().sum(dim=-3, keepdim=True) / 100.0

        state = random_state(3)
        state.traj[0] = state.traj[0, :, :1]  # identical candidates: nothing to learn
        mean = state.mean_traj()
        expected = torch.zeros(3)
        for j in range(3):
            for p in range(NUM_MODES):
                changed = mean.clone()
                changed[j] = state.traj[j, :, p]
                gap = planner(changed, state.box) - planner(mean, state.box)
                expected[j] += state.prob[j, p] * gap.square().sum()
        target = fleet_sensitivity(planner, state)
        torch.testing.assert_close(target, expected, rtol=1e-3, atol=1e-3)
        self.assertLess(float(target[0]), 1e-3)
        self.assertGreater(float(target[1]), 1.0)


def make_scheduler(num_vehicles, **overrides):
    values = dict(
        r_pool=6, t_max_s=1e-3, query_bytes=84, response_bytes=64, d_det_m=50.0, h_max=2, k_v=1,
        c1=0.0, c2=0.02, frame_s=0.2, deadline_s=0.1, vehicle_proc_s=0.02, dt_proc_s=0.02,
    )
    values.update(overrides)
    return QueryDrivenScheduler(SchedulerConfig(**values), num_vehicles)


def still(points, h_max=2):
    """Positions that stay constant over h = 0, ..., h_max."""
    return np.repeat(np.asarray(points, dtype=float)[:, None], h_max + 1, axis=1)


class SchedulerTest(unittest.TestCase):
    def test_directional_budgets_hold_on_every_frame(self):
        rng = np.random.default_rng(0)
        for k_v in (1, 2):
            for r_pool in (3, 6, 10):
                scheduler = make_scheduler(3, r_pool=r_pool, k_v=k_v)
                rate = np.array([0.5e6, 0.8e6, 1.2e6])
                arrivals, horizons = {}, set()
                for frame in range(60):
                    reserved_dl = int(rng.integers(0, 2))
                    plan = scheduler.schedule(
                        frame, rng.random(10), rng.integers(1, 10, 10),
                        rng.uniform(-60, 60, (10, 3, 2)), rng.uniform(-20, 20, (3, 3, 2)),
                        np.repeat(rate[:, None], 3, axis=1), reserved_dl_rb=reserved_dl,
                    )
                    for item in plan.dispatches:
                        horizons.add(item.horizon)
                        arrivals.setdefault(item.arrival_frame, []).append(item.vehicle)
                    # Rebuild both directions from the dispatches alone.
                    queries = np.bincount([d.vehicle for d in plan.dispatches], minlength=3)
                    answers = np.bincount(np.array(arrivals.get(frame, []), dtype=int),
                                          minlength=3)
                    downlink = [min_rbs(int(n), 84, r, 1e-3, r_pool)
                                for n, r in zip(queries, rate)]
                    uplink = [min_rbs(int(n), 64, r, 1e-3, r_pool)
                              for n, r in zip(answers, rate)]
                    self.assertEqual(plan.query_rb.tolist(), downlink)
                    self.assertEqual(scheduler.response_rb(frame).tolist(), uplink)
                    self.assertLessEqual(sum(downlink) + reserved_dl, r_pool)
                    self.assertLessEqual(sum(uplink), r_pool)
                self.assertTrue(horizons - {0}, "the scenario never used h > 0")

    def test_priority_order(self):
        scheduler = make_scheduler(1, r_pool=2)
        plan = scheduler.schedule(
            0, [0.1, 0.5, 0.0, 0.2], [1, 1, 10, 1], still(np.zeros((4, 2))),
            still([[0.0, 0.0]]), np.full((1, 3), 1e6),
        )
        # Scores are 0.12, 0.52, 2.00 and 0.22: the stale obstacle goes first.
        self.assertEqual([d.obstacle for d in plan.dispatches], [2, 1])

    def test_cheapest_observers_and_k_v(self):
        rate = np.repeat(np.array([[0.3e6], [1.0e6], [0.6e6]]), 3, axis=1)
        for k_v, expected in ((1, [1]), (2, [1, 2])):
            plan = make_scheduler(3, r_pool=10, k_v=k_v).schedule(
                0, [1.0], [1], still([[0.0, 0.0]]), still(np.zeros((3, 2))), rate
            )
            self.assertEqual([d.vehicle for d in plan.dispatches], expected)
            self.assertEqual(len({d.horizon for d in plan.dispatches}), 1)

    def first_horizon(self, obstacle_x=(0.0, 0.0, 0.0), reserved_ul_rb=None, **overrides):
        obstacle = np.array([[[x, 0.0] for x in obstacle_x]])
        plan = make_scheduler(1, **overrides).schedule(
            7, [1.0], [1], obstacle, still([[0.0, 0.0]]), np.full((1, 3), 1e6),
            reserved_ul_rb=reserved_ul_rb,
        )
        for item in plan.dispatches:
            self.assertEqual(item.arrival_frame, 7 + item.horizon)
        return [d.horizon for d in plan.dispatches]

    def test_smallest_feasible_horizon(self):
        self.assertEqual(self.first_horizon(), [0])
        self.assertEqual(self.first_horizon(obstacle_x=(70.0, 60.0, 49.0)), [2])
        self.assertEqual(self.first_horizon(obstacle_x=(90.0, 80.0, 70.0)), [])
        self.assertEqual(self.first_horizon(reserved_ul_rb=[6, 0, 0]), [1])

    def test_control_deadline(self):
        # Processing takes 40 ms. T_max counts twice at h = 0 and once at h > 0.
        self.assertEqual(self.first_horizon(deadline_s=0.0425), [0])
        self.assertEqual(self.first_horizon(deadline_s=0.0415), [1])
        self.assertEqual(self.first_horizon(deadline_s=0.0405), [])


class DemoTest(unittest.TestCase):
    def test_demo_exits_with_zero(self):
        result = subprocess.run([sys.executable, "-B", "demo.py"], cwd=ROOT, capture_output=True,
                                text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count("PASS"), 2)
        sweep = result.stdout.split("[3/3]")[1].splitlines()
        self.assertIn("sent, answered: totals per scene; others: means per frame", sweep[0])
        self.assertEqual(sweep[1].split(),
                         "R sent answered staleness[frames] DL RB UL RB".split())
        self.assertEqual([len(row.split()) for row in sweep[2:6]], [6] * 4)


if __name__ == "__main__":
    unittest.main()
