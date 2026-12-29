# A Query-Driven Communication-Efficient Digital Twins Design for Autonomous Driving

Nuocheng Yang, Longyu Zhou, Sihua Wang, Changchuan Yin, and Tony Q. S. Quek

**Core Reference Release**: a compact PyTorch + NumPy implementation of the framework in Sections III-V of the paper, with a synthetic closed-loop demo that needs no dataset and no pretrained weights.

## Overview

A digital twin (DT) on a server simulates the obstacles around connected vehicles and plans for them. It stays accurate only if it is synchronized with the vehicles over a limited pool of wireless resource blocks (RBs).

| | Push-based synchronization | Query-driven synchronization (this work) |
|---|---|---|
| Who decides what is sent | The vehicle, from what it perceives | The DT, from what its own simulation is missing |
| What is sent | Perceived states or features, including those the DT already predicts well | A compact query per selected obstacle, answered by a compact response |
| How it is prioritized | By the content of the perception | By the effect of an obstacle's error on planning, plus a staleness drift term |
| Role of the DT | Passive receiver | Active: simulate, query, refresh |

In each frame the DT

1. advances every obstacle state by one simulation step,
2. scores the obstacles with a lightweight sensitivity estimator Q_psi and the staleness drift,
3. jointly selects obstacles, observing vehicles and response horizons under separate downlink and uplink RB budgets (Algorithm 1), and
4. refreshes the queried obstacles. The vehicle associates the query with a local detection through a polar gate and answers it by cross-attention over the M = 2 + P local feature tokens of that detection. The DT then updates the latent state, the mode probabilities and the trajectories.

## Release Scope & Roadmap

**Included now**

- [x] 3GPP TR 38.901 UMi-Street Canyon channel and RB model
- [x] Polar gate and in-gate nearest association
- [x] Query-response module: cross-attention over the local token stack, latent fusion, Bayesian mode update, motion refinement
- [x] Lightweight sensitivity estimator Q_psi
- [x] Priority-aware cross-timestep joint scheduler (Algorithm 1)
- [x] Synthetic closed-loop demo and unit tests

**After paper acceptance**

- [ ] CARLA 0.9.15 closed-loop evaluation scripts
- [ ] Scenario data generation scripts
- [ ] Pretrained weights

This release does not reproduce the experiments of the paper.

## Paper-to-Code Map

| Paper | Content | Code |
|---|---|---|
| Section III-B, Query-Response & State Update | One-step simulation, query encoder, cross-attention readout, latent fusion, Bayesian mode update, motion refinement | `querydt/query_response.py` |
| Section III-C, 3GPP Channel & RB Model | LOS probability, LOS/NLOS path loss, expected path loss, one-RB rate | `querydt/channel.py` |
| Section V-A, Sensitivity Estimator | Q_psi, its training loss and the offline sensitivity target | `querydt/sensitivity.py` |
| Section V-B, Polar Gate & Cross-Timestep Mechanism | Annular-sector gate with wrapped azimuth, nearest association | `querydt/gating.py` |
| | Query for a response h frames ahead, training losses | `predicted_center`, `make_query`, `coarse_loss`, `fine_loss` in `querydt/query_response.py` |
| Section V-C / Algorithm 1, Joint Scheduler | Priority order, smallest feasible horizon, cheapest visible observer, directional RB budgets | `querydt/scheduler.py` |
| | Minimum RBs of one vehicle in one direction | `min_rbs` in `querydt/channel.py` |

The latency, RB and deadline constraints that the scheduler enforces are stated in Section III-D (Problem Formulation).

## Quickstart

```bash
git clone https://github.com/YangNuoCheng/QueryDT.git
cd QueryDT
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

Output of `python demo.py` on a busy laptop CPU (Python 3.11, PyTorch 2.16). The training time depends on the machine load, and the digits differ across platforms and versions.

```text
[1/3] Training on synthetic tracks (CPU)
      done in 108 s, held-out rank correlation of Q_psi with the offline sensitivity: 0.64

[2/3] Closed loop, scene 0, R = 6 RBs per direction, 4 vehicles, 12 obstacles
frame  top (score)  sent  h=0/1/2  answered  DL RB   UL RB    staleness  ADE[m]
    1    7 ( 3.36)     5    5/0/0         5    6/6     4/6         0.58    0.76
    2    7 ( 3.49)     5    5/0/0         5    6/6     4/6         1.00    0.99
    3    7 ( 5.35)     5    5/0/0         5    6/6     4/6         1.42    1.17
    4    7 ( 4.89)     6    6/0/0         6    6/6     5/6         1.17    1.53
    5    7 ( 5.72)     5    5/0/0         5    6/6     4/6         1.08    1.55
   10    4 ( 4.95)     5    5/0/0         5    6/6     4/6         1.08    1.52
   15    4 ( 4.07)     5    5/0/0         5    6/6     4/6         1.33    1.96
   20    4 ( 3.94)     5    5/0/0         5    6/6     4/6         1.17    1.52
   25    4 ( 4.32)     5    5/0/0         5    6/6     4/6         0.92    1.62

[3/3] RB sweep, 3 scenes x 29 frames (sent, answered: totals per scene; others: means per frame)
  R  sent  answered  staleness[frames]  DL RB  UL RB
  4    93        89               2.55    4.0    3.0
  6   151       149               1.25    6.0    4.2
  8   209       205               0.69    8.0    6.2
 12   325       321               0.09   12.0    9.1

CHECK answered queries rise with R: PASS
CHECK mean staleness falls with R:  PASS
```

How to read it:

- `sent` and `answered` count queries: per frame in [2/3], and in total over the 29 frames of a scene in [3/3]. `h=0/1/2` splits the sent queries by response horizon in frames.
- `staleness` is the mean number of frames since the last refresh of an obstacle.
- `DL RB` and `UL RB` are the RBs used per direction in a frame, out of the pool R.
- All sweep values are averaged over the three scenes; `staleness`, `DL RB` and `UL RB` are also averaged over the frames.
- `ADE` is the mean displacement error of the DT's predicted trajectories in that frame. It only traces the toy scene.

The demo checks that answered queries rise and that mean staleness falls as R grows. The sweep therefore lists scheduling metrics only. It does not evaluate prediction or planning accuracy: `ADE` is **not** monotone in R in this toy world, where small networks are trained briefly and the sweep averages only three scenes. In the frames printed above every query uses h = 0; the unit tests cover h > 0. The printed numbers are synthetic and are not results of the paper.

### Parameters

- **From the paper's parameter table:** 0.2 s frame, T_f = 12, P = 6, 28 GHz carrier, 23 dBm transmit power, 90 kHz RB bandwidth, 32-dimensional query, 84-byte query, 64-byte response.
- **Defaults of this release:** T_max, noise density, antenna heights, gate tolerances, detection range, h_max, K_v, c1 and c2. They are set at the top of `demo.py` and in `UMiChannel`.
- **Meaning of R:** here R is the number of RBs available per direction in a frame. The budgets in the paper's experiments count query-response exchanges per frame, so the two should not be compared directly.

### Implementation notes

- Uplink RBs at an arrival frame also count the responses reserved by earlier dispatches, so the budget holds on every actual frame. A reservation is kept even if the vehicle finds no match.
- The deadline check bounds each transmission time by T_max and takes radio waiting times as zero.
- The noise density is an effective value. Add a receiver noise figure to `n0_dbm_hz` if needed.
- The demo adds a supervised center-error term when it trains the query-response module, so that the center residual is learned.

## Repository Layout

```text
querydt/
  channel.py          channel, rate and minimum-RB functions
  gating.py           polar gate and association
  query_response.py   query, response and state update
  sensitivity.py      Q_psi and its training target
  scheduler.py        Algorithm 1
demo.py               synthetic training and closed loop
tests/test_core.py    unit tests
```

## Citation

Placeholder, to be completed after publication.

```bibtex
@article{yang2026querydriven,
  title   = {A Query-Driven Communication-Efficient Digital Twins Design for Autonomous Driving},
  author  = {Yang, Nuocheng and Zhou, Longyu and Wang, Sihua and Yin, Changchuan and Quek, Tony Q. S.},
  note    = {Publication details to be added},
  year    = {2026}
}
```

## Third-Party Acknowledgments

This repository contains no third-party code, weights or data. The full evaluation builds on the following projects. Obtain them from their official sources and follow their licenses.

| Project | Source | License |
|---|---|---|
| UniAD | https://github.com/OpenDriveLab/UniAD | Apache-2.0 |
| CARLA | https://github.com/carla-simulator/carla | MIT (code), CC-BY (assets) |
| nuScenes | https://www.nuscenes.org | CC BY-NC-SA 4.0, with additional terms of use |

The channel model follows 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz".

## License

Released under the [MIT License](LICENSE).
