# A Query-Driven Communication-Efficient Digital Twins Design for Autonomous Driving

Nuocheng Yang, Longyu Zhou, Sihua Wang, Changchuan Yin, and Tony Q. S. Quek

**Core Reference Release**: a compact PyTorch + NumPy implementation of the core query–response components in Sections III–V of the paper, with a synthetic closed-loop demo that needs no dataset and no pretrained weights.

## Overview

A server-side digital twin (DT) simulates obstacles around connected vehicles and plans their trajectories. It uses planning sensitivity to decide which obstacle states to refresh and exchanges compact latent queries and responses with observing vehicles.

| | Push-based synchronization | Query-driven synchronization (this work) |
|---|---|---|
| Who decides what is sent | The vehicle, from what it perceives | The DT, from what its own simulation is missing |
| What is sent | Perceived states or features, including those the DT already predicts well | A compact query per selected obstacle, answered by a compact response |
| How it is prioritized | By the content of the perception | By the effect of an obstacle's error on planning, plus a staleness drift term |
| Role of the DT | Passive receiver | Active: simulate, query, refresh |

In each frame the DT

1. advances every obstacle state by one simulation step,
2. scores the obstacles with a lightweight sensitivity estimator Q_psi and the staleness drift,
3. jointly selects obstacles, observing vehicles and response horizons. The paper's scheduler admits a downlink query and its uplink response as a pair only when their allocations fit the shared per-frame resource-block (RB) pool at the dispatch and response frames (Algorithm 1), and
4. refreshes the queried obstacles. The vehicle associates the query with a local detection through a polar gate and answers it by cross-attention over the M = 2 + P local feature tokens of that detection. The DT then updates the latent state, the mode probabilities and the trajectories.

## Paper Benchmark

The paper evaluates both protocols in **CARLA 0.9.15 Town05** using the same shared per-frame RB pool under the 28 GHz UMi channel model.

- **Closed loop:** 45 deterministic traffic scenes with four independent noise realizations per scene (180 trajectories). The ego vehicle executes the DT-planned trajectory over 100 frames. The protocol measures trajectory planning error and obstacle staleness.
- **Open loop:** 24 held-out traffic scenes with 73 vehicles each (33 moving and 40 parked). The protocol measures communication per frame, median end-to-end latency, and ablation errors.

## Release Scope & Roadmap

**Included now**

- [x] 3GPP TR 38.901 UMi-Street Canyon channel and RB model
- [x] Polar gate and in-gate nearest association
- [x] Query-response module: cross-attention over the local token stack, latent fusion, Bayesian mode update, motion refinement
- [x] Lightweight sensitivity estimator Q_psi
- [x] Priority-aware cross-timestep scheduling for the synthetic demo
- [x] Synthetic closed-loop demo and unit tests

**After paper acceptance**

- [ ] CARLA 0.9.15 evaluation scripts for both protocols
- [ ] Scenario data generation scripts
- [ ] Pretrained weights

This release runs a synthetic demo. Reproducing the paper's CARLA benchmark and its paired admission rule requires the full evaluation implementation.

## Paper-to-Code Map

| Paper | Content | Code |
|---|---|---|
| Section III-B, Query-Response & State Update | One-step simulation, query encoder, cross-attention readout, latent fusion, Bayesian mode update, motion refinement | `querydt/query_response.py` |
| Section III-C, 3GPP Channel & RB Model | LOS probability, LOS/NLOS path loss, expected path loss, one-RB rate | `querydt/channel.py` |
| Section V-A, Sensitivity Estimator | Q_psi, its training loss and the offline sensitivity target | `querydt/sensitivity.py` |
| Section V-B, Polar Gate & Cross-Timestep Mechanism | Annular-sector gate with wrapped azimuth, nearest association | `querydt/gating.py` |
| | Query for a response h frames ahead, training losses | `predicted_center`, `make_query`, `coarse_loss`, `fine_loss` in `querydt/query_response.py` |
| Section V-C / Algorithm 1, Joint Scheduler | Reference implementation of priority ordering, horizon selection, and observer assignment | `querydt/scheduler.py` |
| | Minimum RBs of one vehicle in one direction | `min_rbs` in `querydt/channel.py` |

Section III-D (Problem Formulation) defines the paper's latency, shared RB pool, and deadline constraints.

## Quickstart

```bash
git clone https://github.com/YangNuoCheng/QueryDT.git
cd QueryDT
pip install -r requirements.txt
python demo.py
python -m unittest discover -s tests -v
```

`python demo.py` trains on synthetic tracks, prints a frame-by-frame trace, and runs an RB sweep over three synthetic scenes.

- `sent` and `answered` count queries: per frame in [2/3], and in total over the 29 frames of a scene in [3/3]. `h=0/1/2` splits the sent queries by response horizon in frames.
- `staleness` is the mean number of frames since the last refresh of an obstacle.
- `DL RB` and `UL RB` report downlink and uplink RB usage in the synthetic demo.
- All sweep values are averaged over the three scenes; `staleness`, `DL RB` and `UL RB` are also averaged over the frames.
- `ADE` is the mean displacement error of the DT's predicted trajectories in that frame. It only traces the toy scene.

The demo checks that answered queries rise and that mean staleness falls as R grows. The sweep reports scheduling metrics, and the unit tests cover response horizons greater than zero.

### Parameters

- **From the paper's parameter table:** 0.2 s frame, T_f = 12, P = 6, 28 GHz carrier, 23 dBm transmit power, 90 kHz RB bandwidth, 32-dimensional query, 84-byte query, 64-byte response.
- **Defaults of this release:** T_max, noise density, antenna heights, gate tolerances, detection range, h_max, K_v, c1 and c2. They are set at the top of `demo.py` and in `UMiChannel`.
- **Meaning of R in the paper:** the total number of RBs in the shared pool per frame for both benchmark protocols. Each vehicle's allocation is paired across downlink and uplink.

### Implementation notes

- The demo tracks responses reserved by earlier dispatches at their arrival frames. A reservation is kept even if the vehicle finds no match.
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
  scheduler.py        synthetic demo scheduler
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

The channel model follows 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz".

## License

Released under the [MIT License](LICENSE).
