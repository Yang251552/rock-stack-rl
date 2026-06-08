# rock-stack-rl

> A 2-3 week toy project: train a Franka Panda in Isaac Lab to place a procedurally-generated irregular rock on a target marker, and compare against a heuristic baseline.
>
> Built as a personal application project for the ETH RSL × Gravis Robotics *"Building with Rocks: Autonomous Construction with Heavy Machinery under Partial Observability"* semester project. **This is not state-of-the-art and not a sim-to-real system** — it is a small, reproducible toy of sub-pipeline (3) of the source project, written to demonstrate familiarity with Isaac Lab + RL.

**Status — Phase 1 done:** procedurally-generated rocks in Isaac Lab + a scripted pick-place heuristic, evaluated over 3 seeds, with a rendered demo and a trajectory analysis figure. PPO training, the PPO-vs-heuristic comparison, and the future-work directions are planned next.

## Demo

![demo](media/heuristic_demo.gif)

*Heuristic baseline in Isaac Lab (headless render): the Franka picks a procedurally-generated convex rock and places it on the target marker.*

![success vs failure](media/heuristic_demo.png)

*Per-episode trajectories (top) and landing accuracy (bottom): the success case lands inside the 2 cm tolerance, while a flatter rock slips just outside.*

## What this is / is not

| ✅ This project | ❌ This project does NOT |
|---|---|
| Stacks a **single** procedurally-generated convex rock | Build meter-scale dry-stone walls |
| Uses a **Franka Panda** as a stand-in manipulator | Run on a real Menzi Muck M445 |
| Evaluates a **heuristic baseline** (PPO comparison planned) | Beat any published result |
| Trains in **Isaac Lab 2.3.2** (PhysX backend) | Use Newton physics or multi-GPU |
| Reports metrics over **3 seeds × 20 episodes** (Phase 1) | Claim sim-to-real |

## Reproduce

```bash
git clone https://github.com/Yang251552/rock-stack-rl.git
cd rock-stack-rl
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Runs on any machine (no GPU)** — regenerate the rock assets and the analysis figure:

```bash
# 20 procedural rocks -> media/rocks_preview.png
python3.11 src/rocks_stack/assets/generate_rocks.py
# success-vs-failure figure from the committed trajectories -> media/heuristic_demo.png
python3.11 scripts/plot_demo.py \
  --inputs media/traj_seed0_ep0.csv media/traj_seed2_ep0.csv \
  --out media/heuristic_demo.png
```

**Needs a GPU box with Isaac Lab 2.3.2** (the simulation — *not* a one-line pip install; requires an NVIDIA GPU + CUDA):

```bash
python3.11 scripts/mesh_import_smoke.py     # asset -> USD -> sim pipeline check
python3.11 scripts/run_heuristic_eval.py    # the results table below (3 rock seeds x 20 episodes)
python3.11 scripts/render_gif.py            # the demo GIF
```

> `requirements.txt` covers only the no-GPU pieces. Isaac Lab is installed separately on the GPU box:
> `pip install isaaclab[isaacsim,all]==2.3.2.post1 --extra-index-url https://pypi.nvidia.com`.
> There is no one-command `reproduce.sh` because the full pipeline requires a GPU.

## Results

**Phase 1 — heuristic baseline** · 60 episodes (3 procedural rock-shape seeds × 20 randomized-pose episodes):

| Policy | Placement success | Placement error (P50) |
|---|---|---|
| Heuristic | **91.7%** — per seed: 100% / 100% / 75% | **1.0 cm** (mean 1.14 ± 0.51) |
| PPO (ours) | *planned — not yet trained* | — |

*Success = rock center within 2 cm of the target in xy. Placed rocks are essentially stationary (they stay within 1 cm for ≈559 of the settle-window steps). Raw per-episode data: `results/heuristic_baseline.csv`.*

All 5 failures come from one flatter rock (seed 2): dropped from the heuristic's fixed place height, its low profile slides just past the target — the offset does not adapt to rock geometry, which is the gap the planned PPO stage targets. The PPO training curve will be added here once trained.

## Architecture

```
observation → policy (PPO MLP) → action (delta-pose + gripper)
              ↑
              Isaac Lab env: Franka arm + procedural convex rock + target marker
```

## Failure modes observed

1. **Flat-rock slip.** The heuristic releases every rock from a fixed place height. A flatter rock (seed 2) dropped from that height slides past the target and lands just outside the 2 cm tolerance — all 5 of the 60 failures (see the landing-zone panel in the demo figure). The placement does not read rock geometry.

*(More modes are added as PPO training and wider randomization surface them — Phase 2.)*

## Limitations (read this before judging the project)

- **Single rock only** in MVP (multi-rock stacking is stretch)
- **Convex hull mesh** — does not capture real rock concavities or mass distribution
- **Franka stand-in**, not excavator hydraulics
- **State observation**, not depth/point cloud (vision is Recommended-tier scope)
- **No sim-to-real**
- **No active perception** — recovering rock geometry from depth/point clouds (TSDF / Gaussian splatting + next-best-view) is future work, not implemented here

## Future-work directions (sketched, not yet implemented)

- **Active perception via in-hand rock manipulation** — recover geometry from depth/point clouds (TSDF / neural implicit / Gaussian splatting) with uncertainty-aware next-best-view.
- **Diffusion-based 6-DoF grasp pose generation** — an SE(3) grasp generator conditioned on the reconstructed mesh + surrounding scene.

## References

The source-project PDF cited the following; the items I read closely while building this:

1. Johns, R.L. et al. *A Framework for Robotic Excavation and Dry Stone Construction*, Science Robotics 2023.
2. Urain, J. et al. *SE(3)-DiffusionFields*, ICRA 2023. (Only skimmed; see diffusion proposal.)
3. Chi, C. et al. *Diffusion Policy*, RSS 2023. (Influence on action representation.)
4. Jud, D. et al. *Autonomous Free-Form Trenching using a Walking Excavator*, IEEE RA-L 2019.
5. Krainin, M. et al. *Autonomous Generation of Complete 3D Object Models Using Next Best View*, ICRA 2011. (Only skimmed; see active-perception proposal.)
6. Qiu, T. et al. *Omni-Scan*, arXiv:2508.00354, 2025.
