from __future__ import annotations

import numpy as np


def evaluate_episode(env, policy, max_steps: int, *, seed: int = 0, verbose: bool = False) -> dict:
    """
    Run one episode and return per-episode metrics.

    Args:
        env: Environment exposing reset(seed) and step(action).
        policy: Policy exposing act(obs).
        max_steps: Maximum number of env steps to execute.

    Returns:
        {
          "success": bool,
          "stability_steps": int,
          "final_height": float,
          "placement_error_cm": float,
        }
    """
    if hasattr(policy, "reset"):
        policy.reset(seed=seed)

    obs = env.reset(seed=seed)
    done = False
    steps = 0
    stability_steps = 0
    released = False
    prev_gripper = float(np.asarray(obs["gripper_state"], dtype=np.float32)[0])
    prev_rock_xyz = np.asarray(obs["rock_pose"], dtype=np.float32)[:3].copy()
    prev_phase = None

    while not done and steps < int(max_steps):
        action = policy.act(obs)
        obs, _reward, done, info = env.step(action)
        steps += 1

        phase = info.get("phase")
        if verbose and phase != prev_phase:
            print(f"step={steps} phase={phase}", flush=True)
            prev_phase = phase

        rock_xyz = np.asarray(obs["rock_pose"], dtype=np.float32)[:3]
        gripper = float(np.asarray(obs["gripper_state"], dtype=np.float32)[0])
        if prev_gripper > 0.5 and gripper <= 0.5:
            released = True
            stability_steps = 0

        if released:
            delta = float(np.linalg.norm(rock_xyz - prev_rock_xyz))
            if delta < 0.01:
                stability_steps += 1
            else:
                stability_steps = 0

        prev_gripper = gripper
        prev_rock_xyz = rock_xyz.copy()

    rock_pose = np.asarray(obs["rock_pose"], dtype=np.float32)
    target_pose = np.asarray(obs["target_pose"], dtype=np.float32)
    placement_error_cm = float(np.linalg.norm(rock_pose[:2] - target_pose[:2]) * 100.0)
    placement_success = placement_error_cm < 2.0

    return {
        "placement_success": placement_success,
        "success": placement_success,
        "stability_steps": int(stability_steps),
        "final_height": float(rock_pose[2]),
        "placement_error_cm": placement_error_cm,
    }


def aggregate_episodes(metric_dicts: list[dict]) -> dict:
    """
    Aggregate episode metrics with mean, std, p50, and p90 summaries.

    Args:
        metric_dicts: Per-episode metric dictionaries.

    Returns:
        Dictionary containing aggregate statistics and n_episodes.
    """
    aggregates: dict[str, float | int] = {"n_episodes": len(metric_dicts)}
    if not metric_dicts:
        return aggregates

    keys = sorted({key for metrics in metric_dicts for key in metrics})
    for key in keys:
        values = np.asarray([metrics[key] for metrics in metric_dicts], dtype=np.float64)
        prefix = "success_rate" if key == "success" else key
        aggregates[f"{prefix}_mean" if key != "success" else prefix] = float(np.mean(values))
        aggregates[f"{prefix}_std"] = float(np.std(values))
        aggregates[f"{prefix}_p50"] = float(np.percentile(values, 50))
        aggregates[f"{prefix}_p90"] = float(np.percentile(values, 90))

    return aggregates
