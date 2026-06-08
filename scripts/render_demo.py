from __future__ import annotations

import argparse
import csv
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

MAX_STEPS = 700
FIELDNAMES = [
    "step",
    "phase",
    "rock_x",
    "rock_y",
    "rock_z",
    "ee_x",
    "ee_y",
    "ee_z",
    "target_x",
    "target_y",
    "target_z",
    "success",
    "placement_error_cm",
]


def _row(step: int, phase: str, rock: np.ndarray, ee: np.ndarray, target: np.ndarray) -> dict:
    return {
        "step": step,
        "phase": phase,
        "rock_x": float(rock[0]),
        "rock_y": float(rock[1]),
        "rock_z": float(rock[2]),
        "ee_x": float(ee[0]),
        "ee_y": float(ee[1]),
        "ee_z": float(ee[2]),
        "target_x": float(target[0]),
        "target_y": float(target[1]),
        "target_z": float(target[2]),
        "success": "",
        "placement_error_cm": "",
    }


def _write_csv(path: Path, records: list[dict], success: bool, placement_error_cm: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for record in records:
        record["success"] = str(success)
        record["placement_error_cm"] = f"{placement_error_cm:.6f}"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)


def run_worker(rock_seed: int, ep_seed: int, out_dir: Path) -> None:
    import os

    from rocks_stack.envs.isaac_env import IsaacRockStackEnv
    from rocks_stack.policies.heuristic_place import HeuristicPlacePolicy

    out_path = out_dir / f"traj_seed{rock_seed}_ep{ep_seed}.csv"
    try:
        env = IsaacRockStackEnv(seed=0, max_steps=MAX_STEPS, headless=True, rock_seed=rock_seed)
        obs = env.reset(seed=ep_seed)
        policy = HeuristicPlacePolicy()
        policy.reset(seed=ep_seed)

        target = obs["target_pose"][:3].copy()
        records = [_row(0, "init", obs["rock_pose"][:3], obs["ee_pose"][:3], target)]
        done = False
        steps = 0
        while not done and steps < MAX_STEPS:
            action = policy.act(obs)
            obs, _, done, info = env.step(action)
            steps += 1
            records.append(
                _row(
                    steps,
                    str(info.get("phase", "")),
                    obs["rock_pose"][:3],
                    obs["ee_pose"][:3],
                    target,
                )
            )

        rock_final = obs["rock_pose"][:3]
        placement_error_cm = float(np.linalg.norm(rock_final[:2] - target[:2]) * 100)
        success = placement_error_cm < 2.0
        _write_csv(out_path, records, success, placement_error_cm)
        print(
            "DEMO_DONE "
            f"rock_seed={rock_seed} ep_seed={ep_seed} success={success} "
            f"placement_error_cm={placement_error_cm:.2f} steps={steps} wrote {out_path}",
            flush=True,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except Exception:
        print(f"DEMO_FAIL rock_seed={rock_seed} ep_seed={ep_seed}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump one Isaac rock-stack demo trajectory to CSV.")
    parser.add_argument("--rock-seed", type=int, required=True)
    parser.add_argument("--ep-seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("media"))
    args = parser.parse_args()
    run_worker(args.rock_seed, args.ep_seed, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
