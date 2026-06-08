from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
N_ROCK_SEEDS = 3
N_EP_PER_SEED = 20
MAX_STEPS = 700
RESULTS_DIR = REPO_ROOT / "results"
FINAL_CSV = RESULTS_DIR / "heuristic_baseline.csv"

BOOL_KEYS = ("success", "placement_success")
INT_KEYS = ("stability_steps",)
FLOAT_KEYS = ("final_height", "placement_error_cm")


def _partial_csv(rock_seed: int) -> Path:
    return RESULTS_DIR / f"_partial_seed{rock_seed}.csv"


def _write_csv(path: Path, rows: list[dict]) -> None:
    leading = ["row_type", "rock_seed", "ep_seed"]
    fieldnames = leading + sorted({k for r in rows for k in r} - set(leading))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_worker(rock_seed: int) -> int:
    import os

    from rocks_stack.envs.isaac_env import IsaacRockStackEnv
    from rocks_stack.eval.metrics import evaluate_episode
    from rocks_stack.policies.heuristic_place import HeuristicPlacePolicy

    print(f"WORKER start rock_seed={rock_seed}", flush=True)
    env = IsaacRockStackEnv(seed=0, max_steps=MAX_STEPS, headless=True, rock_seed=rock_seed)
    rows: list[dict] = []
    failed = False
    try:
        for ep_seed in range(N_EP_PER_SEED):
            verbose = ep_seed == 0 and rock_seed == 0
            policy = HeuristicPlacePolicy(verbose=verbose)
            m = evaluate_episode(env, policy, max_steps=MAX_STEPS, seed=ep_seed, verbose=verbose)
            row = {"row_type": "episode", "rock_seed": rock_seed, "ep_seed": ep_seed}
            row.update(m)
            rows.append(row)
            print(f"rock_seed={rock_seed} ep_seed={ep_seed} m={m}", flush=True)
    except Exception:
        failed = True
        traceback.print_exc()

    # Persist results BEFORE any sim teardown: simulation_app.close() can spin/deadlock
    # in headless Isaac Sim (confirmed on EC2 — close() burns 118% CPU and never returns).
    # This worker is a disposable subprocess, so we write the partial CSV, then hard-exit
    # via os._exit so the OS reclaims the sim + CUDA context. env.close() is intentionally
    # skipped to avoid the hang.
    _write_csv(_partial_csv(rock_seed), rows)
    print(f"WORKER_DONE rock_seed={rock_seed} wrote {_partial_csv(rock_seed)} ({len(rows)} rows)", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1 if failed else 0)


def _cast_metric_row(row: dict) -> dict:
    m = {}
    for k in BOOL_KEYS:
        if k in row and row[k] != "":
            m[k] = row[k] == "True"
    for k in INT_KEYS:
        if k in row and row[k] != "":
            m[k] = int(float(row[k]))
    for k in FLOAT_KEYS:
        if k in row and row[k] != "":
            m[k] = float(row[k])
    return m


def merge() -> int:
    from rocks_stack.eval.metrics import aggregate_episodes

    all_rows: list[dict] = []
    all_metrics: list[dict] = []
    seeds_found = 0
    grand = {}

    for rock_seed in range(N_ROCK_SEEDS):
        p = _partial_csv(rock_seed)
        if not p.exists():
            print(f"MERGE warn: missing partial for rock_seed={rock_seed}", flush=True)
            continue
        seeds_found += 1
        seed_metrics: list[dict] = []
        with p.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("row_type") != "episode":
                    continue
                clean = {"row_type": "episode", "rock_seed": rock_seed, "ep_seed": row.get("ep_seed", "")}
                m = _cast_metric_row(row)
                clean.update(m)
                all_rows.append(clean)
                seed_metrics.append(m)
        all_metrics.extend(seed_metrics)
        seed_agg = aggregate_episodes(seed_metrics)
        agg_row = {"row_type": "aggregate_per_rock_seed", "rock_seed": rock_seed, "ep_seed": ""}
        agg_row.update(seed_agg)
        all_rows.append(agg_row)

    if all_metrics:
        grand = aggregate_episodes(all_metrics)
        grand_row = {"row_type": "aggregate_grand", "rock_seed": "", "ep_seed": ""}
        grand_row.update(grand)
        all_rows.append(grand_row)

    _write_csv(FINAL_CSV, all_rows)
    print(f"MERGE_DONE wrote {FINAL_CSV} ({len(all_rows)} rows, {seeds_found}/{N_ROCK_SEEDS} seeds)", flush=True)
    print(f"grand: {grand}", flush=True)
    return 0 if seeds_found == N_ROCK_SEEDS else 1


def run_driver() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    self_path = str(Path(__file__).resolve())
    worker_fail = False
    for rock_seed in range(N_ROCK_SEEDS):
        print(f"\n=== DRIVER launching worker rock_seed={rock_seed} ===", flush=True)
        proc = subprocess.run([sys.executable, self_path, "--rock-seed", str(rock_seed)])
        if proc.returncode != 0:
            print(f"WORKER_FAIL rock_seed={rock_seed} rc={proc.returncode}", flush=True)
            worker_fail = True
            break
    merge_rc = merge()
    return 1 if (worker_fail or merge_rc != 0) else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rock-seed", type=int, default=None, help="worker mode: run a single rock_seed")
    args = parser.parse_args()

    if args.rock_seed is not None:
        try:
            return run_worker(args.rock_seed)
        except Exception as exc:
            print(f"WORKER_EXCEPTION rock_seed={args.rock_seed}: {exc}", flush=True)
            traceback.print_exc()
            return 1
    return run_driver()


if __name__ == "__main__":
    raise SystemExit(main())
