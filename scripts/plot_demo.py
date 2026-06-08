from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

NUMERIC_KEYS = ("step", "rock_x", "rock_y", "rock_z", "ee_x", "ee_y", "ee_z", "target_x", "target_y", "target_z", "placement_error_cm")


def _read_traj(path: Path) -> dict:
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            clean = dict(row)
            for key in NUMERIC_KEYS:
                clean[key] = float(row[key])
            clean["success"] = row["success"] == "True"
            rows.append(clean)
    if not rows:
        raise ValueError(f"empty trajectory CSV: {path}")
    return {"path": path, "rows": rows}


def _seed_label(path: Path) -> tuple[str, str]:
    match = re.search(r"traj_seed(\d+)_ep(\d+)\.csv$", path.name)
    if match:
        return match.group(1), match.group(2)
    return "?", "?"


def _series(rows: list[dict], key: str) -> list[float]:
    return [row[key] for row in rows]


def _set_limits(ax, xs: list[float], ys: list[float], pad: float = 0.04) -> None:
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    span = max(xmax - xmin, ymax - ymin, pad)
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    half = span / 2 + pad
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)


def _plot_top(ax, rows: list[dict]) -> None:
    rx, ry = _series(rows, "rock_x"), _series(rows, "rock_y")
    ex, ey = _series(rows, "ee_x"), _series(rows, "ee_y")
    target = (rows[0]["target_x"], rows[0]["target_y"])
    ax.plot(rx, ry, "-o", color="#1f77b4", markersize=2.5, linewidth=1.4, label="rock")
    ax.plot(ex, ey, "--", color="#7f7f7f", alpha=0.45, linewidth=1.0, label="ee")
    ax.scatter(rx[0], ry[0], s=42, marker="o", color="#1f77b4", edgecolor="white", zorder=4)
    ax.scatter(target[0], target[1], s=110, marker="*", color="#2ca02c", edgecolor="black", zorder=5)
    ax.add_patch(Circle(target, 0.02, fill=False, color="#2ca02c", linewidth=1.4))
    ax.scatter(rx[-1], ry[-1], s=72, marker="x", color="#d62728", linewidth=2.0, zorder=6)
    _set_limits(ax, rx + ex + [target[0]], ry + ey + [target[1]])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.25, linewidth=0.6)


def _plot_zoom(ax, trajectories: list[dict]) -> None:
    """Overlay each episode's landing point around the shared target (zoomed)."""
    target = (trajectories[0]["rows"][0]["target_x"], trajectories[0]["rows"][0]["target_y"])
    ax.add_patch(Circle(target, 0.02, fill=False, color="#2ca02c", linewidth=1.8, zorder=3))
    ax.scatter(target[0], target[1], s=200, marker="*", color="#2ca02c", edgecolor="black", zorder=4, label="target (±2cm)")
    for traj in trajectories:
        rows = traj["rows"]
        rock_seed, ep_seed = _seed_label(traj["path"])
        success = rows[-1]["success"]
        err = rows[-1]["placement_error_cm"]
        color = "#2ca02c" if success else "#d62728"
        tail = rows[-40:]
        ax.plot(_series(tail, "rock_x"), _series(tail, "rock_y"), "-", color=color, alpha=0.35, linewidth=1.2, zorder=2)
        ax.scatter(
            rows[-1]["rock_x"], rows[-1]["rock_y"], s=130, marker="X", color=color,
            edgecolor="black", linewidth=1.0, zorder=5,
            label=f"seed{rock_seed}: {'success' if success else 'FAIL'} {err:.2f}cm",
        )
    ax.set_xlim(target[0] - 0.045, target[0] + 0.045)
    ax.set_ylim(target[1] - 0.045, target[1] + 0.045)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Landing zone (zoom): success inside tolerance, flat rock slips outside", fontsize=10)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", fontsize=8)


def plot(inputs: list[Path], out: Path) -> None:
    trajectories = [_read_traj(path) for path in inputs]
    n = len(trajectories)
    fig = plt.figure(figsize=(5.2 * n, 9.6))
    gs = fig.add_gridspec(2, n, height_ratios=[1.15, 1.0])
    for col, traj in enumerate(trajectories):
        rows = traj["rows"]
        rock_seed, ep_seed = _seed_label(traj["path"])
        success = rows[-1]["success"]
        err = rows[-1]["placement_error_cm"]
        ax_top = fig.add_subplot(gs[0, col])
        _plot_top(ax_top, rows)
        title_color = "#2ca02c" if success else "#d62728"
        status = "SUCCESS" if success else "FAIL"
        ax_top.set_title(
            f"rock_seed={rock_seed} ep_seed={ep_seed} — top view\n{status} err={err:.2f}cm",
            color=title_color,
        )
        if col == 0:
            ax_top.legend(loc="upper right", fontsize=8)
    ax_zoom = fig.add_subplot(gs[1, :])
    _plot_zoom(ax_zoom, trajectories)
    fig.suptitle("Heuristic pick-place: success vs failure (flat-rock slip past target)", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"PLOT_DONE wrote {out}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot one or more dumped demo trajectories.")
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("media/heuristic_demo.png"))
    args = parser.parse_args()
    plot(args.inputs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
