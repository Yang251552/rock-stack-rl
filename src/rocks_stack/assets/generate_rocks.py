from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


GRANITE_DENSITY_KG_M3 = 2700.0


def generate_rock(seed: int, scale_range: tuple[float, float] = (0.05, 0.15)) -> trimesh.Trimesh:
    """
    Procedurally generate one irregular convex rock.

    Args:
        seed: numpy RNG seed; same seed -> identical mesh.
        scale_range: (min_edge, max_edge) bounding-box edge length in meters.

    Returns:
        trimesh.Trimesh: convex hull of N=8..16 uniformly-sampled 3D points,
                        watertight, with mass density = 2700 kg/m^3 (granite).
                        Mesh is centered at origin.
    """
    min_edge, max_edge = scale_range
    if min_edge <= 0 or max_edge <= 0 or min_edge > max_edge:
        raise ValueError("scale_range must be positive and ordered as (min_edge, max_edge)")

    rng = np.random.default_rng(seed)
    point_count = int(rng.integers(8, 17))
    points = rng.uniform(-0.5, 0.5, size=(point_count, 3))
    points *= rng.uniform(0.65, 1.35, size=(1, 3))

    mesh = trimesh.Trimesh(vertices=points, process=True).convex_hull
    mesh.apply_translation(-mesh.centroid)

    extents = mesh.bounding_box.extents
    longest_extent = float(np.max(extents))
    if longest_extent <= 0:
        raise RuntimeError("generated degenerate rock mesh")

    target_extent = float(rng.uniform(min_edge, max_edge))
    mesh.apply_scale(target_extent / longest_extent)
    mesh.apply_translation(-mesh.centroid)
    mesh.density = GRANITE_DENSITY_KG_M3

    return mesh


def _set_axes_equal(ax) -> None:
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()], dtype=float)
    center = limits.mean(axis=1)
    radius = 0.5 * float(np.max(limits[:, 1] - limits[:, 0]))
    ax.set_xlim3d(center[0] - radius, center[0] + radius)
    ax.set_ylim3d(center[1] - radius, center[1] + radius)
    ax.set_zlim3d(center[2] - radius, center[2] + radius)


def _plot_rock(ax, mesh: trimesh.Trimesh, title: str) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces = mesh.vertices[mesh.faces]
    collection = Poly3DCollection(
        faces,
        facecolor="#9b8f7e",
        edgecolor="#3d3933",
        linewidth=0.35,
        alpha=0.95,
    )
    ax.add_collection3d(collection)

    bounds = mesh.bounds
    padding = 0.01
    ax.set_xlim(bounds[0, 0] - padding, bounds[1, 0] + padding)
    ax.set_ylim(bounds[0, 1] - padding, bounds[1, 1] + padding)
    ax.set_zlim(bounds[0, 2] - padding, bounds[1, 2] + padding)
    _set_axes_equal(ax)
    ax.view_init(elev=24, azim=35)
    ax.set_title(title, fontsize=8)
    ax.set_axis_off()


def _render_preview(rocks: list[trimesh.Trimesh], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 12))
    for index, rock in enumerate(rocks):
        ax = fig.add_subplot(5, 4, index + 1, projection="3d")
        _plot_rock(ax, rock, f"seed={index}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    rocks = [generate_rock(seed) for seed in range(20)]
    output_path = Path(__file__).resolve().parents[3] / "media" / "rocks_preview.png"
    _render_preview(rocks, output_path)

    for seed, rock in enumerate(rocks):
        print(
            f"seed={seed:02d} "
            f"volume={rock.volume:.8f} "
            f"mass={rock.mass:.8f} "
            f"vertex_count={len(rock.vertices)}"
        )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
