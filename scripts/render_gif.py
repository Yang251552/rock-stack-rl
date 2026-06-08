from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

MAX_STEPS = 700


def run(rock_seed: int, ep_seed: int, out_path: Path, max_render_steps: int, stride: int) -> None:
    # Isaac Sim must be launched (with cameras) before importing any isaaclab modules.
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=True, enable_cameras=True)
    sim_app = app_launcher.app
    print("APP launch OK (enable_cameras=True)", flush=True)

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg

    from rocks_stack.envs import isaac_env
    from rocks_stack.policies.heuristic_place import HeuristicPlacePolicy

    # Reuse this camera-enabled app inside the env (it would otherwise launch its
    # own headless app without the rendering pipeline).
    isaac_env._SIMULATION_APP = sim_app
    isaac_env._APP_LAUNCHER = app_launcher

    env = isaac_env.IsaacRockStackEnv(seed=0, max_steps=MAX_STEPS, headless=True, rock_seed=rock_seed)
    cam = Camera(
        cfg=CameraCfg(
            prim_path="/World/demo_cam",
            update_period=0.0,
            height=384,
            width=512,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 50.0)),
        )
    )
    obs = env.reset(seed=ep_seed)
    policy = HeuristicPlacePolicy()
    policy.reset(seed=ep_seed)
    cam.set_world_poses_from_view(
        torch.tensor([[1.65, -1.25, 1.05]], device=env.sim.device),
        torch.tensor([[0.5, 0.0, 0.08]], device=env.sim.device),
    )
    print("scene + camera ready", flush=True)

    frames: list[np.ndarray] = []

    def grab() -> None:
        rgb = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        frames.append(rgb)

    # Warm up the render pipeline (arm holds its reset pose) so the first
    # recorded frame is a real image rather than a blank/gray buffer.
    for _ in range(6):
        env.sim.step()
        cam.update(env.dt)
    grab()
    done = False
    steps = 0
    while not done and steps < min(max_render_steps, MAX_STEPS):
        action = policy.act(obs)
        obs, _, done, _ = env.step(action)
        steps += 1
        cam.update(env.dt)
        if steps % stride == 0:
            grab()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio

    imageio.mimsave(out_path, frames, duration=1.0 / 12.0, loop=0)
    print(f"GIF_DONE rock_seed={rock_seed} ep_seed={ep_seed} frames={len(frames)} wrote {out_path}", flush=True)
    sys.stdout.flush()
    os._exit(0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render one heuristic episode to an animated GIF.")
    parser.add_argument("--rock-seed", type=int, default=0)
    parser.add_argument("--ep-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("media/heuristic_demo.gif"))
    parser.add_argument("--max-render-steps", type=int, default=180)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    try:
        run(args.rock_seed, args.ep_seed, args.out, args.max_render_steps, args.stride)
    except Exception:
        print("GIF_FAIL", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
