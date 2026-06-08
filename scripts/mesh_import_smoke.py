from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def main() -> int:
    print("MESH_IMPORT_SMOKE start", flush=True)
    simulation_app = None
    work_dir = Path(tempfile.mkdtemp(prefix="rock_mesh_smoke_"))

    try:
        from isaaclab.app import AppLauncher

        app_launcher = AppLauncher(headless=True)
        simulation_app = app_launcher.app
        print("APP launch OK", flush=True)
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
        from rocks_stack.assets import generate_rock

        try:
            ConvexHullPropertiesCfg = sim_utils.ConvexHullPropertiesCfg
        except AttributeError:
            from isaaclab.sim.schemas.schemas_cfg import ConvexHullPropertiesCfg
        print("Isaac Lab imports OK", flush=True)

        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device="cuda:0"))
        print("SimulationContext OK", flush=True)
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/ground", ground_cfg)
        print("Ground OK", flush=True)
        mesh = generate_rock(seed=0)
        print(f"Rock mesh generated OK: vertices={len(mesh.vertices)}", flush=True)
        obj_path = work_dir / "rock_000.obj"
        mesh.export(obj_path)
        print(f"OBJ export OK: {obj_path}", flush=True)
        converter = MeshConverter(
            MeshConverterCfg(
                asset_path=str(obj_path),
                usd_dir=str(work_dir / "usd"),
                usd_file_name="rock_000.usd",
                force_usd_conversion=True,
                make_instanceable=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=float(mesh.mass)),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mesh_collision_props=ConvexHullPropertiesCfg(hull_vertex_limit=64),
            )
        )
        print(f"MeshConverter OK: usd={converter.usd_path}", flush=True)
        rock = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Rock",
                spawn=sim_utils.UsdFileCfg(usd_path=converter.usd_path),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(0.0, 0.0, 0.3),
                    rot=(1.0, 0.0, 0.0, 0.0),
                ),
            )
        )
        print("RigidObject created OK", flush=True)
        sim.reset()
        sim_dt = sim.get_physics_dt()
        rock.update(sim_dt)
        print("sim.reset OK", flush=True)
        rock_z = float(rock.data.root_pos_w[0, 2].detach().cpu().item())
        for step in range(60):
            sim.step()
            rock.update(sim_dt)
            if (step + 1) % 20 == 0:
                rock_z = float(rock.data.root_pos_w[0, 2].detach().cpu().item())
                print(f"step={step + 1} rock_z={rock_z:.6f}", flush=True)

        landed_ok = 0.0 <= rock_z <= 0.05
        print(
            f"MESH_IMPORT_SMOKE PASS rock_final_z={rock_z:.6f} landed_ok={landed_ok}",
            flush=True,
        )
        return 0 if landed_ok else 1
    except Exception as exc:
        print(f"MESH_IMPORT_SMOKE FAIL {exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        if simulation_app is not None:
            simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
