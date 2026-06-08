from __future__ import annotations

from typing import Any

import numpy as np


_APP_LAUNCHER: Any | None = None
_SIMULATION_APP: Any | None = None


def _ensure_simulation_app(*, headless: bool) -> Any:
    """Start Isaac Sim once per Python process, before importing Isaac Lab modules."""
    global _APP_LAUNCHER, _SIMULATION_APP

    if _SIMULATION_APP is None:
        from isaaclab.app import AppLauncher

        _APP_LAUNCHER = AppLauncher(headless=headless)
        _SIMULATION_APP = _APP_LAUNCHER.app
    return _SIMULATION_APP


class IsaacRockStackEnv:
    """Isaac Lab-backed single-rock Franka pick/place environment."""

    OBS_KEYS = ("rock_pose", "target_pose", "ee_pose", "gripper_state", "last_contact")
    ACTION_PHASES = ("pick", "transport", "place", "wait")

    def __init__(
        self,
        *,
        seed: int = 0,
        max_steps: int = 200,
        headless: bool = True,
        device: str = "cuda:0",
        rock_seed: int = 0,
        rock_xy_jitter_cm: float = 5.0,
        rock_yaw_jitter_deg: float = 30.0,
    ):
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.headless = bool(headless)
        self.device = str(device)
        self.rock_seed = int(rock_seed)
        self._rock_xy_jitter_m = float(rock_xy_jitter_cm) / 100.0
        self._rock_yaw_jitter_rad = float(np.deg2rad(rock_yaw_jitter_deg))
        self.step_count = 0

        self.simulation_app = _ensure_simulation_app(headless=self.headless)

        import tempfile
        from pathlib import Path

        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
        from isaaclab.utils.math import subtract_frame_transforms
        from rocks_stack.assets import generate_rock

        try:
            ConvexHullPropertiesCfg = sim_utils.ConvexHullPropertiesCfg
        except AttributeError:
            from isaaclab.sim.schemas.schemas_cfg import ConvexHullPropertiesCfg

        self._torch = torch
        self._sim_utils = sim_utils
        self._Articulation = Articulation
        self._RigidObject = RigidObject
        self._RigidObjectCfg = RigidObjectCfg
        self._DifferentialIKController = DifferentialIKController
        self._DifferentialIKControllerCfg = DifferentialIKControllerCfg
        self._subtract_frame_transforms = subtract_frame_transforms

        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=0.01, device=self.device)
        )
        self.dt = float(self.sim.get_physics_dt())

        sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
        sim_utils.DomeLightCfg(intensity=3000.0).func(
            "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0)
        )

        self._rock_work_dir = Path(tempfile.mkdtemp(prefix=f"rock_env_{self.rock_seed}_"))
        rock_mesh = generate_rock(seed=self.rock_seed)
        obj_path = self._rock_work_dir / "rock.obj"
        rock_mesh.export(obj_path)
        converter = MeshConverter(
            MeshConverterCfg(
                asset_path=str(obj_path),
                usd_dir=str(self._rock_work_dir / "usd"),
                usd_file_name="rock.usd",
                force_usd_conversion=True,
                make_instanceable=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=float(rock_mesh.mass)),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                mesh_collision_props=ConvexHullPropertiesCfg(hull_vertex_limit=64),
            )
        )
        self._rock_usd_path = converter.usd_path
        self._rock_mesh_mass = float(rock_mesh.mass)

        self._rock_init_pos = (0.5, -0.2, 0.05)
        self._rock_init_quat_wxyz = (1.0, 0.0, 0.0, 0.0)
        self._target_pos = (0.5, 0.2, 0.05)
        self._target_quat_wxyz = (1.0, 0.0, 0.0, 0.0)
        self._ee_default_target_pos = (0.4, 0.0, 0.4)
        self._ee_target_quat_wxyz = (0.0, 1.0, 0.0, 0.0)
        self._gripper_state = 0.0
        self._attached = False
        self._attach_offset_w = None

        self.rock = self._make_rock()
        self.robot = self._make_franka()
        self.diff_ik = self._make_diff_ik()

        self.sim.reset()
        self._resolve_robot_indices()
        self._reset_robot_state()
        self.rock.update(self.dt)
        self.robot.update(self.dt)
        self.set_ee_target(self._ee_default_target_pos, self._ee_target_quat_wxyz)
        self._obs = self._make_obs()

    def reset(self, seed: int) -> dict:
        self.seed = int(seed)
        self.step_count = 0
        self._gripper_state = 0.0
        self._attached = False
        self._attach_offset_w = None

        rng = np.random.default_rng(self.seed)
        base_x, base_y, base_z = (0.5, -0.2, 0.05)
        dx = float(rng.uniform(-self._rock_xy_jitter_m, self._rock_xy_jitter_m))
        dy = float(rng.uniform(-self._rock_xy_jitter_m, self._rock_xy_jitter_m))
        yaw = float(rng.uniform(-self._rock_yaw_jitter_rad, self._rock_yaw_jitter_rad))
        self._rock_init_pos = (base_x + dx, base_y + dy, base_z)
        self._rock_init_quat_wxyz = (
            float(np.cos(yaw / 2)),
            0.0,
            0.0,
            float(np.sin(yaw / 2)),
        )

        self.sim.reset()
        self._reset_rock_state()
        self._reset_robot_state()
        self.set_ee_target(self._ee_default_target_pos, self._ee_target_quat_wxyz)
        self.rock.write_data_to_sim()
        self.robot.write_data_to_sim()
        self.sim.step()
        self.rock.update(self.dt)
        self.robot.update(self.dt)
        self._obs = self._make_obs()
        return self._copy_obs()

    def step(self, action) -> tuple[dict, float, bool, dict]:
        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_arr.size >= 3:
            self.set_ee_target(action_arr[:3], self._ee_target_quat_wxyz)
        gripper_cmd = float(action_arr[3]) if action_arr.size >= 4 else 0.0
        phase_idx = int(round(float(action_arr[4]))) if action_arr.size >= 5 else -1

        if gripper_cmd > 0.5:
            self.attach_rock()
        elif gripper_cmd < -0.5:
            self.detach_rock()

        self._apply_ik_step()
        if self._attached:
            self._sync_attached_rock_to_ee()

        self.robot.write_data_to_sim()
        self.sim.step()
        self.robot.update(self.dt)

        if self._attached:
            self._sync_attached_rock_to_ee()
        self.rock.update(self.dt)

        self.step_count += 1
        self._obs = self._make_obs()
        done = self.step_count >= self.max_steps
        phase = (
            self.ACTION_PHASES[phase_idx]
            if 0 <= phase_idx < len(self.ACTION_PHASES)
            else "unknown"
        )
        return self._copy_obs(), 0.0, done, {"phase": phase, "attached": self._attached}

    def set_ee_target(self, pos_w, quat_w) -> None:
        """Set the next absolute world-frame end-effector pose target for IK."""
        torch = self._torch

        pos_w_t = torch.as_tensor(
            pos_w, dtype=torch.float32, device=self.sim.device
        ).reshape(1, 3)
        quat_w_t = torch.as_tensor(
            quat_w, dtype=torch.float32, device=self.sim.device
        ).reshape(1, 4)
        root_pose_w = self.robot.data.root_pose_w
        target_pos_b, target_quat_b = self._subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            pos_w_t,
            quat_w_t,
        )
        self._ee_target_pos_w = pos_w_t
        self._ee_target_quat_w = quat_w_t
        self.diff_ik.set_command(torch.cat((target_pos_b, target_quat_b), dim=1))

    def attach_rock(self) -> None:
        """Kinematically attach the rock to the current end-effector pose."""
        if self._attached:
            return

        ee_pos_w = self._read_ee_pose_w_tensor()[:, 0:3]
        rock_pos_w = self.rock.data.root_pos_w[:, 0:3]
        self._attach_offset_w = (rock_pos_w - ee_pos_w).clone()
        self._attached = True
        self._gripper_state = 1.0
        self._sync_attached_rock_to_ee()

    def detach_rock(self) -> None:
        """Release the kinematically attached rock back to normal dynamics."""
        self._attached = False
        self._attach_offset_w = None
        self._gripper_state = 0.0
        root_velocity = self._torch.zeros(
            (1, 6), dtype=self._torch.float32, device=self.sim.device
        )
        self.rock.write_root_velocity_to_sim(root_velocity)

    def render(self, mode: str = "rgb_array") -> np.ndarray:
        del mode
        return np.zeros((128, 128, 3), dtype=np.uint8)

    def close(self) -> None:
        global _APP_LAUNCHER, _SIMULATION_APP

        if _SIMULATION_APP is not None:
            _SIMULATION_APP.close()
            _SIMULATION_APP = None
            _APP_LAUNCHER = None

    def _make_rock(self) -> Any:
        sim_utils = self._sim_utils
        RigidObject = self._RigidObject
        RigidObjectCfg = self._RigidObjectCfg

        rock_cfg = RigidObjectCfg(
            prim_path="/World/Rock",
            spawn=sim_utils.UsdFileCfg(usd_path=self._rock_usd_path),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=self._rock_init_pos,
                rot=self._rock_init_quat_wxyz,
            ),
        )
        return RigidObject(cfg=rock_cfg)

    def _make_franka(self) -> Any:
        try:
            from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG
        except ImportError:
            from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

        franka_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/Franka")
        return self._Articulation(cfg=franka_cfg)

    def _make_diff_ik(self) -> Any:
        diff_ik_cfg = self._DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
        )
        return self._DifferentialIKController(
            diff_ik_cfg, num_envs=1, device=self.sim.device
        )

    def _resolve_robot_indices(self) -> None:
        joint_ids, joint_names = self.robot.find_joints("panda_joint.*")
        body_ids, body_names = self.robot.find_bodies("panda_hand")
        if len(joint_ids) != 7:
            raise RuntimeError(f"Expected 7 panda arm joints, got {len(joint_ids)}: {joint_names}")
        if len(body_ids) != 1:
            raise RuntimeError(f"Expected one panda_hand body, got {len(body_ids)}: {body_names}")

        self._franka_joint_ids = joint_ids
        self._hand_body_id = body_ids[0]
        self._hand_jacobian_id = (
            self._hand_body_id - 1 if self.robot.is_fixed_base else self._hand_body_id
        )

    def _reset_robot_state(self) -> None:
        joint_pos = self.robot.data.default_joint_pos.clone()
        joint_vel = self.robot.data.default_joint_vel.clone()
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel)
        self.robot.reset()
        self.robot.update(self.dt)
        self.diff_ik.reset()

    def _reset_rock_state(self) -> None:
        torch = self._torch

        root_pose = torch.tensor(
            [(*self._rock_init_pos, *self._rock_init_quat_wxyz)],
            dtype=torch.float32,
            device=self.device,
        )
        root_velocity = torch.zeros((1, 6), dtype=torch.float32, device=self.device)
        self.rock.write_root_pose_to_sim(root_pose)
        self.rock.write_root_velocity_to_sim(root_velocity)

    def _apply_ik_step(self) -> None:
        jacobian = self.robot.root_physx_view.get_jacobians()[
            :, self._hand_jacobian_id, :, self._franka_joint_ids
        ]
        ee_pose_w = self._read_ee_pose_w_tensor()
        root_pose_w = self.robot.data.root_pose_w
        joint_pos = self.robot.data.joint_pos[:, self._franka_joint_ids]

        ee_pos_b, ee_quat_b = self._subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],
            ee_pose_w[:, 3:7],
        )
        joint_pos_des = self.diff_ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
        self.robot.set_joint_position_target(
            joint_pos_des, joint_ids=self._franka_joint_ids
        )

    def _sync_attached_rock_to_ee(self) -> None:
        torch = self._torch

        if self._attach_offset_w is None:
            self._attach_offset_w = torch.tensor(
                [[0.0, 0.0, -0.05]], dtype=torch.float32, device=self.sim.device
            )
        ee_pose_w = self._read_ee_pose_w_tensor()
        root_pose = torch.cat(
            (ee_pose_w[:, 0:3] + self._attach_offset_w, ee_pose_w[:, 3:7]),
            dim=1,
        )
        root_velocity = torch.zeros((1, 6), dtype=torch.float32, device=self.sim.device)
        self.rock.write_root_pose_to_sim(root_pose)
        self.rock.write_root_velocity_to_sim(root_velocity)

    def _read_ee_pose_w_tensor(self):
        if hasattr(self.robot.data, "body_pose_w"):
            return self.robot.data.body_pose_w[:, self._hand_body_id]
        return self.robot.data.body_state_w[:, self._hand_body_id, 0:7]

    def _make_obs(self) -> dict:
        return {
            "rock_pose": self._read_rock_pose(),
            "target_pose": np.concatenate(
                [
                    np.array(self._target_pos, dtype=np.float32),
                    self._quat_wxyz_to_xyzw_np(
                        np.array(self._target_quat_wxyz, dtype=np.float32)
                    ),
                ]
            ),
            "ee_pose": self._read_ee_pose(),
            "gripper_state": np.array([self._gripper_state], dtype=np.float32),
            "last_contact": np.zeros(3, dtype=np.float32),
        }

    def _read_rock_pose(self) -> np.ndarray:
        root_pos_w = self.rock.data.root_pos_w[0].detach().cpu().numpy()
        root_quat_wxyz = self.rock.data.root_quat_w[0].detach().cpu().numpy()
        root_quat_xyzw = root_quat_wxyz[[1, 2, 3, 0]]
        return np.concatenate([root_pos_w, root_quat_xyzw]).astype(np.float32)

    def _read_ee_pose(self) -> np.ndarray:
        ee_pose_w = self._read_ee_pose_w_tensor()[0].detach().cpu().numpy()
        ee_quat_xyzw = ee_pose_w[3:7][[1, 2, 3, 0]]
        return np.concatenate([ee_pose_w[0:3], ee_quat_xyzw]).astype(np.float32)

    @staticmethod
    def _quat_wxyz_to_xyzw_np(quat_wxyz: np.ndarray) -> np.ndarray:
        return quat_wxyz[[1, 2, 3, 0]].astype(np.float32)

    def _copy_obs(self) -> dict:
        return {key: self._obs[key].copy() for key in self.OBS_KEYS}
