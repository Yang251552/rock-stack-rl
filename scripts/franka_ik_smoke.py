from __future__ import annotations

import traceback


def _load_franka_cfg():
    # 用 HIGH_PD 版: 普通 FRANKA_PANDA_CFG 增益软 (为 RL 调), IK 位置跟踪会振荡;
    # HIGH_PD 高刚度增益专为 task-space IK 跟踪 (Isaac Lab 官方 run_diff_ik.py 用的就是它)。
    try:
        from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

        print("FRANKA cfg import OK: FRANKA_PANDA_HIGH_PD_CFG (high-PD for IK)", flush=True)
        return FRANKA_PANDA_HIGH_PD_CFG
    except ImportError:
        from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

        print(
            "FRANKA cfg import OK: FRANKA_PANDA_HIGH_PD_CFG (robots.franka fallback)",
            flush=True,
        )
        return FRANKA_PANDA_HIGH_PD_CFG


def _body_pose_w(robot, body_id: int):
    if hasattr(robot.data, "body_pose_w"):
        return robot.data.body_pose_w[:, body_id]
    return robot.data.body_state_w[:, body_id, 0:7]


def main() -> int:
    print("FRANKA_IK_SMOKE start", flush=True)

    simulation_app = None

    try:
        from isaaclab.app import AppLauncher

        app_launcher = AppLauncher(headless=True)
        simulation_app = app_launcher.app
        print("APP launch OK", flush=True)

        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from isaaclab.utils.math import subtract_frame_transforms

        print("Isaac Lab imports OK", flush=True)

        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=0.01, device="cuda:0")
        )
        print("SimulationContext OK", flush=True)

        sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
        light_cfg = sim_utils.DomeLightCfg(intensity=3000.0)
        light_cfg.func("/World/Light", light_cfg)
        print("Ground + light OK", flush=True)

        franka_cfg = _load_franka_cfg().replace(prim_path="/World/Franka")
        robot = Articulation(cfg=franka_cfg)
        print("FRANKA load OK: /World/Franka", flush=True)

        diff_ik_cfg = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=False,
            ik_method="dls",
        )
        diff_ik = DifferentialIKController(diff_ik_cfg, num_envs=1, device=sim.device)
        print("DifferentialIKController OK", flush=True)

        sim.reset()
        sim_dt = sim.get_physics_dt()
        robot.update(sim_dt)
        print("sim.reset OK", flush=True)

        joint_ids, joint_names = robot.find_joints("panda_joint.*")
        body_ids, body_names = robot.find_bodies("panda_hand")
        if len(joint_ids) != 7:
            raise RuntimeError(f"Expected 7 panda arm joints, got {len(joint_ids)}: {joint_names}")
        if len(body_ids) != 1:
            raise RuntimeError(f"Expected one panda_hand body, got {len(body_ids)}: {body_names}")

        hand_body_id = body_ids[0]
        if robot.is_fixed_base:
            hand_jacobian_id = hand_body_id - 1
        else:
            hand_jacobian_id = hand_body_id

        print(
            "Index resolve OK: "
            f"joint_ids={joint_ids}, joint_names={joint_names}, "
            f"hand_body_id={hand_body_id}, hand_jacobian_id={hand_jacobian_id}",
            flush=True,
        )

        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        robot.reset()
        robot.update(sim_dt)
        print("FRANKA joint reset OK", flush=True)

        ee_target_pos_w = torch.tensor([[0.4, 0.0, 0.4]], device=sim.device)
        ee_target_quat_w = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=sim.device)
        root_pose_w = robot.data.root_pose_w
        ee_target_pos_b, ee_target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_target_pos_w,
            ee_target_quat_w,
        )
        ik_command = torch.cat((ee_target_pos_b, ee_target_quat_b), dim=1)

        diff_ik.reset()
        diff_ik.set_command(ik_command)
        joint_pos_des = robot.data.joint_pos[:, joint_ids].clone()
        print(
            "IK target set OK: "
            f"pos_w={ee_target_pos_w[0].detach().cpu().numpy().tolist()}, "
            f"quat_wxyz={ee_target_quat_w[0].detach().cpu().numpy().tolist()}",
            flush=True,
        )

        for step in range(150):
            jacobian = robot.root_physx_view.get_jacobians()[
                :, hand_jacobian_id, :, joint_ids
            ]
            ee_pose_w = _body_pose_w(robot, hand_body_id)
            root_pose_w = robot.data.root_pose_w
            joint_pos = robot.data.joint_pos[:, joint_ids]

            ee_pos_b, ee_quat_b = subtract_frame_transforms(
                root_pose_w[:, 0:3],
                root_pose_w[:, 3:7],
                ee_pose_w[:, 0:3],
                ee_pose_w[:, 3:7],
            )
            joint_pos_des = diff_ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

            robot.set_joint_position_target(joint_pos_des, joint_ids=joint_ids)
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim_dt)

            if step in (0, 49, 99, 149):
                ee_pos_w = _body_pose_w(robot, hand_body_id)[:, 0:3]
                err = torch.linalg.norm(ee_pos_w - ee_target_pos_w, dim=1).item()
                print(f"IK step {step + 1}/150: ee_pos_error={err:.6f} m", flush=True)

        final_ee_pos_w = _body_pose_w(robot, hand_body_id)[:, 0:3]
        final_err = torch.linalg.norm(final_ee_pos_w - ee_target_pos_w, dim=1).item()
        print(
            "Final ee position: "
            f"actual={final_ee_pos_w[0].detach().cpu().numpy().tolist()}, "
            f"target={ee_target_pos_w[0].detach().cpu().numpy().tolist()}, "
            f"L2={final_err:.6f} m",
            flush=True,
        )

        if final_err < 0.05:
            print("FRANKA_IK_SMOKE PASS", flush=True)
            return 0

        print(f"FRANKA_IK_SMOKE FAIL: ee_pos_error={final_err:.6f} >= 0.05", flush=True)
        return 1
    except Exception as exc:
        print(f"FRANKA_IK_SMOKE FAIL: {exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        if simulation_app is not None:
            simulation_app.close()
            print("simulation_app.close OK", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
