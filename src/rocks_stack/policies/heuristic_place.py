from __future__ import annotations

import numpy as np

from .base_policy import Policy


class HeuristicPlacePolicy(Policy):
    """
    Scripted sim policy for kinematic pick/place.

    The Isaac env interprets the returned action as:
        [ee_x, ee_y, ee_z, gripper_cmd, phase_id]
    where gripper_cmd > 0.5 attaches and gripper_cmd < -0.5 detaches.
    """

    PHASES = ("pick", "transport", "place", "wait")
    PHASE_TO_ID = {phase: idx for idx, phase in enumerate(PHASES)}

    def __init__(
        self,
        target_xy: tuple[float, float] | None = None,
        *,
        reach_tol_m: float = 0.02,
        max_phase_steps: int = 180,
        wait_steps: int = 80,
        verbose: bool = False,
    ):
        if target_xy is None:
            self.target_xy = None
        else:
            self.target_xy = tuple(target_xy)
        self.reach_tol_m = float(reach_tol_m)
        self.max_phase_steps = int(max_phase_steps)
        self.wait_steps = int(wait_steps)
        self.verbose = bool(verbose)
        self.reset()

    @property
    def phase(self) -> str:
        return self.PHASES[self._phase_idx]

    def reset(self, seed: int | None = None) -> None:
        del seed
        self._phase_idx = 0
        self._step_in_phase = 0
        self._pick_stage = "above"
        self._place_stage = "above"
        self._last_target = np.array([0.4, 0.0, 0.4], dtype=np.float32)

    def act(self, obs: dict) -> np.ndarray:
        rock_pose = np.asarray(obs["rock_pose"], dtype=np.float32)
        target_pose = np.asarray(obs["target_pose"], dtype=np.float32).copy()
        ee_pose = np.asarray(obs["ee_pose"], dtype=np.float32)
        gripper_state = float(np.asarray(obs["gripper_state"], dtype=np.float32)[0])

        if self.target_xy is not None:
            target_pose[0:2] = np.asarray(self.target_xy, dtype=np.float32)

        ee_target = self._compute_target(rock_pose, target_pose, ee_pose, gripper_state)
        gripper_cmd = self._compute_gripper_cmd(ee_pose, ee_target, gripper_state)

        self._step_in_phase += 1
        self._last_target = ee_target.astype(np.float32)
        return np.array(
            [
                ee_target[0],
                ee_target[1],
                ee_target[2],
                gripper_cmd,
                float(self._phase_idx),
            ],
            dtype=np.float32,
        )

    def _compute_target(
        self,
        rock_pose: np.ndarray,
        target_pose: np.ndarray,
        ee_pose: np.ndarray,
        gripper_state: float,
    ) -> np.ndarray:
        phase = self.phase

        if phase == "pick":
            return self._pick_target(rock_pose, ee_pose, gripper_state)
        if phase == "transport":
            return self._transport_target(target_pose, ee_pose)
        if phase == "place":
            return self._place_target(target_pose, ee_pose, gripper_state)
        return self._wait_target()

    def _pick_target(
        self, rock_pose: np.ndarray, ee_pose: np.ndarray, gripper_state: float
    ) -> np.ndarray:
        rock_xyz = rock_pose[:3]
        above = rock_xyz + np.array([0.0, 0.0, 0.15], dtype=np.float32)
        # 不下降到碰撞高度: kinematic attach 不需物理接触 rock。ee 停 rock 上方 15cm,
        # rock 不被 gripper 推走 → attach offset 垂直 (水平≈0), 消除 4.87cm x 偏。
        low = rock_xyz + np.array([0.0, 0.0, 0.15], dtype=np.float32)

        if self._pick_stage == "above":
            if self._arrived(ee_pose, above) or self._phase_timed_out():
                self._pick_stage = "low"
                self._step_in_phase = 0
                return low
            return above

        if gripper_state > 0.5:
            self._set_phase("transport")
            return self._last_target

        return low

    def _transport_target(self, target_pose: np.ndarray, ee_pose: np.ndarray) -> np.ndarray:
        target = target_pose[:3] + np.array([0.0, 0.0, 0.15], dtype=np.float32)
        if self._arrived(ee_pose, target) or self._phase_timed_out():
            self._set_phase("place")
        return target

    def _place_target(
        self, target_pose: np.ndarray, ee_pose: np.ndarray, gripper_state: float
    ) -> np.ndarray:
        above = target_pose[:3] + np.array([0.0, 0.0, 0.20], dtype=np.float32)
        # 补偿 attach 时 offset_z≈-0.15 (ee 在 rock 上方 15cm attach): ee 到 target+0.18,
        # rock = ee + offset_z ≈ target+0.03, detach 后短距落到 target。
        low = target_pose[:3] + np.array([0.0, 0.0, 0.18], dtype=np.float32)

        if self._place_stage == "above":
            if self._arrived(ee_pose, above) or self._phase_timed_out():
                self._place_stage = "low"
                self._step_in_phase = 0
                return low
            return above

        if gripper_state <= 0.5 and self._step_in_phase > 1:
            self._set_phase("wait")
            return self._last_target

        return low

    def _wait_target(self) -> np.ndarray:
        if self._step_in_phase >= self.wait_steps:
            return self._last_target
        return self._last_target

    def _compute_gripper_cmd(
        self, ee_pose: np.ndarray, ee_target: np.ndarray, gripper_state: float
    ) -> float:
        if self.phase == "pick" and self._pick_stage == "low":
            if gripper_state <= 0.5 and (
                self._arrived(ee_pose, ee_target) or self._phase_timed_out()
            ):
                return 1.0
        if self.phase == "place" and self._place_stage == "low":
            if gripper_state > 0.5 and (
                self._arrived(ee_pose, ee_target) or self._phase_timed_out()
            ):
                return -1.0
        return 0.0

    def _arrived(self, ee_pose: np.ndarray, target_xyz: np.ndarray) -> bool:
        return float(np.linalg.norm(ee_pose[:3] - target_xyz[:3])) < self.reach_tol_m

    def _phase_timed_out(self) -> bool:
        return self._step_in_phase >= self.max_phase_steps

    def _set_phase(self, phase: str) -> None:
        phase_idx = self.PHASE_TO_ID[phase]
        if phase_idx == self._phase_idx:
            return
        if self.verbose:
            print(f"phase {self.phase} -> {phase}", flush=True)
        self._phase_idx = phase_idx
        self._step_in_phase = 0
