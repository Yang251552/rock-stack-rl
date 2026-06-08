from __future__ import annotations

import numpy as np


class RockStackEnv:
    """
    Sim-backend-agnostic env skeleton.
    Phase 0: return constant obs/reward/done without binding Isaac Lab / MJX.
    Phase 1: bind a sim backend without breaking this public interface.
    """

    OBS_KEYS = ("rock_pose", "target_pose", "ee_pose", "gripper_state", "last_contact")

    def __init__(self, *, seed: int = 0, max_steps: int = 200):
        self.seed = int(seed)
        self.max_steps = int(max_steps)
        self.step_count = 0
        self._obs = self._make_obs()

    def reset(self, seed: int) -> dict:
        """
        Return obs dict with EXACT keys/shapes/dtypes:
            rock_pose       (7,) float32
            target_pose     (7,) float32
            ee_pose         (7,) float32
            gripper_state   (1,) float32
            last_contact    (3,) float32
        """
        self.seed = int(seed)
        self.step_count = 0
        self._obs = self._make_obs()
        return self._copy_obs()

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        """
        Args:
            action: array-like shape (5,) = (dx, dy, dz, dyaw, gripper_open_signal).
        Returns:
            (obs, reward, done, info).
        """
        del action
        self.step_count += 1
        done = self.step_count >= self.max_steps
        return self._copy_obs(), 0.0, done, {"phase": "skeleton"}

    def render(self, mode: str = "rgb_array") -> np.ndarray:
        """Phase 0 placeholder: return a black RGB frame."""
        del mode
        return np.zeros((128, 128, 3), dtype=np.uint8)

    @staticmethod
    def _make_obs() -> dict:
        quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return {
            "rock_pose": np.concatenate(
                [np.array([0.3, 0.0, 0.05], dtype=np.float32), quat_xyzw]
            ),
            "target_pose": np.concatenate(
                [np.array([0.5, 0.0, 0.1], dtype=np.float32), quat_xyzw]
            ),
            "ee_pose": np.concatenate(
                [np.array([0.0, 0.0, 0.0], dtype=np.float32), quat_xyzw]
            ),
            "gripper_state": np.array([0.0], dtype=np.float32),
            "last_contact": np.zeros(3, dtype=np.float32),
        }

    def _copy_obs(self) -> dict:
        return {key: self._obs[key].copy() for key in self.OBS_KEYS}
