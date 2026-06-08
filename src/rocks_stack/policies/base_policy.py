from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Policy(ABC):
    @abstractmethod
    def act(self, obs: dict) -> np.ndarray:
        """
        Args:
            obs: dict with keys matching RockStackEnv.OBS_KEYS.

        Returns:
            np.ndarray shape (5,) float32 = (dx, dy, dz, dyaw, gripper_open_signal).
        """

