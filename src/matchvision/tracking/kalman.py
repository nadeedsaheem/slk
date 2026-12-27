"""Lightweight constant-velocity Kalman filter for 2D bounding-box tracking.

State vector (8-D): [cx, cy, w, h, vx, vy, vw, vh]
Measurement vector (4-D): [cx, cy, w, h]
Pure NumPy implementation (zero SciPy/PyTorch dependency on Windows).
"""

from __future__ import annotations

import numpy as np


def xyxy_to_cxcywh(xyxy: list[float] | np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + w * 0.5
    cy = y1 + h * 0.5
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> list[float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5]


class KalmanBoxTracker:
    """Constant-velocity Kalman filter over [cx, cy, w, h]."""

    def __init__(self, initial_xyxy: list[float] | np.ndarray) -> None:
        meas = xyxy_to_cxcywh(initial_xyxy)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = meas

        # Transition matrix (dt = 1 frame step)
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0

        # Measurement matrix
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[:4, :4] = np.eye(4, dtype=np.float64)

        # Initial covariance scaled by object size
        h = max(1.0, meas[3])
        std_pos = [h * 0.05, h * 0.05, h * 0.05, h * 0.05]
        std_vel = [h * 0.10, h * 0.10, h * 0.05, h * 0.05]
        self.covariance = np.diag(np.square(std_pos + std_vel))

    def predict(self) -> np.ndarray:
        """Advance state by one frame step and return predicted [x1, y1, x2, y2]."""
        h = max(1.0, float(self.mean[3]))
        q_pos = (h * 0.04) ** 2
        q_vel = (h * 0.015) ** 2
        q = np.diag([q_pos, q_pos, q_pos * 0.5, q_pos, q_vel, q_vel, q_vel * 0.25, q_vel])

        self.mean = self._F @ self.mean
        self.mean[2] = max(1.0, self.mean[2])
        self.mean[3] = max(1.0, self.mean[3])
        self.covariance = self._F @ self.covariance @ self._F.T + q
        return np.array(cxcywh_to_xyxy(self.mean), dtype=np.float64)

    def update(self, xyxy: list[float] | np.ndarray) -> np.ndarray:
        """Correct state using a new observed bounding box [x1, y1, x2, y2]."""
        z = xyxy_to_cxcywh(xyxy)
        h = max(1.0, float(self.mean[3]))
        r = np.diag([(h * 0.05) ** 2] * 4)

        innovation = z - (self._H @ self.mean)
        s = self._H @ self.covariance @ self._H.T + r
        k = self.covariance @ self._H.T @ np.linalg.inv(s)

        self.mean = self.mean + k @ innovation
        self.mean[2] = max(1.0, self.mean[2])
        self.mean[3] = max(1.0, self.mean[3])
        identity = np.eye(8, dtype=np.float64)
        self.covariance = (identity - k @ self._H) @ self.covariance
        return np.array(cxcywh_to_xyxy(self.mean), dtype=np.float64)

    @property
    def xyxy(self) -> list[float]:
        return cxcywh_to_xyxy(self.mean)
