from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import linalg


class KalmanFilterXYAH:
    """Constant-velocity Kalman filter for [cx, cy, aspect, height]."""

    def __init__(self) -> None:
        self.motion_mat = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.motion_mat[i, i + 4] = 1.0
        self.update_mat = np.eye(4, 8, dtype=np.float64)
        self.std_weight_position = 1.0 / 20
        self.std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean_pos = measurement.astype(np.float64)
        mean_vel = np.zeros(4, dtype=np.float64)
        mean = np.r_[mean_pos, mean_vel]
        std = [
            2 * self.std_weight_position * measurement[3],
            2 * self.std_weight_position * measurement[3],
            1e-2,
            2 * self.std_weight_position * measurement[3],
            10 * self.std_weight_velocity * measurement[3],
            10 * self.std_weight_velocity * measurement[3],
            1e-5,
            10 * self.std_weight_velocity * measurement[3],
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray):
        std_pos = [
            self.std_weight_position * mean[3],
            self.std_weight_position * mean[3],
            1e-2,
            self.std_weight_position * mean[3],
        ]
        std_vel = [self.std_weight_velocity * mean[3]] * 4
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self.motion_mat @ mean
        covariance = self.motion_mat @ covariance @ self.motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean: np.ndarray, covariance: np.ndarray):
        std = [
            self.std_weight_position * mean[3],
            self.std_weight_position * mean[3],
            1e-1,
            self.std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))
        projected_mean = self.update_mat @ mean
        projected_cov = self.update_mat @ covariance @ self.update_mat.T + innovation_cov
        return projected_mean, projected_cov

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray):
        projected_mean, projected_cov = self.project(mean, covariance)
        chol_factor, lower = linalg.cho_factor(
            projected_cov, lower=True, check_finite=False
        )
        kalman_gain = linalg.cho_solve(
            (chol_factor, lower),
            self.update_mat @ covariance.T,
            check_finite=False,
        ).T
        innovation = measurement - projected_mean
        new_mean = mean + innovation @ kalman_gain.T
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_cov

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        projected_mean, projected_cov = self.project(mean, covariance)
        if only_position:
            projected_mean = projected_mean[:2]
            projected_cov = projected_cov[:2, :2]
        try:
            chol_factor, lower = linalg.cho_factor(
                projected_cov, lower=True, check_finite=False
            )
            diff = measurements - projected_mean
            distances = np.sum(
                linalg.cho_solve((chol_factor, lower), diff.T, check_finite=False).T * diff,
                axis=1,
            )
        except linalg.LinAlgError:
            inv = np.linalg.inv(projected_cov)
            diff = measurements - projected_mean
            distances = np.sum((diff @ inv) * diff, axis=1)
        return distances
