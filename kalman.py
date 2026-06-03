"""
Constant Velocity Kalman Filter for 2D bounding-box center tracking.

State vector: [x, y, vx, vy]
Measurement:  [x, y]   (center of bbox from the visual tracker)

Predicts where the object should be next frame assuming constant velocity,
then corrects with the tracker measurement when available. During occlusion
(no measurement) we keep predicting -> graceful coast.
"""

import numpy as np


class ConstantVelocityKalman:
    def __init__(self, dt: float = 1.0, process_noise: float = 1.0,
                 measurement_noise: float = 10.0):
        self.dt = dt

        # State transition 
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=np.float32)

        # Measurement matrix 
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        q = process_noise
        self.Q = np.eye(4, dtype=np.float32) * q

        r = measurement_noise
        self.R = np.eye(2, dtype=np.float32) * r

        self.P = np.eye(4, dtype=np.float32) * 500.0
        self.x = np.zeros((4, 1), dtype=np.float32)
        self.initialized = False

    def initialize(self, cx: float, cy: float):
        self.x = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 10.0
        self.initialized = True

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, cx: float, cy: float):
        z = np.array([[cx], [cy]], dtype=np.float32)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4, dtype=np.float32) - K @ self.H) @ self.P
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self):
        return float(self.x[2]), float(self.x[3])
