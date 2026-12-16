"""Kalman filter estimating the ball position and velocity from noisy position measurements.

What a robot runs on its camera detections: a camera gives positions, not velocities, and
differentiating noisy positions amplifies the noise (3 cm at 50 Hz gives about 2 m/s of velocity
noise). The filter instead weighs each measurement against a motion model.

Model, per world axis: constant velocity, the acceleration being white noise of spectral
density q (m^2/s^3). State x = (p, v), transition F = [[1, dt], [0, 1]], process noise
Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]]. Measurement z = p + noise of variance r. With an
isotropic measurement noise the axes are independent, so each is a 2-state filter, batched
over environments and axes: covariance entries P_pp, P_pv, P_vv of shape (num_envs, 3).

The filter runs in a fixed (world) frame: in the robot's frame a ball at rest would appear to
move whenever the robot turns, breaking the constant velocity model. On the robot that frame is
its odometry.

Environments start uninitialized, with a zero state: the first measurement sets the position,
with the velocity unknown (variance initial_velocity_var). A step without a measurement (ball not
seen) only predicts, and the covariance grows. An uninitialized environment does not predict: its
state stays zero until the ball is seen, so nothing from an earlier episode survives a reset.
"""

from __future__ import annotations

import torch


class BallKalmanFilter:
  def __init__(
    self,
    num_envs: int,
    dt: float,
    measurement_std: float,
    accel_noise_density: float,
    initial_velocity_std: float,
    device: str,
  ):
    self.dt = dt
    self.r = measurement_std**2
    """Default measurement variance, m^2 (update() may give one per environment)."""
    self.q = accel_noise_density
    """Spectral density of the acceleration noise, m^2/s^3."""
    self.initial_velocity_var = initial_velocity_std**2

    shape = (num_envs, 3)
    self.pos = torch.zeros(shape, device=device)
    """Estimated position, world frame."""
    self.vel = torch.zeros(shape, device=device)
    """Estimated velocity, world frame."""
    self.p_pp = torch.zeros(shape, device=device)
    self.p_pv = torch.zeros(shape, device=device)
    self.p_vv = torch.zeros(shape, device=device)
    self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
    """The ball was measured at least once since the reset (has_seen)."""
    self.time_since_seen = torch.zeros(num_envs, device=device)
    """s since the last measurement; 0 while uninitialized."""

  def _all(self) -> torch.Tensor:
    return torch.ones_like(self.initialized)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Forget the ball: zero state and covariance; the next measurement re-initializes these environments."""
    ids = slice(None) if env_ids is None else env_ids
    for buffer in (self.pos, self.vel, self.p_pp, self.p_pv, self.p_vv, self.time_since_seen):
      buffer[ids] = 0.0
    self.initialized[ids] = False

  def predict(self, mask: torch.Tensor | None = None) -> None:
    """Advance the estimate by dt with the constant velocity model, in the initialized environments
    (and among them only those in mask, if given)."""
    dt, q = self.dt, self.q
    run = self.initialized if mask is None else self.initialized & mask
    run3 = run.unsqueeze(-1)
    self.pos = torch.where(run3, self.pos + dt * self.vel, self.pos)
    # P <- F P F^T + Q, written out for the 2x2 symmetric P.
    p_pp = self.p_pp + 2.0 * dt * self.p_pv + dt**2 * self.p_vv + q * dt**3 / 3.0
    p_pv = self.p_pv + dt * self.p_vv + q * dt**2 / 2.0
    p_vv = self.p_vv + q * dt
    self.p_pp = torch.where(run3, p_pp, self.p_pp)
    self.p_pv = torch.where(run3, p_pv, self.p_pv)
    self.p_vv = torch.where(run3, p_vv, self.p_vv)
    self.time_since_seen = torch.where(run, self.time_since_seen + dt, self.time_since_seen)

  def update(
    self,
    measurement: torch.Tensor,
    visible: torch.Tensor | None = None,
    measurement_var: torch.Tensor | None = None,
  ) -> None:
    """Correct the estimate with a position measurement, world frame (num_envs, 3).

    Only the initialized environments where the ball is visible (all if visible is None) are
    corrected; the others are initialized from the measurement where it is visible. Where
    visible, time_since_seen restarts at 0.

    Args:
      measurement: (num_envs, 3), ignored where not visible.
      visible: (num_envs,) bool, where the measurement is valid.
      measurement_var: (num_envs,) per-environment variance, m^2 (default: measurement_std^2), e.g.
        growing with the distance for a camera.
    """
    seen = self._all() if visible is None else visible
    r = self.r if measurement_var is None else measurement_var.unsqueeze(-1).expand_as(self.p_pp)
    correct = (seen & self.initialized).unsqueeze(-1)
    # Gain K = P H^T / (H P H^T + r), H = [1, 0].
    s = self.p_pp + r
    k_p, k_v = self.p_pp / s, self.p_pv / s
    innovation = measurement - self.pos
    self.pos = torch.where(correct, self.pos + k_p * innovation, self.pos)
    self.vel = torch.where(correct, self.vel + k_v * innovation, self.vel)
    # P <- (I - K H) P.
    p_pp, p_pv, p_vv = (1.0 - k_p) * self.p_pp, (1.0 - k_p) * self.p_pv, self.p_vv - k_v * self.p_pv
    self.p_pp = torch.where(correct, p_pp, self.p_pp)
    self.p_pv = torch.where(correct, p_pv, self.p_pv)
    self.p_vv = torch.where(correct, p_vv, self.p_vv)

    start = (seen & ~self.initialized).unsqueeze(-1)
    self.pos = torch.where(start, measurement, self.pos)
    self.vel = torch.where(start, 0.0, self.vel)
    self.p_pp = torch.where(start, r, self.p_pp)
    self.p_pv = torch.where(start, 0.0, self.p_pv)
    self.p_vv = torch.where(start, self.initial_velocity_var, self.p_vv)
    self.initialized |= seen
    self.time_since_seen = torch.where(seen, 0.0, self.time_since_seen)
