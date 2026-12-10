"""Ball and goal observations, expressed in the robot's base frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .ball_filter import BallKalmanFilter

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

  from .commands import KickCommand


def _to_base(env: ManagerBasedRlEnv, vec_w: torch.Tensor, robot_name: str) -> torch.Tensor:
  robot: Entity = env.scene[robot_name]
  return quat_apply_inverse(robot.data.root_link_quat_w, vec_w)


def ball_pos_b(env: ManagerBasedRlEnv, ball_name: str = "ball", robot_name: str = "robot") -> torch.Tensor:
  """Ball center relative to the robot root, base frame. Shape (num_envs, 3)."""
  ball: Entity = env.scene[ball_name]
  robot: Entity = env.scene[robot_name]
  return _to_base(env, ball.data.root_link_pos_w - robot.data.root_link_pos_w, robot_name)


def ball_lin_vel_b(env: ManagerBasedRlEnv, ball_name: str = "ball", robot_name: str = "robot") -> torch.Tensor:
  """Ball linear velocity, base frame. Shape (num_envs, 3)."""
  ball: Entity = env.scene[ball_name]
  return _to_base(env, ball.data.root_link_lin_vel_w, robot_name)


def kick_target_pos_b(env: ManagerBasedRlEnv, command_name: str = "kick", robot_name: str = "robot") -> torch.Tensor:
  """Goal center (middle of the goal line) relative to the robot root, base frame. Shape (num_envs, 3)."""
  command: KickCommand = env.command_manager.get_term(command_name)
  robot: Entity = env.scene[robot_name]
  return _to_base(env, command.goal_pos_w - robot.data.root_link_pos_w, robot_name)


class ball_estimate:
  """Ball position and velocity as a robot would estimate them, base frame. Shape (num_envs, 6).

  Stands in for a camera and its tracker: each step the true ball position is measured with
  Gaussian noise of measurement_std per axis and fed to a Kalman filter (BallKalmanFilter), which
  runs in the world frame (the robot's odometry, assumed perfect here). Output: (position
  relative to the robot root, velocity), both in the base frame. The noise is part of the
  sensor, so it is not set with the term's noise config.
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    self.filter = BallKalmanFilter(
      num_envs=env.num_envs,
      dt=env.step_dt,
      measurement_std=params["measurement_std"],
      accel_noise_density=params["accel_noise_density"],
      initial_velocity_std=params["initial_velocity_std"],
      device=env.device,
    )
    self._last_step = -1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    # Called before the kick command places the new ball: the filter starts from the next
    # measurement.
    self.filter.reset(env_ids)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    measurement_std: float,
    accel_noise_density: float,
    initial_velocity_std: float,
    ball_name: str = "ball",
    robot_name: str = "robot",
  ) -> torch.Tensor:
    del accel_noise_density, initial_velocity_std  # Used at construction.
    ball: Entity = env.scene[ball_name]
    robot: Entity = env.scene[robot_name]
    measurement = ball.data.root_link_pos_w + measurement_std * torch.randn_like(ball.data.root_link_pos_w)
    # The observations may be computed more than once per step (after a reset): the filter
    # advances only on a new step, and otherwise only initializes the environments just reset.
    if env.common_step_counter != self._last_step:
      self._last_step = env.common_step_counter
      self.filter.predict()
      self.filter.update(measurement)
    else:
      self.filter.update(measurement, visible=~self.filter.initialized)
    pos_b = _to_base(env, self.filter.pos - robot.data.root_link_pos_w, robot_name)
    vel_b = _to_base(env, self.filter.vel, robot_name)
    return torch.cat((pos_b, vel_b), dim=-1)
