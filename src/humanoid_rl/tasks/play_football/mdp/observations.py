"""Ball and goal observations, expressed in the robot's base frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse

from humanoid_rl.assets.football import BALL_RADIUS
from humanoid_rl.perception.virtual_camera import VirtualCameraCfg, VirtualHeadCamera

from .ball_filter import BallKalmanFilter
from .commands import KickCommand
from .occlusion import BallOcclusion

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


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
  command = KickCommand.of(env, command_name)
  robot: Entity = env.scene[robot_name]
  return _to_base(env, command.goal_pos_w - robot.data.root_link_pos_w, robot_name)


class ball_estimate:
  """The ball as the robot perceives it through its head camera, base frame. Shape (num_envs, 9).

  Pipeline, each policy step: the virtual head camera (perception.virtual_camera) captures a frame
  when due, its simulated detector boxes the ball unless something hides it (BallOcclusion: the
  robot's own body, the goal), and the box is projected to the ground with the
  camera pose of the capture; the measurement reaches the policy latency_steps later and corrects a
  Kalman filter (BallKalmanFilter) in the world frame (the robot's odometry, assumed perfect here).
  The measurement variance grows with the distance, as the projection error does
  (src/examples/ball_projection_errors.py): std = measurement_std + measurement_std_per_m2 d^2.

  Output: (position relative to the robot root (3), velocity (3), visible_now, has_seen,
  time_since_seen_norm), positions and velocities in the base frame.
    visible_now: the last delivered frame found the ball. Held between frames: a step without a
      frame is not a miss.
    has_seen: the ball was measured since the reset. Until then position and velocity are 0
      (nothing from the previous episode, nor from the true ball, reaches the policy).
    time_since_seen_norm: time since the last measurement over time_since_seen_max, clipped to 1;
      1 until the ball is first seen.
  The noise is part of the sensor, so it is not set with the term's noise config.

  The term holds the vision state for the critic (vision_flags), the rewards and the kick command's
  metrics, which reach it through KickCommand.vision.
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    camera_cfg = params["camera"]
    if not isinstance(camera_cfg, VirtualCameraCfg):
      raise TypeError(f"ball_estimate needs a VirtualCameraCfg as camera (set per robot), got {camera_cfg!r}.")
    self.camera = VirtualHeadCamera(camera_cfg, env.num_envs, BALL_RADIUS, env.device)
    self.filter = BallKalmanFilter(
      num_envs=env.num_envs,
      dt=env.step_dt,
      measurement_std=params["measurement_std"],
      accel_noise_density=params["accel_noise_density"],
      initial_velocity_std=params["initial_velocity_std"],
      device=env.device,
    )
    robot: Entity = env.scene[params.get("robot_name", "robot")]
    body_ids, _ = robot.find_bodies(params["camera_body"]) if params["camera_body"] else ([], [])
    if len(body_ids) != 1:
      raise ValueError(f"Camera body {params['camera_body']!r} (set per robot) matches {len(body_ids)} bodies.")
    self.camera_body = body_ids[0]
    self.occlusion = BallOcclusion(env, params["camera_body"], robot_name=params.get("robot_name", "robot"))
    self.time_since_seen_max = params.get("time_since_seen_max", 2.0)
    self.visible_now = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    """The last delivered frame found the ball."""
    self.frame = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    """A frame was delivered this step."""
    self.pos_err = torch.zeros(env.num_envs, device=env.device)
    """m, horizontal distance from the filter's position to the true ball (0 until has_seen). For metrics."""
    self.last_step = -1
    """env.common_step_counter of the last call: the state above is that step's."""
    self._pending_reset = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self._bind_command(env, params.get("command_name", "kick"))

  def _bind_command(self, env: ManagerBasedRlEnv, command_name: str) -> None:
    """Give the command this term, for its vision metrics. Overridden by tasks with another command."""
    KickCommand.of(env, command_name).vision = self

  @property
  def has_seen(self) -> torch.Tensor:
    return self.filter.initialized

  def time_since_seen_norm(self) -> torch.Tensor:
    norm = torch.clamp(self.filter.time_since_seen / self.time_since_seen_max, 0.0, 1.0)
    return torch.where(self.has_seen, norm, 1.0)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    # Called before the kick command places the new ball: the camera's delay line is emptied and
    # the filter forgets the ball, both starting again from the next frame.
    ids = slice(None) if env_ids is None else env_ids
    self.camera.reset(env_ids)
    self.filter.reset(env_ids)
    self.visible_now[ids] = False
    self.frame[ids] = False
    self.pos_err[ids] = 0.0
    self._pending_reset[ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    camera: VirtualCameraCfg,
    measurement_std: float,
    measurement_std_per_m2: float,
    accel_noise_density: float,
    initial_velocity_std: float,
    time_since_seen_max: float = 2.0,
    command_name: str = "kick",
    camera_body: str = "",
    ball_name: str = "ball",
    robot_name: str = "robot",
  ) -> torch.Tensor:
    del camera, accel_noise_density, initial_velocity_std, time_since_seen_max, command_name, camera_body  # At init.
    ball: Entity = env.scene[ball_name]
    robot: Entity = env.scene[robot_name]
    # The observations may be computed more than once per step (an explicit reset recomputes them):
    # everything advances on a new step, and otherwise only the environments reset since.
    if env.common_step_counter != self.last_step:
      self.last_step = env.common_step_counter
      advance = torch.ones_like(self._pending_reset)
    else:
      advance = self._pending_reset.clone()
    self._pending_reset[:] = False

    cam_pos = robot.data.body_link_pos_w[:, self.camera_body]
    cam_rot = matrix_from_quat(robot.data.body_link_quat_w[:, self.camera_body])
    self.filter.predict(advance)
    hidden = self.occlusion(cam_pos, ball.data.root_link_pos_w, BALL_RADIUS)
    out = self.camera.step(cam_pos, cam_rot, ball.data.root_link_pos_w, advance, hidden)
    detected = out.detected & advance
    distance = torch.norm((out.position_w - cam_pos)[:, :2], dim=-1)
    std = measurement_std + measurement_std_per_m2 * distance**2
    self.filter.update(out.position_w, detected, std**2)
    self.frame = torch.where(advance, out.frame, self.frame)
    self.visible_now = torch.where(advance & out.frame, out.detected, self.visible_now)
    error = torch.norm((self.filter.pos - ball.data.root_link_pos_w)[:, :2], dim=-1)
    self.pos_err = torch.where(self.has_seen, error, 0.0)

    seen = self.has_seen.unsqueeze(-1)
    pos_b = torch.where(seen, _to_base(env, self.filter.pos - robot.data.root_link_pos_w, robot_name), 0.0)
    vel_b = torch.where(seen, _to_base(env, self.filter.vel, robot_name), 0.0)
    flags = torch.stack((self.visible_now.float(), self.has_seen.float(), self.time_since_seen_norm()), dim=-1)
    return torch.cat((pos_b, vel_b, flags), dim=-1)


def vision_flags(env: ManagerBasedRlEnv, command_name: str = "kick") -> torch.Tensor:
  """The actor's vision state, for the critic: (visible_now, has_seen, time_since_seen_norm). Shape (num_envs, 3).

  Read from the actor's ball_estimate term, which must be computed first in the same step (the
  actor group comes before the critic's).
  """
  vision = KickCommand.of(env, command_name).vision
  if vision is None:
    raise RuntimeError("vision_flags needs the actor's ball_estimate term.")
  return torch.stack((vision.visible_now.float(), vision.has_seen.float(), vision.time_since_seen_norm()), dim=-1)
