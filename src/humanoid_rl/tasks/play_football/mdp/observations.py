"""Ball and goal observations, expressed in the robot's base frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.utils.lab_api.math import quat_apply_inverse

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
