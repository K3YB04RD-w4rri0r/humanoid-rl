"""Reception rewards. Weights are per second; the one-off amounts are divided by dt, so that their
weight is an amount per episode. They only read the trial (commands.ReceiveCommand)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import body_angular_velocity_penalty, self_collision_cost

from humanoid_rl.perception.ball_projection import PinholeCamera
from humanoid_rl.tasks.play_football.mdp.rewards import ball_out_of_view, foot_slip

from .commands import ReceiveCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def first_deceleration(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Fraction of the ball's speed removed, once (over dt: the weight is an episode amount)."""
  return ReceiveCommand.of(env, command_name).decel_fraction / env.step_dt


def retention(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return ReceiveCommand.of(env, command_name).retention


def reception_success(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return ReceiveCommand.of(env, command_name).success_now.float() / env.step_dt


def reception_failure(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """2, 1 or 0.5 once (over dt); use a negative weight."""
  return ReceiveCommand.of(env, command_name).penalty_now / env.step_dt


def foot_approach(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return ReceiveCommand.of(env, command_name).approach / env.step_dt


def action_rate_capped(env: ManagerBasedRlEnv, limit: float = 150.0) -> torch.Tensor:
  return envs_mdp.action_rate_l2(env).clamp(max=limit)


class receive_gaze(ball_out_of_view):
  """1 - in_view before the first contact, while the ball is at least min_distance away (negative
  weight). The in-view measure is the shooting task's (true ball, occlusion, centering)."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    camera: PinholeCamera,
    camera_cfg: SceneEntityCfg,
    release_distance: float = 0.45,
    min_box_px: float = 4.0,
    centering_weight: float = 0.5,
    centering_std: float = 0.5,
  ) -> torch.Tensor:
    command = ReceiveCommand.of(env, command_name)
    ball = command.ball.data.root_link_pos_w
    _, in_view = self._in_view(env, ball, camera, camera_cfg, min_box_px, centering_weight, centering_std)
    far = torch.norm((ball - command.robot.data.root_link_pos_w)[:, :2], dim=-1) >= release_distance
    return (~command.touched & far).float() * (1.0 - in_view)


class motion_cost:
  """The movement costs, summed then clipped to [0, limit] (negative weight):
  joint limits + self collisions + 0.05 trunk angular velocity + 0.1 foot slip + 0.15 (1 - posture).
  The raw weighted terms and the clipped steps are recorded in the command, for the logs."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    posture_cfg = SceneEntityCfg("robot", joint_names=(".*",))
    posture_cfg.resolve(env.scene)
    params = {"asset_cfg": posture_cfg, "std": cfg.params["posture_std"]}
    self.posture_params = params
    self.posture = envs_mdp.posture(RewardTermCfg(func=envs_mdp.posture, weight=1.0, params=params), env)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    posture_std: dict,
    trunk_cfg: SceneEntityCfg,
    feet_cfg: SceneEntityCfg,
    limit: float = 0.10,
  ) -> torch.Tensor:
    terms = torch.stack(
      (
        envs_mdp.joint_pos_limits(env),
        self_collision_cost(env, sensor_name="self_collision"),
        0.05 * body_angular_velocity_penalty(env, asset_cfg=trunk_cfg),
        0.1 * foot_slip(env, sensor_name="feet_ground_contact", asset_cfg=feet_cfg),
        0.15 * (1.0 - self.posture(env, **self.posture_params)),
      ),
      dim=1,
    )
    total = terms.sum(dim=1)
    command = ReceiveCommand.of(env, command_name)
    command.cost_raw += terms
    command.cost_capped_steps += (total > limit).float()
    command.cost_steps += 1.0
    return total.clamp(0.0, limit)
