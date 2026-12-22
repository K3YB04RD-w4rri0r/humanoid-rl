# Copied from 66Leslie/booster-mjlab at 3c5b8e1 (src/mjlab_playground/tasks/getup/mdp/rewards.py).
# Apache License 2.0, see src/humanoid_rl/tasks/getup/LICENSE.booster-mjlab. Lineage: mujocolab/mjlab_playground (Apache-2.0).
# Changed: imports point to this package; penalties for trunk spin, hard ground hits and flight.
"""Reward functions for the getup task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.mdp.rewards import self_collision_cost  # noqa: F401
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Projected gravity in body frame when upright.
_UP_VEC = torch.tensor([0.0, 0.0, -1.0])


def orientation_reward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for upright orientation."""
  asset: Entity = env.scene[asset_cfg.name]
  gravity = asset.data.projected_gravity_b
  up = _UP_VEC.to(gravity.device)
  error = torch.sum(torch.square(up - gravity), dim=-1)
  return torch.exp(-2.0 * error)


def height_reward(
  env: ManagerBasedRlEnv,
  desired_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for raising a body to the desired height."""
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2].squeeze(-1)
  clamped = torch.clamp(height, max=desired_height)
  return (torch.exp(clamped) - 1.0) / (math.exp(desired_height) - 1.0)


def _is_upright(asset: Entity, orientation_threshold: float) -> torch.Tensor:
  gravity = asset.data.projected_gravity_b
  up = _UP_VEC.to(gravity.device)
  error = torch.sum(torch.square(up - gravity), dim=-1)
  return (error < orientation_threshold).float()


def _is_at_desired_height(
  asset: Entity, desired_height: float, height_tolerance: float
) -> torch.Tensor:
  height = asset.data.root_link_pos_w[:, 2]
  clamped = torch.clamp(height, max=desired_height)
  error = desired_height - clamped
  return (error < height_tolerance).float()


class gated_posture_reward:
  """Reward for returning to default pose, gated on being upright."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(
      cfg.params["asset_cfg"].joint_names,
    )

    _, _, std = resolve_matching_names_values(
      data=cfg.params["std"],
      list_of_strings=joint_names,
    )
    self.std = torch.tensor(std, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: dict[str, float],
    orientation_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del std  # Resolved in __init__.
    asset: Entity = env.scene[asset_cfg.name]
    gate = _is_upright(asset, orientation_threshold)
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)
    return gate * torch.exp(-torch.mean(error_squared / (self.std**2), dim=1))


class getup_success:
  """Binary success metric: 1 once the robot has stood up, 0 otherwise."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self._stood_up = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      self._stood_up[:] = 0.0
    else:
      self._stood_up[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    desired_height: float = 0.275,
    height_tolerance: float = 0.02,
    orientation_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    standing = _is_upright(asset, orientation_threshold) * _is_at_desired_height(
      asset, desired_height, height_tolerance
    )
    self._stood_up = torch.maximum(self._stood_up, standing)
    return self._stood_up


##
# Calm get-up: penalties for spin, hard ground hits and flight. Each skips the first
# ``settle_steps`` steps, while the robot drops and lands with the policy switched off.
##


def _past_settle(env: ManagerBasedRlEnv, settle_steps: int) -> torch.Tensor:
  return env.episode_length_buf > settle_steps


def _trunk_spin(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.norm(asset.data.root_link_ang_vel_w, dim=-1)


def _non_foot_ids(env: ManagerBasedRlEnv, sensor_name: str, foot_body_names: tuple[str, ...]) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  ids = [i for i, name in enumerate(sensor.primary_names) if name not in set(foot_body_names)]
  return torch.tensor(ids, device=env.device, dtype=torch.long)


def _peak_ground_force(env: ManagerBasedRlEnv, sensor_name: str, body_ids: torch.Tensor) -> torch.Tensor:
  """Largest ground force on one of ``body_ids`` (N), over the step's physics substeps.

  Needs a robot-vs-terrain contact sensor with one primary per body and ``history_length`` set.
  """
  force_history = env.scene[sensor_name].data.force_history  # [B, N, H, 3]
  assert force_history is not None
  return torch.norm(force_history[:, body_ids], dim=-1).amax(dim=(1, 2))


def _airborne(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """True where no robot body touches the ground."""
  found = env.scene[sensor_name].data.found  # [B, N]
  assert found is not None
  return found.sum(dim=-1) == 0


def trunk_spin_cost(
  env: ManagerBasedRlEnv,
  threshold: float,
  settle_steps: int = 0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared trunk spin speed above ``threshold`` (rad/s); free below it."""
  excess = torch.clamp(_trunk_spin(env, asset_cfg) - threshold, min=0.0)
  return torch.square(excess) * _past_settle(env, settle_steps)


class body_impact_cost:
  """Squared ground force on a non-foot body above ``threshold``, in units of ``scale`` (both N)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._body_ids = _non_foot_ids(env, cfg.params["sensor_name"], cfg.params["foot_body_names"])

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    foot_body_names: tuple[str, ...],
    threshold: float,
    scale: float,
    settle_steps: int = 0,
  ) -> torch.Tensor:
    del foot_body_names  # Resolved in __init__.
    excess = torch.clamp(_peak_ground_force(env, sensor_name, self._body_ids) - threshold, min=0.0) / scale
    return torch.square(excess) * _past_settle(env, settle_steps)


def airborne_cost(env: ManagerBasedRlEnv, sensor_name: str, settle_steps: int = 0) -> torch.Tensor:
  """1 on a step with no robot body touching the ground (jumps, flips, kip-ups)."""
  return (_airborne(env, sensor_name) & _past_settle(env, settle_steps)).float()
