"""Metrics that measure how violent a get-up is.

Every metric ignores the first ``settle_steps`` steps, while the robot drops and lands
with the policy switched off.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from .rewards import _is_at_desired_height, _is_upright

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _past_settle(env: ManagerBasedRlEnv, settle_steps: int) -> torch.Tensor:
  return env.episode_length_buf > settle_steps


def trunk_ang_speed(
  env: ManagerBasedRlEnv, settle_steps: int = 0, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Trunk spin speed (rad/s)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.norm(asset.data.root_link_ang_vel_w, dim=-1) * _past_settle(env, settle_steps)


def trunk_lin_speed(
  env: ManagerBasedRlEnv, settle_steps: int = 0, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Trunk speed (m/s)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.norm(asset.data.root_link_lin_vel_w, dim=-1) * _past_settle(env, settle_steps)


def mechanical_power(
  env: ManagerBasedRlEnv, settle_steps: int = 0, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """sum |torque * joint speed| (W), as ``energy_termination`` computes it."""
  asset: Entity = env.scene[asset_cfg.name]
  power = torch.sum(
    torch.abs(asset.data.actuator_force[:, asset_cfg.actuator_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids]),
    dim=-1,
  )
  return power * _past_settle(env, settle_steps)


class body_ground_force:
  """Largest ground contact force on one non-foot body (N), over the step's physics substeps.

  Needs a robot-vs-terrain contact sensor with one primary per body and ``history_length`` set.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    feet = set(cfg.params["foot_body_names"])
    keep = [i for i, name in enumerate(sensor.primary_names) if name not in feet]
    self._keep = torch.tensor(keep, device=env.device, dtype=torch.long)

  def __call__(
    self, env: ManagerBasedRlEnv, sensor_name: str, foot_body_names: tuple[str, ...], settle_steps: int = 0
  ) -> torch.Tensor:
    del foot_body_names
    force_history = env.scene[sensor_name].data.force_history  # [B, N, H, 3]
    assert force_history is not None
    peak = torch.norm(force_history[:, self._keep], dim=-1).amax(dim=(1, 2))
    return peak * _past_settle(env, settle_steps)


class airborne_fraction:
  """Fraction of steps, after settle, with no robot body touching the ground."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self._steps = torch.zeros(env.num_envs, device=env.device)
    self._airborne = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._steps[ids] = 0.0
    self._airborne[ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, sensor_name: str, settle_steps: int = 0) -> torch.Tensor:
    found = env.scene[sensor_name].data.found  # [B, N]
    assert found is not None
    counted = _past_settle(env, settle_steps).float()
    self._steps += counted
    self._airborne += counted * (found.sum(dim=-1) == 0).float()
    return self._airborne / self._steps.clamp(min=1.0)


class time_to_stand:
  """Seconds from reset until ``getup_success`` first holds; the elapsed time while it has not."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    # Counts its own steps: training starts episodes at random lengths.
    self._steps = torch.zeros(env.num_envs, device=env.device)
    self._time = torch.zeros(env.num_envs, device=env.device)
    self._stood_up = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._steps[ids] = 0.0
    self._time[ids] = 0.0
    self._stood_up[ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    desired_height: float,
    height_tolerance: float = 0.02,
    orientation_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    standing = (
      _is_upright(asset, orientation_threshold) * _is_at_desired_height(asset, desired_height, height_tolerance)
    ).bool()
    self._steps += 1.0
    self._time = torch.where(self._stood_up, self._time, self._steps * env.step_dt)
    self._stood_up |= standing
    return self._time
