"""Joint position action with an optional limiter on the head-pitch target (experimental, off by default).

Replays of the reference PlayFootball-Flat-K1 policy (W&B 0fb07a82) show its head pitch parked
at a joint stop about 65 % of the time and its target jumping by up to 40 rad/s. When enabled,
the head-pitch motor target (default + scale * action) is, at each policy step and per
environment:
  1. clamped to [lo + margin, hi - margin], lo and hi the joint's limits in the model;
  2. then moved at most rate * step_dt from the last target sent.
Clamping first keeps the result inside the bounds, since the last target sent is inside them.
The limit is applied once per policy step (50 Hz, in process_actions), and the target is held
over the physics substeps, as any joint target. Yaw and the other joints are untouched.

The limited target is written back as the action, both in this term's raw_action and in the
action manager's current action: last_action (observations) and action_rate_l2 see the applied
action, as in the replay, where the limited action was passed to env.step. The policy's sample
itself is not changed (PPO stores it for its log-probabilities): the limiter is part of the
environment's dynamics.

Per environment state: the last target sent. An environment that has been reset restarts it,
at its next step, from its measured pitch (clamped into the bounds), independently of the others.
Disabled, the term is mjlab's JointPositionAction unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class HeadPitchLimitedJointPositionActionCfg(JointPositionActionCfg):
  head_pitch_limit: bool = False
  """Enable the head-pitch limiter (experimental). Off: plain joint position targets."""
  head_pitch_joint: str = ""
  """The head-pitch joint, one of the controlled joints. Set per-robot."""
  head_pitch_margin: float = 0.2
  """rad, kept inside each joint stop."""
  head_pitch_rate: float = 2.0
  """rad/s, largest change of the applied target (0.04 rad per 50 Hz policy step)."""

  def build(self, env: ManagerBasedRlEnv) -> HeadPitchLimitedJointPositionAction:
    return HeadPitchLimitedJointPositionAction(self, env)


class HeadPitchLimitedJointPositionAction(JointPositionAction):
  def __init__(self, cfg: HeadPitchLimitedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._limit_cfg = cfg
    if not cfg.head_pitch_limit:
      return
    if cfg.head_pitch_joint not in self.target_names:
      raise ValueError(f"head_pitch_joint {cfg.head_pitch_joint!r} is not controlled by this action")
    if cfg.head_pitch_margin < 0.0 or cfg.head_pitch_rate <= 0.0:
      raise ValueError("head_pitch_margin must be >= 0 and head_pitch_rate > 0")
    self._pitch_index = self.target_names.index(cfg.head_pitch_joint)
    self._pitch_joint_id = int(self.target_ids[self._pitch_index])
    lo, hi = self._bounds()
    if not bool((lo < hi).all()):
      raise ValueError(f"head_pitch_margin {cfg.head_pitch_margin} leaves no range inside the joint limits")
    self._max_step = cfg.head_pitch_rate * env.step_dt
    self._last_target = torch.zeros(self.num_envs, device=self.device)
    self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self._manager_column: int | None = None

  def _bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-environment bounds of the applied target (num_envs,), from the model's joint range."""
    limits = self._entity.data.joint_pos_limits[:, self._pitch_joint_id]
    return limits[:, 0] + self._limit_cfg.head_pitch_margin, limits[:, 1] - self._limit_cfg.head_pitch_margin

  def _column(self) -> int:
    """This term's pitch column in the action manager's action (found once all terms exist)."""
    if self._manager_column is None:
      manager = self._env.action_manager
      start = 0
      for name in manager.active_terms:
        term = manager.get_term(name)
        if term is self:
          break
        start += term.action_dim
      self._manager_column = start + self._pitch_index
    return self._manager_column

  def _pitch(self, value: torch.Tensor | float) -> torch.Tensor | float:
    return value[:, self._pitch_index] if isinstance(value, torch.Tensor) else value

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    if not self._limit_cfg.head_pitch_limit:
      return
    lo, hi = self._bounds()
    i = self._pitch_index
    # Environments reset since their last step: restart from the measured pitch.
    measured = self._entity.data.joint_pos[:, self._pitch_joint_id]
    self._last_target = torch.where(self._fresh, torch.clamp(measured, lo, hi), self._last_target)
    self._fresh[:] = False

    wish = self._processed_actions[:, i]
    target = torch.clamp(wish, lo, hi)
    target = torch.clamp(target, self._last_target - self._max_step, self._last_target + self._max_step)
    self._last_target = target.clone()

    scale, offset = self._pitch(self._scale), self._pitch(self._offset)
    applied = (target - offset) / scale
    self._raw_actions[:, i] = applied
    self._processed_actions[:, i] = applied * scale + offset
    self._env.action_manager.action[:, self._column()] = applied

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if self._limit_cfg.head_pitch_limit:
      self._fresh[slice(None) if env_ids is None else env_ids] = True
