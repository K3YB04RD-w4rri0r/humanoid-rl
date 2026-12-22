"""Performance-driven kick curriculum.

One difficulty ladder for all environments. Each level sets how far the ball (the meeting
point) is from the robot, the commanded ball speeds, whether and how the ball rolls, and how
often it starts off to a side, out of the head camera's view. The
level moves up when the goal rate of the episodes finished at the current level is high, and
down when it is low, so the task stays reachable: early on, a nearby ball and slow commands;
then the robot must walk to the ball and strike harder (Joga raises the commanded speed by
iteration instead); then the ball rolls, faster and from wider directions.

The strike-zone reward weight is not part of this ladder: it fades by iteration instead (see
the env config). Tied to the levels, it never faded: waiting next to the ball paid as much as
kicking, so no goals were scored, so the level never rose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from .commands import KickCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class KickLevel(TypedDict):
  """KickCommandCfg fields set at this level. Each level sets all of them, so that moving down
  from a rolling level to a still one stops the ball rolling."""

  ball_distance_range: tuple[float, float]
  speed_range: tuple[float, float]
  ball_rolls: bool
  ball_heading_max: float
  ball_arrival_speed_range: tuple[float, float]
  ball_offview_fraction: float


class kick_curriculum:
  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self.level = 0
    self.episodes = 0
    self.goals = 0
    self.last_rate = 0.0
    """Goal rate of the last full block."""
    self._apply(env, cfg.params)

  def _apply(self, env: ManagerBasedRlEnv, params: dict) -> None:
    stage: KickLevel = params["levels"][self.level]
    command = KickCommand.of(env, params["command_name"])
    for field, value in stage.items():
      setattr(command.cfg, field, value)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    levels: list[KickLevel],
    promote_above: float,
    demote_below: float,
    min_episodes: int,
  ) -> dict[str, torch.Tensor]:
    # Called before the kick command resamples, so it still holds the finished episodes.
    # Skip the reset at startup, before any episode was played.
    if env.common_step_counter > 0:
      command = KickCommand.of(env, command_name)
      self.episodes += len(env_ids)
      self.goals += int(command.scored[env_ids].sum()) # defines success 

    if self.episodes >= min_episodes:
      self.last_rate = self.goals / self.episodes
      self.episodes = self.goals = 0
      step = 0
      if self.last_rate > promote_above and self.level < len(levels) - 1:
        step = 1
      elif self.last_rate < demote_below and self.level > 0:
        step = -1
      if step:
        self.level += step
        self._apply(env, {"levels": levels, "command_name": command_name})

    stage = levels[self.level]
    return {
      "level": torch.tensor(float(self.level)),
      "goal_rate": torch.tensor(self.last_rate),
      "ball_distance_max": torch.tensor(stage["ball_distance_range"][1]),
      "speed_max": torch.tensor(stage["speed_range"][1]),
      "ball_arrival_speed_max": torch.tensor(stage["ball_arrival_speed_range"][1]),
      "ball_heading_max": torch.tensor(stage["ball_heading_max"]),
      "ball_offview_fraction": torch.tensor(stage["ball_offview_fraction"]),
    }
