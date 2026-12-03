"""Performance-driven kick curriculum.

One difficulty ladder for all environments. Each level sets how far the ball starts from the
robot, the commanded ball speeds, and the strike-zone reward weight. The level moves up when
the goal rate of the episodes finished at the current level is high, and down when it is low,
so the task stays reachable: early on, a nearby ball and slow commands; later, the robot must
walk to the ball and strike harder (Joga raises the commanded speed by iteration instead).

The strike-zone weight fades with the levels, as in Joga: before the strike the robot earns
strike zone + face ball - time to kick, after it only still after kick. With the starting
weight, waiting next to the ball can pay as much as kicking it; fading the weight makes the
strike worth more than waiting.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

  from .commands import KickCommand


class KickLevel(TypedDict):
  ball_distance_range: tuple[float, float]
  speed_range: tuple[float, float]
  strike_zone_weight: float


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
    command: KickCommand = env.command_manager.get_term(params["command_name"])
    command.cfg.ball_distance_range = stage["ball_distance_range"]
    command.cfg.speed_range = stage["speed_range"]
    env.reward_manager.get_term_cfg(params["strike_zone_reward"]).weight = stage["strike_zone_weight"]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    strike_zone_reward: str,
    levels: list[KickLevel],
    promote_above: float,
    demote_below: float,
    min_episodes: int,
  ) -> dict[str, torch.Tensor]:
    # Called before the kick command resamples, so it still holds the finished episodes.
    # Skip the reset at startup, before any episode was played.
    if env.common_step_counter > 0:
      command: KickCommand = env.command_manager.get_term(command_name)
      self.episodes += len(env_ids)
      self.goals += int(command.scored[env_ids].sum())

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
        self._apply(env, {"levels": levels, "command_name": command_name, "strike_zone_reward": strike_zone_reward})

    stage = levels[self.level]
    return {
      "level": torch.tensor(float(self.level)),
      "goal_rate": torch.tensor(self.last_rate),
      "ball_distance_max": torch.tensor(stage["ball_distance_range"][1]),
      "speed_max": torch.tensor(stage["speed_range"][1]),
    }
