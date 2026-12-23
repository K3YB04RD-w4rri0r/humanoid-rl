"""Reception curriculum: three levels (commands.LEVELS), moved by success and fall rates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from .commands import LEVELS, NOMINAL_FRICTION, RANDOM_FRICTION, SUCCESS, ReceiveCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class receive_curriculum:
  """One level for all environments, from the outcomes of disjoint blocks of at least min_episodes
  finished episodes of that level. Two blocks in a row at >= promote_success with
  <= promote_falls move it up; demote_blocks in a row at > demote_falls move it down. Few successes
  do not: a new level starts near 10 %, and going back after two blocks (about 40 iterations) left
  no time to learn it. Also sets the ball friction of the level (the reset event applies it, before
  the command launches the ball)."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self.episodes = self.successes = self.falls = 0
    self.up = self.down = 0
    self.rate = self.fall_rate = 0.0
    """Of the last full block."""
    command = ReceiveCommand.of(env, cfg.params["command_name"])
    self._apply(env, command)

  def _apply(self, env: ManagerBasedRlEnv, command: ReceiveCommand) -> None:
    ranges = RANDOM_FRICTION if LEVELS[command.level]["friction_random"] else NOMINAL_FRICTION
    env.event_manager.get_term_cfg("ball_friction").params["ranges"] = dict(ranges)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    min_episodes: int = 2000,
    promote_success: float = 0.65,
    promote_falls: float = 0.15,
    demote_falls: float = 0.30,
    demote_blocks: int = 20,
  ) -> dict[str, torch.Tensor]:
    # Called before the reset: the command still holds the finished episodes. A reset that
    # interrupts an episode (no outcome) does not count.
    command = ReceiveCommand.of(env, command_name)
    if command.cfg.fixed_level < 0:
      finished = env_ids[command.done[env_ids] & (command.episode_level[env_ids] == command.global_level)]
      self.episodes += len(finished)
      self.successes += int((command.outcome[finished] == SUCCESS).sum())
      self.falls += int(command.fell[finished].sum())
      if self.episodes >= min_episodes:
        self.rate = self.successes / self.episodes
        self.fall_rate = self.falls / self.episodes
        self.episodes = self.successes = self.falls = 0
        promote = self.rate >= promote_success and self.fall_rate <= promote_falls
        demote = self.fall_rate > demote_falls
        self.up = self.up + 1 if promote else 0
        self.down = self.down + 1 if demote else 0
        step = 0
        if self.up >= 2 and command.global_level < len(LEVELS) - 1:
          step = 1
        elif self.down >= demote_blocks and command.global_level > 0:
          step = -1
        if step:
          command.global_level += step
          self.up = self.down = 0
    self._apply(env, command)
    return {
      "level": torch.tensor(float(command.level)),
      "success_rate": torch.tensor(self.rate),
      "fall_rate": torch.tensor(self.fall_rate),
      "block_episodes": torch.tensor(float(self.episodes)),
      "promote_streak": torch.tensor(float(self.up)),
      "demote_streak": torch.tensor(float(self.down)),
    }
