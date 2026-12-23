"""Reception observations: the shooting task's head camera, attached to the reception command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from humanoid_rl.tasks.play_football.mdp.observations import ball_estimate

from .commands import ReceiveCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class receive_ball_estimate(ball_estimate):
  """The shooting task's head camera and tracker, attached to the reception command."""

  def _bind_command(self, env: ManagerBasedRlEnv, command_name: str) -> None:
    ReceiveCommand.of(env, command_name).vision = self


def receive_vision_flags(env: ManagerBasedRlEnv, command_name: str = "receive") -> torch.Tensor:
  """The actor's (visible_now, has_seen, time_since_seen_norm), for the critic."""
  vision = ReceiveCommand.of(env, command_name).vision
  if vision is None:
    raise RuntimeError("receive_vision_flags needs the actor's ball_estimate term.")
  return torch.stack((vision.visible_now.float(), vision.has_seen.float(), vision.time_since_seen_norm()), dim=-1)


def receive_state(env: ManagerBasedRlEnv, command_name: str = "receive") -> torch.Tensor:
  """Privileged, for the critic: (first_touch_seen, first_touch_valid, time since it over 1.2 s,
  fraction of the window held, level / 2). Shape (num_envs, 5). valid stays 0 until the grace is over."""
  command = ReceiveCommand.of(env, command_name)
  touched = command.touched
  settled = command.valid_touch & ~command.second_touch & (command.step - command.touch_step > command.grace)
  since = torch.where(touched, (command.step - command.touch_step) * env.step_dt / 1.2, 0.0).clamp(0.0, 1.0)
  held = command.held / command.window.clamp(min=1)
  return torch.stack((touched.float(), settled.float(), since, held, command.episode_level / 2.0), dim=-1)
