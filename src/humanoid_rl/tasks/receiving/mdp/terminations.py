"""The reception's only termination: it advances the trial, so mjlab runs it before the rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .commands import ReceiveCommand

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def receive_trial_end(env: ManagerBasedRlEnv, command_name: str = "receive") -> torch.Tensor:
  """Advance the trial and end the episode when it has an outcome. The only termination term."""
  return ReceiveCommand.of(env, command_name).advance_trial()
