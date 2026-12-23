"""PPO configuration of the Booster K1 receiving task: the shooting task's networks and PPO."""

from pathlib import Path

from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.rl.runner import MjlabOnPolicyRunner

from humanoid_rl.tasks.play_football.config.k1.rl_cfg import booster_k1_play_football_ppo_runner_cfg
from humanoid_rl.tasks.receiving.mdp.commands import GAMMA, ReceiveCommand


def booster_k1_receive_football_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """In its own experiment; it starts from scratch, without any shooting checkpoint."""
  cfg = booster_k1_play_football_ppo_runner_cfg()
  assert cfg.algorithm.gamma == GAMMA, "The approach potential assumes PPO's discount."
  # Less than shooting (0.01): the reception noise drifted up under the capped action rate penalty.
  cfg.algorithm.entropy_coef = 0.002
  cfg.experiment_name = "k1_receive_football"
  cfg.max_iterations = 6_000
  return cfg


class ReceiveOnPolicyRunner(MjlabOnPolicyRunner):
  def save(self, path: str, infos=None) -> None:
    command = ReceiveCommand.of(self.env.unwrapped, "receive")
    level = command.level
    super().save(path, {**(infos or {}), "receive_level": level})
    # The supervisor can pair the saved level with the checkpoint without loading Torch.
    sidecar = Path(path).with_suffix(".level")
    partial = sidecar.with_suffix(".level.tmp")
    partial.write_text(str(level))
    partial.replace(sidecar)
