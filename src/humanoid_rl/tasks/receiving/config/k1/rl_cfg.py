"""PPO configuration of the Booster K1 receiving task: the shooting task's networks and PPO."""

from mjlab.rl import RslRlOnPolicyRunnerCfg

from humanoid_rl.tasks.play_football.config.k1.rl_cfg import booster_k1_play_football_ppo_runner_cfg
from humanoid_rl.tasks.receiving.mdp.receiving import GAMMA


def booster_k1_receive_football_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """In its own experiment; it starts from scratch, without any shooting checkpoint."""
  cfg = booster_k1_play_football_ppo_runner_cfg()
  assert cfg.algorithm.gamma == GAMMA, "The approach potential assumes PPO's discount."
  cfg.experiment_name = "k1_receive_football"
  cfg.max_iterations = 6_000
  return cfg
