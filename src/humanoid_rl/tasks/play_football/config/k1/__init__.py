from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import booster_k1_play_football_env_cfg
from .rl_cfg import booster_k1_play_football_ppo_runner_cfg

register_mjlab_task(
  task_id="PlayFootball-Flat-K1",
  env_cfg=booster_k1_play_football_env_cfg(),
  play_env_cfg=booster_k1_play_football_env_cfg(play=True),
  rl_cfg=booster_k1_play_football_ppo_runner_cfg(),
)

# Experimental: the same task with the head-pitch limiter on (0.2 rad inside the joint stops,
# 2 rad/s), for comparative runs and to play a checkpoint with it (play has no --env overrides).
# Same observations, actions and experiment directory: checkpoints load in both tasks.
register_mjlab_task(
  task_id="PlayFootball-Flat-K1-PitchLimit",
  env_cfg=booster_k1_play_football_env_cfg(head_pitch_limit=True),
  play_env_cfg=booster_k1_play_football_env_cfg(play=True, head_pitch_limit=True),
  rl_cfg=booster_k1_play_football_ppo_runner_cfg(),
)
