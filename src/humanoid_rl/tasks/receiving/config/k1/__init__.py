from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import booster_k1_receive_football_env_cfg
from .rl_cfg import ReceiveOnPolicyRunner, booster_k1_receive_football_ppo_runner_cfg

# Ground reception: cushion a ball rolling at the robot with one foot.
register_mjlab_task(
  task_id="ReceiveFootball-Flat-K1",
  env_cfg=booster_k1_receive_football_env_cfg(),
  play_env_cfg=booster_k1_receive_football_env_cfg(play=True),
  runner_cls=ReceiveOnPolicyRunner,
  rl_cfg=booster_k1_receive_football_ppo_runner_cfg(),
)
