"""Booster K1 play-football environment configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg

from humanoid_rl.assets.booster_k1 import K1_ACTION_SCALE, get_k1_robot_cfg
from humanoid_rl.tasks.play_football.play_football_env_cfg import make_play_football_env_cfg

# The head is not part of the action: its actuators hold the default pose (no camera to aim).
_ACTUATED = (".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", ".*_shoulder_.*", ".*_elbow_.*")


def booster_k1_play_football_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_play_football_env_cfg()

  cfg.scene.entities = {"robot": get_k1_robot_cfg(), **cfg.scene.entities}
  cfg.viewer.body_name = "trunk"

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = _ACTUATED
  joint_pos_action.scale = {k: v for k, v in K1_ACTION_SCALE.items() if "head" not in k}

  # Trunk at 0.543 m when standing (booster_k1.HOME_KEYFRAME).
  cfg.terminations["base_too_low"].params["minimum_height"] = 0.3

  if play:
    cfg.observations["actor"].enable_corruption = False

  return cfg
