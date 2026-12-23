"""Booster K1 ground-reception environment configuration.

The robot, ball, head camera, actions, resets and physics are the shooting task's K1 configuration,
reused without its goal; the task's own terms come from receiving_env_cfg.py.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from humanoid_rl.tasks.play_football.config.k1.env_cfgs import _FEET, booster_k1_play_football_env_cfg
from humanoid_rl.tasks.receiving import mdp
from humanoid_rl.tasks.receiving.receiving_env_cfg import COMMAND, set_receiving_terms

_SHOOTING_ONLY_SENSORS = ("arm_ball_contact", "leg_ball_contact")


def _non_foot_ball_contact() -> ContactSensorCfg:
  """One column per robot body other than the feet (their subtree is the ankle_roll body alone)."""
  return ContactSensorCfg(
    name="non_foot_ball_contact",
    primary=ContactMatch(mode="body", pattern=r".*", entity="robot", exclude=_FEET),
    secondary=ContactMatch(mode="body", pattern="ball", entity="ball"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )


def booster_k1_receive_football_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  # play=False: the shooting play variant would apply its hardest level.
  cfg = booster_k1_play_football_env_cfg(play=False)

  del cfg.scene.entities["goal"]
  cfg.scene.sensors = tuple(s for s in cfg.scene.sensors or () if s.name not in _SHOOTING_ONLY_SENSORS)
  cfg.scene.sensors += (_non_foot_ball_contact(),)

  # K1-specific values, as the shooting configuration sets them.
  camera = cfg.rewards["ball_out_of_view"].params
  pose_std = cfg.rewards["pose"].params["std"]
  feet = cfg.rewards["foot_slip"].params["asset_cfg"]

  set_receiving_terms(cfg)

  cfg.rewards["gaze"].params.update(camera=camera["camera"], camera_cfg=camera["camera_cfg"])
  cfg.rewards["motion_cost"].params.update(
    posture_std=pose_std, trunk_cfg=SceneEntityCfg("robot", body_names=("trunk",)), feet_cfg=feet
  )

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.scene.env_spacing = 6.0
    cfg.curriculum = {}
    command = cfg.commands[COMMAND]
    assert isinstance(command, mdp.ReceiveCommandCfg)
    command.fixed_level = 0

  return cfg
