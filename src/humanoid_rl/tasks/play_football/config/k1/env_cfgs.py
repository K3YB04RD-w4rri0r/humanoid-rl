"""Booster K1 play-football environment configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from humanoid_rl.assets.booster_k1 import (
  HEAD_CAMERA_FOVY_DEG,
  HEAD_CAMERA_RESOLUTION,
  K1_ACTION_SCALE,
  get_k1_robot_cfg,
)
from humanoid_rl.perception.ball_projection import PinholeCamera
from humanoid_rl.perception.virtual_camera import VirtualCameraCfg
from humanoid_rl.tasks.play_football.mdp import HeadPitchLimitedJointPositionActionCfg
from humanoid_rl.tasks.play_football.play_football_env_cfg import make_play_football_env_cfg

# Every joint, the head included: the policy aims the head camera at the ball (22 actions).
_ACTUATED = (".*_hip_.*", ".*_knee_.*", ".*_ankle_.*", ".*_shoulder_.*", ".*_elbow_.*", r"aahead_.*_joint")
_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
_HEAD_CAMERA = PinholeCamera(*HEAD_CAMERA_RESOLUTION, HEAD_CAMERA_FOVY_DEG)
_HEAD_PITCH_JOINT = "aahead_pitch_joint"
"""Range -0.314 to 0.794 rad in K1_22dof.xml."""
_HEAD_CAMERA_BODY = "head_booster_stereo_rgb_link"
"""Its frame is the camera's optical frame (x right, y down, z forward): see booster_k1._add_head_camera."""

# Joga's sizes are for a G1, pelvis about 0.79 m high when standing; the K1's trunk is at
# 0.543 m (booster_k1.HOME_KEYFRAME). Lengths below are scaled by about 0.7 unless noted.
_FOOT_STANCE_HEIGHT = 0.038
"""m, height of the foot body origin when standing (its collision box sole is 3.8 cm below)."""
_SWING_HEIGHT = 0.07
"""m, Joga's 0.1 m foot clearance, scaled."""
_STRIKE_ZONE = (0.15, 0.0)
"""m, ball center just ahead of the toes: standing, the toes are 0.073 m ahead of the trunk
(measured), plus the ball radius 0.073 m. Joga's G1 value is (0.1, 0)."""

# Pose reward tolerance (rad). Wider on the kicking joints (hip and knee pitch) than for
# standing, so a kick costs little pose reward; Joga instead widens it with the command speed.
_POSE_STD = {
  r".*_hip_pitch_joint": 0.3,
  r".*_knee_pitch_joint": 0.3,
  r".*_ankle_pitch_joint": 0.25,
  r".*_hip_roll_joint": 0.1,
  r".*_hip_yaw_joint": 0.1,
  r".*_ankle_roll_joint": 0.15,
  r".*_(shoulder|elbow)_.*_joint": 0.5,
  # Wide: the head turns to look for the ball (yaw +-58 deg, pitch -18 to +45 deg).
  r"aahead_.*_joint": 0.9,
}


def _contact_sensors() -> tuple[ContactSensorCfg, ...]:
  ball = ContactMatch(mode="body", pattern="ball", entity="ball")
  return (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_ankle_roll_link$", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    ),
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
    ContactSensorCfg(
      name="arm_ball_contact",
      primary=ContactMatch(mode="subtree", pattern=r"^aa(left|right)_shoulder_pitch_link$", entity="robot"),
      secondary=ball,
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    ),
    # The feet: marks the strike (KickCommand). A strike lasts about 10 ms, less than a policy
    # step (4 substeps of 5 ms), so the last 4 substeps are kept.
    ContactSensorCfg(
      name="foot_ball_contact",
      primary=ContactMatch(mode="subtree", pattern=r"^(left|right)_ankle_roll_link$", entity="robot"),
      secondary=ball,
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      history_length=4,
    ),
    # Legs except the feet: the ball should be struck with the foot.
    ContactSensorCfg(
      name="leg_ball_contact",
      primary=ContactMatch(
        mode="body", pattern=r"^(left|right)_(hip_pitch|hip_roll|hip_yaw|knee_pitch|ankle_pitch)_link$", entity="robot"
      ),
      secondary=ball,
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    ),
  )


def booster_k1_play_football_env_cfg(play: bool = False, head_pitch_limit: bool = False) -> ManagerBasedRlEnvCfg:
  """head_pitch_limit: experimental, keep the head-pitch target 0.2 rad inside the joint stops and
  change it at most 2 rad/s (mdp.HeadPitchLimitedJointPositionActionCfg). Off by default."""
  cfg = make_play_football_env_cfg()

  cfg.scene.entities = {"robot": get_k1_robot_cfg(), **cfg.scene.entities}
  cfg.scene.sensors = (cfg.scene.sensors or ()) + _contact_sensors()
  cfg.viewer.body_name = "trunk"

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, HeadPitchLimitedJointPositionActionCfg)
  joint_pos_action.actuator_names = _ACTUATED
  joint_pos_action.scale = dict(K1_ACTION_SCALE)
  joint_pos_action.head_pitch_joint = _HEAD_PITCH_JOINT
  joint_pos_action.head_pitch_limit = head_pitch_limit

  ball_estimate = cfg.observations["actor"].terms["ball_estimate"]
  ball_estimate.params.update(camera=VirtualCameraCfg(camera=_HEAD_CAMERA), camera_body=_HEAD_CAMERA_BODY)
  cfg.rewards["ball_out_of_view"].params.update(
    camera=_HEAD_CAMERA, camera_cfg=SceneEntityCfg("robot", body_names=(_HEAD_CAMERA_BODY,))
  )

  trunk = SceneEntityCfg("robot", body_names=("trunk",))
  feet = SceneEntityCfg("robot", body_names=_FEET)
  cfg.rewards["ball_in_strike_zone"].params["zone"] = _STRIKE_ZONE
  cfg.rewards["upright"].params["asset_cfg"] = trunk
  cfg.rewards["torso_ang_vel"].params["asset_cfg"] = trunk
  cfg.rewards["pose"].params["std"] = _POSE_STD
  cfg.rewards["foot_clearance"].params.update(
    target_height=_SWING_HEIGHT, stance_height=_FOOT_STANCE_HEIGHT, asset_cfg=feet
  )
  cfg.rewards["foot_slip"].params["asset_cfg"] = feet

  cfg.terminations["base_too_low"].params["minimum_height"] = 0.3

  if play:
    cfg.observations["actor"].enable_corruption = False
    # Each environment is its own MuJoCo world: the spacing only places them for display. A scene
    # spans the goal (up to about 7 m ahead) and the rolling ball's start: space them apart.
    cfg.scene.env_spacing = 12.0
    # The curriculum level is not saved in checkpoints and would restart at level 0 (ball within
    # 0.6 m), never promoting with a few play environments: show the hardest level instead.
    hardest = cfg.curriculum.pop("kick_levels").params["levels"][-1]
    for field, value in hardest.items():
      setattr(cfg.commands["kick"], field, value)

  return cfg
