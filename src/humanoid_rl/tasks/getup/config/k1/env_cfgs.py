# Copied from 66Leslie/booster-mjlab at 3c5b8e1 (src/mjlab_playground/tasks/getup/config/k1/env_cfgs.py).
# Apache License 2.0, see src/humanoid_rl/tasks/getup/LICENSE.booster-mjlab. Lineage: mujocolab/mjlab_playground (Apache-2.0).
# Changed: imports point to this package; joint and body names follow Booster's K1_22dof.xml;
# metrics for spin, speed, ground impacts, power, flight and time to stand; 12 s episodes (was 8 s);
# calm get-up: action scale 0.25 (was 0.6), ramped penalties for spin, hard ground hits, flight and
# torque, and the power cap back on.
"""Booster K1 getup environment configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from humanoid_rl.assets.booster_k1 import get_k1_robot_cfg
from humanoid_rl.tasks.getup import mdp
from humanoid_rl.tasks.getup.getup_env_cfg import make_getup_env_cfg
from humanoid_rl.tasks.getup.mdp.actions import (
  SettleRelativeJointPositionActionCfg,
)

# Derived from the K1 standing/getup calibration in the MotrixLab scene.
_TORSO_HEIGHT = 0.543
_HIP_HEIGHT = 0.466
_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
_SETTLE_STEPS = 50
_WEIGHT_N = 19.67 * 9.81  # K1_22dof.xml total mass (kg) times gravity: about 193 N.

# Calm get-up penalties at full strength. Each ramps up from a tenth of this by iteration 2500.
_PENALTY_WEIGHTS = {
  "trunk_spin": -0.05,
  "ground_impact": -0.05,
  "airborne": -1.0,
  "joint_torques_l2": -1e-5,
}


def _ramp(reward_name: str, weight: float) -> CurriculumTermCfg:
  return CurriculumTermCfg(
    func=mdp.reward_curriculum,
    params={
      "reward_name": reward_name,
      "stages": [
        {"step": 0, "weight": 0.1 * weight},
        {"step": 1500 * 24, "weight": 0.5 * weight},
        {"step": 2500 * 24, "weight": weight},
      ],
    },
  )


def booster_k1_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Booster K1 getup task configuration."""
  cfg = make_getup_env_cfg()

  cfg.scene.entities = {"robot": get_k1_robot_cfg()}
  cfg.episode_length_s = 12.0  # Long enough that a slow get-up still earns most of the standing reward.

  cfg.observations["actor"].terms["base_ang_vel"].func = mdp.base_ang_vel
  cfg.observations["actor"].terms["base_ang_vel"].params = {}
  cfg.observations["critic"].terms["base_ang_vel"].func = mdp.base_ang_vel
  cfg.observations["critic"].terms["base_ang_vel"].params = {}
  cfg.observations["critic"].terms["base_lin_vel"].func = mdp.base_lin_vel
  cfg.observations["critic"].terms["base_lin_vel"].params = {}

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (self_collision_cfg,)

  ground_contact_cfg = ContactSensorCfg(
    name="ground_contact",
    primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    history_length=4,  # One policy step of physics substeps (decimation).
  )
  cfg.scene.sensors = cfg.scene.sensors + (ground_contact_cfg,)

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name},
  )

  cfg.rewards["torso_height"].params["desired_height"] = _TORSO_HEIGHT
  cfg.rewards["torso_height"].params["asset_cfg"] = SceneEntityCfg(
    "robot", body_names=("trunk",)
  )
  cfg.rewards["left_hip_height"] = RewardTermCfg(
    func=mdp.height_reward,
    weight=0.5,
    params={
      "desired_height": _HIP_HEIGHT,
      "asset_cfg": SceneEntityCfg("robot", body_names=("left_hip_pitch_link",)),
    },
  )
  cfg.rewards["right_hip_height"] = RewardTermCfg(
    func=mdp.height_reward,
    weight=0.5,
    params={
      "desired_height": _HIP_HEIGHT,
      "asset_cfg": SceneEntityCfg("robot", body_names=("right_hip_pitch_link",)),
    },
  )
  cfg.metrics["getup_success"].params["desired_height"] = _TORSO_HEIGHT
  settle = {"settle_steps": _SETTLE_STEPS}
  cfg.metrics["peak_trunk_ang_speed"] = MetricsTermCfg(func=mdp.trunk_ang_speed, reduce="max", params=settle)
  cfg.metrics["peak_trunk_lin_speed"] = MetricsTermCfg(func=mdp.trunk_lin_speed, reduce="max", params=settle)
  cfg.metrics["peak_power"] = MetricsTermCfg(func=mdp.mechanical_power, reduce="max", params=settle)
  cfg.metrics["peak_body_ground_force"] = MetricsTermCfg(
    func=mdp.body_ground_force,
    reduce="max",
    params={"sensor_name": ground_contact_cfg.name, "foot_body_names": _FEET, **settle},
  )
  cfg.metrics["airborne_fraction"] = MetricsTermCfg(
    func=mdp.airborne_fraction, reduce="last", params={"sensor_name": ground_contact_cfg.name, **settle}
  )
  cfg.metrics["time_to_stand"] = MetricsTermCfg(
    func=mdp.time_to_stand, reduce="last", params={**cfg.metrics["getup_success"].params}
  )

  cfg.rewards["posture"].params["std"] = {
    r".*_hip_roll_joint": 0.08,
    r".*_hip_yaw_joint": 0.08,
    r".*_hip_pitch_joint": 0.12,
    r".*_knee_pitch_joint": 0.15,
    r".*_ankle_pitch_joint": 0.2,
    r".*_ankle_roll_joint": 0.2,
    r"aahead_.*_joint": 0.15,
    r".*_(shoulder|elbow)_.*_joint": 0.5,
  }

  cfg.viewer.body_name = "trunk"

  cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg(
    "robot", body_names=("trunk",)
  )

  cfg.events["reset_fallen_or_standing"].params["fall_height"] = 0.65

  assert isinstance(cfg.actions["joint_pos"], SettleRelativeJointPositionActionCfg)
  cfg.actions["joint_pos"].settle_steps = _SETTLE_STEPS
  cfg.terminations["energy"].params["settle_steps"] = _SETTLE_STEPS
  cfg.terminations["energy"].params["threshold"] = float("inf")
  cfg.rewards["action_rate_l2"].weight = -0.005
  cfg.rewards["joint_vel_l2"].weight = 0.0

  # Calm get-up: smaller moves, and penalties that leave slow moves free.
  cfg.actions["joint_pos"].scale = 0.25  # Largest joint move per step (rad), was 0.6.
  settle = {"settle_steps": _SETTLE_STEPS}
  cfg.rewards["trunk_spin"] = RewardTermCfg(func=mdp.trunk_spin_cost, weight=0.0, params={"threshold": 2.0, **settle})
  cfg.rewards["ground_impact"] = RewardTermCfg(
    func=mdp.body_impact_cost,
    weight=0.0,
    params={
      "sensor_name": ground_contact_cfg.name,
      "foot_body_names": _FEET,
      "threshold": _WEIGHT_N,
      "scale": _WEIGHT_N,
      **settle,
    },
  )
  cfg.rewards["airborne"] = RewardTermCfg(
    func=mdp.airborne_cost, weight=0.0, params={"sensor_name": ground_contact_cfg.name, **settle}
  )
  cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=mdp.joint_torques_l2, weight=0.0)
  for name, weight in _PENALTY_WEIGHTS.items():
    cfg.rewards[name].weight = 0.1 * weight

  # K1 has no waist joint, so supine recovery needs larger full-body swings for
  # longer than T1. Keep the getup reward simple, but delay regularization.
  cfg.curriculum = {
    "action_rate_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "action_rate_l2",
        "stages": [
          {"step": 0, "weight": -0.005},
          {"step": 1500 * 24, "weight": -0.01},
          {"step": 2500 * 24, "weight": -0.03},
          {"step": 3500 * 24, "weight": -0.05},
          {"step": 4500 * 24, "weight": -0.08},
        ],
      },
    ),
    "joint_vel_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "joint_vel_l2",
        "stages": [
          {"step": 0, "weight": 0.0},
          {"step": 2500 * 24, "weight": -0.002},
          {"step": 3500 * 24, "weight": -0.005},
          {"step": 4500 * 24, "weight": -0.008},
        ],
      },
    ),
    # Episode ends when motor power, sum |torque * joint speed|, goes over the threshold (W).
    "energy_threshold": CurriculumTermCfg(
      func=mdp.termination_curriculum,
      params={
        "termination_name": "energy",
        "stages": [
          {"step": 1500 * 24, "params": {"threshold": 3600.0}},
          {"step": 2500 * 24, "params": {"threshold": 2400.0}},
          {"step": 3500 * 24, "params": {"threshold": 1200.0}},
        ],
      },
    ),
    **{f"{name}_weight": _ramp(name, weight) for name, weight in _PENALTY_WEIGHTS.items()},
  }

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 1.0

  return cfg
