"""Ground-reception task: a ball rolls at the standing robot, which cushions it with one foot.

Robot-independent part; config/<robot>/env_cfgs.py builds the robot, ball, camera, actions, resets
and physics (reused from the shooting task) and fills in the robot-specific parameters here.

What the policy observes and what it is rewarded for are this task's own. The observations keep the
shooting task's terms, order, noise and history, with a constant zero command and the same head camera.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from humanoid_rl.tasks.receiving import mdp

COMMAND = "receive"


def _set_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  # The proprioception terms and the camera parameters are the base config's (the shooting task's).
  base_actor = cfg.observations["actor"].terms
  base_critic = cfg.observations["critic"].terms
  command = {"command_name": COMMAND}
  actor = {
    **{name: base_actor[name] for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")},
    "receive_command": ObservationTermCfg(func=mdp.generated_commands, params=command),
    "ball_estimate": ObservationTermCfg(
      func=mdp.receive_ball_estimate, params={**base_actor["ball_estimate"].params, **command}
    ),
  }
  critic = {
    **{name: term for name, term in actor.items() if name != "ball_estimate"},
    "vision": ObservationTermCfg(func=mdp.receive_vision_flags, params=command),
    "ball_pos": base_critic["ball_pos"],
    "base_lin_vel": base_critic["base_lin_vel"],
    "ball_lin_vel": base_critic["ball_lin_vel"],
    "receive_state": ObservationTermCfg(func=mdp.receive_state, params=command),
  }
  cfg.observations["actor"].terms = actor
  cfg.observations["critic"].terms = critic


def _rewards() -> dict[str, RewardTermCfg]:
  command = {"command_name": COMMAND}
  return {
    "first_deceleration": RewardTermCfg(func=mdp.first_deceleration, weight=2.0, params=command),
    "retention": RewardTermCfg(func=mdp.retention, weight=0.4, params=command),
    "success": RewardTermCfg(func=mdp.reception_success, weight=4.0, params=command),
    "failure": RewardTermCfg(func=mdp.reception_failure, weight=-1.0, params=command),
    "foot_approach": RewardTermCfg(func=mdp.foot_approach, weight=1.0, params=command),
    "gaze": RewardTermCfg(
      func=mdp.receive_gaze,
      weight=-0.1,
      params={
        **command,
        "camera": None,  # Set per-robot: a PinholeCamera.
        "camera_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot: the camera body.
      },
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_capped, weight=-0.005),
    "motion_cost": RewardTermCfg(
      func=mdp.motion_cost,
      weight=-1.0,
      params={
        **command,
        "posture_std": {},  # Set per-robot.
        "trunk_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "feet_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
      },
    ),
  }


def set_receiving_terms(cfg: ManagerBasedRlEnvCfg) -> None:
  """Give cfg this task's command, observations, rewards, termination and curriculum, in place."""
  cfg.commands = {COMMAND: mdp.ReceiveCommandCfg(debug_vis=True)}
  _set_observations(cfg)
  cfg.rewards = _rewards()
  # Reward weights are per second; the one-off amounts are divided by dt by their terms.
  cfg.scale_rewards_by_dt = True
  cfg.terminations = {"receive_trial_end": TerminationTermCfg(func=mdp.receive_trial_end, time_out=False)}
  cfg.curriculum = {"receive_levels": CurriculumTermCfg(func=mdp.receive_curriculum, params={"command_name": COMMAND})}
  # Nominal ball friction until the curriculum (or a fixed level) says otherwise.
  cfg.events["ball_friction"].params["ranges"] = dict(mdp.NOMINAL_FRICTION)
  # The trial ends itself (4 s without a valid contact); this only normalizes the logged returns.
  cfg.episode_length_s = 4.0
