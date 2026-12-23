"""Booster K1 ground-reception environment configuration.

Built from the shooting task's K1 configuration (robot, ball, head camera, actions, resets, physics),
with the goal removed and its own command, rewards, termination and curriculum (mdp/receiving.py).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from humanoid_rl.tasks.play_football.config.k1.env_cfgs import _FEET, booster_k1_play_football_env_cfg
from humanoid_rl.tasks.receiving import mdp
from humanoid_rl.tasks.receiving.mdp import receiving

_COMMAND = "receive"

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

  cfg.commands = {_COMMAND: receiving.ReceiveCommandCfg(debug_vis=True)}

  # Same terms, order, noise and history as the shooting task. The command is a constant zero, and the
  # ball estimate is the same camera, attached to the reception command.
  actor = cfg.observations["actor"].terms
  shooting_estimate = actor["ball_estimate"]
  estimate = ObservationTermCfg(
    func=receiving.receive_ball_estimate, params={**shooting_estimate.params, "command_name": _COMMAND}
  )
  command = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": _COMMAND})
  cfg.observations["actor"].terms = {
    ("receive_command" if name == "kick_command" else name): (
      command if name == "kick_command" else estimate if name == "ball_estimate" else term
    )
    for name, term in actor.items()
  }
  critic = cfg.observations["critic"].terms
  cfg.observations["critic"].terms = {
    **{name: term for name, term in cfg.observations["actor"].terms.items() if name != "ball_estimate"},
    "vision": ObservationTermCfg(func=receiving.receive_vision_flags, params={"command_name": _COMMAND}),
    "ball_pos": critic["ball_pos"],
    "base_lin_vel": critic["base_lin_vel"],
    "ball_lin_vel": critic["ball_lin_vel"],
    "receive_state": ObservationTermCfg(func=receiving.receive_state, params={"command_name": _COMMAND}),
  }

  # Nominal ball friction until the curriculum (or a fixed level) says otherwise.
  cfg.events["ball_friction"].params["ranges"] = dict(receiving.NOMINAL_FRICTION)

  shooting = cfg.rewards
  trunk = SceneEntityCfg("robot", body_names=("trunk",))
  receive = {"command_name": _COMMAND}
  cfg.rewards = {
    "first_deceleration": RewardTermCfg(func=receiving.first_deceleration, weight=2.0, params=receive),
    "retention": RewardTermCfg(func=receiving.retention, weight=0.4, params=receive),
    "success": RewardTermCfg(func=receiving.reception_success, weight=4.0, params=receive),
    "failure": RewardTermCfg(func=receiving.reception_failure, weight=-1.0, params=receive),
    "foot_approach": RewardTermCfg(func=receiving.foot_approach, weight=1.0, params=receive),
    "gaze": RewardTermCfg(
      func=receiving.receive_gaze,
      weight=-0.1,
      params={
        **receive,
        "camera": shooting["ball_out_of_view"].params["camera"],
        "camera_cfg": shooting["ball_out_of_view"].params["camera_cfg"],
      },
    ),
    "action_rate": RewardTermCfg(func=receiving.action_rate_capped, weight=-0.01),
    "motion_cost": RewardTermCfg(
      func=receiving.motion_cost,
      weight=-1.0,
      params={
        **receive,
        "posture_std": shooting["pose"].params["std"],
        "trunk_cfg": trunk,
        "feet_cfg": shooting["foot_slip"].params["asset_cfg"],
      },
    ),
  }
  # Reward weights are per second; the one-off amounts are divided by dt by their terms.
  cfg.scale_rewards_by_dt = True

  cfg.terminations = receiving.termination_cfg()
  cfg.curriculum = {
    "receive_levels": CurriculumTermCfg(func=receiving.receive_curriculum, params={"command_name": _COMMAND})
  }
  # The trial ends itself (4 s without a valid contact); this only normalizes the logged returns.
  cfg.episode_length_s = 4.0

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.scene.env_spacing = 6.0
    cfg.curriculum = {}
    command_cfg = cfg.commands[_COMMAND]
    assert isinstance(command_cfg, receiving.ReceiveCommandCfg)
    command_cfg.fixed_level = 0

  return cfg
