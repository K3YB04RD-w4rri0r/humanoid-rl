"""Play-football task: kick a ball at a commanded velocity, towards a goal.

Robot-independent base configuration; config/<robot>/env_cfgs.py fills in the robot.

Design follows Joga's shooting skill (Narula et al., MIT, appendix B): the policy is commanded
a ball velocity, observes the ball in its own frame, and outputs joint position targets at
50 Hz. The ball is perceived through a virtual head camera (geometric detector boxes, projected
to the ground, through a Kalman filter): the policy moves its head to find and keep the ball in
view. No pushes, no robot randomization.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from humanoid_rl.assets.football import get_ball_cfg, get_goal_cfg
from humanoid_rl.tasks.play_football import mdp


def make_play_football_env_cfg() -> ManagerBasedRlEnvCfg:
  ##
  # Commands
  ##

  commands = {"kick": mdp.KickCommandCfg(debug_vis=True)}

  ##
  # Observations
  ##

  # Joga's actor: proprioception, the command and the ball, with a 3-step history.
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)),
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.03, n_max=0.03)),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "kick_command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "kick"}),
    # The head camera and its tracker (mdp.ball_estimate): detector boxes from a virtual camera
    # (25 Hz, 20 ms late, 1 px and 1 deg of error, 5 % of misses), projected to the ground, through
    # a Kalman filter that gives the ball velocity too. Plus whether the ball is seen now, was seen
    # at all, and how long ago. The measurement std follows the projection error measured by
    # src/examples/ball_projection_errors.py with 1 px and 1 deg (median 2 cm at 1 m, 18 cm at
    # 3 m, 45 cm at 5 m): 2 cm + 2 cm/m^2 d^2. accel_noise_density tuned on synthetic rolls and
    # kicks with 3 cm measurements: about 0.17 m/s of velocity error on a rolling ball, and 0.26 s
    # to follow a 3 m/s strike (higher values follow faster but are noisier).
    "ball_estimate": ObservationTermCfg(
      func=mdp.ball_estimate,
      params={
        "camera": None,  # Set per-robot: a VirtualCameraCfg.
        "camera_body": "",  # Set per-robot: the body whose frame is the camera's optical frame.
        "measurement_std": 0.02,
        "measurement_std_per_m2": 0.02,
        "accel_noise_density": 1.0,
        "initial_velocity_std": 2.0,
        "time_since_seen_max": 2.0,
        "command_name": "kick",
      },
    ),
  }

  # The critic sees the same terms without noise, the true ball position instead of the
  # estimate, plus privileged state. And what the actor knows of the ball (seen now, ever, how
  # long ago), which the returns depend on when the ball is out of view. It is read from the
  # actor's ball_estimate, computed just before (the actor group comes first).
  critic_terms = {
    **{name: term for name, term in actor_terms.items() if name != "ball_estimate"},
    "vision": ObservationTermCfg(func=mdp.vision_flags, params={"command_name": "kick"}),
    "ball_pos": ObservationTermCfg(func=mdp.ball_pos_b),
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    "ball_lin_vel": ObservationTermCfg(func=mdp.ball_lin_vel_b),
    "kick_target": ObservationTermCfg(func=mdp.kick_target_pos_b),
  }

  observations = {
    "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True, enable_corruption=True, history_length=3),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False, history_length=3
    ),
  }

  ##
  # Actions
  ##

  # Joint position targets. Optionally (off by default, experimental) the head-pitch target is kept
  # off the joint stops and its rate limited (mdp.HeadPitchLimitedJointPositionActionCfg).
  actions: dict[str, ActionTermCfg] = {
    "joint_pos": mdp.HeadPitchLimitedJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),  # Set per-robot.
      scale=0.5,  # Set per-robot.
      use_default_offset=True,
      head_pitch_joint="",  # Set per-robot.
    )
  }

  ##
  # Events
  ##

  events = {
    # The robot starts standing in its default pose at the environment origin, facing +x.
    # Ball and goal are placed by the kick command, which resets after the events.
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    # Ball contact (Joga Table VIII ranges): sliding, torsional, rolling friction.
    "ball_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("ball", geom_names=(".*",)),
        "axes": [0, 1, 2],
        "ranges": {0: (0.5, 0.9), 1: (0.01, 0.6), 2: (0.014, 0.028)},
      },
    ),
  }

  ##
  # Rewards
  ##

  # Joga Table V, passing/shooting column, same weights. Left out for now: foot swing height
  # (-0.25) and angular momentum (-0.02). Added: a goal bonus.
  kick = {"command_name": "kick"}
  rewards = {
    # Task.
    "ball_exit_velocity": RewardTermCfg(func=mdp.ball_exit_velocity, weight=15.0, params=kick),
    "ball_in_strike_zone": RewardTermCfg(
      func=mdp.ball_in_strike_zone,
      weight=1.5,  # Faded by strike_zone_fade, so waiting by the ball stops paying.
      params={**kick, "zone": (0.1, 0.0)},  # Set per-robot.
    ),
    "face_ball": RewardTermCfg(func=mdp.face_ball, weight=1.0, params=kick),
    # Vision: a cost until the ball is first seen, and while it is far and out of view (not in Joga).
    "ball_out_of_view": RewardTermCfg(
      func=mdp.ball_out_of_view,
      weight=-0.5,
      params={
        **kick,
        "camera": None,  # Set per-robot: a PinholeCamera.
        "camera_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot: the camera body.
        "release_distance": 1.0,
      },
    ),
    "still_after_kick": RewardTermCfg(func=mdp.still_after_kick, weight=2.0, params=kick),
    "time_to_kick": RewardTermCfg(func=mdp.time_to_kick, weight=-0.25, params=kick),
    "goal_scored": RewardTermCfg(func=mdp.goal_scored, weight=2.0, params=kick),
    # Regularization.
    "upright": RewardTermCfg(
      func=mdp.upright,
      weight=1.0,
      params={"std": math.sqrt(0.2), "asset_cfg": SceneEntityCfg("robot", body_names=())},  # Set per-robot.
    ),
    "pose": RewardTermCfg(
      func=mdp.posture,
      weight=1.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)), "std": {}},  # Set per-robot.
    ),
    # Penalties.
    "foot_clearance": RewardTermCfg(
      func=mdp.foot_clearance,
      weight=-2.0,
      params={
        "target_height": 0.1,  # Set per-robot.
        "stance_height": 0.0,  # Set per-robot.
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
      },
    ),
    "flat_orientation": RewardTermCfg(func=mdp.flat_orientation_l2, weight=-1.5),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"}
    ),
    "arm_ball_contact": RewardTermCfg(func=mdp.contact_count, weight=-1.0, params={"sensor_name": "arm_ball_contact"}),
    "leg_ball_contact": RewardTermCfg(func=mdp.contact_count, weight=-1.0, params={"sensor_name": "leg_ball_contact"}),
    "foot_slip": RewardTermCfg(
      func=mdp.foot_slip,
      weight=-0.1,
      params={"sensor_name": "feet_ground_contact", "asset_cfg": SceneEntityCfg("robot", body_names=())},
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.1),
    # Head-pitch limiter only (0 when off): a pitch target pushed beyond its bounds costs its squared excess,
    # else its mean and spread drift (no gradient there). 1 rad beyond costs about action_rate's total.
    "head_pitch_windup": RewardTermCfg(func=mdp.head_pitch_windup, weight=-1.0),
    "torso_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-0.05,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},  # Set per-robot.
    ),
    "soft_landing": RewardTermCfg(func=mdp.soft_landing, weight=-1e-5, params={"sensor_name": "feet_ground_contact"}),
  }

  ##
  # Curriculum
  ##

  # Still ball first: its distance grows from a kick in place (0.3-0.6 m: one leg swing
  # reaches it) to walking about 3 m to the ball; commanded speeds grow with it, as the goal
  # distance follows the speed (KickCommand). Then the ball rolls through the meeting point:
  # first slowly and towards the goal (the robot follows it), nearby; then faster, across the
  # shot and from ahead, as far. Arrival speeds start at 0 (a ball that stops at the meeting
  # point) at every rolling level. A growing fraction of the still-ball episodes starts with the
  # ball off to a side, out of view (KickCommandCfg.ball_offview_azimuth_range); a fixed one of
  # the rolling-ball episodes.
  def still(distance_max: float, speed: tuple[float, float], offview: float) -> mdp.KickLevel:
    return {
      "ball_distance_range": (0.3, distance_max),
      "speed_range": speed,
      "ball_rolls": False,
      "ball_heading_max": 0.0,
      "ball_arrival_speed_range": (0.0, 0.0),
      "ball_offview_fraction": offview,
    }

  def rolling(distance_max: float, heading_max_deg: float, arrival_speed_max: float) -> mdp.KickLevel:
    return {
      "ball_distance_range": (0.3, distance_max),
      "speed_range": (3.0, 6.0),
      "ball_rolls": True,
      "ball_heading_max": math.radians(heading_max_deg),
      "ball_arrival_speed_range": (0.0, arrival_speed_max),
      "ball_offview_fraction": 0.25,
    }

  curriculum = {
    "kick_levels": CurriculumTermCfg(
      func=mdp.kick_curriculum,
      params={
        "command_name": "kick",
        "levels": [
          still(0.6, (1.5, 2.5), 0.1),
          still(0.8, (1.5, 3.0), 0.2),
          still(1.2, (2.0, 3.5), 0.3),
          still(1.8, (2.0, 4.0), 0.4),
          still(2.4, (2.5, 5.0), 0.5),
          still(3.0, (3.0, 6.0), 0.5),
          rolling(1.5, 30.0, 0.5),
          rolling(2.0, 60.0, 1.0),
          rolling(2.5, 90.0, 1.5),
          rolling(3.0, 120.0, 1.5),
          rolling(3.0, 150.0, 2.0),
        ],
        "promote_above": 0.6,
        "demote_below": 0.2,
        "min_episodes": 2000,
      },
    ),
    # Joga's Table VII fade, by iteration (24 env steps each, as in rl_cfg.py). Before the strike
    # the robot earns strike zone + face ball - time to kick (2.25 per step at weight 1.5), after
    # it still after kick (2.0): at 0.5, waiting pays 1.25 and kicking becomes worth it.
    "strike_zone_fade": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "ball_in_strike_zone",
        "stages": [
          {"step": 0, "weight": 1.5},
          {"step": 400 * 24, "weight": 1.0},
          {"step": 1200 * 24, "weight": 0.5},
        ],
      },
    ),
  }

  ##
  # Metrics (per-step means over an episode, logged as Episode_Metrics/*)
  ##

  # The head pitch, with or without the limiter: joint at a stop (as measured in the replays), and the
  # policy's target beyond the limiter's bounds (share of steps, and by how much).
  metrics = {
    "head_pitch_at_stop": MetricsTermCfg(func=mdp.head_pitch_at_stop),
    "head_pitch_target_clamped": MetricsTermCfg(func=mdp.head_pitch_target_clamped),
    "head_pitch_excess_abs": MetricsTermCfg(func=mdp.head_pitch_excess_abs),
  }

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}),
    "base_too_low": TerminationTermCfg(
      func=mdp.root_height_below_minimum,
      params={"minimum_height": 0.3},  # Set per-robot.
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"ball": get_ball_cfg(), "goal": get_goal_cfg()},  # Robot added per-robot.
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=3.0,
      elevation=-25.0,
      azimuth=150.0,
    ),
    sim=SimulationCfg(
      njmax=300,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        impratio=10,
        cone="elliptic",
      ),
    ),
    decimation=4,  # 50 Hz policy.
    # Room for a ball rolling to a meeting point 3 m away, which arrives up to 4.5 s in
    # (KickCommandCfg), then the shot.
    episode_length_s=7.0,
  )
