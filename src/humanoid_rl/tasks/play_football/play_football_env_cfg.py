"""Play-football task: kick a ball at a commanded velocity, towards a goal.

Robot-independent base configuration; config/<robot>/env_cfgs.py fills in the robot.

Design follows Joga's shooting skill (Narula et al., MIT, appendix B): the policy is commanded
a ball velocity, observes the ball in its own frame, and outputs joint position targets at
50 Hz. Simulation only for now: no perception model, no pushes, no robot randomization.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import GaussianNoiseCfg as Gnoise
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
    # Stand-in for a camera: the true ball position plus Gaussian noise (Joga's DR baseline
    # used 0.12 m for a perception pipeline; 3 cm keeps the task learnable without one).
    "ball_pos": ObservationTermCfg(func=mdp.ball_pos_b, noise=Gnoise(std=0.03)),
  }

  # The critic sees the same terms without noise, plus privileged state.
  critic_terms = {
    **actor_terms,
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    "ball_lin_vel": ObservationTermCfg(func=mdp.ball_lin_vel_b),
    "kick_target": ObservationTermCfg(func=mdp.kick_target_pos_b),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=True, history_length=3
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False, history_length=3
    ),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),  # Set per-robot.
      scale=0.5,  # Set per-robot.
      use_default_offset=True,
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
    rewards={},
    terminations=terminations,
    curriculum={},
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
    episode_length_s=5.0,
  )
