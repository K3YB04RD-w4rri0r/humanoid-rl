"""Kick command: where the ball is, which way and how fast it must leave, where the goal is.

Joga-style objective: the policy is commanded a ball velocity v_cmd (horizontal), not a goal.
At each reset this command places the ball in front of the robot, samples a shot direction and
speed, and places the goal on that line at a distance the ball can reach at that speed, so a
goal scored means the right direction and the right speed. Placing the goal from the speed
(rather than the reverse) keeps the goal reachable while the curriculum still asks for slow
kicks.

Then, until the strike, v_cmd points from the ball center to the goal center at the sampled
speed, recomputed every step: the ball may move before it is struck. It is frozen at the
strike, so that the kick is judged against the direction the ball had to take when struck.

The robot is reset at its environment origin facing +x; the shot direction is randomized
instead of the robot heading, which is equivalent on flat ground since every observation is
in the robot frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, sample_uniform, yaw_quat

from humanoid_rl.assets.football import BALL_RADIUS, GOAL_HEIGHT, GOAL_LINE_X, GOAL_WIDTH

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

ROLL_DISTANCE_PER_SPEED_SQ = 0.15
"""m / (m/s)^2. A kicked ball stops after about 0.15 v^2 on the nominal turf contact
(measured by src/examples/check_football_assets.py: 4 m/s -> 2.4 m, 5 m/s -> 3.7 m)."""


class KickCommand(CommandTerm):
  cfg: KickCommandCfg

  def __init__(self, cfg: KickCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.robot_name]
    self.ball: Entity = env.scene[cfg.ball_name]
    self.goal: Entity = env.scene[cfg.goal_name]
    self.foot_ball_contact: ContactSensor = env.scene[cfg.foot_contact_sensor_name]

    n, device = self.num_envs, self.device
    self.vel_cmd_w = torch.zeros(n, 3, device=device)
    """Commanded ball velocity, world frame (z = 0): speed towards the goal center."""
    self.speed = torch.zeros(n, device=device)
    """Commanded ball speed, sampled per episode."""
    self.goal_pos_w = torch.zeros(n, 3, device=device)
    """Middle of the goal line, on the ground."""
    self.goal_quat_w = torch.zeros(n, 4, device=device)
    self.scored = torch.zeros(n, dtype=torch.bool, device=device)
    """Latched once the whole ball is in the goal during this episode."""
    self.scored_now = torch.zeros(n, dtype=torch.bool, device=device)
    """True on the step the goal is scored."""
    self.kicked = torch.zeros(n, dtype=torch.bool, device=device)
    """Latched once a foot first pushes the ball harder than kick_force_threshold (the strike)."""
    self.steps_since_kick = torch.zeros(n, dtype=torch.long, device=device)

    self.metrics["goal_scored"] = torch.zeros(n, device=device)
    self.metrics["kicked"] = torch.zeros(n, device=device)
    self.metrics["commanded_speed"] = torch.zeros(n, device=device)
    self.metrics["goal_distance"] = torch.zeros(n, device=device)

  @property
  def command(self) -> torch.Tensor:
    """v_cmd (x, y) in the robot's yaw frame. Shape (num_envs, 2)."""
    heading = yaw_quat(self.robot.data.root_link_quat_w)
    return quat_apply_inverse(heading, self.vel_cmd_w)[:, :2]

  def ball_in_goal(self) -> torch.Tensor:
    """Whole ball past the goal line, between the posts, under the crossbar."""
    ball_g = quat_apply_inverse(self.goal_quat_w, self.ball.data.root_link_pos_w - self.goal_pos_w)
    return (
      (ball_g[:, 0] > GOAL_LINE_X + BALL_RADIUS)
      & (ball_g[:, 1].abs() < GOAL_WIDTH / 2)
      & (ball_g[:, 2] < GOAL_HEIGHT)
    )

  def foot_struck_ball(self) -> torch.Tensor:
    """A foot pushed the ball harder than kick_force_threshold during the last policy step.

    By contact rather than by ball speed, so that it also works when the ball already rolls.
    """
    forces = self.foot_ball_contact.data.force_history  # (envs, feet, substeps, 3)
    assert forces is not None
    return (torch.norm(forces, dim=-1) > self.cfg.kick_force_threshold).flatten(1).any(dim=-1)

  @property
  def before_kick(self) -> torch.Tensor:
    """Joga's I_pre: 1 until the strike."""
    return ~self.kicked

  @property
  def in_kick_window(self) -> torch.Tensor:
    """Joga's I_win: 1 during the short window after the strike, where the kick is judged."""
    return self.kicked & (self.steps_since_kick <= self.cfg.kick_window_steps)

  def _update_metrics(self) -> None:
    # Runs once per policy step, after the rewards: rewards see the kick state of the
    # previous step (one step late, 20 ms).
    self.steps_since_kick += self.kicked.long()
    self.kicked |= self.foot_struck_ball()
    in_goal = self.ball_in_goal()
    self.scored_now = in_goal & ~self.scored
    self.scored |= in_goal
    self.metrics["goal_scored"] = self.scored.float()
    self.metrics["kicked"] = self.kicked.float()

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n, device = len(env_ids), self.device
    cfg = self.cfg
    origins = self._env.scene.env_origins[env_ids]
    zeros = torch.zeros(n, device=device)

    # Ball in front of the robot, on the ground, at rest.
    ball_x = sample_uniform(*cfg.ball_distance_range, (n,), device=device)
    ball_y = sample_uniform(*cfg.ball_lateral_range, (n,), device=device)
    ball_pos = torch.stack((ball_x, ball_y, torch.full_like(ball_x, BALL_RADIUS)), dim=-1) + origins
    ball_quat = quat_from_euler_xyz(zeros, zeros, zeros)
    self.ball.write_root_link_pose_to_sim(torch.cat((ball_pos, ball_quat), dim=-1), env_ids=env_ids)
    self.ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device), env_ids=env_ids)

    # Shot direction around the robot's forward axis, speed from the curriculum.
    angle = sample_uniform(-cfg.max_shot_angle, cfg.max_shot_angle, (n,), device=device)
    speed = sample_uniform(*cfg.speed_range, (n,), device=device)
    direction = torch.stack((torch.cos(angle), torch.sin(angle), zeros), dim=-1)

    # Goal facing the ball, its line crossed by the shot where the ball still rolls: the ball
    # center must travel the distance to the line, plus the post depth and a radius to be in.
    reach = ROLL_DISTANCE_PER_SPEED_SQ * speed**2
    fraction = sample_uniform(*cfg.goal_reach_fraction, (n,), device=device)
    distance = torch.clamp(fraction * reach - (GOAL_LINE_X + BALL_RADIUS), *cfg.goal_distance_clip)
    goal_pos = ball_pos + distance.unsqueeze(-1) * direction
    goal_pos[:, 2] = origins[:, 2]
    goal_quat = quat_from_euler_xyz(zeros, zeros, angle)
    self.goal.write_mocap_pose_to_sim(torch.cat((goal_pos, goal_quat), dim=-1), env_ids=env_ids)

    self.goal_pos_w[env_ids] = goal_pos
    self.goal_quat_w[env_ids] = goal_quat
    self.speed[env_ids] = speed
    self.vel_cmd_w[env_ids] = speed.unsqueeze(-1) * direction
    self.scored[env_ids] = False
    self.scored_now[env_ids] = False
    self.kicked[env_ids] = False
    self.steps_since_kick[env_ids] = 0
    self.metrics["commanded_speed"][env_ids] = speed
    self.metrics["goal_distance"][env_ids] = distance

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids  # Every environment: those just reset start with their ball at rest.
    to_goal = self.goal_pos_w - self.ball.data.root_link_pos_w
    to_goal[:, 2] = 0.0
    direction = to_goal / torch.clamp(torch.norm(to_goal, dim=-1, keepdim=True), min=1e-6)
    aiming = self.before_kick.unsqueeze(-1)
    self.vel_cmd_w = torch.where(aiming, self.speed.unsqueeze(-1) * direction, self.vel_cmd_w)

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    for batch in visualizer.get_env_indices(self.num_envs):
      start = self.ball.data.root_link_pos_w[batch].cpu().numpy()
      visualizer.add_arrow(
        start=start,
        end=start + 0.3 * self.vel_cmd_w[batch].cpu().numpy(),
        color=(0.1, 0.4, 1.0, 1.0),
        width=0.015,
        label=f"kick_command_{batch}",
      )
      visualizer.add_sphere(
        center=self.goal_pos_w[batch].cpu().numpy(),
        radius=0.05,
        color=(1.0, 0.5, 0.0, 1.0),
        label=f"kick_target_{batch}",
      )


@dataclass(kw_only=True)
class KickCommandCfg(CommandTermCfg):
  robot_name: str = "robot"
  ball_name: str = "ball"
  goal_name: str = "goal"
  foot_contact_sensor_name: str = "foot_ball_contact"
  """Contact sensor between the feet and the ball, with a substep history (set per robot)."""
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  """Sampled once per episode, at reset."""

  ball_distance_range: tuple[float, float] = (0.3, 0.6)
  """m, ball ahead of the robot origin. Widened by the curriculum."""
  ball_lateral_range: tuple[float, float] = (-0.15, 0.15)
  """m, ball to the side of the robot."""
  speed_range: tuple[float, float] = (1.5, 2.5)
  """m/s, commanded ball speed. Widened by the curriculum."""
  max_shot_angle: float = math.radians(30.0)
  """rad, commanded direction around the robot's forward axis."""
  goal_reach_fraction: tuple[float, float] = (0.5, 0.7)
  """Goal line at this fraction of the ball's rolling distance at the commanded speed. Below
  1 so that the ball still reaches it when the ball friction is randomized."""
  goal_distance_clip: tuple[float, float] = (0.1, 4.0)
  """m, ball to goal line. At the slowest commands the goal line is just past the ball."""
  kick_force_threshold: float = 10.0
  """N, foot-ball contact force that marks the strike. A 3 m/s strike on the 0.2 kg ball,
  about 10 ms long, pushes about 60 N; a foot brushing the ball pushes much less."""
  kick_window_steps: int = 5
  """Policy steps (0.1 s at 50 Hz) after the strike during which the ball velocity is rewarded.
  Short, because a kicked ball slides and slows down quickly."""

  def build(self, env: ManagerBasedRlEnv) -> KickCommand:
    return KickCommand(self, env)
