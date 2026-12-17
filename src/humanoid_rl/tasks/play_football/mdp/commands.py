"""Kick command: where the ball is, which way and how fast it must leave, where the goal is.

Joga-style objective: the policy is commanded a ball velocity v_cmd (horizontal), not a goal.
At each reset this command places the ball in front of the robot, samples a shot direction and
speed, and places the goal on that line at a distance the ball can reach at that speed, so a
goal scored means the right direction and the right speed. Placing the goal from the speed
(rather than the reverse) keeps the goal reachable while the curriculum still asks for slow
kicks.

The ball either waits at a point in front of the robot or, once the curriculum sets
ball_rolls, rolls through that point (the meeting point, see ball_motion.py): the goal is
placed from it, and only a goal after a strike counts, since a rolling ball could roll in by
itself.

Then, until the strike, v_cmd points from the ball center to the goal center at the sampled
speed, recomputed every step: the ball may move before it is struck. It is frozen at the
strike, so that the kick is judged against the direction the ball had to take when struck.

The robot is reset at its environment origin facing +x; the shot direction is randomized
instead of the robot heading, which is equivalent on flat ground since every observation is
in the robot frame.

Vision: in a fraction of the episodes (ball_offview_fraction, set by the curriculum) the meeting
point is placed off to a side (ball_offview_azimuth_range), out of the head camera's view with
the head straight, so that the policy must turn its head (or body) to find the ball.

The command the policy observes must not tell it where the ball is. v_cmd above follows the true
ball, so it is kept for the rewards and to judge the strike, and the policy observes a perceived
v_cmd instead: from the ball estimate (the Kalman filter's position, see observations.ball_estimate)
to the goal once the ball has been seen, and the episode's sampled shot direction before (it does
not depend on where the ball is). Frozen at the strike, like v_cmd.

The command also logs the vision metrics (Metrics/kick/vision_*), from the actor's ball
estimate (observations.ball_estimate, which registers itself as `vision`).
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

from humanoid_rl.assets.football import BALL_INERTIA_RATIO, BALL_RADIUS, GOAL_HEIGHT, GOAL_LINE_X, GOAL_WIDTH

from .ball_motion import plan_launch, rolling_deceleration

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

  from .observations import ball_estimate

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
    """Commanded ball velocity, world frame (z = 0): speed towards the goal center, from the true ball."""
    self.perceived_vel_cmd_w = torch.zeros(n, 3, device=device)
    """The same, from the ball as the robot perceives it: what the policy observes (command)."""
    self.speed = torch.zeros(n, device=device)
    """Commanded ball speed, sampled per episode."""
    self.goal_pos_w = torch.zeros(n, 3, device=device)
    """Middle of the goal line, on the ground."""
    self.goal_quat_w = torch.zeros(n, 4, device=device)
    self.meeting_pos_w = torch.zeros(n, 3, device=device)
    """Where the ball waits, or rolls through (ball_rolls), for the robot to strike it."""
    self.scored = torch.zeros(n, dtype=torch.bool, device=device)
    """Latched once the whole ball is in the goal after the strike during this episode."""
    self.scored_now = torch.zeros(n, dtype=torch.bool, device=device)
    """True on the step the goal is scored."""
    self.kicked = torch.zeros(n, dtype=torch.bool, device=device)
    """Latched at the strike: a foot pushes the ball harder than kick_force_threshold and the ball's
    velocity changes by more than kick_min_speed_change in that step (a clear contact)."""
    self.steps_since_kick = torch.zeros(n, dtype=torch.long, device=device)
    self.kick_quality = torch.zeros(n, device=device)
    """Best exit_velocity_match() of the kick window, latched: how well the ball was struck."""
    self._ball_vel_prev = torch.zeros(n, 3, device=device)
    """Ball velocity at the end of the previous policy step (or as placed at the reset)."""

    self.metrics["goal_scored"] = torch.zeros(n, device=device)
    self.metrics["kicked"] = torch.zeros(n, device=device)
    self.metrics["kick_quality"] = torch.zeros(n, device=device)
    self.metrics["commanded_speed"] = torch.zeros(n, device=device)
    self.metrics["goal_distance"] = torch.zeros(n, device=device)

    # Vision. Per-step values are those the policy observed (the ball estimate of the previous
    # step); a step is counted from the first one after the reset.
    self.vision: ball_estimate | None = None
    """The actor's ball estimate term: set by it when built (after this command)."""
    head = self.robot.find_joints(cfg.head_yaw_joint)[0] if cfg.head_yaw_joint else []
    self._head_yaw_joint = head[0] if len(head) == 1 else None
    self._vision_steps = torch.zeros(n, device=device)
    self._pre_kick_steps = torch.zeros(n, device=device)
    self._visible_steps = torch.zeros(n, device=device)
    self._missed_frames = torch.zeros(n, device=device)
    """Frames in a row without the ball (a step without a frame does not count)."""
    self._unseen_time = torch.zeros(n, device=device)
    """s since the ball was last seen, or since the episode started."""
    self._start_hidden = torch.zeros(n, dtype=torch.bool, device=device)
    self._searching = torch.zeros(n, dtype=torch.bool, device=device)
    self._searches = torch.zeros(n, device=device)
    self._reacquired = torch.zeros(n, device=device)
    self._reacquire_time = torch.zeros(n, device=device)
    self._pos_err_sum = torch.zeros(n, device=device)
    self._pos_err_steps = torch.zeros(n, device=device)
    self._head_yaw_sum = torch.zeros(n, device=device)
    for name in ("vision_visible_rate", "vision_seen", "vision_start_hidden", "head_yaw_abs_mean"):
      self.metrics[name] = torch.zeros(n, device=device)

  @staticmethod
  def of(env: ManagerBasedRlEnv, name: str) -> KickCommand:
    """The environment's kick command term called name.

    The command manager types its terms as CommandTerm (or None, for the null manager): the check
    narrows the type, and fails clearly if the term is another command.
    """
    term = env.command_manager.get_term(name)
    if not isinstance(term, KickCommand):
      raise TypeError(f"Command {name!r} is {type(term).__name__}, not KickCommand.")
    return term

  @property
  def command(self) -> torch.Tensor:
    """Perceived v_cmd (x, y) in the robot's yaw frame. Shape (num_envs, 2)."""
    heading = yaw_quat(self.robot.data.root_link_quat_w)
    return quat_apply_inverse(heading, self.perceived_vel_cmd_w)[:, :2]

  def ball_in_goal(self) -> torch.Tensor:
    """Whole ball past the goal line, between the posts, under the crossbar."""
    ball_g = quat_apply_inverse(self.goal_quat_w, self.ball.data.root_link_pos_w - self.goal_pos_w)
    return (
      (ball_g[:, 0] > GOAL_LINE_X + BALL_RADIUS) & (ball_g[:, 1].abs() < GOAL_WIDTH / 2) & (ball_g[:, 2] < GOAL_HEIGHT)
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

  def exit_velocity_match(self, z_weight: float = 0.0) -> torch.Tensor:
    """exp(-|v_ball,xy - v_cmd|^2 - z_weight v_ball,z^2): 1 when the ball moves as commanded."""
    vel = self.ball.data.root_link_lin_vel_w
    error = torch.sum(torch.square(vel[:, :2] - self.vel_cmd_w[:, :2]), dim=-1)
    return torch.exp(-error - z_weight * torch.square(vel[:, 2]))

  def _update_metrics(self) -> None:
    # Runs once per policy step, after the rewards: rewards see the kick state of the
    # previous step (one step late, 20 ms).
    self.steps_since_kick += self.kicked.long()
    ball_vel = self.ball.data.root_link_lin_vel_w
    speed_change = torch.norm((ball_vel - self._ball_vel_prev)[:, :2], dim=-1)
    self._ball_vel_prev = ball_vel.clone()
    self.kicked |= self.foot_struck_ball() & (speed_change > self.cfg.kick_min_speed_change)
    window_match = torch.where(self.in_kick_window, self.exit_velocity_match(), 0.0)
    self.kick_quality = torch.maximum(self.kick_quality, window_match)
    in_goal = self.ball_in_goal() & self.kicked
    self.scored_now = in_goal & ~self.scored
    self.scored |= in_goal
    self.metrics["goal_scored"] = self.scored.float()
    self.metrics["kicked"] = self.kicked.float()
    self.metrics["kick_quality"] = self.kick_quality
    self._update_vision_metrics()

  def _update_vision_metrics(self) -> None:
    """Accumulate the vision state the policy observed.

    A search starts before the strike when cfg.vision_loss_frames frames in a row miss the ball:
    from the episode's start (a hidden start), or after it was seen (a loss). A single missed
    detection (the camera's simulated dropouts) is not a loss. The search ends when the ball is
    seen again (reacquired), its time counted from the last sighting, or from the episode's start;
    or it ends with the episode.
    """
    vision = self.vision
    if vision is None:
      return
    dt = self._env.step_dt
    counting = self._env.episode_length_buf > 0
    visible = vision.visible_now & counting
    pre = self.before_kick & counting

    self._vision_steps += counting.float()
    self._pre_kick_steps += pre.float()
    self._visible_steps += (pre & visible).float()

    found = self._searching & visible
    self._reacquired += found.float()
    self._reacquire_time += torch.where(found, self._unseen_time, 0.0)
    self._searching &= ~found

    missed_frame = vision.frame & counting & ~vision.visible_now
    self._missed_frames = torch.where(visible, 0.0, self._missed_frames + missed_frame.float())
    self._unseen_time = torch.where(visible, 0.0, torch.where(counting, self._unseen_time + dt, self._unseen_time))
    begin = pre & ~self._searching & missed_frame & (self._missed_frames == self.cfg.vision_loss_frames)
    self._start_hidden |= begin & ~vision.has_seen
    self._searching |= begin
    self._searches += begin.float()

    tracked = counting & vision.has_seen
    self._pos_err_sum += torch.where(tracked, vision.pos_err, 0.0)
    self._pos_err_steps += tracked.float()
    if self._head_yaw_joint is not None:
      yaw = self.robot.data.joint_pos[:, self._head_yaw_joint].abs()
      self._head_yaw_sum += torch.where(counting, yaw, 0.0)

    self.metrics["vision_visible_rate"] = self._visible_steps / self._pre_kick_steps.clamp(min=1.0)
    self.metrics["vision_seen"] = vision.has_seen.float()
    self.metrics["vision_start_hidden"] = self._start_hidden.float()
    self.metrics["head_yaw_abs_mean"] = self._head_yaw_sum / self._vision_steps.clamp(min=1.0)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    """Log the episodes' metrics; plus, over the finished episodes, the vision ratios whose
    denominators vary by episode (left out when no episode has any, rather than logged as 0)."""
    assert isinstance(env_ids, torch.Tensor)
    extras: dict[str, float] = {}
    if self.vision is not None and bool(self._vision_steps[env_ids].sum() > 0):
      searches = float(self._searches[env_ids].sum())
      reacquired = float(self._reacquired[env_ids].sum())
      tracked = float(self._pos_err_steps[env_ids].sum())
      if searches > 0:
        extras["vision_reacquire_rate"] = reacquired / searches
      if reacquired > 0:
        extras["vision_time_to_reacquire_s"] = float(self._reacquire_time[env_ids].sum()) / reacquired
      if tracked > 0:
        extras["vision_filter_pos_err_m"] = float(self._pos_err_sum[env_ids].sum()) / tracked
    extras.update(super().reset(env_ids))
    return extras

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n, device = len(env_ids), self.device
    cfg = self.cfg
    origins = self._env.scene.env_origins[env_ids]
    zeros = torch.zeros(n, device=device)

    # Meeting point in front of the robot, on the ground: where the ball waits, or rolls through.
    meet_x = sample_uniform(*cfg.ball_distance_range, (n,), device=device)
    meet_y = sample_uniform(*cfg.ball_lateral_range, (n,), device=device)
    # Or, in a fraction of the episodes, at the same distance off to a side, out of view.
    offview = torch.rand(n, device=device) < cfg.ball_offview_fraction
    side = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    azimuth = side * sample_uniform(*cfg.ball_offview_azimuth_range, (n,), device=device)
    meet_x, meet_y = (
      torch.where(offview, meet_x * torch.cos(azimuth), meet_x),
      torch.where(offview, meet_x * torch.sin(azimuth), meet_y),
    )
    meeting = torch.stack((meet_x, meet_y, torch.full_like(meet_x, BALL_RADIUS)), dim=-1) + origins
    # Shot direction around the robot's forward axis, speed from the curriculum.
    angle = sample_uniform(-cfg.max_shot_angle, cfg.max_shot_angle, (n,), device=device)
    speed = sample_uniform(*cfg.speed_range, (n,), device=device)
    direction = torch.stack((torch.cos(angle), torch.sin(angle), zeros), dim=-1)

    # Goal facing the ball, its line crossed by the shot where the ball still rolls: the ball
    # center must travel the distance to the line, plus the post depth and a radius to be in.
    reach = ROLL_DISTANCE_PER_SPEED_SQ * speed**2
    fraction = sample_uniform(*cfg.goal_reach_fraction, (n,), device=device)
    distance = torch.clamp(fraction * reach - (GOAL_LINE_X + BALL_RADIUS), *cfg.goal_distance_clip)
    goal_pos = meeting + distance.unsqueeze(-1) * direction
    goal_pos[:, 2] = origins[:, 2]
    goal_quat = quat_from_euler_xyz(zeros, zeros, angle)
    self.goal.write_mocap_pose_to_sim(torch.cat((goal_pos, goal_quat), dim=-1), env_ids=env_ids)

    if cfg.ball_rolls:
      ball_pos, ball_vel = self._launch_through(env_ids, meeting, angle, goal_pos)
    else:
      ball_pos, ball_vel = meeting, torch.zeros(n, 6, device=device)
    ball_quat = quat_from_euler_xyz(zeros, zeros, zeros)
    self.ball.write_root_link_pose_to_sim(torch.cat((ball_pos, ball_quat), dim=-1), env_ids=env_ids)
    self.ball.write_root_link_velocity_to_sim(ball_vel, env_ids=env_ids)
    self._ball_vel_prev[env_ids] = ball_vel[:, :3]
    self.meeting_pos_w[env_ids] = meeting

    self.goal_pos_w[env_ids] = goal_pos
    self.goal_quat_w[env_ids] = goal_quat
    self.speed[env_ids] = speed
    self.vel_cmd_w[env_ids] = speed.unsqueeze(-1) * direction
    self.perceived_vel_cmd_w[env_ids] = speed.unsqueeze(-1) * direction
    self.scored[env_ids] = False
    self.scored_now[env_ids] = False
    self.kicked[env_ids] = False
    self.steps_since_kick[env_ids] = 0
    self.kick_quality[env_ids] = 0.0
    for buffer in (
      self._vision_steps,
      self._pre_kick_steps,
      self._visible_steps,
      self._missed_frames,
      self._unseen_time,
      self._searches,
      self._reacquired,
      self._reacquire_time,
      self._pos_err_sum,
      self._pos_err_steps,
      self._head_yaw_sum,
    ):
      buffer[env_ids] = 0.0
    for flag in (self._start_hidden, self._searching):
      flag[env_ids] = False
    self.metrics["commanded_speed"][env_ids] = speed
    self.metrics["goal_distance"][env_ids] = distance

  def _launch_through(
    self, env_ids: torch.Tensor, meeting: torch.Tensor, shot_angle: torch.Tensor, goal_pos: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Ball start position and (linear, angular) velocity, world frame, rolling through meeting."""
    n, device, cfg = len(env_ids), self.device, self.cfg
    robot_pos = self._env.scene.env_origins[env_ids]  # The robot starts there, facing +x.
    to_robot = robot_pos - meeting
    # Direction of travel around the shot direction: 0 rolls towards the goal (from the robot's
    # side), pi/2 across, beyond from the goal's side (around the goal, kept out below).
    heading = shot_angle + sample_uniform(-cfg.ball_heading_max, cfg.ball_heading_max, (n,), device=device)
    arrival_speed = sample_uniform(*cfg.ball_arrival_speed_range, (n,), device=device)
    # Leave the robot time to get there: its approach time, plus some slack.
    reach_time = cfg.robot_reaction_time + torch.norm(to_robot[:, :2], dim=-1) / cfg.robot_approach_speed
    arrival_time = reach_time + sample_uniform(*cfg.ball_arrival_slack_range, (n,), device=device)
    # Rolling friction as randomized for this episode (the reset events run before this).
    friction = self._env.sim.model.geom_friction
    geom = self.ball.indexing.geom_ids[0]
    mu_roll = friction[env_ids, geom, 2] if friction.ndim == 3 else friction[geom, 2].expand(n)
    deceleration = rolling_deceleration(mu_roll, BALL_RADIUS, BALL_INERTIA_RATIO)
    keep_out = ((robot_pos, cfg.robot_clearance), (goal_pos, GOAL_WIDTH / 2 + cfg.goal_clearance))
    pos, lin_vel, ang_vel = plan_launch(
      meeting, heading, arrival_speed, arrival_time, deceleration, BALL_RADIUS, keep_out
    )
    return pos, torch.cat((lin_vel, ang_vel), dim=-1)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids  # Every environment.
    aiming = self.before_kick.unsqueeze(-1)
    self.vel_cmd_w = torch.where(aiming, self._towards_goal(self.ball.data.root_link_pos_w), self.vel_cmd_w)
    if self.vision is None:
      self.perceived_vel_cmd_w = self.vel_cmd_w
      return
    # From the estimate once the ball was seen; before, the sampled shot direction stays.
    seen = self.vision.has_seen.unsqueeze(-1)
    perceived = torch.where(seen, self._towards_goal(self.vision.filter.pos), self.perceived_vel_cmd_w)
    self.perceived_vel_cmd_w = torch.where(aiming, perceived, self.perceived_vel_cmd_w)

  def _towards_goal(self, ball_pos_w: torch.Tensor) -> torch.Tensor:
    """The commanded speed, horizontally from ball_pos_w towards the goal center. Shape (num_envs, 3)."""
    to_goal = self.goal_pos_w - ball_pos_w
    to_goal[:, 2] = 0.0
    direction = to_goal / torch.clamp(torch.norm(to_goal, dim=-1, keepdim=True), min=1e-6)
    return self.speed.unsqueeze(-1) * direction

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
        center=self.meeting_pos_w[batch].cpu().numpy(),
        radius=0.03,
        color=(0.2, 0.9, 0.2, 1.0),
        label=f"meeting_point_{batch}",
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
  """m, meeting point ahead of the robot origin. Widened by the curriculum."""
  ball_lateral_range: tuple[float, float] = (-0.15, 0.15)
  """m, meeting point to the side of the robot."""
  ball_offview_fraction: float = 0.0
  """Fraction of the episodes whose meeting point is off to a side instead (ball_offview_azimuth_range),
  at the sampled distance. Set by the curriculum."""
  ball_offview_azimuth_range: tuple[float, float] = (math.radians(55.0), math.radians(95.0))
  """rad, left or right of the robot's forward axis, for those episodes. The head camera sees about
  50 degrees to each side with the head straight; turning the head (+-58 degrees) brings up to
  about 108 degrees into view."""
  vision_loss_frames: int = 3
  """Frames in a row without the ball that make a loss, for the vision metrics (3 at 25 Hz: 0.12 s;
  with 5 % of simulated dropouts, 3 in a row happen about once in 8000 frames)."""
  head_yaw_joint: str | None = "aahead_yaw_joint"
  """For the head_yaw_abs_mean metric (None: not logged)."""
  ball_rolls: bool = False
  """The ball rolls through the meeting point instead of waiting there. Set by the curriculum."""
  ball_heading_max: float = 0.0
  """rad, rolling ball's direction of travel at the meeting point, around the shot direction:
  0 rolls towards the goal, pi/2 across the shot. Widened by the curriculum. Not around the
  direction to the robot: the goal stands ahead, so a ball rolling at the robot would come
  through it."""
  ball_arrival_speed_range: tuple[float, float] = (0.0, 0.0)
  """m/s, rolling ball's speed at the meeting point (0: it stops there). Set by the curriculum."""
  ball_arrival_slack_range: tuple[float, float] = (0.0, 1.5)
  """s, rolling ball's arrival time at the meeting point beyond the robot's approach time."""
  robot_approach_speed: float = 1.2
  """m/s, for the approach time. The trained static kicker covers about 2 m/s; kept below."""
  robot_reaction_time: float = 0.5
  """s, added to the approach time (the static kicker strikes about 0.4 s plus its walk)."""
  robot_clearance: float = 0.25
  """m, a rolling ball's path keeps this far from the robot origin before the meeting point,
  which must itself be further."""
  goal_clearance: float = 0.15
  """m, a rolling ball's path keeps this far beyond the goal's half width from its center."""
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
  kick_min_speed_change: float = 1.0
  """m/s, change of the ball's ground velocity in the step of the contact that marks the strike. A
  softer contact (a touch, a push) leaves the episode before the strike: it neither ends the
  approach rewards nor earns the after-kick ones. Not in Joga. In run 422f9191 (counting any
  contact) the median contact moved the ball at 0.6-0.7 m/s, against commands of 1.5-2.5 m/s; 17-30
  % of exploratory contacts passed 1 m/s. A change rather than a speed, so that a contact with a
  ball already rolling is judged by what the foot did."""
  kick_window_steps: int = 5
  """Policy steps (0.1 s at 50 Hz) after the strike during which the ball velocity is rewarded.
  Short, because a kicked ball slides and slows down quickly."""

  def build(self, env: ManagerBasedRlEnv) -> KickCommand:
    return KickCommand(self, env)
