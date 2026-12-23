"""Ground reception: a ball rolls at the standing robot, which must cushion it with one foot.

ReceiveCommand holds the whole trial state, one per environment. Each episode draws a launch (the
ball rolls through a meeting point ahead of the robot) from its level, then follows the trial:

  first foot contact  valid if the ball came in fast enough (s_in >= 0.55 m/s) and that step
                      removed enough of its horizontal speed (absolute and fraction of s_in)
  grace               the same foot may stay on the ball for a few steps; a second foot, a new
                      contact after a gap, or a contact after the grace ends the gesture
  control window      starts the step after the grace; at each step the ball must be in a disc ahead
                      of the trunk, slow, low, near where it was touched, and the robot slow. The first
                      break closes the retention credit, but the window runs to its last step
  end                 success at the last window step without a break; fall, contact with another
                      body or pinning the ball: at once; ball 4 m away: at once; no valid first touch:
                      after 4 s. Every end is a terminal (not a time-out).

The state advances in one place, ReceiveCommand.advance_trial(), called by the only termination
term (receive_trial_end), which mjlab runs before the rewards. Everything else reads it. Steps are
counted from the reset by the command itself (the runner randomizes episode_length_buf at start),
and index 0 is the first step of the episode.

Positions and speeds are read from the simulation's derived quantities, which lag one physics
substep (5 ms) at that point of the step, consistently (mjlab, ManagerBasedRlEnv.step).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch
from mjlab.entity import Entity
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.mdp import body_angular_velocity_penalty, self_collision_cost
from mjlab.utils.lab_api.math import quat_apply_inverse, sample_uniform, yaw_quat

from humanoid_rl.assets.football import BALL_FRICTION, BALL_INERTIA_RATIO, BALL_RADIUS
from humanoid_rl.perception.ball_projection import PinholeCamera
from humanoid_rl.tasks.play_football.mdp.ball_motion import plan_launch, rolling_deceleration
from humanoid_rl.tasks.play_football.mdp.observations import ball_estimate
from humanoid_rl.tasks.play_football.mdp.rewards import ball_out_of_view, foot_slip

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class ReceiveLevel(TypedDict):
  angle: float
  """rad, half range of the direction of travel around "from straight ahead"."""
  lateral: float
  """m, half range of the meeting point's y."""
  speed: tuple[float, float]
  """m/s, ball speed at the meeting point (unobstructed)."""
  time: tuple[float, float]
  """s, time to reach the meeting point (unobstructed)."""
  window: int
  """Control window, policy steps."""
  grace: int
  """Steps after the first contact step during which the same foot may stay on the ball."""
  min_drop: float
  """m/s, speed the first contact step must remove."""
  min_drop_fraction: float
  max_ball_speed: float
  zone_radius: float
  max_drift: float
  """m, horizontal, world frame, from the ball's position at the first contact."""
  max_height: float
  """m, ball centre above or below its resting height."""
  max_base_speed: float
  friction_random: bool


LEVELS: tuple[ReceiveLevel, ...] = (
  {
    "angle": math.radians(8.0),
    "lateral": 0.04,
    "speed": (0.90, 1.10),
    "time": (0.50, 0.65),
    "window": 30,
    "grace": 8,
    "min_drop": 0.18,
    "min_drop_fraction": 0.30,
    "max_ball_speed": 0.75,
    "zone_radius": 0.23,
    "max_drift": 0.30,
    "max_height": 0.03,
    "max_base_speed": 0.55,
    "friction_random": False,
  },
  {
    "angle": math.radians(20.0),
    "lateral": 0.12,
    "speed": (1.05, 1.40),
    "time": (0.60, 0.90),
    "window": 40,
    "grace": 6,
    "min_drop": 0.22,
    "min_drop_fraction": 0.33,
    "max_ball_speed": 0.55,
    "zone_radius": 0.19,
    "max_drift": 0.24,
    "max_height": 0.025,
    "max_base_speed": 0.45,
    "friction_random": False,
  },
  {
    "angle": math.radians(32.0),
    "lateral": 0.22,
    "speed": (1.25, 1.65),
    "time": (0.70, 1.10),
    "window": 50,
    "grace": 5,
    "min_drop": 0.25,
    "min_drop_fraction": 0.35,
    "max_ball_speed": 0.35,
    "zone_radius": 0.15,
    "max_drift": 0.18,
    "max_height": 0.02,
    "max_base_speed": 0.35,
    "friction_random": True,
  },
)

NOMINAL_FRICTION = {i: (mu, mu) for i, mu in enumerate(BALL_FRICTION)}
RANDOM_FRICTION = {0: (0.5, 0.9), 1: (0.01, 0.6), 2: (0.014, 0.028)}
"""The shooting task's ranges (Joga Table VIII), per friction axis."""

MEETING_X = 0.24
ZONE_CENTRE = (0.20, 0.0)
"""m, in the trunk's yaw frame."""
MIN_INCOMING_SPEED = 0.55
CONTACT_FORCE = 2.0
"""N, on any substep of the step."""
PIN_HEIGHT = 0.02
PIN_DISTANCE = 0.08
FALL_ANGLE = math.radians(70.0)
FALL_HEIGHT = 0.3
FAR_DISTANCE = 4.0
TIMEOUT_STEPS = 200
"""4 s at 50 Hz, without a valid first contact."""
GAMMA = 0.99
"""PPO's discount, shared with the approach potential (config/k1/rl_cfg.py)."""
LATERAL_FACE = 0.55
"""|u_y| of the foot-to-ball unit vector, foot frame, from which the contact is the foot's side."""

OUTCOMES = ("success", "fall", "other_body", "pin", "ball_far", "control_broken", "timeout")
"""Terminal outcomes, in ReceiveCommand.outcome (0 = still running)."""
SUCCESS, FALL, OTHER_BODY, PIN, BALL_FAR, CONTROL_BROKEN, TIMEOUT = range(1, 8)
BREAKS = ("contact", "zone", "speed", "height", "drift", "base_speed")


class ReceiveCommand(CommandTerm):
  cfg: ReceiveCommandCfg

  def __init__(self, cfg: ReceiveCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.robot_name]
    self.ball: Entity = env.scene[cfg.ball_name]
    self.foot_contact: ContactSensor = env.scene[cfg.foot_contact_sensor_name]
    self.other_contact: ContactSensor = env.scene[cfg.other_contact_sensor_name]
    # The sensor's columns, matched to the foot bodies by name.
    names = [n.split("/")[-1] for n in self.foot_contact.primary_names]
    self.feet = [self.robot.find_bodies(name)[0][0] for name in names]
    if len(self.feet) != 2:
      raise ValueError(f"Expected two feet in {cfg.foot_contact_sensor_name}, got {names}.")
    self.left_column = next(i for i, name in enumerate(names) if name.startswith("left"))

    n, device = self.num_envs, self.device

    def flags() -> torch.Tensor:
      return torch.zeros(n, dtype=torch.bool, device=device)

    def steps(value: int = 0) -> torch.Tensor:
      return torch.full((n,), value, dtype=torch.long, device=device)

    def reals(*shape: int) -> torch.Tensor:
      return torch.zeros(n, *shape, device=device)

    self.global_level = 0
    """The curriculum's level; an episode latches it at its reset (episode_level)."""
    self.last_step = -1
    """env.common_step_counter of the last advance."""
    # Launch.
    self.episode_level = steps()
    self.meeting_pos_w = reals(3)
    self.launch_angle = reals()
    """rad, theta: direction of travel around -x."""
    self.launch_speed = reals()
    self.launch_time = reals()
    self.lateral = reals()
    self.start_pos_w = reals(3)
    # Thresholds of the episode (from its level).
    self.window = steps()
    self.grace = steps()
    self.min_drop = reals()
    self.min_drop_fraction = reals()
    self.max_ball_speed = reals()
    self.zone_radius = reals()
    self.max_drift = reals()
    self.max_height = reals()
    self.max_base_speed = reals()
    # Trial.
    self.step = steps(-1)
    """Index of the last step advanced since the reset (-1: none yet)."""
    self.outcome = steps()
    self.done = flags()
    self.fell = flags()
    self.touch_step = steps(-1)
    self.touch_foot = steps(-1)
    self.touch_pos_w = reals(3)
    self.valid_touch = flags()
    """The first contact step passed the speed thresholds, with one foot."""
    self.failed = flags()
    """The gesture can no longer succeed (latched)."""
    self.second_touch = flags()
    self.early_second_touch = flags()
    """A second touch before the window opened: no window, the episode runs to its time-out."""
    self.released = flags()
    """The foot has left the ball since the first contact."""
    self.s_in = reals()
    self.s_out = reals()
    self.lateral_face = reals()
    self.held = steps()
    """Window steps passed before the first break."""
    self.broken = flags()
    self.break_step = steps(-1)
    self.break_reasons = torch.zeros(n, len(BREAKS), dtype=torch.bool, device=device)
    self.ball_drift_max = reals()
    self.zone_distance = reals()
    """m, ball to the zone centre at the last step."""
    self._ball_speed_prev = reals()
    # Per step, read by the rewards.
    self.decel_fraction = reals()
    """Fraction of s_in removed, on the step of a valid first contact, else 0."""
    self.retention = reals()
    """exp(-(s / s_max)^2) on the window's steps before the first break, else 0."""
    self.success_now = flags()
    self.penalty_now = reals()
    """2, 1 or 0.5 on the step of a failed end, else 0."""
    self.approach = reals()
    """gamma Phi(s') - Phi(s) of the foot approach potential, this step."""
    self.phi = reals()
    self._prime = flags()
    # Before the first contact, for the diagnostics.
    self.foot_distance_start = reals()
    self.foot_distance_touch = reals()
    self.foot_travel = reals()
    self._foot_pos_prev = reals(2, 3)

    # Motion costs, raw and clipped (filled by the reward term motion_cost).
    self.cost_raw = reals(5)
    self.cost_capped_steps = reals()
    self.cost_steps = reals()

    # Vision. What the policy observed (the ball estimate of the previous step).
    self.vision: ball_estimate | None = None
    head = self.robot.find_joints([cfg.head_yaw_joint, cfg.head_pitch_joint], preserve_order=True)[0]
    self._head_joints = head
    self.vision_steps = reals()
    self.pre_steps = reals()
    self.visible_pre_steps = reals()
    self.first_seen_step = steps(-1)
    self.age_at_touch = reals()
    self.pos_err_sum = reals()
    self.vel_err_sum = reals()
    self.tracked_steps = reals()
    self.head_yaw_sum = reals()
    self.head_limit_steps = reals()

  @staticmethod
  def of(env: ManagerBasedRlEnv, name: str) -> ReceiveCommand:
    term = env.command_manager.get_term(name)
    if not isinstance(term, ReceiveCommand):
      raise TypeError(f"Command {name!r} is {type(term).__name__}, not ReceiveCommand.")
    return term

  @property
  def command(self) -> torch.Tensor:
    """The wanted outgoing horizontal ball velocity: always zero. Shape (num_envs, 2)."""
    return torch.zeros(self.num_envs, 2, device=self.device)

  @property
  def touched(self) -> torch.Tensor:
    return self.touch_step >= 0

  @property
  def level(self) -> int:
    """Level given to the next episodes."""
    return self.cfg.fixed_level if self.cfg.fixed_level >= 0 else self.global_level

  ##
  # State read by the rewards and the observations.
  ##

  def ball_in_yaw_frame(self) -> torch.Tensor:
    heading = yaw_quat(self.robot.data.root_link_quat_w)
    rel = self.ball.data.root_link_pos_w - self.robot.data.root_link_pos_w
    return quat_apply_inverse(heading, rel)[:, :2]

  def foot_distance(self) -> torch.Tensor:
    """Horizontal distance from the ball centre to the nearer foot origin."""
    feet = self.robot.data.body_link_pos_w[:, self.feet, :2]
    return torch.norm(feet - self.ball.data.root_link_pos_w[:, None, :2], dim=-1).min(dim=1).values

  def potential(self) -> torch.Tensor:
    """Phi(s) = 0.25 exp(-(d / 0.3)^2) while an untouched ball rolls ahead, else 0."""
    speed = torch.norm(self.ball.data.root_link_lin_vel_w[:, :2], dim=-1)
    active = ~self.touched & ~self.done & (self.ball_in_yaw_frame()[:, 0] > 0) & (speed >= MIN_INCOMING_SPEED)
    return torch.where(active, 0.25 * torch.exp(-torch.square(self.foot_distance() / 0.3)), 0.0)

  ##
  # The trial.
  ##

  def advance_trial(self) -> torch.Tensor:
    """Advance every environment by the policy step just simulated. Returns the terminals."""
    counter = self._env.common_step_counter
    if counter == self.last_step:
      return self.done
    self.last_step = counter
    self.step += 1
    k = self.step
    pos = self.ball.data.root_link_pos_w
    vel = self.ball.data.root_link_lin_vel_w
    speed = torch.norm(vel[:, :2], dim=-1)

    forces = self.foot_contact.data.force_history  # (envs, feet, substeps, 3)
    other = self.other_contact.data.force_history
    assert forces is not None and other is not None
    active = (torch.norm(forces, dim=-1) >= CONTACT_FORCE).any(dim=-1)  # (envs, feet)
    any_foot = active.any(dim=1)
    both = active.all(dim=1)
    other_body = (torch.norm(other, dim=-1) >= CONTACT_FORCE).flatten(1).any(dim=1)

    fell = envs_mdp.bad_orientation(self._env, limit_angle=FALL_ANGLE) | envs_mdp.root_height_below_minimum(
      self._env, minimum_height=FALL_HEIGHT
    )
    feet_pos = self.robot.data.body_link_pos_w[:, self.feet]
    pinning = (
      active
      & (feet_pos[:, :, 2] - pos[:, None, 2] >= PIN_HEIGHT)
      & (torch.norm((feet_pos - pos[:, None])[:, :, :2], dim=-1) <= PIN_DISTANCE)
    ).any(dim=1)
    far = torch.norm((pos - self._env.scene.env_origins)[:, :2], dim=-1) > FAR_DISTANCE

    # Foot travel before the first contact (diagnostic).
    travel = torch.norm(feet_pos - self._foot_pos_prev, dim=-1).max(dim=1).values
    self.foot_travel += torch.where(self.touched | self.done, 0.0, travel)
    self._foot_pos_prev = feet_pos.clone()

    # First contact, and the contacts after it.
    first = any_foot & ~self.touched
    later = self.touched & ~first
    again = later & any_foot
    other_foot = active.gather(1, (1 - self.touch_foot.clamp(min=0))[:, None])[:, 0]
    second = again & (other_foot | self.released | (k - self.touch_step > self.grace))
    self.released |= later & ~any_foot
    self.second_touch |= second
    self.early_second_touch |= second & (k - self.touch_step <= self.grace)
    self.failed |= second

    foot = torch.where(active[:, 0], 0, 1)
    self.touch_step = torch.where(first, k, self.touch_step)
    self.touch_foot = torch.where(first, foot, self.touch_foot)
    self.touch_pos_w = torch.where(first[:, None], pos, self.touch_pos_w)
    self.s_in = torch.where(first, self._ball_speed_prev, self.s_in)
    self.s_out = torch.where(first, speed, self.s_out)
    drop = self._ball_speed_prev - speed
    valid = (
      first
      & ~both
      & (self._ball_speed_prev >= MIN_INCOMING_SPEED)
      & (drop >= self.min_drop)
      & (drop >= self.min_drop_fraction * self._ball_speed_prev)
    )
    self.valid_touch |= valid
    self.failed |= first & ~valid
    self._record_first_contact(first, foot, pos)
    self._ball_speed_prev = speed

    # Control window: the steps touch + grace + 1 to touch + grace + window, if it opens.
    since = k - self.touch_step - self.grace
    opens = self.valid_touch & ~self.early_second_touch
    in_window = opens & (since >= 1) & (since <= self.window)
    last = opens & (since == self.window)
    conditions = self._window_conditions(any_foot, pos, vel)
    broke = in_window & ~self.broken & conditions.any(dim=1)
    self.break_reasons = torch.where(broke[:, None], conditions, self.break_reasons)
    self.break_step = torch.where(broke, since, self.break_step)
    self.broken |= broke
    self.failed |= broke
    holding = in_window & ~self.broken
    self.held += holding.long()
    drift = torch.norm((pos - self.touch_pos_w)[:, :2], dim=-1)
    self.ball_drift_max = torch.where(in_window, torch.maximum(self.ball_drift_max, drift), self.ball_drift_max)

    # Terminals, in order of priority.
    pending = opens & (since < self.window)
    ends = (
      (FALL, fell),
      (OTHER_BODY, other_body),
      (PIN, pinning),
      (BALL_FAR, far),
      (SUCCESS, last & ~self.broken),
      (CONTROL_BROKEN, last & self.broken),
      (TIMEOUT, (k >= TIMEOUT_STEPS - 1) & ~pending),
    )
    outcome = torch.zeros_like(self.outcome)
    for code, condition in reversed(ends):
      outcome = torch.where(condition, code, outcome)
    ending = (outcome > 0) & ~self.done
    self.outcome = torch.where(ending, outcome, self.outcome)
    self.done |= ending
    self.fell |= fell

    fatal = fell | other_body | pinning
    self.decel_fraction = torch.where(valid & ~fatal, (drop / self.s_in.clamp(min=1e-6)).clamp(0.0, 1.0), 0.0)
    max_speed = self.max_ball_speed.clamp(min=1e-6)
    self.retention = torch.where(holding & ~fatal, torch.exp(-torch.square(torch.norm(vel, dim=-1) / max_speed)), 0.0)
    self.success_now = ending & (outcome == SUCCESS)
    penalty = torch.where(fatal, 2.0, torch.where(outcome == CONTROL_BROKEN, 0.5, 1.0))
    self.penalty_now = torch.where(ending & (outcome != SUCCESS), penalty, 0.0)

    phi = torch.where(self.done, 0.0, self.potential())
    self.approach = GAMMA * phi - self.phi
    self.phi = phi
    return self.done

  def _record_first_contact(self, first: torch.Tensor, foot: torch.Tensor, pos: torch.Tensor) -> None:
    if not bool(first.any()):
      return
    index = torch.as_tensor(self.feet, device=self.device)[foot]
    rows = torch.arange(self.num_envs, device=self.device)
    rel = pos - self.robot.data.body_link_pos_w[rows, index]
    rel_foot = quat_apply_inverse(self.robot.data.body_link_quat_w[rows, index], rel)
    face = rel_foot[:, 1].abs() / torch.norm(rel_foot, dim=-1).clamp(min=1e-6)
    self.lateral_face = torch.where(first, face, self.lateral_face)
    self.foot_distance_touch = torch.where(first, self.foot_distance(), self.foot_distance_touch)
    if self.vision is not None:
      self.age_at_touch = torch.where(first, self.vision.filter.time_since_seen, self.age_at_touch)

  def _window_conditions(self, any_foot: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
    """(envs, len(BREAKS)) bool: which of the window's conditions fail this step."""
    local = self.ball_in_yaw_frame()
    centre = torch.tensor(ZONE_CENTRE, device=self.device)
    self.zone_distance = torch.norm(local - centre, dim=-1)
    base_speed = torch.norm(self.robot.data.root_link_lin_vel_w, dim=-1)
    return torch.stack(
      (
        any_foot,
        (local[:, 0] <= 0) | (self.zone_distance > self.zone_radius),
        torch.norm(vel, dim=-1) > self.max_ball_speed,
        (pos[:, 2] - BALL_RADIUS).abs() > self.max_height,
        torch.norm((pos - self.touch_pos_w)[:, :2], dim=-1) > self.max_drift,
        base_speed > self.max_base_speed,
      ),
      dim=1,
    )

  ##
  # Command term.
  ##

  def _update_metrics(self) -> None:
    """Accumulate the vision state the policy observed."""
    vision = self.vision
    if vision is None:
      return
    counting = (self._env.episode_length_buf > 0) & ~self._prime
    visible = vision.visible_now & counting
    pre = ~self.touched & counting
    self.vision_steps += counting.float()
    self.pre_steps += pre.float()
    self.visible_pre_steps += (pre & visible).float()
    newly = visible & (self.first_seen_step < 0)
    self.first_seen_step = torch.where(newly, self.step, self.first_seen_step)
    tracked = counting & vision.has_seen
    vel_err = torch.norm((vision.filter.vel - self.ball.data.root_link_lin_vel_w)[:, :2], dim=-1)
    self.pos_err_sum += torch.where(tracked, vision.pos_err, 0.0)
    self.vel_err_sum += torch.where(tracked, vel_err, 0.0)
    self.tracked_steps += tracked.float()
    joints = self.robot.data.joint_pos[:, self._head_joints]
    limits = self.robot.data.joint_pos_limits[:, self._head_joints]
    at_limit = ((joints - limits[..., 0] < 0.05) | (limits[..., 1] - joints < 0.05)).any(dim=1)
    self.head_yaw_sum += torch.where(counting, joints[:, 0].abs(), 0.0)
    self.head_limit_steps += (counting & at_limit).float()

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    del env_ids
    # Called after the simulation's forward, on a reset too: seed the approach potential and the
    # feet's positions of the environments just reset. Nothing advances here.
    if not bool(self._prime.any()):
      return
    feet = self.robot.data.body_link_pos_w[:, self.feet]
    distance = self.foot_distance()
    self.phi = torch.where(self._prime, self.potential(), self.phi)
    self._foot_pos_prev = torch.where(self._prime[:, None, None], feet, self._foot_pos_prev)
    self.foot_distance_start = torch.where(self._prime, distance, self.foot_distance_start)
    self._prime[:] = False

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    """Log the finished episodes: rates over them, and means over those each value exists for."""
    assert isinstance(env_ids, torch.Tensor)
    extras = self._episode_log(env_ids[self.done[env_ids]])
    extras.update(super().reset(env_ids))
    return extras

  def _episode_log(self, ids: torch.Tensor) -> dict[str, float]:
    if len(ids) == 0:
      return {}
    outcome, touched, valid = self.outcome[ids], self.touched[ids], self.valid_touch[ids]
    log = {f"{name}_rate": float((outcome == i + 1).float().mean()) for i, name in enumerate(OUTCOMES)}
    log["no_contact_rate"] = float((~touched).float().mean())
    log["valid_first_touch_rate"] = float(valid.float().mean())
    log["second_touch_rate"] = float(self.second_touch[ids].float().mean())
    log["level"] = float(self.episode_level[ids].float().mean())

    def mean(name: str, values: torch.Tensor, select: torch.Tensor) -> None:
      if bool(select.any()):
        log[name] = float(values[select].float().mean())

    s_in, s_out = self.s_in[ids], self.s_out[ids]
    mean("touch_s_in", s_in, touched)
    mean("touch_s_out", s_out, touched)
    mean("touch_damped_fraction", 1.0 - s_out / s_in.clamp(min=1e-6), touched)
    mean("touch_left_foot", (self.touch_foot[ids] == self.left_column).float(), touched)
    mean("touch_lateral_face", (self.lateral_face[ids] >= LATERAL_FACE).float(), touched)
    mean("touch_time_s", (self.touch_step[ids] + 1) * self._env.step_dt, touched)
    mean("age_at_touch_s", self.age_at_touch[ids], touched & (self.first_seen_step[ids] >= 0))
    mean("foot_approach_m", self.foot_distance_start[ids] - self.foot_distance_touch[ids], touched)
    mean("foot_travel_m", self.foot_travel[ids], torch.ones_like(touched))

    opened = valid & (self.held[ids] + self.broken[ids].long() > 0)
    broken = self.broken[ids]
    mean("window_held_s", self.held[ids] * self._env.step_dt, opened)
    mean("window_break_step", self.break_step[ids], broken)
    mean("window_drift_m", self.ball_drift_max[ids], opened)
    mean("window_zone_distance_m", self.zone_distance[ids], opened)
    for i, name in enumerate(BREAKS):
      mean(f"break_{name}", self.break_reasons[ids, i].float(), broken)

    seen = self.first_seen_step[ids] >= 0
    mean("vision_seen", seen.float(), torch.ones_like(seen))
    mean("vision_first_seen_s", (self.first_seen_step[ids] + 1) * self._env.step_dt, seen)
    mean("vision_visible_rate", self.visible_pre_steps[ids] / self.pre_steps[ids].clamp(min=1), self.pre_steps[ids] > 0)
    tracked = self.tracked_steps[ids]
    mean("vision_filter_pos_err_m", self.pos_err_sum[ids] / tracked.clamp(min=1), tracked > 0)
    mean("vision_filter_vel_err_mps", self.vel_err_sum[ids] / tracked.clamp(min=1), tracked > 0)
    counted = self.vision_steps[ids].clamp(min=1)
    mean("head_yaw_abs_mean", self.head_yaw_sum[ids] / counted, self.vision_steps[ids] > 0)
    mean("head_at_limit_rate", self.head_limit_steps[ids] / counted, self.vision_steps[ids] > 0)

    steps = self.cost_steps[ids].clamp(min=1)
    for i, name in enumerate(("joint_limits", "self_collision", "trunk_ang_vel", "foot_slip", "posture")):
      mean(f"cost_{name}_per_s", self.cost_raw[ids, i] / steps, self.cost_steps[ids] > 0)
    mean("cost_capped_rate", self.cost_capped_steps[ids] / steps, self.cost_steps[ids] > 0)
    return log

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n, device = len(env_ids), self.device
    level = LEVELS[self.level]

    def draw(low: float, high: float) -> torch.Tensor:
      return sample_uniform(low, high, (n,), device=device)

    lateral = draw(-level["lateral"], level["lateral"])
    angle = draw(-level["angle"], level["angle"])
    self.launch(env_ids, self.level, lateral, angle, draw(*level["speed"]), draw(*level["time"]))

  def launch(
    self,
    env_ids: torch.Tensor,
    index: int,
    lateral: torch.Tensor,
    angle: torch.Tensor,
    speed: torch.Tensor,
    time: torch.Tensor,
  ) -> None:
    """Start a trial of level index, its ball rolling to the meeting point as given (each (len(env_ids),))."""
    n, device = len(env_ids), self.device
    level = LEVELS[index]
    meeting = self._env.scene.env_origins[env_ids].clone()
    meeting[:, 0] += MEETING_X
    meeting[:, 1] += lateral
    meeting[:, 2] += BALL_RADIUS
    # This episode's rolling friction: the reset events run before the command.
    friction = self._env.sim.model.geom_friction
    geom = self.ball.indexing.geom_ids[0]
    mu_roll = friction[env_ids, geom, 2] if friction.ndim == 3 else friction[geom, 2].expand(n)
    deceleration = rolling_deceleration(mu_roll, BALL_RADIUS, BALL_INERTIA_RATIO)
    pos, lin_vel, ang_vel = plan_launch(meeting, math.pi + angle, speed, time, deceleration, BALL_RADIUS)
    quat = torch.zeros(n, 4, device=device)
    quat[:, 0] = 1.0
    self.ball.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
    self.ball.write_root_link_velocity_to_sim(torch.cat((lin_vel, ang_vel), dim=-1), env_ids=env_ids)

    self.episode_level[env_ids] = index
    self.meeting_pos_w[env_ids] = meeting
    self.start_pos_w[env_ids] = pos
    self.launch_angle[env_ids] = angle
    self.launch_speed[env_ids] = speed
    self.launch_time[env_ids] = time
    self.lateral[env_ids] = lateral
    self.window[env_ids] = level["window"]
    self.grace[env_ids] = level["grace"]
    for name in (
      "min_drop",
      "min_drop_fraction",
      "max_ball_speed",
      "zone_radius",
      "max_drift",
      "max_height",
      "max_base_speed",
    ):
      getattr(self, name)[env_ids] = level[name]
    self._ball_speed_prev[env_ids] = torch.norm(lin_vel[:, :2], dim=-1)
    self._clear_trial(env_ids)

  def _clear_trial(self, env_ids: torch.Tensor) -> None:
    self.step[env_ids] = -1
    self.touch_step[env_ids] = -1
    self.touch_foot[env_ids] = -1
    self.break_step[env_ids] = -1
    self.first_seen_step[env_ids] = -1
    for buffer in (
      self.outcome,
      self.done,
      self.fell,
      self.touch_pos_w,
      self.valid_touch,
      self.failed,
      self.second_touch,
      self.early_second_touch,
      self.released,
      self.s_in,
      self.s_out,
      self.lateral_face,
      self.held,
      self.broken,
      self.break_reasons,
      self.ball_drift_max,
      self.zone_distance,
      self.decel_fraction,
      self.retention,
      self.success_now,
      self.penalty_now,
      self.approach,
      self.phi,
      self.foot_distance_start,
      self.foot_distance_touch,
      self.foot_travel,
      self.cost_raw,
      self.cost_capped_steps,
      self.cost_steps,
      self.vision_steps,
      self.pre_steps,
      self.visible_pre_steps,
      self.age_at_touch,
      self.pos_err_sum,
      self.vel_err_sum,
      self.tracked_steps,
      self.head_yaw_sum,
      self.head_limit_steps,
    ):
      buffer[env_ids] = 0
    self._prime[env_ids] = True

  def _debug_vis_impl(self, visualizer) -> None:
    for batch in visualizer.get_env_indices(self.num_envs):
      visualizer.add_sphere(
        center=self.meeting_pos_w[batch].cpu().numpy(),
        radius=0.03,
        color=(0.2, 0.9, 0.2, 1.0),
        label=f"meeting_point_{batch}",
      )


@dataclass(kw_only=True)
class ReceiveCommandCfg(CommandTermCfg):
  robot_name: str = "robot"
  ball_name: str = "ball"
  foot_contact_sensor_name: str = "foot_ball_contact"
  other_contact_sensor_name: str = "non_foot_ball_contact"
  head_yaw_joint: str = "aahead_yaw_joint"
  head_pitch_joint: str = "aahead_pitch_joint"
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  """Sampled once per episode, at reset."""
  fixed_level: int = -1
  """-1: the curriculum's level. 0 to 2: that level, without promotion or demotion."""

  def __post_init__(self) -> None:
    if not -1 <= self.fixed_level < len(LEVELS):
      raise ValueError(f"fixed_level must be -1 (curriculum) or 0 to {len(LEVELS) - 1}, got {self.fixed_level}.")

  def build(self, env: ManagerBasedRlEnv) -> ReceiveCommand:
    return ReceiveCommand(self, env)


##
# Termination, observations, rewards, curriculum.
##


def receive_trial_end(env: ManagerBasedRlEnv, command_name: str = "receive") -> torch.Tensor:
  """Advance the trial and end the episode when it has an outcome. The only termination term."""
  return ReceiveCommand.of(env, command_name).advance_trial()


class receive_ball_estimate(ball_estimate):
  """The shooting task's head camera and tracker, attached to the reception command."""

  def _bind_command(self, env: ManagerBasedRlEnv, command_name: str) -> None:
    ReceiveCommand.of(env, command_name).vision = self


def receive_vision_flags(env: ManagerBasedRlEnv, command_name: str = "receive") -> torch.Tensor:
  """The actor's (visible_now, has_seen, time_since_seen_norm), for the critic."""
  vision = ReceiveCommand.of(env, command_name).vision
  if vision is None:
    raise RuntimeError("receive_vision_flags needs the actor's ball_estimate term.")
  return torch.stack((vision.visible_now.float(), vision.has_seen.float(), vision.time_since_seen_norm()), dim=-1)


def receive_state(env: ManagerBasedRlEnv, command_name: str = "receive") -> torch.Tensor:
  """Privileged, for the critic: (first_touch_seen, first_touch_valid, time since it over 1.2 s,
  fraction of the window held, level / 2). Shape (num_envs, 5). valid stays 0 until the grace is over."""
  command = ReceiveCommand.of(env, command_name)
  touched = command.touched
  settled = command.valid_touch & ~command.second_touch & (command.step - command.touch_step > command.grace)
  since = torch.where(touched, (command.step - command.touch_step) * env.step_dt / 1.2, 0.0).clamp(0.0, 1.0)
  held = command.held / command.window.clamp(min=1)
  return torch.stack((touched.float(), settled.float(), since, held, command.episode_level / 2.0), dim=-1)


def first_deceleration(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Fraction of the ball's speed removed, once (over dt: the weight is an episode amount)."""
  return ReceiveCommand.of(env, command_name).decel_fraction / env.step_dt


def retention(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return ReceiveCommand.of(env, command_name).retention


def reception_success(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return ReceiveCommand.of(env, command_name).success_now.float() / env.step_dt


def reception_failure(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """2, 1 or 0.5 once (over dt); use a negative weight."""
  return ReceiveCommand.of(env, command_name).penalty_now / env.step_dt


def foot_approach(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return ReceiveCommand.of(env, command_name).approach / env.step_dt


def action_rate_capped(env: ManagerBasedRlEnv, limit: float = 25.0) -> torch.Tensor:
  return envs_mdp.action_rate_l2(env).clamp(max=limit)


class receive_gaze(ball_out_of_view):
  """1 - in_view before the first contact, while the ball is at least min_distance away (negative
  weight). The in-view measure is the shooting task's (true ball, occlusion, centering)."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    camera: PinholeCamera,
    camera_cfg: SceneEntityCfg,
    release_distance: float = 0.45,
    min_box_px: float = 4.0,
    centering_weight: float = 0.5,
    centering_std: float = 0.5,
  ) -> torch.Tensor:
    command = ReceiveCommand.of(env, command_name)
    ball = command.ball.data.root_link_pos_w
    _, in_view = self._in_view(env, ball, camera, camera_cfg, min_box_px, centering_weight, centering_std)
    far = torch.norm((ball - command.robot.data.root_link_pos_w)[:, :2], dim=-1) >= release_distance
    return (~command.touched & far).float() * (1.0 - in_view)


class motion_cost:
  """The movement costs, summed then clipped to [0, limit] (negative weight):
  joint limits + self collisions + 0.05 trunk angular velocity + 0.1 foot slip + 0.15 (1 - posture).
  The raw weighted terms and the clipped steps are recorded in the command, for the logs."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    posture_cfg = SceneEntityCfg("robot", joint_names=(".*",))
    posture_cfg.resolve(env.scene)
    params = {"asset_cfg": posture_cfg, "std": cfg.params["posture_std"]}
    self.posture_params = params
    self.posture = envs_mdp.posture(RewardTermCfg(func=envs_mdp.posture, weight=1.0, params=params), env)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    posture_std: dict,
    trunk_cfg: SceneEntityCfg,
    feet_cfg: SceneEntityCfg,
    limit: float = 0.10,
  ) -> torch.Tensor:
    terms = torch.stack(
      (
        envs_mdp.joint_pos_limits(env),
        self_collision_cost(env, sensor_name="self_collision"),
        0.05 * body_angular_velocity_penalty(env, asset_cfg=trunk_cfg),
        0.1 * foot_slip(env, sensor_name="feet_ground_contact", asset_cfg=feet_cfg),
        0.15 * (1.0 - self.posture(env, **self.posture_params)),
      ),
      dim=1,
    )
    total = terms.sum(dim=1)
    command = ReceiveCommand.of(env, command_name)
    command.cost_raw += terms
    command.cost_capped_steps += (total > limit).float()
    command.cost_steps += 1.0
    return total.clamp(0.0, limit)


class receive_curriculum:
  """One level for all environments, from the outcomes of disjoint blocks of at least min_episodes
  finished episodes of that level. Two blocks in a row move it: up at >= promote_success with
  <= promote_falls, down at < demote_success or > demote_falls. Also sets the ball friction of
  the level (the reset event applies it, before the command launches the ball)."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self.episodes = self.successes = self.falls = 0
    self.up = self.down = 0
    self.rate = self.fall_rate = 0.0
    """Of the last full block."""
    command = ReceiveCommand.of(env, cfg.params["command_name"])
    self._apply(env, command)

  def _apply(self, env: ManagerBasedRlEnv, command: ReceiveCommand) -> None:
    ranges = RANDOM_FRICTION if LEVELS[command.level]["friction_random"] else NOMINAL_FRICTION
    env.event_manager.get_term_cfg("ball_friction").params["ranges"] = dict(ranges)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    min_episodes: int = 2000,
    promote_success: float = 0.65,
    promote_falls: float = 0.15,
    demote_success: float = 0.25,
    demote_falls: float = 0.30,
  ) -> dict[str, torch.Tensor]:
    # Called before the reset: the command still holds the finished episodes. A reset that
    # interrupts an episode (no outcome) does not count.
    command = ReceiveCommand.of(env, command_name)
    if command.cfg.fixed_level < 0:
      finished = env_ids[command.done[env_ids] & (command.episode_level[env_ids] == command.global_level)]
      self.episodes += len(finished)
      self.successes += int((command.outcome[finished] == SUCCESS).sum())
      self.falls += int(command.fell[finished].sum())
      if self.episodes >= min_episodes:
        self.rate = self.successes / self.episodes
        self.fall_rate = self.falls / self.episodes
        self.episodes = self.successes = self.falls = 0
        promote = self.rate >= promote_success and self.fall_rate <= promote_falls
        demote = self.rate < demote_success or self.fall_rate > demote_falls
        self.up = self.up + 1 if promote else 0
        self.down = self.down + 1 if demote else 0
        step = 0
        if self.up >= 2 and command.global_level < len(LEVELS) - 1:
          step = 1
        elif self.down >= 2 and command.global_level > 0:
          step = -1
        if step:
          command.global_level += step
          self.up = self.down = 0
    self._apply(env, command)
    return {
      "level": torch.tensor(float(command.level)),
      "success_rate": torch.tensor(self.rate),
      "fall_rate": torch.tensor(self.fall_rate),
      "block_episodes": torch.tensor(float(self.episodes)),
      "promote_streak": torch.tensor(float(self.up)),
      "demote_streak": torch.tensor(float(self.down)),
    }


def termination_cfg() -> dict[str, TerminationTermCfg]:
  return {"receive_trial_end": TerminationTermCfg(func=receive_trial_end, time_out=False)}
