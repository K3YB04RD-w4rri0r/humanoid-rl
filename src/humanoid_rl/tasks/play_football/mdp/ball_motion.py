"""Rolling ball launches: where to start a ball, and how fast, so that it passes a meeting point.

Sampling a ball's start and velocity directly gives many impossible episodes: the ball stops
far from the robot, or passes before the robot can get there. Instead, the scene is planned
backwards from a meeting point P the robot can reach, the direction the ball travels when it
gets there, its speed then (v_a), and when (t_a).

A ball rolling without slipping slows down at a constant rate, from its rolling friction
(MuJoCo applies a torque mu_r N against the rolling): a = mu_r g / (r (1 + I / (m r^2))).
Hence, over t_a, it travels d = v_a t_a + a t_a^2 / 2 and starts at v0 = v_a + a t_a.

The ball is launched already rolling (spin omega = z x v / r). Launched without spin it would
first slide, losing speed to the sliding friction much faster (it rolls half as far), and
would miss P.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

GRAVITY = 9.81
"""m/s^2."""


def rolling_deceleration(
  rolling_friction: torch.Tensor, radius: float, inertia_ratio: float
) -> torch.Tensor:
  """Deceleration of a ball rolling without slipping on flat ground, m/s^2.

  rolling_friction: MuJoCo's rolling friction coefficient (a length, m). inertia_ratio: I / (m r^2).
  """
  return rolling_friction * GRAVITY / (radius * (1.0 + inertia_ratio))


def plan_launch(
  meeting_point: torch.Tensor,
  heading: torch.Tensor,
  arrival_speed: torch.Tensor,
  arrival_time: torch.Tensor,
  deceleration: torch.Tensor,
  radius: float,
  keep_out: Sequence[tuple[torch.Tensor, float]] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Start position, linear and angular velocity of a ball that rolls through meeting_point.

  Args:
    meeting_point: (n, 3) world, on the ground (z = ball radius).
    heading: (n,) world yaw of the ball's direction of travel.
    arrival_speed: (n,) speed at the meeting point, m/s; 0 for a ball that stops there.
    arrival_time: (n,) time to reach the meeting point, s.
    deceleration: (n,) rolling deceleration, m/s^2 (rolling_deceleration).
    radius: ball radius, m.
    keep_out: disks the ball path must not cross (the robot, the goal), each a (center (n, 3)
      world, radius m). Where the path would cross one, the ball starts closer to the meeting
      point instead, so it arrives earlier than arrival_time; inside one, it starts there.

  Returns:
    (position, linear velocity, angular velocity), each (n, 3), world frame.
  """
  zeros = torch.zeros_like(heading)
  direction = torch.stack((torch.cos(heading), torch.sin(heading), zeros), dim=-1)
  distance = arrival_speed * arrival_time + 0.5 * deceleration * arrival_time**2

  for center, keep_out_radius in keep_out:
    distance = torch.minimum(distance, _free_path(meeting_point, direction, center, keep_out_radius))

  start_speed = torch.sqrt(arrival_speed**2 + 2.0 * deceleration * distance)
  position = meeting_point - distance.unsqueeze(-1) * direction
  lin_vel = start_speed.unsqueeze(-1) * direction
  up = torch.zeros_like(lin_vel)
  up[:, 2] = 1.0
  ang_vel = torch.linalg.cross(up, lin_vel) / radius
  return position, lin_vel, ang_vel


def _free_path(point: torch.Tensor, direction: torch.Tensor, center: torch.Tensor, radius: float) -> torch.Tensor:
  """How far back from point, against direction, the ball can start without crossing the disk.

  The path back is X(s) = point - s u, s >= 0. It meets the disk where |point - C - s u| = R,
  that is s^2 - 2 b s + c = 0, with b = (point - C) . u and c = |point - C|^2 - R^2: at the
  smallest root, if the disk is behind point (b > 0) and the line meets it. inf where it does
  not; 0 where point is inside the disk and the path comes from its far side.
  """
  rel = (point - center)[:, :2]
  b = torch.sum(rel * direction[:, :2], dim=-1)
  c = torch.sum(rel**2, dim=-1) - radius**2
  discriminant = b**2 - c
  entry = torch.clamp(b - torch.sqrt(torch.clamp(discriminant, min=0.0)), min=0.0)
  return torch.where((b > 0) & (discriminant >= 0), entry, torch.full_like(entry, torch.inf))
