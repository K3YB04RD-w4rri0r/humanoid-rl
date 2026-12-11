"""Ball position from a detection box: the camera ray through the ball's centre, met with the ground.

A pixel gives a direction, not a distance: the ball is somewhere on the ray through it. On flat
ground the ball's centre is one radius above the floor, which fixes the point on the ray. So the
position needs the box, the camera's intrinsics, and the camera's pose in a ground frame (z up,
floor at z = 0): its height and its tilt. On the robot that pose comes from the IMU (trunk roll and
pitch) and forward kinematics (trunk to head camera, through the two head joints).

Frames: the optical frame has x right, y down, z forward (OpenCV, ROS). Pixel coordinates are
continuous, pixel (i, j) covering [i, i + 1) x [j, j + 1), so the image centre is (width/2, height/2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]
"""x_min, y_min, x_max, y_max in continuous pixel coordinates (x_max is one past the last column)."""


@dataclass(frozen=True)
class PinholeCamera:
  """Ideal pinhole camera with square pixels and the principal point at the image centre."""

  width: int
  height: int
  fovy_deg: float

  @property
  def focal_px(self) -> float:
    return (self.height / 2) / math.tan(math.radians(self.fovy_deg) / 2)

  @property
  def cx(self) -> float:
    return self.width / 2

  @property
  def cy(self) -> float:
    return self.height / 2

  def pixel_ray(self, u: float, v: float) -> np.ndarray:
    """Direction through pixel point (u, v), optical frame, scaled to z = 1."""
    return np.array([(u - self.cx) / self.focal_px, (v - self.cy) / self.focal_px, 1.0])

  def box_center_ray(self, box: Box) -> np.ndarray:
    """Direction through the middle of the box, optical frame, z = 1.

    Not the direction to the ball's centre: a sphere's image is stretched away from the image
    centre, the more so near the edges of a wide lens, so the box's middle sits outward of it.
    """
    x0, y0, x1, y1 = box
    return self.pixel_ray((x0 + x1) / 2, (y0 + y1) / 2)

  def sphere_center_ray(self, box: Box) -> np.ndarray:
    """Direction to the centre of a sphere whose image the box tightly bounds, optical frame, z = 1.

    The box's left and right edges are two planes through the camera that touch the sphere. Both
    contain the camera's vertical axis, so the sphere's centre lies on the plane halfway between them
    in angle: its horizontal angle is the mean of the edges' angles, not the angle of the mean pixel.
    Likewise for the top and bottom edges, around the horizontal axis. Exact for any sphere size.
    """
    x0, y0, x1, y1 = box
    f = self.focal_px
    yaw = (math.atan((x0 - self.cx) / f) + math.atan((x1 - self.cx) / f)) / 2
    pitch = (math.atan((y0 - self.cy) / f) + math.atan((y1 - self.cy) / f)) / 2
    return np.array([math.tan(yaw), math.tan(pitch), 1.0])


def ball_on_ground(
  ray_optical: np.ndarray, cam_pos_g: np.ndarray, cam_rot_g: np.ndarray, ball_radius: float
) -> np.ndarray | None:
  """Where the ray meets the height of a ball's centre lying on the ground.

  Args:
    ray_optical: direction to the ball's centre in the camera's optical frame.
    cam_pos_g: camera position in a ground frame (z up, floor at z = 0).
    cam_rot_g: rotation from the optical frame to the ground frame (columns: optical axes).
    ball_radius: the ball's centre is this high above the floor.

  Returns:
    The ball's centre in the ground frame, or None when the ray does not go down to that height
    (ball above the horizon: no position from a single camera on flat ground).
  """
  direction = cam_rot_g @ ray_optical
  drop = ball_radius - cam_pos_g[2]
  if direction[2] >= 0 or drop >= 0:
    return None
  return cam_pos_g + (drop / direction[2]) * direction
