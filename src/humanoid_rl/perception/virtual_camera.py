"""Virtual head camera: the ball detector's 2D box, simulated by geometry, batched over environments.

Rendering images and running a detector (YOLO) for thousands of environments at every policy step
is out of reach during PPO. What the rest of the pipeline needs from a frame is the detector's
output: a box around the ball, (x_min, y_min, x_max, y_max) in pixels, or nothing. This module
produces that box by projecting the true ball sphere into a pinhole camera, then degrades it the
way a detector and a robot would: frames at the camera rate, delivered a few steps late, box edges
off by a pixel or so, the camera's tilt a little wrong, and detections sometimes missed.

The box is the contract with a real detector. Everything downstream of `BallDetections` (box to
ground position, filter, policy) is the same whether the box comes from `detect_ball_box` here or
from YOLO on an RGB image; only the camera pose at capture is needed with it.

    true ball, camera pose ──project──> box ──noise, dropout──> BallDetections ──box_to_ground──> position
                                                                (YOLO: same type)

Frames, as in ball_projection.py: the optical frame has x right, y down, z forward (OpenCV, ROS);
camera rotations map optical to world vectors (columns: optical axes in the world). The ground is
the world's z = 0 plane (flat terrain). Pixel coordinates are continuous, the image spans
[0, width] x [0, height].

Ported from the NumPy reference (ball_projection.PinholeCamera.sphere_center_ray, ball_on_ground),
which src/examples/check_ball_vision_loop.py checks it against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from humanoid_rl.perception.ball_projection import PinholeCamera

##
# Geometry (pure functions, batched over a leading dimension).
##


def project_sphere_box(
  camera: PinholeCamera, cam_pos_w: torch.Tensor, cam_rot_w: torch.Tensor, center_w: torch.Tensor, radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
  """Tight box of a sphere's image, and whether the sphere is wholly in front of the camera.

  The box's left and right edges are the two planes through the camera's vertical axis that touch
  the sphere: at angles phi +- asin(r / rho) around that axis, phi the angle of the centre and rho
  its distance from the axis. Same for the top and bottom edges. Exact for any sphere size (the
  inverse of PinholeCamera.sphere_center_ray).

  Args:
    camera: intrinsics.
    cam_pos_w: (n, 3) camera position.
    cam_rot_w: (n, 3, 3) optical to world rotation.
    center_w: (n, 3) sphere centre.
    radius: sphere radius.

  Returns:
    box (n, 4) x_min, y_min, x_max, y_max in pixels (meaningless where not in front), and
    in_front (n,) bool: every edge plane is less than 90 degrees off the optical axis.
  """
  p = torch.einsum("nji,nj->ni", cam_rot_w, center_w - cam_pos_w)  # R^T (c - t): optical frame.
  x, y, z = p.unbind(-1)
  f = camera.focal_px
  rho_x = torch.sqrt(x * x + z * z)
  rho_y = torch.sqrt(y * y + z * z)
  half_x = torch.asin(torch.clamp(radius / rho_x.clamp(min=1e-9), max=1.0))
  half_y = torch.asin(torch.clamp(radius / rho_y.clamp(min=1e-9), max=1.0))
  phi_x, phi_y = torch.atan2(x, z), torch.atan2(y, z)
  limit = math.pi / 2 - 1e-3
  in_front = (
    (z > 0) & (rho_x > radius) & (rho_y > radius) & ((phi_x.abs() + half_x) < limit) & ((phi_y.abs() + half_y) < limit)
  )
  box = torch.stack(
    (
      camera.cx + f * torch.tan((phi_x - half_x).clamp(-limit, limit)),
      camera.cy + f * torch.tan((phi_y - half_y).clamp(-limit, limit)),
      camera.cx + f * torch.tan((phi_x + half_x).clamp(-limit, limit)),
      camera.cy + f * torch.tan((phi_y + half_y).clamp(-limit, limit)),
    ),
    dim=-1,
  )
  return box, in_front


def box_in_image(camera: PinholeCamera, box: torch.Tensor, min_box_px: float) -> torch.Tensor:
  """The box lies strictly inside the image (a box cut by the border is rejected, as a detector's
  would be unreliable) and is at least min_box_px wide and high. Shape (n,)."""
  x0, y0, x1, y1 = box.unbind(-1)
  return (
    (x0 > 0) & (y0 > 0) & (x1 < camera.width) & (y1 < camera.height) & (x1 - x0 >= min_box_px) & (y1 - y0 >= min_box_px)
  )


def box_center_distance(camera: PinholeCamera, box: torch.Tensor) -> torch.Tensor:
  """Distance of the box's middle from the image centre: 0 at the centre, 1 in a corner. Shape (n,)."""
  u = ((box[:, 0] + box[:, 2]) / 2 - camera.cx) / camera.cx
  v = ((box[:, 1] + box[:, 3]) / 2 - camera.cy) / camera.cy
  return torch.sqrt(u * u + v * v) / math.sqrt(2.0)


def sphere_center_ray(camera: PinholeCamera, box: torch.Tensor) -> torch.Tensor:
  """Direction to the centre of the sphere the box tightly bounds, optical frame, z = 1. Shape (n, 3).

  Batched PinholeCamera.sphere_center_ray: the mean of the edges' angles, not the box's middle.
  """
  f = camera.focal_px
  x0, y0, x1, y1 = box.unbind(-1)
  yaw = (torch.atan((x0 - camera.cx) / f) + torch.atan((x1 - camera.cx) / f)) / 2
  pitch = (torch.atan((y0 - camera.cy) / f) + torch.atan((y1 - camera.cy) / f)) / 2
  return torch.stack((torch.tan(yaw), torch.tan(pitch), torch.ones_like(yaw)), dim=-1)


def ball_on_ground(
  ray_optical: torch.Tensor, cam_pos_w: torch.Tensor, cam_rot_w: torch.Tensor, ball_radius: float
) -> tuple[torch.Tensor, torch.Tensor]:
  """Where each ray meets the height of a ball's centre lying on the ground (batched ball_on_ground).

  Returns:
    position (n, 3), zero where invalid, and valid (n,) bool: False where the ray does not go down
    to that height (above the horizon) or the camera is below it.
  """
  direction = torch.einsum("nij,nj->ni", cam_rot_w, ray_optical)
  drop = ball_radius - cam_pos_w[:, 2]
  valid = (direction[:, 2] < 0) & (drop < 0)
  scale = torch.where(valid, drop / torch.where(valid, direction[:, 2], -1.0), 0.0)
  position = cam_pos_w + scale.unsqueeze(-1) * direction
  return torch.where(valid.unsqueeze(-1), position, 0.0), valid


def rotation_about_x(angle: torch.Tensor) -> torch.Tensor:
  """(n, 3, 3) rotations about the x axis (the optical frame's: a pitch error of the camera)."""
  c, s = torch.cos(angle), torch.sin(angle)
  one, zero = torch.ones_like(angle), torch.zeros_like(angle)
  return torch.stack((one, zero, zero, zero, c, -s, zero, s, c), dim=-1).reshape(-1, 3, 3)


##
# Detector contract.
##


class BallDetections(NamedTuple):
  """One frame's detector output per environment: what a real detector (YOLO) must provide."""

  box: torch.Tensor
  """(n, 4) x_min, y_min, x_max, y_max, continuous pixels. Zero where not valid."""
  valid: torch.Tensor
  """(n,) bool: the ball was detected in this frame."""


def detect_ball_box(
  camera: PinholeCamera,
  cam_pos_w: torch.Tensor,
  cam_rot_w: torch.Tensor,
  ball_pos_w: torch.Tensor,
  ball_radius: float,
  min_box_px: float = 4.0,
  pixel_noise_std: float = 0.0,
  dropout_prob: float = 0.0,
  hidden: torch.Tensor | None = None,
) -> BallDetections:
  """Simulated detector: the true sphere's box, edges off by N(0, pixel_noise_std), sometimes missed.

  A ball is detectable when wholly in front of the camera, with its true box strictly inside the
  image and at least min_box_px wide and high, and not hidden (hidden: (n,) bool, from the scene,
  e.g. the robot's body between camera and ball). A detectable ball is then missed with probability
  dropout_prob (motion blur, a weak detector).
  """
  box, in_front = project_sphere_box(camera, cam_pos_w, cam_rot_w, ball_pos_w, ball_radius)
  valid = in_front & box_in_image(camera, box, min_box_px)
  if hidden is not None:
    valid &= ~hidden
  if dropout_prob > 0:
    valid &= torch.rand(valid.shape, device=valid.device) >= dropout_prob
  if pixel_noise_std > 0:
    box = box + pixel_noise_std * torch.randn_like(box)
  return BallDetections(torch.where(valid.unsqueeze(-1), box, 0.0), valid)


def box_to_ground(
  camera: PinholeCamera,
  detections: BallDetections,
  cam_pos_w: torch.Tensor,
  cam_rot_w: torch.Tensor,
  ball_radius: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Ball centre on the ground from a detection and the camera pose at capture. Detector-agnostic.

  Returns position (n, 3), zero where invalid, and valid (n,): detected and below the horizon.
  """
  ray = sphere_center_ray(camera, detections.box)
  position, below_horizon = ball_on_ground(ray, cam_pos_w, cam_rot_w, ball_radius)
  valid = detections.valid & below_horizon
  return torch.where(valid.unsqueeze(-1), position, 0.0), valid


##
# Camera with a frame rate, latency and pose error.
##


@dataclass(frozen=True)
class VirtualCameraCfg:
  camera: PinholeCamera
  """Intrinsics (the K1 head camera: booster_k1.HEAD_CAMERA_*)."""
  period_steps: int = 2
  """Policy steps between frames: 2 at a 50 Hz policy is a 25 Hz camera."""
  latency_steps: int = 1
  """Policy steps from capture to the measurement reaching the policy (exposure, transfer, detector)."""
  pixel_noise_std: float = 1.0
  """px, per box edge and per frame (a good detector)."""
  tilt_noise_deg: float = 1.0
  """deg, error of the camera's pitch used to project the box, per frame (head encoder, IMU, calibration)."""
  dropout_prob: float = 0.05
  """Probability that a detectable ball is missed in a frame."""
  min_box_px: float = 4.0
  """px, smallest box a detector finds (the ball is about 4.7 px high at 7 m)."""
  randomize_phase: bool = True
  """At reset, start each environment's frame clock at a random step of the period."""


class CameraOutput(NamedTuple):
  """What reaches the policy this step, per environment (all (n,) or (n, k) tensors)."""

  frame: torch.Tensor
  """bool: a frame was delivered this step (False between frames: not a missed detection)."""
  detected: torch.Tensor
  """bool: a frame was delivered and the ball found in it, with a position below the horizon."""
  position_w: torch.Tensor
  """(n, 3) measured ball centre, world frame; zero where not detected."""
  box: torch.Tensor
  """(n, 4) the detection box; zero where not detected."""
  center_distance: torch.Tensor
  """0 to 1, distance of the box from the image centre; 1 where not detected."""


class VirtualHeadCamera:
  """Per-environment frame clock and delay line around detect_ball_box and box_to_ground.

  Each step, an environment whose frame clock is due captures a frame: the detector's box is
  projected to the ground with the camera pose of that instant (plus the pitch error). The
  result enters a delay line latency_steps long and comes out that many steps later. Between
  frames the output has frame = False, which is not a miss: a miss is frame & ~detected.

  reset() empties the delay line of the given environments, so nothing captured in an earlier
  episode is ever delivered after it: the first latency_steps steps of an episode carry no frame.
  """

  _SLOTS = 10  # frame, detected, position (3), box (4), centre distance

  def __init__(self, cfg: VirtualCameraCfg, num_envs: int, ball_radius: float, device: str):
    if cfg.period_steps < 1 or cfg.latency_steps < 0:
      raise ValueError(f"period_steps must be >= 1 and latency_steps >= 0, got {cfg}.")
    self.cfg = cfg
    self.ball_radius = ball_radius
    self.num_envs = num_envs
    self.device = device
    self.clock = torch.zeros(num_envs, dtype=torch.long, device=device)
    """Steps since the episode's first step, shifted by the phase: a frame when clock % period == 0."""
    self.delay = torch.zeros(num_envs, cfg.latency_steps + 1, self._SLOTS, device=device)
    """Delay line, newest first: slot 0 is this step's capture, slot latency_steps is delivered."""
    self.reset()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.delay[ids] = 0.0
    self.delay[ids, :, 9] = 1.0  # No detection: centre distance 1.
    if self.cfg.randomize_phase and self.cfg.period_steps > 1:
      n = self.clock[ids].shape[0]
      self.clock[ids] = torch.randint(0, self.cfg.period_steps, (n,), device=self.device)
    else:
      self.clock[ids] = 0

  def step(
    self,
    cam_pos_w: torch.Tensor,
    cam_rot_w: torch.Tensor,
    ball_pos_w: torch.Tensor,
    advance: torch.Tensor | None = None,
    hidden: torch.Tensor | None = None,
  ) -> CameraOutput:
    """Advance one policy step and return what is delivered now.

    Args:
      cam_pos_w, cam_rot_w: (n, 3), (n, 3, 3) camera pose now (optical to world).
      ball_pos_w: (n, 3) true ball centre now.
      advance: (n,) bool, environments to advance (default all). The others keep their clock and
        delay line, and their output is what they last delivered.
      hidden: (n,) bool, the ball is hidden behind something now (see detect_ball_box).
    """
    cfg, n = self.cfg, self.num_envs
    move = torch.ones(n, dtype=torch.bool, device=self.device) if advance is None else advance

    capture = (self.clock % cfg.period_steps) == 0
    rot = cam_rot_w
    if cfg.tilt_noise_deg > 0:
      tilt = math.radians(cfg.tilt_noise_deg) * torch.randn(n, device=self.device)
      rot = cam_rot_w @ rotation_about_x(tilt)
    detections = detect_ball_box(
      cfg.camera,
      cam_pos_w,
      cam_rot_w,
      ball_pos_w,
      self.ball_radius,
      cfg.min_box_px,
      cfg.pixel_noise_std,
      cfg.dropout_prob,
      hidden,
    )
    detections = BallDetections(detections.box, detections.valid & capture)
    position, detected = box_to_ground(cfg.camera, detections, cam_pos_w, rot, self.ball_radius)
    center = torch.where(detected, box_center_distance(cfg.camera, detections.box), 1.0)
    slot = torch.cat(
      (
        capture.float().unsqueeze(-1),
        detected.float().unsqueeze(-1),
        position,
        torch.where(detected.unsqueeze(-1), detections.box, 0.0),
        center.unsqueeze(-1),
      ),
      dim=-1,
    )
    shifted = torch.cat((slot.unsqueeze(1), self.delay[:, :-1]), dim=1)
    self.delay = torch.where(move.view(n, 1, 1), shifted, self.delay)
    self.clock = torch.where(move, self.clock + 1, self.clock)
    return self.delivered()

  def delivered(self) -> CameraOutput:
    out = self.delay[:, -1]
    return CameraOutput(
      frame=out[:, 0] > 0.5,
      detected=out[:, 1] > 0.5,
      position_w=out[:, 2:5],
      box=out[:, 5:9],
      center_distance=out[:, 9],
    )
