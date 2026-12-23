"""Kick rewards, after Joga's passing/shooting column (Narula et al., MIT, appendix Table V).

Before the strike (I_pre) the robot is drawn to the ball and made to face it, at a small cost
per step; during a short window after it (I_win) the ball velocity is compared with v_cmd;
afterwards the robot is rewarded for standing still, so that it does not chase the ball.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, yaw_quat

from humanoid_rl.assets.football import BALL_RADIUS
from humanoid_rl.perception.ball_projection import PinholeCamera
from humanoid_rl.perception.virtual_camera import box_center_distance, box_in_image, project_sphere_box

from .commands import KickCommand
from .occlusion import BallOcclusion

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


_ROBOT = SceneEntityCfg("robot")


def _kick(env: ManagerBasedRlEnv, command_name: str) -> KickCommand:
  return KickCommand.of(env, command_name)


def _ball_in_yaw_frame(env: ManagerBasedRlEnv, command: KickCommand) -> torch.Tensor:
  """Ball relative to the robot root, in the robot's yaw frame, (x, y)."""
  heading = yaw_quat(command.robot.data.root_link_quat_w)
  rel = command.ball.data.root_link_pos_w - command.robot.data.root_link_pos_w
  return quat_apply_inverse(heading, rel)[:, :2]


def ball_exit_velocity(env: ManagerBasedRlEnv, command_name: str, z_weight: float = 0.0) -> torch.Tensor:
  """I_win exp(-|v_ball,xy - v_cmd|^2 - z_weight v_ball,z^2). z_weight > 0 penalizes loft (passes)."""
  command = _kick(env, command_name)
  return command.in_kick_window.float() * command.exit_velocity_match(z_weight)


def ball_in_strike_zone(
  env: ManagerBasedRlEnv, command_name: str, zone: tuple[float, float], sharpness: float = 6.0
) -> torch.Tensor:
  """I_pre exp(-sharpness |p_ball - zone|^2): ball at the zone point of the robot's yaw frame."""
  command = _kick(env, command_name)
  zone_t = torch.tensor(zone, device=env.device)
  dist_sq = torch.sum(torch.square(_ball_in_yaw_frame(env, command) - zone_t), dim=-1)
  return command.before_kick.float() * torch.exp(-sharpness * dist_sq)


def face_ball(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_pre exp(-2 (1 - x)) + (1 - I_pre), x the forward component of the unit robot-to-ball vector.

  Not in Joga after the strike: Joga pays it only before (I_pre), so the strike ended it. In run
  064ee048 (b3f8084) that loss was the largest cost of a strike, -1.5 to -3.8 per episode against
  the same start without one (paired CPU test), never faded unlike the strike zone. Paid in full
  once the ball is struck, it is no longer lost by kicking. The strike needs a clear contact
  (KickCommandCfg.kick_min_speed_change), so a push cannot earn it.
  """
  command = _kick(env, command_name)
  rel = _ball_in_yaw_frame(env, command)
  forward = rel[:, 0] / torch.clamp(torch.norm(rel, dim=-1), min=1e-6)
  return command.before_kick.float() * torch.exp(-2.0 * (1.0 - forward)) + command.kicked.float()


class ball_out_of_view:
  """I_pre s (1 - v ((1 - w) + w exp(-(c / std)^2))): a cost (negative weight) while the policy should
  be looking for the ball, or keeping it in view.

  v: the true ball's box lies inside the head camera's image (as the virtual camera's detector
  requires) and nothing hides its centre (BallOcclusion: the robot's body, the goal); c: the box's
  distance from the image centre, 0 to 1 (corner). Privileged: from the true ball and the camera
  pose after the action, without the sensor's frame rate, delay, noise or misses.

  s, when it applies: until the policy has seen the ball (the actor's has_seen), and whenever the
  ball is further than release_distance from the robot. Once the ball was seen and is close, the
  cost is off: there, in kicking posture, the ball lies under the camera's view, and keeping it in
  view would pull the robot away from the strike zone (seen in runs eaa19320 and 9eddf06a).

  A cost rather than a bonus: it is zero when the policy does what is asked, so it adds no value to
  waiting before the strike, and approaching the ball never loses it. Not in Joga.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    camera_cfg: SceneEntityCfg = cfg.params["camera_cfg"]
    names = camera_cfg.body_names
    bodies = (names,) if isinstance(names, str) else tuple(names or ())
    if len(bodies) != 1:
      raise ValueError(f"ball_out_of_view needs one camera body (set per robot), got {names}.")
    self.occlusion = BallOcclusion(env, bodies[0], robot_name=camera_cfg.name)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    camera: PinholeCamera,
    camera_cfg: SceneEntityCfg,
    release_distance: float = 1.0,
    min_box_px: float = 4.0,
    centering_weight: float = 0.5,
    centering_std: float = 0.5,
  ) -> torch.Tensor:
    command = _kick(env, command_name)
    ball = command.ball.data.root_link_pos_w
    visible, in_view = self._in_view(env, ball, camera, camera_cfg, min_box_px, centering_weight, centering_std)
    seen = command.vision.has_seen if command.vision is not None else torch.ones_like(visible)
    far = torch.norm((ball - command.robot.data.root_link_pos_w)[:, :2], dim=-1) > release_distance
    applies = command.before_kick & (~seen | far)
    return applies.float() * (1.0 - in_view)

  def _in_view(
    self,
    env: ManagerBasedRlEnv,
    ball: torch.Tensor,
    camera: PinholeCamera,
    camera_cfg: SceneEntityCfg,
    min_box_px: float,
    centering_weight: float,
    centering_std: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """(visible, in_view): v and v ((1 - w) + w exp(-(c / std)^2)) above, from the true ball."""
    robot: Entity = env.scene[camera_cfg.name]
    cam_pos = robot.data.body_link_pos_w[:, camera_cfg.body_ids].reshape(-1, 3)
    cam_rot = matrix_from_quat(robot.data.body_link_quat_w[:, camera_cfg.body_ids].reshape(-1, 4))
    box, in_front = project_sphere_box(camera, cam_pos, cam_rot, ball, BALL_RADIUS)
    visible = in_front & box_in_image(camera, box, min_box_px) & ~self.occlusion(cam_pos, ball, BALL_RADIUS)
    centering = torch.exp(-torch.square(box_center_distance(camera, box) / centering_std))
    return visible, torch.where(visible, (1.0 - centering_weight) + centering_weight * centering, 0.0)


def still_after_kick(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """(1 - I_pre) exp(-2 |v_base,xy|): stay in place once the ball is gone. As in Joga.

  Scaled by the kick quality q until 0f1da67, because touching or blocking the ball and then
  freezing beat shooting. That also made every strike a loss while q was low: in run 422f9191 a
  kick returned 3 to 8 less than no kick from the same start (paired CPU test). The strike now
  requires a clear contact (KickCommandCfg.kick_min_speed_change) instead.
  """
  command = _kick(env, command_name)
  speed = torch.norm(command.robot.data.root_link_lin_vel_w[:, :2], dim=-1)
  return command.kicked.float() * torch.exp(-2.0 * speed)


def time_to_kick(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_pre: 1 per step until the strike (use a negative weight)."""
  return _kick(env, command_name).before_kick.float()


def goal_scored(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """1 on the step the whole ball enters the goal. Not in Joga: a small bonus of ours."""
  return _kick(env, command_name).scored_now.float()


def contact_count(env: ManagerBasedRlEnv, sensor_name: str, force_threshold: float = 5.0) -> torch.Tensor:
  """Number of the sensor's primaries in contact with more than force_threshold newtons."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  return torch.sum(torch.norm(sensor.data.force, dim=-1) > force_threshold, dim=-1).float()


def foot_clearance(
  env: ManagerBasedRlEnv, target_height: float, stance_height: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """sum_i |h_i - target| |v_i,xy|: moving feet should be at the target height (flat ground).

  h_i is the foot body height above its standing height, so this works without foot sites.
  """
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2] - stance_height
  speed = torch.norm(asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
  return torch.sum(torch.abs(height - target_height) * speed, dim=-1)


def foot_slip(env: ManagerBasedRlEnv, sensor_name: str, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  """sum_i contact_i |v_i,xy|^2: feet on the ground should not slide."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  in_contact = (sensor.data.found > 0).float()
  speed_sq = torch.sum(torch.square(asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]), dim=-1)
  return torch.sum(in_contact * speed_sq, dim=-1)
