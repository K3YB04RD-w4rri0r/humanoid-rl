"""Whether something stands between the head camera and the ball: the robot's own body, or the goal.

The virtual camera (perception.virtual_camera) projects the ball geometrically, so without this
it would see the ball through the robot's legs and arms or a goal post. One ray per environment,
from the camera to the ball's centre, is cast in the MuJoCo Warp scene (mujoco_warp.rays): the
ball is hidden when the ray hits another geom first.

Approximations:
  - The centre only: a ball half hidden is visible as long as its centre is (a detector often finds
    a half-hidden ball).
  - The robot's visual meshes (group 1) and its collision geoms (group 0, also the goal's and the
    ball's) are tested. The visual meshes give the robot's real silhouette: its legs have few
    collision geoms.
  - The head's own geoms (the body carrying the camera) are left out: the camera sits on them.
  - The goal's nets are transparent (a ray that hits a net first counts as not hidden, even if a
    post were behind it).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_GROUPS_0_1 = wp.types.vector(length=6, dtype=float)(-1, -1, 0, 0, 0, 0)
"""mujoco_warp's group mask: -1 includes, 0 excludes. Groups 0 (collision) and 1 (robot visual)."""


class BallOcclusion:
  def __init__(
    self,
    env: ManagerBasedRlEnv,
    camera_body: str,
    ball_geoms: str = r"^ball/",
    transparent_geoms: str = r"^goal/.*_net$",
    robot_name: str = "robot",
  ):
    self._env = env
    mj_model = env.sim.mj_model
    camera_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"{robot_name}/{camera_body}")
    if camera_id < 0:
      raise ValueError(f"No body {robot_name}/{camera_body} for the camera.")
    # The camera body itself has no geom: leave out the head link it is fixed to.
    head_id = int(mj_model.body_parentid[camera_id])
    names = [mj_model.geom(i).name for i in range(mj_model.ngeom)]
    see_through = [
      i for i, name in enumerate(names) if re.search(ball_geoms, name) or re.search(transparent_geoms, name)
    ]
    if not any(re.search(ball_geoms, name) for name in names):
      raise ValueError(f"No ball geom matches {ball_geoms!r}.")

    n, device = env.num_envs, env.sim.wp_device
    self._see_through = torch.tensor(see_through, device=env.device, dtype=torch.long)
    self._pnt = wp.zeros((n, 1), dtype=wp.vec3, device=device)
    self._vec = wp.zeros((n, 1), dtype=wp.vec3, device=device)
    self._dist = wp.zeros((n, 1), dtype=float, device=device)
    self._geomid = wp.zeros((n, 1), dtype=int, device=device)
    self._normal = wp.zeros((n, 1), dtype=wp.vec3, device=device)
    self._bodyexclude = wp.array([head_id], dtype=int, device=device)

  def __call__(self, cam_pos_w: torch.Tensor, ball_pos_w: torch.Tensor, ball_radius: float) -> torch.Tensor:
    """(num_envs,) bool: a geom other than the ball (or a net) is hit before the ball's surface."""
    n = cam_pos_w.shape[0]
    to_ball = ball_pos_w - cam_pos_w
    distance = torch.norm(to_ball, dim=-1)
    wp.to_torch(self._pnt).view(n, 3).copy_(cam_pos_w)
    wp.to_torch(self._vec).view(n, 3).copy_(to_ball / distance.clamp(min=1e-6).unsqueeze(-1))
    mjwarp.rays(
      self._env.sim.wp_model,
      self._env.sim.wp_data,
      self._pnt,  # ty: ignore[invalid-argument-type]  (warp's array2d annotation, as in mjlab)
      self._vec,  # ty: ignore[invalid-argument-type]  (warp's array2d annotation, as in mjlab)
      _GROUPS_0_1,
      True,
      self._bodyexclude,
      self._dist,  # ty: ignore[invalid-argument-type]  (warp's array2d annotation, as in mjlab)
      self._geomid,  # ty: ignore[invalid-argument-type]  (warp's array2d annotation, as in mjlab)
      self._normal,  # ty: ignore[invalid-argument-type]  (warp's array2d annotation, as in mjlab)
    )
    hit = wp.to_torch(self._dist).view(n)
    geom = wp.to_torch(self._geomid).view(n)
    blocking = (geom >= 0) & ~torch.isin(geom, self._see_through)
    return blocking & (hit >= 0) & (hit < distance - ball_radius)
