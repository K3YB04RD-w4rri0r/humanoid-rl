"""How far off is the ball position estimated from the K1 head camera? Error curves against distance.

Places the K1 and a ball at random (ball 0.4-7 m away, head turned roughly towards it, trunk tilted
a few degrees), renders the head camera's segmentation, takes the ball's exact box, and projects it
to the ground with humanoid_rl.perception.ball_projection. The true camera pose is known here, so
the errors come only from the method and from the errors added on purpose:
  box middle      the ray through the box's middle pixel, exact box, exact pose
  sphere centre   the exact ray to the sphere's centre, exact box, exact pose
  + 1 px          sphere centre, each box edge off by N(0, 1 px) (a good detector)
  + 1 deg         sphere centre, camera pitch off by N(0, 1 deg) (head encoder, IMU, calibration)
  + 1 px + 1 deg  both

  uv run python src/examples/ball_projection_errors.py               # 3000 samples, CPU, ~1 min
  uv run python src/examples/ball_projection_errors.py --samples 500 --out /tmp/errors.png
"""

import argparse
import math
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

from humanoid_rl.assets.booster_k1 import HEAD_CAMERA_FOVY_DEG, HEAD_CAMERA_NAME, HEAD_CAMERA_RESOLUTION, HOME_KEYFRAME
from humanoid_rl.assets.booster_k1 import get_spec as get_k1_spec
from humanoid_rl.assets.football import BALL_RADIUS, get_ball_spec
from humanoid_rl.perception.ball_projection import Box, PinholeCamera, ball_on_ground

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MUJOCO_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])
"""A MuJoCo camera looks along -z with y up; the optical frame looks along +z with y down."""
HEAD_YAW_RANGE = (-1.012, 1.012)
HEAD_PITCH_RANGE = (-0.314, 0.794)
"""rad, from K1_22dof.xml."""
CONDITIONS = ("box middle", "sphere centre", "+ 1 px", "+ 1 deg", "+ 1 px + 1 deg")


def build_model() -> mujoco.MjModel:
  spec = mujoco.MjSpec()
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 1), rgba=(0.2, 0.6, 0.2, 1))
  spec.worldbody.add_light(pos=(0, 0, 5), dir=(0, 0, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
  spec.worldbody.add_frame().attach_body(get_ball_spec().body("ball"), "ball/", "")
  spec.worldbody.add_frame().attach_body(get_k1_spec().worldbody.first_body(), "robot/", "")
  spec.visual.global_.offwidth, spec.visual.global_.offheight = HEAD_CAMERA_RESOLUTION
  return spec.compile()


def quat_from_roll_pitch(roll: float, pitch: float) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_euler2Quat(q, np.array([roll, pitch, 0.0]), "xyz")
  return q


def rot_x(angle: float) -> np.ndarray:
  c, s = math.cos(angle), math.sin(angle)
  return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ball_box(seg: np.ndarray, ball_geom: int) -> Box | None:
  """Tight box of the ball's pixels, or None if hidden or cut by the image border."""
  mask = (seg[..., 0] == ball_geom) & (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
  ys, xs = np.nonzero(mask)
  if len(xs) < 4:
    return None
  box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
  width, height = HEAD_CAMERA_RESOLUTION
  if box[0] == 0 or box[1] == 0 or box[2] == width or box[3] == height:
    return None
  return box


def sample(model, data, renderer, camera, rng, n: int) -> dict[str, np.ndarray]:
  cam_id = model.camera(f"robot/{HEAD_CAMERA_NAME}").id
  ball_geom = model.geom("ball/ball_geom").id
  ball_adr = model.jnt_qposadr[model.joint("ball/ball_joint").id]
  root_adr = model.jnt_qposadr[model.joint("robot/world_joint").id]
  yaw_adr = model.jnt_qposadr[model.joint("robot/aahead_yaw_joint").id]
  pitch_adr = model.jnt_qposadr[model.joint("robot/aahead_pitch_joint").id]

  rows: dict[str, list] = {"distance": [], "box_height": [], **{c: [] for c in CONDITIONS}}
  while len(rows["distance"]) < n:
    distance = rng.uniform(0.4, 7.0)
    bearing = rng.uniform(-math.radians(70), math.radians(70))
    ball = np.array([distance * math.cos(bearing), distance * math.sin(bearing), BALL_RADIUS])

    mujoco.mj_resetData(model, data)
    data.qpos[root_adr : root_adr + 3] = HOME_KEYFRAME.pos
    tilt = rng.normal(0.0, math.radians(3.0), size=2)
    data.qpos[root_adr + 3 : root_adr + 7] = quat_from_roll_pitch(*tilt)
    # The head looks roughly at the ball, as a policy tracking it would.
    data.qpos[yaw_adr] = np.clip(bearing + rng.uniform(-0.4, 0.4), *HEAD_YAW_RANGE)
    data.qpos[pitch_adr] = np.clip(math.atan2(0.8, distance) - 0.2 + rng.uniform(-0.3, 0.3), *HEAD_PITCH_RANGE)
    data.qpos[ball_adr : ball_adr + 3] = ball
    data.qpos[ball_adr + 3 : ball_adr + 7] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)

    renderer.update_scene(data, camera=cam_id)
    box = ball_box(renderer.render(), ball_geom)
    if box is None:
      continue

    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3) @ MUJOCO_TO_OPTICAL
    noisy_box: Box = tuple(np.asarray(box) + rng.normal(0.0, 1.0, size=4))  # type: ignore[assignment]
    tilted_rot = cam_rot @ rot_x(rng.normal(0.0, math.radians(1.0)))
    estimates = {
      "box middle": ball_on_ground(camera.box_center_ray(box), cam_pos, cam_rot, BALL_RADIUS),
      "sphere centre": ball_on_ground(camera.sphere_center_ray(box), cam_pos, cam_rot, BALL_RADIUS),
      "+ 1 px": ball_on_ground(camera.sphere_center_ray(noisy_box), cam_pos, cam_rot, BALL_RADIUS),
      "+ 1 deg": ball_on_ground(camera.sphere_center_ray(box), cam_pos, tilted_rot, BALL_RADIUS),
      "+ 1 px + 1 deg": ball_on_ground(camera.sphere_center_ray(noisy_box), cam_pos, tilted_rot, BALL_RADIUS),
    }
    rows["distance"].append(distance)
    rows["box_height"].append(box[3] - box[1])
    for name, estimate in estimates.items():
      # Above the horizon after the added error: no position at all, counted as an infinite error.
      rows[name].append(np.inf if estimate is None else float(np.linalg.norm(estimate[:2] - ball[:2])))
  return {k: np.asarray(v) for k, v in rows.items()}


def summarize(rows: dict[str, np.ndarray], bins: np.ndarray) -> None:
  which = np.digitize(rows["distance"], bins) - 1
  print(f"{'distance (m)':>13} {'n':>5} {'box (px)':>9} " + " ".join(f"{c:>15}" for c in CONDITIONS))
  print(f"{'':>13} {'':>5} {'':>9} " + " ".join(f"{'median / p90 cm':>15}" for _ in CONDITIONS))
  for i in range(len(bins) - 1):
    sel = which == i
    if not sel.any():
      continue
    cells = []
    for c in CONDITIONS:
      err = rows[c][sel] * 100
      cells.append(f"{np.median(err):6.1f} / {np.percentile(err, 90):6.1f}")
    box = np.median(rows["box_height"][sel])
    print(f"{bins[i]:5.1f} - {bins[i + 1]:4.1f}  {sel.sum():5d} {box:9.1f} " + " ".join(f"{c:>15}" for c in cells))


def plot(rows: dict[str, np.ndarray], bins: np.ndarray, out: Path) -> None:
  which = np.digitize(rows["distance"], bins) - 1
  centres = (bins[:-1] + bins[1:]) / 2
  fig, (ax_err, ax_box) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2, 1]})
  for c in CONDITIONS:
    med = [np.median(rows[c][which == i]) * 100 if (which == i).any() else np.nan for i in range(len(centres))]
    p90 = [np.percentile(rows[c][which == i], 90) * 100 if (which == i).any() else np.nan for i in range(len(centres))]
    (line,) = ax_err.plot(centres, med, marker="o", label=c)
    ax_err.fill_between(centres, med, p90, color=line.get_color(), alpha=0.12)
  ax_err.set_yscale("log")
  ax_err.set_xlabel("ball distance from the robot (m)")
  ax_err.set_ylabel("horizontal position error (cm)")
  ax_err.set_title("Ball position from the head camera: median (line) to 90th percentile (band)")
  ax_err.grid(True, which="both", alpha=0.3)
  ax_err.legend()
  ax_box.scatter(rows["distance"], rows["box_height"], s=4, alpha=0.4)
  ax_box.set_yscale("log")
  ax_box.set_xlabel("ball distance from the robot (m)")
  ax_box.set_ylabel("ball height in the image (px)")
  ax_box.set_title("How big the ball looks to a detector")
  ax_box.grid(True, which="both", alpha=0.3)
  fig.tight_layout()
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=120)
  print(f"\nplot: {out}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--samples", type=int, default=3000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=Path("logs/perception/ball_projection_errors.png"))
  args = parser.parse_args()

  model = build_model()
  data = mujoco.MjData(model)
  width, height = HEAD_CAMERA_RESOLUTION
  renderer = mujoco.Renderer(model, height=height, width=width)
  renderer.enable_segmentation_rendering()
  camera = PinholeCamera(width, height, HEAD_CAMERA_FOVY_DEG)

  rows = sample(model, data, renderer, camera, np.random.default_rng(args.seed), args.samples)
  bins = np.arange(0.0, 7.5, 0.5)
  summarize(rows, bins)
  plot(rows, bins, args.out)


if __name__ == "__main__":
  main()
