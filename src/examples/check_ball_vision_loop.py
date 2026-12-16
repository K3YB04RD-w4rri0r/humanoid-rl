"""Check the ball vision pipeline on CPU: virtual head camera, Kalman filter, 9D observation.

Deterministic checks (seeded; the environment checks turn the camera's noise and misses off):
  projection   the batched Torch geometry matches the NumPy reference (ball_projection.py)
  reference    against rendered segmentation boxes (as in ball_projection_errors.py): visibility
               agreement, box edges, and position errors with 1 px + 1 deg, per distance
  camera       frame rate, latency, a missed detection vs no frame, reset empties the delay line
  filter       reset to zero, no prediction before the first measurement, time since seen
  episode      PlayFootball-Flat-K1 through its normal entry points (env.reset, env.step):
               visible -> lost -> found again by turning the head (aahead_yaw_joint), then a
               reset with the ball out of view: no leak from the previous episode, partial
               resets leave the other environments alone, vision metrics logged; the observed
               kick command ignores an unseen ball
  occlusion    a goal post or the robot's body hides the ball, nets do not, the head does not
  reward       the out-of-view cost is off near a seen ball, on until the ball is first seen
  metrics      a single missed detection is not a loss of the ball, several in a row are

Checks perception and filtering only: it says nothing about a learned search behaviour.

  uv run python src/examples/check_ball_vision_loop.py                 # all, about 1 min
  uv run python src/examples/check_ball_vision_loop.py --only camera filter episode
  uv run python src/examples/check_ball_vision_loop.py --samples 600   # more reference scenes
Writes a summary to logs/perception/check_ball_vision_loop.json; exits 1 if a check fails.
"""

import argparse
import dataclasses
import json
import math
import sys
from itertools import pairwise
from pathlib import Path

import mjlab  # noqa: F401  (before any humanoid_rl asset module: see humanoid_rl/__init__.py)
import numpy as np
import torch

from humanoid_rl.assets.booster_k1 import HEAD_CAMERA_FOVY_DEG, HEAD_CAMERA_RESOLUTION
from humanoid_rl.assets.football import BALL_RADIUS, GOAL_WIDTH, POST_SIZE
from humanoid_rl.perception import ball_projection as ref_np
from humanoid_rl.perception.virtual_camera import (
  BallDetections,
  VirtualCameraCfg,
  VirtualHeadCamera,
  ball_on_ground,
  box_in_image,
  box_to_ground,
  detect_ball_box,
  project_sphere_box,
  rotation_about_x,
  sphere_center_ray,
)
from humanoid_rl.tasks.play_football.mdp.ball_filter import BallKalmanFilter

CAMERA = ref_np.PinholeCamera(*HEAD_CAMERA_RESOLUTION, HEAD_CAMERA_FOVY_DEG)
RESULTS: dict[str, dict] = {}
FAILURES: list[str] = []


def group(obs: dict, name: str) -> torch.Tensor:
  """One concatenated observation group."""
  value = obs[name]
  assert isinstance(value, torch.Tensor)
  return value


def check(section: str, name: str, ok: bool, detail: str = "") -> None:
  RESULTS.setdefault(section, {})[name] = {"ok": bool(ok), "detail": detail}
  print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
  if not ok:
    FAILURES.append(f"{section}/{name}")


def random_rotation(rng: np.random.Generator) -> np.ndarray:
  q, r = np.linalg.qr(rng.normal(size=(3, 3)))
  q *= np.sign(np.diag(r))
  return q if np.linalg.det(q) > 0 else -q


##
# Projection: Torch against the NumPy reference.
##


def check_projection(rng: np.random.Generator) -> None:
  print("projection: Torch geometry against ball_projection.py")
  n = 2000
  cx, cy = CAMERA.cx, CAMERA.cy
  boxes = np.stack(
    (
      rng.uniform(1, cx, n),
      rng.uniform(1, cy, n),
      rng.uniform(cx, CAMERA.width - 1, n),
      rng.uniform(cy, CAMERA.height - 1, n),
    ),
    axis=-1,
  )
  rays_np = [CAMERA.sphere_center_ray(tuple(b)) for b in boxes]
  rays_t = sphere_center_ray(CAMERA, torch.tensor(boxes, dtype=torch.float64)).numpy()
  ray_err = float(np.abs(np.stack(rays_np) - rays_t).max())
  check("projection", "sphere_center_ray", ray_err < 1e-9, f"max diff {ray_err:.1e}")

  positions = [np.array((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.3, 1.2))) for _ in range(n)]
  rotations = [random_rotation(rng) for _ in range(n)]
  ground_np = [
    ref_np.ball_on_ground(r, p, rot, BALL_RADIUS) for r, p, rot in zip(rays_np, positions, rotations, strict=True)
  ]
  pos_t, valid_t = ball_on_ground(
    torch.tensor(np.stack(rays_np)), torch.tensor(np.stack(positions)), torch.tensor(np.stack(rotations)), BALL_RADIUS
  )
  valid_np = np.array([g is not None for g in ground_np])
  same_valid = bool((valid_np == valid_t.numpy()).all())
  err = max(
    (float(np.abs(g - p).max()) for g, p in zip(ground_np, pos_t.numpy(), strict=True) if g is not None),
    default=0.0,
  )
  check("projection", "ball_on_ground", same_valid and err < 1e-9, f"same validity {same_valid}, max diff {err:.1e}")

  # Round trip: the box of a sphere, back to its centre's direction.
  centres = np.stack((rng.uniform(-2, 2, n), rng.uniform(-1, 1, n), rng.uniform(0.5, 7, n)), axis=-1)
  eye = torch.eye(3, dtype=torch.float64).expand(n, 3, 3)
  box, in_front = project_sphere_box(
    CAMERA, torch.zeros(n, 3, dtype=torch.float64), eye, torch.tensor(centres), BALL_RADIUS
  )
  ray = sphere_center_ray(CAMERA, box).numpy()
  expected = centres / centres[:, 2:3]
  sel = in_front.numpy()
  round_trip = float(np.abs(ray[sel] - expected[sel]).max())
  check("projection", "box round trip", round_trip < 1e-9, f"max diff {round_trip:.1e} over {sel.sum()} spheres")


##
# Against rendered boxes (src/examples/ball_projection_errors.py).
##


def check_reference(rng: np.random.Generator, samples: int) -> None:
  print(f"reference: {samples} rendered scenes (segmentation boxes), as in ball_projection_errors.py")
  import mujoco

  sys.path.insert(0, str(Path(__file__).resolve().parent))
  import ball_projection_errors as ref  # noqa: E402

  model = ref.build_model()
  data = mujoco.MjData(model)
  width, height = HEAD_CAMERA_RESOLUTION
  renderer = mujoco.Renderer(model, height=height, width=width)
  renderer.enable_segmentation_rendering()
  cam_id = model.camera("robot/head_camera").id
  ball_geom = model.geom("ball/ball_geom").id
  ball_adr = model.jnt_qposadr[model.joint("ball/ball_joint").id]
  root_adr = model.jnt_qposadr[model.joint("robot/world_joint").id]
  yaw_adr = model.jnt_qposadr[model.joint("robot/aahead_yaw_joint").id]
  pitch_adr = model.jnt_qposadr[model.joint("robot/aahead_pitch_joint").id]

  rows = []
  for _ in range(samples):
    distance = rng.uniform(0.4, 7.0)
    bearing = rng.uniform(-math.radians(110), math.radians(110))  # Some out of view.
    ball = np.array([distance * math.cos(bearing), distance * math.sin(bearing), BALL_RADIUS])
    mujoco.mj_resetData(model, data)
    data.qpos[root_adr : root_adr + 3] = (0.0, 0.0, 0.543)
    data.qpos[root_adr + 3 : root_adr + 7] = ref.quat_from_roll_pitch(*rng.normal(0.0, math.radians(3.0), size=2))
    data.qpos[yaw_adr] = rng.uniform(*ref.HEAD_YAW_RANGE)
    data.qpos[pitch_adr] = rng.uniform(*ref.HEAD_PITCH_RANGE)
    data.qpos[ball_adr : ball_adr + 3] = ball
    data.qpos[ball_adr + 3 : ball_adr + 7] = (1, 0, 0, 0)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam_id)
    seg_box = ref.ball_box(renderer.render(), ball_geom)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3) @ ref.MUJOCO_TO_OPTICAL
    rows.append((distance, ball, seg_box, cam_pos, cam_rot))

  cam_pos = torch.tensor(np.stack([r[3] for r in rows]))
  cam_rot = torch.tensor(np.stack([r[4] for r in rows]))
  balls = torch.tensor(np.stack([r[1] for r in rows]))
  box, in_front = project_sphere_box(CAMERA, cam_pos, cam_rot, balls, BALL_RADIUS)
  ours = (in_front & box_in_image(CAMERA, box, 4.0)).numpy()
  theirs = np.array([r[2] is not None for r in rows])
  agree = float((ours == theirs).mean())
  check(
    "reference",
    "visibility agreement",
    agree >= 0.97,
    f"{agree:.1%} of {samples} (visible: ours {ours.sum()}, rendered {theirs.sum()}; "
    f"differences are balls cut by or touching the border, or at 4 px)",
  )
  both = ours & theirs
  seg = np.stack([r[2] if r[2] is not None else (0, 0, 0, 0) for r in rows])
  # The rendered box is pixel-quantized: its edges are whole pixels covering the image.
  edge_err = np.abs(box.numpy()[both] - seg[both])
  check(
    "reference",
    "box edges vs rendered",
    float(np.median(edge_err)) < 1.0,
    f"median {np.median(edge_err):.2f} px, p90 {np.percentile(edge_err, 90):.2f} px (rendered edges are whole pixels)",
  )

  # Position errors with 1 px + 1 deg, ours (box from geometry) and the reference (box from the render).
  torch.manual_seed(0)
  sel = torch.tensor(both)
  noisy = box[sel] + torch.randn_like(box[sel])
  tilt = rotation_about_x(math.radians(1.0) * torch.randn(int(sel.sum()), dtype=torch.float64))
  rot = cam_rot[sel] @ tilt
  pos, valid = box_to_ground(CAMERA, BallDetections(noisy, torch.ones_like(sel[sel])), cam_pos[sel], rot, BALL_RADIUS)
  err_ours = torch.where(valid, torch.norm((pos - balls[sel])[:, :2], dim=-1), torch.inf).numpy()
  seg_noisy = torch.tensor(seg[both]) + torch.randn(int(sel.sum()), 4, dtype=torch.float64)
  pos_r, valid_r = box_to_ground(
    CAMERA, BallDetections(seg_noisy, torch.ones_like(sel[sel])), cam_pos[sel], rot, BALL_RADIUS
  )
  err_ref = torch.where(valid_r, torch.norm((pos_r - balls[sel])[:, :2], dim=-1), torch.inf).numpy()
  distances = np.array([r[0] for r in rows])[both]
  print(f"    {'distance (m)':>13} {'n':>4} {'virtual median / p90 cm':>24} {'rendered median / p90 cm':>25}")
  table = []
  ratios = []
  for lo, hi in ((0.4, 1.5), (1.5, 3.0), (3.0, 5.0), (5.0, 7.0)):
    b = (distances >= lo) & (distances < hi)
    if b.sum() < 5:
      continue
    mo, po = np.median(err_ours[b]) * 100, np.percentile(err_ours[b], 90) * 100
    mr, pr = np.median(err_ref[b]) * 100, np.percentile(err_ref[b], 90) * 100
    ratios.append(mo / mr)
    table.append({"bin_m": [lo, hi], "n": int(b.sum()), "virtual_cm": [mo, po], "rendered_cm": [mr, pr]})
    print(f"    {lo:5.1f} - {hi:4.1f}  {b.sum():4d} {mo:11.1f} / {po:9.1f} {mr:12.1f} / {pr:9.1f}")
  RESULTS["reference"]["error_table"] = table  # type: ignore[assignment]
  same_order = all(0.5 <= r <= 2.0 for r in ratios)
  check(
    "reference",
    "error medians, same order",
    same_order,
    "virtual / rendered median per bin: " + ", ".join(f"{r:.2f}" for r in ratios),
  )


##
# Virtual camera: frame rate, latency, misses, reset.
##


def check_camera() -> None:
  print("camera: frame rate, latency, misses, reset")
  n = 3
  cam_pos = torch.tensor([[0.0, 0.0, 0.85]]).repeat(n, 1)
  # Optical axes in the world, camera looking ahead (+x) and 30 deg down.
  down = math.radians(30.0)
  forward = torch.tensor([math.cos(down), 0.0, -math.sin(down)])
  right = torch.tensor([0.0, -1.0, 0.0])
  rot = torch.stack((right, torch.linalg.cross(forward, right), forward), dim=-1).expand(n, 3, 3).clone()
  ball = torch.tensor([[1.5, 0.0, BALL_RADIUS]]).repeat(n, 1)
  exact = VirtualCameraCfg(
    camera=CAMERA, pixel_noise_std=0.0, tilt_noise_deg=0.0, dropout_prob=0.0, randomize_phase=False
  )

  cam = VirtualHeadCamera(dataclasses.replace(exact, period_steps=2, latency_steps=0), n, BALL_RADIUS, "cpu")
  frames = [bool(cam.step(cam_pos, rot, ball).frame[0]) for _ in range(6)]
  check("camera", "a frame every 2 steps", frames == [True, False] * 3, str(frames))

  cam = VirtualHeadCamera(dataclasses.replace(exact, period_steps=1, latency_steps=2), n, BALL_RADIUS, "cpu")
  out = [cam.step(cam_pos, rot, ball) for _ in range(4)]
  detected = [bool(o.detected[0]) for o in out]
  err = float(torch.norm(out[-1].position_w[0] - ball[0]))
  check("camera", "latency 2: first detection on the 3rd step", detected == [False, False, True, True], str(detected))
  check("camera", "exact box -> exact position", err < 1e-5, f"{err:.1e} m")

  # The ball leaves; with 2 steps of latency the policy still gets the old frames for 2 steps.
  away = torch.tensor([[-1.5, 0.0, BALL_RADIUS]]).repeat(n, 1)
  late = [bool(cam.step(cam_pos, rot, away).detected[0]) for _ in range(3)]
  check("camera", "frames arrive late", late == [True, True, False], str(late))

  # Reset of env 0 mid-flight: frames captured before it are never delivered.
  for _ in range(2):
    cam.step(cam_pos, rot, ball)
  cam.reset(torch.tensor([0]))
  after = cam.step(cam_pos, rot, ball)
  check(
    "camera",
    "reset empties the delay line",
    (not bool(after.frame[0])) and bool(after.detected[1]),
    f"env 0 frame {bool(after.frame[0])}, env 1 detected {bool(after.detected[1])}",
  )

  # Advancing only some environments (an explicit reset recomputes the observations in a step).
  cam = VirtualHeadCamera(dataclasses.replace(exact, period_steps=2, latency_steps=0), n, BALL_RADIUS, "cpu")
  cam.step(cam_pos, rot, ball)
  clock = cam.clock.clone()
  cam.step(cam_pos, rot, ball, advance=torch.tensor([True, False, False]))
  check("camera", "only the advanced environments move", cam.clock.tolist() == [clock[0] + 1, clock[1], clock[2]])

  # A missed detection is a frame without the ball; a step between frames is no frame at all.
  cam = VirtualHeadCamera(dataclasses.replace(exact, dropout_prob=1.0, latency_steps=0), n, BALL_RADIUS, "cpu")
  outs = [cam.step(cam_pos, rot, ball) for _ in range(2)]
  check(
    "camera",
    "miss (frame, no ball) vs no frame",
    bool(outs[0].frame[0]) and not bool(outs[0].detected[0]) and not bool(outs[1].frame[0]),
    f"step 0 frame {bool(outs[0].frame[0])} detected {bool(outs[0].detected[0])}, step 1 frame {bool(outs[1].frame[0])}",
  )

  # Box contract: the detector output alone (as YOLO would give it) gives the position.
  det = detect_ball_box(CAMERA, cam_pos, rot, ball, BALL_RADIUS)
  pos, valid = box_to_ground(CAMERA, det, cam_pos, rot, BALL_RADIUS)
  err = float(torch.norm(pos - ball, dim=-1).max())
  check("camera", "box contract round trip", bool(valid.all()) and err < 1e-5, f"box {det.box[0].round().tolist()}")

  # Noise as configured: 1 px + 1 deg, 5 % misses.
  torch.manual_seed(0)
  m = 4000
  cam = VirtualHeadCamera(
    dataclasses.replace(
      exact, period_steps=1, latency_steps=0, dropout_prob=0.05, pixel_noise_std=1.0, tilt_noise_deg=1.0
    ),
    m,
    BALL_RADIUS,
    "cpu",
  )
  out = cam.step(cam_pos[:1].expand(m, 3), rot[:1].expand(m, 3, 3), ball[:1].expand(m, 3))
  miss = 1.0 - float(out.detected.float().mean())
  err = torch.norm((out.position_w - ball[:1])[out.detected, :2], dim=-1)
  check(
    "camera",
    "noise: misses and error at 1.5 m",
    0.04 < miss < 0.06 and 0.01 < float(err.median()) < 0.08,
    f"misses {miss:.1%}, median error {float(err.median()) * 100:.1f} cm (reference at 1.5-2 m: 4.6 cm)",
  )


##
# Filter: reset, no prediction before the first measurement, time since seen.
##


def check_filter() -> None:
  print("filter: reset, uninitialized environments, time since seen")
  kf = BallKalmanFilter(2, 0.02, 0.03, 1.0, 2.0, "cpu")
  ball = torch.tensor([[3.0, 2.0, BALL_RADIUS], [1.0, 0.0, BALL_RADIUS]])
  for _ in range(20):
    kf.predict()
    kf.update(ball, torch.tensor([True, True]))
  kf.reset(torch.tensor([0]))
  zero = all(float(t[0].abs().max()) == 0.0 for t in (kf.pos, kf.vel, kf.p_pp, kf.p_pv, kf.p_vv))
  check("filter", "reset zeroes state and covariance", zero and not bool(kf.initialized[0]) and bool(kf.initialized[1]))
  for _ in range(10):
    kf.predict()
    kf.update(ball, torch.tensor([False, False]))
  check(
    "filter",
    "no prediction before the first measurement",
    float(kf.pos[0].abs().max()) == 0.0 and float(kf.time_since_seen[0]) == 0.0,
  )
  tss, ppp = [], []
  for _ in range(50):
    kf.predict()
    kf.update(ball, torch.tensor([False, False]))
    tss.append(float(kf.time_since_seen[1]))
    ppp.append(float(kf.p_pp[1, 0]))
  increasing = all(b > a for a, b in pairwise(tss)) and all(b > a for a, b in pairwise(ppp))
  finite = all(bool(torch.isfinite(t).all()) for t in (kf.pos, kf.vel, kf.p_pp, kf.p_pv, kf.p_vv))
  check(
    "filter", "lost: time since seen and P_pp grow, finite", increasing and finite, f"time since seen {tss[-1]:.2f} s"
  )
  kf.update(ball, torch.tensor([True, True]), measurement_var=torch.tensor([0.04, 0.01]))
  check(
    "filter",
    "seen again: time since seen 0, env 0 starts at the measurement",
    float(kf.time_since_seen.abs().max()) == 0.0 and torch.allclose(kf.pos[0], ball[0]),
  )


##
# The task, through its normal entry points.
##


def check_episode() -> None:
  print("episode: PlayFootball-Flat-K1, 2 environments, exact camera (no noise, no misses)")
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs.mdp.actions import JointPositionAction

  from humanoid_rl.assets.booster_k1 import K1_ACTION_SCALE
  from humanoid_rl.tasks.play_football.config.k1.env_cfgs import booster_k1_play_football_env_cfg
  from humanoid_rl.tasks.play_football.mdp import KickCommand

  torch.manual_seed(0)
  cfg = booster_k1_play_football_env_cfg()
  cfg.scene.num_envs = 2
  cfg.observations["actor"].enable_corruption = False
  term = cfg.observations["actor"].terms["ball_estimate"]
  term.params["camera"] = dataclasses.replace(
    term.params["camera"], pixel_noise_std=0.0, tilt_noise_deg=0.0, dropout_prob=0.0, randomize_phase=False
  )
  latency = term.params["camera"].latency_steps
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  obs, _ = env.reset()

  robot, ball, goal = env.scene["robot"], env.scene["ball"], env.scene["goal"]
  command = KickCommand.of(env, "kick")
  vision = command.vision
  assert vision is not None
  origins = env.scene.env_origins
  dims = {k: list(v) for k, v in env.observation_manager.group_obs_dim.items()}  # type: ignore[arg-type]
  check(
    "episode",
    "dimensions",
    env.action_manager.total_action_dim == 22 and dims["actor"] == [249] and dims["critic"] == [267],
    f"actions {env.action_manager.total_action_dim}, actor {dims['actor']}, critic {dims['critic']}",
  )

  action_term = env.action_manager.get_term("joint_pos")
  assert isinstance(action_term, JointPositionAction)
  action_names = action_term.target_names
  yaw_index = list(action_names).index("aahead_yaw_joint")
  pitch_index = list(action_names).index("aahead_pitch_joint")
  yaw_scale = K1_ACTION_SCALE[".*head.*"]
  ids = torch.arange(2)

  def place(rel_xy: tuple[float, float], env_ids: torch.Tensor = ids) -> None:
    pos = origins[env_ids].clone()
    pos[:, 0] += rel_xy[0]
    pos[:, 1] += rel_xy[1]
    pos[:, 2] = BALL_RADIUS
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(len(env_ids), 1)
    ball.write_root_link_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=env_ids)
    ball.write_root_link_velocity_to_sim(torch.zeros(len(env_ids), 6), env_ids=env_ids)

  def place_goal(rel_xy: tuple[float, float], yaw: float = 0.0) -> None:
    """The goal (a mocap body) at rel_xy from each environment's origin, turned by yaw."""
    pos = origins.clone()
    pos[:, 0] += rel_xy[0]
    pos[:, 1] += rel_xy[1]
    pos[:, 2] = 0.0
    quat = torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]).repeat(2, 1)
    goal.write_mocap_pose_to_sim(torch.cat((pos, quat), dim=-1), env_ids=ids)

  # The base is held in its standing pose: untrained (zero) actions would let the robot fall within
  # about a second, and this checks the perception, not the balance.
  base_pose = robot.data.root_link_pose_w.clone()

  def run(steps: int, head_yaw: float, head_pitch: float = 0.0) -> list[dict]:
    action = torch.zeros(2, env.action_manager.total_action_dim)
    action[:, yaw_index] = head_yaw / yaw_scale
    action[:, pitch_index] = head_pitch / yaw_scale
    trace = []
    for _ in range(steps):
      robot.write_root_link_pose_to_sim(base_pose, env_ids=ids)
      robot.write_root_link_velocity_to_sim(torch.zeros(2, 6), env_ids=ids)
      out, _, terminated, timed_out, extras = env.step(action)
      if bool((terminated | timed_out).any()):
        raise RuntimeError("An environment ended during the check (the robot fell?).")
      est = group(out, "actor")[:, -9:]  # Newest frame of the 3-step history of the last term.
      trace.append(
        {
          "visible": float(est[0, 6]),
          "has_seen": float(est[0, 7]),
          "tss_norm": float(est[0, 8]),
          "tss": float(vision.filter.time_since_seen[0]),
          "p_pp": float(vision.filter.p_pp[0, 0]),
          "err": float(vision.pos_err[0]),
          "finite": bool(torch.isfinite(group(out, "actor")).all() and torch.isfinite(group(out, "critic")).all()),
          "head_yaw": float(robot.data.joint_pos[0, robot.joint_names.index("aahead_yaw_joint")]),
        }
      )
    return trace

  # Phase 1, visible: ball 1.5 m ahead, head straight.
  place((1.5, 0.0))
  p1 = run(15, 0.0)
  last = p1[-1]
  check(
    "episode",
    "phase 1 visible",
    last["visible"] == 1 and last["has_seen"] == 1 and last["err"] < 0.10,
    f"visible {last['visible']:.0f}, has_seen {last['has_seen']:.0f}, error {last['err'] * 100:.1f} cm",
  )

  # Phase 2, lost: the ball moves 85 deg to the left, out of view.
  place((1.5 * math.cos(math.radians(85)), 1.5 * math.sin(math.radians(85))))
  p2 = run(20, 0.0)
  lost = p2[latency + 2 :]  # After the frames already in flight.
  check(
    "episode",
    "phase 2 lost",
    all(t["visible"] == 0 and t["has_seen"] == 1 for t in lost)
    and all(b["tss"] > a["tss"] and b["p_pp"] > a["p_pp"] for a, b in pairwise(lost))
    and all(t["finite"] for t in p2),
    f"visible {p2[-1]['visible']:.0f}, time since seen {p2[-1]['tss']:.2f} s, P_pp {p2[0]['p_pp']:.1e} -> {p2[-1]['p_pp']:.1e}",
  )

  # Phase 3, found: turn the head 0.9 rad to the left.
  p3 = run(40, 0.9)
  first = next((i for i, t in enumerate(p3) if t["visible"] == 1), None)
  ok = first is not None and p3[first]["tss"] == 0.0
  settle = next((i for i, t in enumerate(p3) if t["err"] < 0.15 and i >= (first or 0)), None)
  check(
    "episode",
    "phase 3 found again",
    ok and settle is not None and p3[-1]["err"] < 0.15,
    f"seen after {first} steps (head yaw {p3[first or 0]['head_yaw']:.2f} rad), error < 15 cm after "
    f"{settle} steps, final {p3[-1]['err'] * 100:.1f} cm",
  )
  RESULTS["episode"]["trace"] = {"visible": p1, "lost": p2, "found": p3}  # type: ignore[assignment]

  # An episode with the ball at (3, 2) (a fresh one: the ball does not jump 2 m under a converged
  # filter), then a reset with the ball out of view, by a time-out in env.step (the auto-reset
  # path), env 0 only.
  env.reset()
  place((3.0, 2.0))
  run(15, 0.0)
  seen_before = [bool(vision.has_seen[i]) for i in range(2)]
  command.cfg.ball_offview_fraction = 1.0
  command.cfg.ball_offview_azimuth_range = (math.radians(100.0), math.radians(110.0))
  env.episode_length_buf[0] = env.max_episode_length - 1
  out, _, _, timed_out, extras = env.step(torch.zeros(2, env.action_manager.total_action_dim))
  history = group(out, "actor")[0, -27:].reshape(3, 9)
  neutral = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1.0])
  check(
    "episode",
    "reset by time-out, ball out of view: nothing leaks",
    seen_before == [True, True] and bool(timed_out[0]) and bool((history == neutral).all()),
    f"env 0 ball estimate, 3-step history: {history.tolist()}",
  )
  check(
    "episode",
    "partial reset leaves env 1 alone",
    bool(vision.has_seen[1]) and bool(vision.visible_now[1]) and float(vision.pos_err[1]) < 0.10,
    f"env 1 has_seen {bool(vision.has_seen[1])}, visible {bool(vision.visible_now[1])}, "
    f"error {float(vision.pos_err[1]) * 100:.1f} cm",
  )
  keys = sorted(k for k in extras["log"] if "vision" in k or "head_yaw" in k)
  check("episode", "vision metrics logged at the reset", len(keys) >= 5, ", ".join(keys))
  RESULTS["episode"]["metrics_at_reset"] = {k: float(extras["log"][k]) for k in keys}  # type: ignore[assignment]

  # A few steps later the hidden ball is still unknown to the actor (the camera does not see it).
  after = run(10, 0.0)
  check(
    "episode",
    "ball out of view stays unknown",
    all(t["has_seen"] == 0 and t["visible"] == 0 for t in after)
    and float(group(out, "actor")[0, -9:-3].abs().max()) == 0,
  )

  # The observed command says nothing of the unseen ball: moved behind the robot, step after step,
  # it turns the true v_cmd (used for the rewards) but not the one the policy sees.
  # World frame: the robot frame turns a little with the robot itself.
  observed, true = [command.perceived_vel_cmd_w[0].clone()], [command.vel_cmd_w[0].clone()]
  for k in range(6):
    place((-1.0, -1.5 + 0.6 * k), env_ids=torch.tensor([0]))
    run(1, 0.0)
    observed.append(command.perceived_vel_cmd_w[0].clone())
    true.append(command.vel_cmd_w[0].clone())
  observed_change = max(float(torch.norm(o - observed[0])) for o in observed)
  true_change = max(float(torch.norm(t - true[0])) for t in true)
  check(
    "episode",
    "observed command ignores the unseen ball",
    not bool(vision.has_seen[0]) and observed_change == 0.0 and true_change > 0.1,
    f"observed v_cmd changes by {observed_change:.1e} m/s, the true one by {true_change:.2f} m/s",
  )

  # Explicit reset of env 0 (env.reset(env_ids)): observations recomputed in the same step, env 1
  # must not advance twice.
  clock, p_pp = int(vision.camera.clock[1]), vision.filter.p_pp[1].clone()
  env.reset(env_ids=torch.tensor([0]))
  check(
    "episode",
    "explicit partial reset: env 1 not advanced twice",
    int(vision.camera.clock[1]) == clock and torch.equal(vision.filter.p_pp[1], p_pp) and not bool(vision.has_seen[0]),
    f"env 1 frame clock {clock} -> {int(vision.camera.clock[1])}",
  )

  # Occlusion: a goal post between the camera and the ball hides it (no detection, full
  # out-of-view cost); the goal's nets do not; the robot's body does; its own head does not hide a
  # ball at its feet.
  post_y = GOAL_WIDTH / 2 + POST_SIZE / 2
  reward_term = env.reward_manager.get_term_cfg("ball_out_of_view")
  occlusion = vision.occlusion

  def out_of_view_cost() -> float:
    """The ball_out_of_view term for env 0, before its (negative) weight: 0 to 1."""
    return float(reward_term.func(env, **reward_term.params)[0])

  def hidden_at(rel_xyz: tuple[float, float, float]) -> bool:
    cam = robot.data.body_link_pos_w[:, vision.camera_body]
    return bool(occlusion(cam, origins + torch.tensor(rel_xyz), BALL_RADIUS)[0])

  env.reset()
  place_goal((1.2, -post_y))  # Left post 1.2 m straight ahead, the ball 2 m ahead behind it.
  place((2.0, 0.0))
  behind_post = run(12, 0.0)
  cost_hidden = out_of_view_cost()
  place_goal((6.0, 6.0))  # Out of the way.
  clear = run(12, 0.0)
  cost_clear = out_of_view_cost()
  check(
    "occlusion",
    "goal post hides the ball",
    all(t["visible"] == 0 and t["has_seen"] == 0 for t in behind_post) and cost_hidden == 1.0,
    f"behind the post: seen {behind_post[-1]['has_seen']:.0f}, out-of-view cost {cost_hidden:.2f}",
  )
  check(
    "occlusion",
    "post moved away: the ball is seen",
    clear[-1]["visible"] == 1 and cost_clear < 0.5,
    f"seen {clear[-1]['visible']:.0f}, out-of-view cost {cost_clear:.2f}",
  )

  env.reset()
  place_goal((1.2, 0.0), yaw=math.pi)  # Turned around: its back net between the robot and the ball.
  place((1.1, 0.0))
  through_net = run(12, 0.0)
  check("occlusion", "nets are transparent", through_net[-1]["visible"] == 1)

  check(
    "occlusion",
    "the robot's body hides a ball behind it",
    hidden_at((-0.3, 0.0, BALL_RADIUS)) and not hidden_at((1.5, 0.0, BALL_RADIUS)),
    "ray test, field of view aside: ball 0.3 m behind hidden, 1.5 m ahead not",
  )

  env.reset()
  place_goal((6.0, 6.0))
  place((0.35, 0.0))
  feet = run(20, 0.0, head_pitch=0.7)
  check(
    "occlusion",
    "ball at the feet, head down: seen",
    feet[-1]["visible"] == 1 and feet[-1]["err"] < 0.05,
    f"head pitch command 0.7 rad, error {feet[-1]['err'] * 100:.1f} cm",
  )

  # The out-of-view cost is off once the ball was seen and is close (in kicking posture it lies
  # under the camera's view), and on for a close ball never seen.
  run(15, 0.0, head_pitch=0.0)
  cost_near_seen = out_of_view_cost()
  near_hidden = not hidden_at((0.35, 0.0, BALL_RADIUS)) and vision.visible_now[0].item() is False
  env.reset()
  place_goal((6.0, 6.0))
  place((0.35, 0.0))
  never = run(10, 0.0, head_pitch=0.0)
  cost_near_unseen = out_of_view_cost()
  check(
    "reward",
    "out-of-view cost: off near a seen ball, on until the ball is seen",
    near_hidden and cost_near_seen == 0.0 and never[-1]["has_seen"] == 0 and cost_near_unseen == 1.0,
    f"ball 0.35 m, head up: seen before {cost_near_seen:.2f}, never seen {cost_near_unseen:.2f}",
  )

  # Vision metrics: one missed frame (a simulated dropout) is not a loss; several in a row are, and
  # the ball found again counts as reacquired.
  env.reset()
  place_goal((6.0, 6.0))
  place((2.0, 0.0))
  run(10, 0.0)
  exact = vision.camera.cfg
  searches = float(command._searches[0])
  vision.camera.cfg = dataclasses.replace(exact, dropout_prob=1.0)
  run(2, 0.0)  # One frame (a frame every 2 steps).
  vision.camera.cfg = exact
  run(6, 0.0)
  after_one = float(command._searches[0]) - searches
  reacquired = float(command._reacquired[0])
  vision.camera.cfg = dataclasses.replace(exact, dropout_prob=1.0)
  run(12, 0.0)  # Six frames.
  vision.camera.cfg = exact
  run(6, 0.0)
  after_six = float(command._searches[0]) - searches
  found = float(command._reacquired[0]) - reacquired
  check(
    "metrics",
    "a single dropout is not a loss, six missed frames are",
    after_one == 0 and after_six == 1 and found == 1,
    f"losses after 1 missed frame {after_one:.0f}, after 6 {after_six:.0f}, reacquired {found:.0f}",
  )
  env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--only", nargs="*", default=["projection", "reference", "camera", "filter", "episode"])
  parser.add_argument("--samples", type=int, default=300)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", type=Path, default=Path("logs/perception/check_ball_vision_loop.json"))
  args = parser.parse_args()

  rng = np.random.default_rng(args.seed)
  torch.manual_seed(args.seed)
  if "projection" in args.only:
    check_projection(rng)
  if "reference" in args.only:
    check_reference(rng, args.samples)
  if "camera" in args.only:
    check_camera()
  if "filter" in args.only:
    check_filter()
  if "episode" in args.only:
    check_episode()

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps({"failures": FAILURES, "results": RESULTS}, indent=1))
  print(f"\n{'FAILED: ' + ', '.join(FAILURES) if FAILURES else 'all checks passed'}  (summary: {args.out})")
  sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
  main()
