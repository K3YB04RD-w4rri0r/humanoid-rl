"""Check the football ball and goal in plain MuJoCo (CPU, runs on macOS).

Runs the ball tests Joga calibrated against (FIFA turf tests), plus a shot into the goal:
  uv run python src/examples/check_football_assets.py
Opens the K1, the ball and the goal in the MuJoCo viewer:
  uv run python src/examples/check_football_assets.py --view

Simulation settings match the K1 tasks: 5 ms timestep, elliptic cones, impratio 10.
"""

import argparse

import mujoco
import mujoco.viewer
import numpy as np

# football first: it imports mjlab, which imports this repo's tasks, which import booster_k1.
# Importing booster_k1 first would make that chain meet a half-initialized booster_k1.
from humanoid_rl.assets.football import (  # isort: skip
  BALL_RADIUS,
  GOAL_HEIGHT,
  GOAL_LINE_X,
  GOAL_WIDTH,
  get_ball_spec,
  get_goal_spec,
)
from humanoid_rl.assets.booster_k1 import HOME_KEYFRAME, get_spec as get_k1_spec  # isort: skip

BALL_JOINT = "ball/ball_joint"
GOAL_X = 3.0
"""m, goal line position in the world for this check."""


def build_model(with_robot: bool) -> mujoco.MjModel:
  spec = mujoco.MjSpec()
  spec.option.timestep = 0.005
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10
  spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), rgba=(0.2, 0.5, 0.2, 1))
  spec.worldbody.add_light(pos=(0, 0, 4), dir=(0, 0, -1))

  spec.worldbody.add_frame().attach_body(get_ball_spec().body("ball"), "ball/", "")
  spec.worldbody.add_frame(pos=(GOAL_X, 0, 0)).attach_body(get_goal_spec().body("goal"), "goal/", "")
  if with_robot:
    k1 = get_k1_spec()
    robot_frame = spec.worldbody.add_frame(pos=HOME_KEYFRAME.pos)
    robot_frame.attach_body(k1.worldbody.first_body(), "robot/", "")
  return spec.compile()


def ball_state(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
  adr = model.jnt_qposadr[model.joint(BALL_JOINT).id]
  vadr = model.jnt_dofadr[model.joint(BALL_JOINT).id]
  return data.qpos[adr : adr + 3], data.qvel[vadr : vadr + 3]


def reset_ball(model, data, pos, vel) -> None:
  mujoco.mj_resetData(model, data)
  adr = model.jnt_qposadr[model.joint(BALL_JOINT).id]
  vadr = model.jnt_dofadr[model.joint(BALL_JOINT).id]
  data.qpos[adr : adr + 3] = pos
  data.qpos[adr + 3 : adr + 7] = (1, 0, 0, 0)
  data.qvel[vadr : vadr + 3] = vel
  mujoco.mj_forward(model, data)


def drop_test(model, data) -> float:
  """FIFA vertical rebound: drop from 2 m (bottom of the ball), return the rebound height."""
  reset_ball(model, data, (-2.0, 0, 2.0 + BALL_RADIUS), (0, 0, 0))
  bounced, peak = False, 0.0
  for _ in range(int(3.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)
    pos, vel = ball_state(model, data)
    if not bounced and vel[2] > 0:
      bounced = True
    if bounced:
      peak = max(peak, pos[2] - BALL_RADIUS)
      if vel[2] < 0:
        break
  return peak


def roll_test(model, data, speed: float, spin: bool = True) -> float:
  """Roll from the ground at speed, return the distance until the ball stops.

  spin=True starts rolling without slipping (FIFA ramp test); spin=False starts sliding, as
  after a kick, and loses speed until it rolls.
  """
  start = np.array((-6.0, 0, BALL_RADIUS))
  reset_ball(model, data, start, (speed, 0, 0))
  if spin:  # omega_y = v / r.
    vadr = model.jnt_dofadr[model.joint(BALL_JOINT).id]
    data.qvel[vadr + 4] = speed / BALL_RADIUS
  for _ in range(int(20.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)
    _, vel = ball_state(model, data)
    if np.linalg.norm(vel[:2]) < 0.01:
      break
  pos, _ = ball_state(model, data)
  return float(pos[0] - start[0])


def shot_test(model, data, speed: float, y_target: float) -> tuple[bool, np.ndarray]:
  """Kick the ball from 2 m in front of the goal towards y_target, return (goal, final pos)."""
  start = np.array((GOAL_X - 2.0, 0.0, BALL_RADIUS))
  direction = np.array((2.0, y_target, 0.0))
  direction /= np.linalg.norm(direction)
  reset_ball(model, data, start, speed * direction)
  scored = False
  for _ in range(int(4.0 / model.opt.timestep)):
    mujoco.mj_step(model, data)
    pos, _ = ball_state(model, data)
    local = pos - (GOAL_X, 0, 0)
    if local[0] > GOAL_LINE_X + BALL_RADIUS and abs(local[1]) < GOAL_WIDTH / 2 and local[2] < GOAL_HEIGHT:
      scored = True
  return scored, ball_state(model, data)[0].copy()


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--view", action="store_true", help="open the K1, ball and goal in the MuJoCo viewer")
  args = parser.parse_args()

  if args.view:
    model = build_model(with_robot=True)
    mujoco.viewer.launch(model)
    return

  model = build_model(with_robot=False)
  data = mujoco.MjData(model)

  rebound = drop_test(model, data)
  print(f"drop 2 m -> rebound {rebound:.2f} m   (FIFA turf: 0.60-1.00 m, for a size-5 ball)")
  # A 1 m FIFA ramp gives roughly sqrt(2 g h) ~ 4.4 m/s minus losses; 4 m/s is an approximation.
  distance = roll_test(model, data, speed=4.0)
  print(f"roll at 4 m/s -> {distance:.1f} m          (FIFA turf: 4-10 m from the 1 m ramp)")
  kicks = ", ".join(f"{v} m/s -> {roll_test(model, data, v, spin=False):.1f} m" for v in (2, 3, 4, 5, 6))
  print(f"kicked ball, distance until it stops: {kicks}")
  for speed, y in ((5.0, 0.0), (5.0, 1.0), (5.0, 2.5)):
    scored, pos = shot_test(model, data, speed, y)
    expected = abs(y) * 1.0 < GOAL_WIDTH / 2  # Aim point inside the posts.
    status = "ok" if scored == expected else "UNEXPECTED"
    print(
      f"shot {speed} m/s towards y={y:+.1f} m -> goal={scored} (expected {expected}) {status}, ends at {np.round(pos, 2)}"
    )


if __name__ == "__main__":
  main()
