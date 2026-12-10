"""Football props sized for the K1: a FIFA size-1 ball and a RoboCup KidSize goal.

Goal and field sizes: RoboCup Humanoid League Laws of the Game 2023/2024, Law 1 (Table 1) and
Law 2 (KidSize plays with a FIFA size-1 ball). The laws give no radius or mass for that ball;
the values below are typical of size-1 balls, to be revised if the real ball is measured.

Ball contact parameters: Joga (Narula et al., MIT), appendix Table VIII, where they were
calibrated for a size-5 ball against FIFA turf tests. On our smaller, lighter ball they are a
starting point, checked with src/examples/check_football_assets.py.
"""

import mujoco
from mjlab.entity import EntityCfg

##
# Ball.
##

BALL_RADIUS = 0.073
"""m. FIFA size 1: circumference about 46 cm."""
BALL_MASS = 0.2
"""kg."""
BALL_INERTIA_RATIO = 2.0 / 3.0
"""I / (m r^2): a hollow shell (a solid sphere, MuJoCo's default from the geom, is 2/5)."""

# Joga Table VIII nominal values (ball-ground contact). The ball has contact priority, so these
# are used as is in every ball contact instead of being mixed with the other geom's values.
BALL_FRICTION = (0.75, 0.05, 0.02)
"""Sliding, torsional, rolling."""
BALL_SOLREF = (0.055, 0.18)
"""Time constant (s), damping ratio. Low damping ratio: the ball bounces."""
BALL_SOLIMP = (0.85, 0.95, 0.001, 0.5, 2.0)
BALL_PRIORITY = 2
"""Above the K1's geoms (priority 1, see booster_k1.get_spec)."""


def get_ball_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball")
  body.add_freejoint(name="ball_joint")
  inertia = BALL_INERTIA_RATIO * BALL_MASS * BALL_RADIUS**2
  body.explicitinertial = True
  body.mass = BALL_MASS
  body.inertia = (inertia, inertia, inertia)
  body.add_geom(
    name="ball_geom",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(BALL_RADIUS, 0.0, 0.0),
    condim=6,  # Rolling and torsional friction.
    priority=BALL_PRIORITY,
    friction=BALL_FRICTION,
    solref=BALL_SOLREF,
    solimp=BALL_SOLIMP,
    rgba=(0.95, 0.95, 0.95, 1.0),
  )
  return spec


def get_ball_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(0.4, 0.0, BALL_RADIUS)),
  )


##
# Goal.
##

GOAL_WIDTH = 2.6
"""m, between the inner faces of the posts."""
GOAL_HEIGHT = 1.2
"""m, from the ground to the lower edge of the crossbar."""
GOAL_DEPTH = 0.6
"""m, from the goal line to the back of the net."""
POST_SIZE = 0.1
"""m, square posts and crossbar (the laws allow 8 to 12 cm)."""
NET_THICKNESS = 0.02
"""m. Rigid boxes stand in for the net."""

# Goal frame: origin on the ground at the middle of the goal line, the posts centered on it.
# The mouth faces -x (the field) and the net extends towards +x. A goal is scored when the
# whole ball is past the line between the posts and under the crossbar:
# x > GOAL_LINE_X + BALL_RADIUS, |y| < GOAL_WIDTH / 2, z < GOAL_HEIGHT.
GOAL_LINE_X = POST_SIZE / 2
"""m, back edge of the posts in the goal frame."""


def get_goal_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  # No joint: mjlab makes a fixed entity a mocap body, so each environment can place it.
  body = spec.worldbody.add_body(name="goal")

  white = (1.0, 1.0, 1.0, 1.0)
  net = (0.6, 0.6, 0.6, 0.35)
  half_post = POST_SIZE / 2
  half_width = GOAL_WIDTH / 2
  half_depth = GOAL_DEPTH / 2
  post_center_y = half_width + half_post
  outer_half_width = half_width + POST_SIZE

  def box(name: str, half_size, pos, rgba) -> None:
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=half_size, pos=pos, rgba=rgba)

  for side, sign in (("left", 1.0), ("right", -1.0)):
    box(
      f"{side}_post",
      (half_post, half_post, (GOAL_HEIGHT + POST_SIZE) / 2),
      (0.0, sign * post_center_y, (GOAL_HEIGHT + POST_SIZE) / 2),
      white,
    )
    box(
      f"{side}_net",
      (half_depth, NET_THICKNESS / 2, GOAL_HEIGHT / 2),
      (half_depth, sign * (half_width + NET_THICKNESS / 2), GOAL_HEIGHT / 2),
      net,
    )
  box(
    "crossbar",
    (half_post, outer_half_width, half_post),
    (0.0, 0.0, GOAL_HEIGHT + half_post),
    white,
  )
  box(
    "back_net",
    (NET_THICKNESS / 2, half_width, GOAL_HEIGHT / 2),
    (GOAL_DEPTH + NET_THICKNESS / 2, 0.0, GOAL_HEIGHT / 2),
    net,
  )
  box(
    "roof_net",
    (half_depth, half_width, NET_THICKNESS / 2),
    (half_depth, 0.0, GOAL_HEIGHT + NET_THICKNESS / 2),
    net,
  )
  return spec


def get_goal_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=get_goal_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(3.0, 0.0, 0.0)),
  )
