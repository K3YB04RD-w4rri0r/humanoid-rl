"""Check ReceiveFootball-Flat-K1 (ground reception) on CPU, and evaluate a policy on fixed launches.

  uv run python tests/check_receiving.py                       # checks, a few minutes
  uv run python tests/check_receiving.py --only rules returns  # some of them
  uv run python tests/check_receiving.py --eval --level 0 --seed 701 --episodes 512 --device cuda:0 --agent zero
  uv run python tests/check_receiving.py --eval --level 0 --seed 701 --episodes 512 --device cuda:0 \\
      --checkpoint logs/rsl_rl/k1_receive_football/RUN/model_1200.pt

Checks:
  wiring      task IDs, observation terms and sizes, the shooting tasks unchanged, friction per level
  launch      the ball alone passes the meeting point as planned, rolling, and starts clear of the robot
  vision      nothing of the ball before it is seen; level-0 arrivals are seen before the meeting point
  rules       the trial's rules on scripted states and contacts: first contact, grace, window, ends
  returns     the discounted returns of the plan's level-0 trajectories, through the real reward manager
  curriculum  promotion, demotion, and interrupted episodes
  episode     the real environment: termination before reward before reset, partial resets, history

The rules and returns run the real command, termination and reward managers, on doubles of what the
command reads (robot, ball and contact sensors). No physics there: they say nothing about whether a
reception is physically possible or learnable.

Evaluation: the training configuration (noise on) at a fixed level, the mean action of the policy, one
episode per environment, all launches drawn at once from the seed, so that two checkpoints see the same
launches. Writes a JSON summary to logs/receiving/.
"""

import argparse
import importlib.util
import json
import math
import sys
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mjlab  # noqa: F401  (before any humanoid_rl asset module: see humanoid_rl/__init__.py)
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.curriculum_manager import CurriculumManager
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from tensordict import TensorDict

from humanoid_rl.assets.football import BALL_RADIUS
from humanoid_rl.tasks.receiving import mdp as R
from humanoid_rl.tasks.receiving.config.k1.env_cfgs import booster_k1_receive_football_env_cfg
from humanoid_rl.tasks.receiving.config.k1.rl_cfg import booster_k1_receive_football_ppo_runner_cfg

TASK = "ReceiveFootball-Flat-K1"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
  print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
  if not ok:
    FAILURES.append(name)


def make_env(
  num_envs: int,
  level: int = 0,
  seed: int = 0,
  device: str = "cpu",
  corruption: bool = False,
  auto_reset: bool = True,
) -> tuple[ManagerBasedRlEnv, R.ReceiveCommand]:
  cfg = booster_k1_receive_football_env_cfg()
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  cfg.auto_reset = auto_reset
  cfg.observations["actor"].enable_corruption = corruption
  command_cfg = cfg.commands["receive"]
  assert isinstance(command_cfg, R.ReceiveCommandCfg)
  command_cfg.fixed_level = level
  env = ManagerBasedRlEnv(cfg, device=device)
  env.reset(seed=seed)
  return env, R.ReceiveCommand.of(env, "receive")


def hold_robot(env: ManagerBasedRlEnv, x_offset: float = 0.0) -> Callable[[], None]:
  """Keep the robot standing still in its default pose (x_offset m from its origin), by rewriting it
  before every physics substep. Without control it falls within 1.5 s. Returns the undo."""
  robot = env.scene["robot"]
  root = robot.data.default_root_state.clone()
  root[:, :3] += env.scene.env_origins
  root[:, 0] += x_offset
  joints = robot.data.default_joint_pos.clone()
  step = env.sim.step

  def held() -> None:
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    step()

  env.sim.step = held

  def undo() -> None:
    env.sim.step = step

  return undo


def zeros(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)


def actor_ball(obs: object) -> torch.Tensor:
  """The newest ball estimate of the actor's observation, (envs, 9)."""
  assert isinstance(obs, dict)
  actor = obs["actor"]
  assert isinstance(actor, torch.Tensor)
  return actor[:, -9:]  # The last term, the newest of its 3-step history last.


##
# Wiring.
##

SHOOTING = ("PlayFootball-Flat-K1", "PlayFootball-Flat-K1-PitchLimit")


def check_wiring(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("wiring")
  check("the three task IDs are registered", all(t in list_tasks() for t in (TASK, *SHOOTING)))
  shooting = load_env_cfg(SHOOTING[0])
  actor = list(env.observation_manager.active_terms["actor"])
  expected = [n if n != "kick_command" else "receive_command" for n in shooting.observations["actor"].terms]
  check("actor terms: the shooting task's, in the same order", actor == expected, ", ".join(actor))
  dims = env.observation_manager.group_obs_dim
  check(
    "sizes: actor 249, critic 273 (no goal, 5 trial scalars), 22 actions",
    dims["actor"] == (249,) and dims["critic"] == (273,) and env.action_manager.total_action_dim == 22,
    f"actor {dims['actor']}, critic {dims['critic']}, actions {env.action_manager.total_action_dim}",
  )
  check("command is (0, 0)", bool((command.command == 0).all()) and command.command.shape[1] == 2)
  check(
    "shooting task untouched by building the reception",
    "goal" in shooting.scene.entities
    and set(shooting.commands) == {"kick"}
    and "leg_ball_contact" in [s.name for s in shooting.scene.sensors or ()]
    and shooting.observations["actor"].terms["ball_estimate"].params["command_name"] == "kick"
    and shooting.events["ball_friction"].params["ranges"][0] == (0.5, 0.9),
  )
  feet = [n.split("/")[-1] for n in env.scene["foot_ball_contact"].primary_names]
  others = [n.split("/")[-1] for n in env.scene["non_foot_ball_contact"].primary_names]
  check(
    "feet in one contact sensor only",
    len(feet) == 2 and not set(feet) & set(others) and "trunk" in others,
    f"feet {feet}; {len(others)} other bodies",
  )
  check("no goal in the scene", "goal" not in env.scene.entities)

  friction, geom = env.sim.model.geom_friction, env.scene["ball"].indexing.geom_ids[0]
  seen = {}
  for level in (0, 2, 1):
    command.cfg.fixed_level = level
    env.reset()
    seen[level] = friction[:, geom].clone()
  nominal = torch.tensor([0.75, 0.05, 0.02])
  check(
    "friction: nominal at levels 0 and 1 (restored after 2), randomized at 2",
    all(torch.allclose(seen[i], nominal.expand(env.num_envs, 3)) for i in (0, 1))
    and not torch.allclose(seen[2], nominal.expand(env.num_envs, 3))
    and bool(((seen[2][:, 2] >= 0.014) & (seen[2][:, 2] <= 0.028)).all()),
    f"level 2 rolling {seen[2][:, 2].min():.4f}..{seen[2][:, 2].max():.4f}",
  )
  command.cfg.fixed_level = 0
  env.reset()


##
# Launch.
##


def check_launch(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("launch: the ball alone (robot moved 10 m back)")
  n = env.num_envs
  ids = torch.arange(n)
  undo = hold_robot(env, x_offset=-10.0)
  ball = env.scene["ball"]
  worst = {"pos": 0.0, "time": 0.0, "speed": 0.0, "spin": 0.0}
  clearance = math.inf

  def roll(index: int, lateral, angle, speed, time) -> None:
    nonlocal clearance
    command.cfg.fixed_level = index
    env.reset()
    command.launch(ids, index, lateral, angle, speed, time)
    env.scene.write_data_to_sim()
    env.sim.forward()
    origin = env.scene.env_origins
    meeting = command.meeting_pos_w[:, :2]
    direction = torch.stack((-torch.cos(angle), -torch.sin(angle)), dim=-1)
    start = command.start_pos_w - origin
    # Start clear of the standing robot: toes 0.073 m ahead of the trunk axis.
    clearance = min(clearance, float(start[:, 0].min()) - BALL_RADIUS - 0.073)
    vel = ball.data.root_link_lin_vel_w
    spin = torch.linalg.cross(torch.tensor([[0.0, 0.0, 1.0]]).expand(n, 3), vel) / BALL_RADIUS
    worst["spin"] = max(worst["spin"], float((ball.data.root_link_ang_vel_w - spin).norm(dim=-1).max()))
    previous = ball.data.root_link_pos_w[:, :2].clone()
    done = torch.zeros(n, dtype=torch.bool)
    for k in range(1, 80):
      sim_step_only()
      pos, v = ball.data.root_link_pos_w[:, :2], ball.data.root_link_lin_vel_w[:, :2]
      past = ((pos - meeting) * direction).sum(dim=-1)
      before = ((previous - meeting) * direction).sum(dim=-1)
      cross = (past >= 0) & (before < 0) & ~done
      if cross.any():
        fraction = -before[cross] / (past[cross] - before[cross])
        at = previous[cross] + fraction[:, None] * (pos[cross] - previous[cross])
        t = (k - 1 + fraction) * env.step_dt
        worst["pos"] = max(worst["pos"], float((at - meeting[cross]).norm(dim=-1).max()))
        worst["time"] = max(worst["time"], float((t - time[cross]).abs().max()))
        worst["speed"] = max(worst["speed"], float((v[cross].norm(dim=-1) - speed[cross]).abs().max()))
        done |= cross
      previous = pos.clone()
      if done.all():
        break
    if not done.all():
      worst["pos"] = math.inf

  def sim_step_only() -> None:
    """One policy step of physics, without the trial (no terminations here)."""
    for _ in range(env.cfg.decimation):
      env.scene.write_data_to_sim()
      env.sim.step()
      env.scene.update(dt=env.physics_dt)
    env.sim.forward()

  for index, level in enumerate(R.LEVELS):
    # Every corner of the level's ranges, then 32 draws.
    corners = torch.cartesian_prod(
      torch.tensor([-level["lateral"], level["lateral"]]),
      torch.tensor([-level["angle"], level["angle"]]),
      torch.tensor(level["speed"]),
      torch.tensor(level["time"]),
    )
    for chunk in corners.split(n):
      padded = chunk[torch.arange(n) % len(chunk)]
      roll(index, *padded.unbind(dim=1))
    for _ in range(math.ceil(32 / n)):
      roll(
        index,
        (torch.rand(n) * 2 - 1) * level["lateral"],
        (torch.rand(n) * 2 - 1) * level["angle"],
        level["speed"][0] + torch.rand(n) * (level["speed"][1] - level["speed"][0]),
        level["time"][0] + torch.rand(n) * (level["time"][1] - level["time"][0]),
      )
    # Randomized friction (level 2): the rolling model underestimates the arrival speed, by up to
    # about 0.5 m/s with a high rolling or a low sliding friction. The plan's tolerance holds at the
    # nominal friction only.
    time_tol, speed_tol = (0.15, 0.6) if level["friction_random"] else (0.10, 0.15)
    check(
      f"level {index}: passes the meeting point within 0.06 m, {time_tol:.2f} s, {speed_tol:.2f} m/s",
      worst["pos"] <= 0.06 and worst["time"] <= time_tol and worst["speed"] <= speed_tol,
      f"worst {worst['pos']:.3f} m, {worst['time']:.3f} s, {worst['speed']:.3f} m/s",
    )
    worst.update(pos=0.0, time=0.0, speed=0.0)
  check("launched rolling", worst["spin"] < 1e-3, f"max spin error {worst['spin']:.1e} rad/s")
  check("starts clear of the robot at rest", clearance > 0.0, f"closest start {clearance:.3f} m ahead of the toes")
  undo()
  command.cfg.fixed_level = 0
  env.reset()


##
# Vision.
##


def check_vision(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("vision: level-0 arrivals, robot held standing, head at rest")
  n = env.num_envs
  ids = torch.arange(n)
  command.cfg.fixed_level = 0
  undo = hold_robot(env)
  detected = total = 0
  leak = 0.0
  single_foot = 0
  for _ in range(math.ceil(64 / n)):
    env.reset()
    half = n // 2
    level = R.LEVELS[0]

    def mirrored(values: torch.Tensor, sign: float, half: int = half) -> torch.Tensor:
      return torch.cat((values[:half], sign * values[:half]))

    lateral = mirrored((torch.rand(n) * 2 - 1) * level["lateral"], -1.0)
    angle = mirrored((torch.rand(n) * 2 - 1) * level["angle"], -1.0)
    speed = mirrored(0.9 + torch.rand(n) * 0.2, 1.0)
    time = mirrored(0.5 + torch.rand(n) * 0.15, 1.0)
    command.launch(ids, 0, lateral, angle, speed, time)
    env.scene.write_data_to_sim()
    env.sim.forward()
    obs = env.observation_manager.compute(update_history=True)
    hidden = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1.0])
    leak = max(leak, float((actor_ball(obs) - hidden).abs().max()))
    seen = torch.zeros(n, dtype=torch.bool)
    touched_single = torch.zeros(n, dtype=torch.bool)
    for k in range(int(0.65 / env.step_dt)):
      obs = env.step(zeros(env))[0]
      assert command.vision is not None
      seen |= command.vision.has_seen & ((k + 1) * env.step_dt <= time)
      unseen = ~command.vision.has_seen
      if unseen.any():
        leak = max(leak, float((actor_ball(obs)[unseen] - hidden).abs().max()))
      forces = env.scene["foot_ball_contact"].data.force_history
      active = (forces.norm(dim=-1) >= R.CONTACT_FORCE).any(dim=-1)
      touched_single |= active.sum(dim=1) == 1
    detected += int(seen.sum())
    single_foot += int(touched_single.sum())
    total += n
  check("nothing of the ball in the actor before it is seen", leak == 0.0, f"max {leak:.3f}")
  check(
    "seen before the meeting point on >= 90 % of level-0 arrivals",
    detected / total >= 0.9,
    f"{detected}/{total}",
  )
  check("a ball can touch one foot without the other", single_foot > 0, f"{single_foot}/{total} arrivals")
  undo()
  env.reset()


##
# Scripted trials: the real command and managers on doubles of what the command reads.
##


class Script:
  """One policy step at a time: set the doubles, run the termination then the reward manager.

  The robot stands at its origin facing +x, its feet at their standing places. The ball is at
  `ball` (x, y, z relative to the origin) with `velocity`; contacts are per-step forces.
  """

  FEET = ((0.0, 0.1, 0.038), (0.0, -0.1, 0.038))  # Left, right.

  def __init__(self, env: ManagerBasedRlEnv, command: R.ReceiveCommand):
    self.env, self.command = env, command
    n = env.num_envs
    origins = env.scene.env_origins
    self.saved = (command.robot, command.ball, command.foot_contact, command.other_contact)
    real = command.robot
    identity = torch.tensor([1.0, 0, 0, 0]).expand(n, 4).clone()
    bodies = torch.zeros(n, real.data.body_link_pos_w.shape[1], 3) + origins[:, None]
    quats = torch.tensor([1.0, 0, 0, 0]).expand(n, real.data.body_link_pos_w.shape[1], 4).clone()
    for column, foot in enumerate(command.feet):
      side = 0 if column == command.left_column else 1
      bodies[:, foot] = origins + torch.tensor(self.FEET[side])
    self.robot = SimpleNamespace(
      data=SimpleNamespace(
        root_link_pos_w=origins + torch.tensor([0.0, 0.0, 0.543]),
        root_link_quat_w=identity,
        root_link_lin_vel_w=torch.zeros(n, 3),
        body_link_pos_w=bodies,
        body_link_quat_w=quats,
        joint_pos=real.data.joint_pos.clone(),
        joint_pos_limits=real.data.joint_pos_limits.clone(),
      ),
    )
    self.ball = SimpleNamespace(
      data=SimpleNamespace(root_link_pos_w=origins.clone(), root_link_lin_vel_w=torch.zeros(n, 3)),
      indexing=command.ball.indexing,
      write_root_link_pose_to_sim=command.ball.write_root_link_pose_to_sim,
      write_root_link_velocity_to_sim=command.ball.write_root_link_velocity_to_sim,
    )
    self.feet_forces = torch.zeros(n, 2, 4, 3)
    self.other_forces = torch.zeros(n, len(command.other_contact.primary_names), 4, 3)
    command.robot = self.robot  # ty: ignore[invalid-assignment]
    command.ball = self.ball  # ty: ignore[invalid-assignment]
    command.foot_contact = SimpleNamespace(data=SimpleNamespace(force_history=self.feet_forces))  # ty: ignore[invalid-assignment]
    command.other_contact = SimpleNamespace(data=SimpleNamespace(force_history=self.other_forces))  # ty: ignore[invalid-assignment]

  def close(self) -> None:
    command = self.command
    command.robot, command.ball, command.foot_contact, command.other_contact = self.saved

  def set_ball(self, x: float, y: float, vx: float, z: float = BALL_RADIUS, envs: slice = slice(None)) -> None:
    origins = self.env.scene.env_origins
    self.ball.data.root_link_pos_w[envs] = origins[envs] + torch.tensor([x, y, z])
    self.ball.data.root_link_lin_vel_w[envs] = torch.tensor([vx, 0.0, 0.0])

  def start(self, x: float = 0.6, y: float = 0.02, speed: float = 1.0) -> None:
    """Reset every env with the ball rolling at the robot from x."""
    self.set_ball(x, y, -speed)
    self.env.reset()
    self.command._ball_speed_prev[:] = speed

  def step(
    self,
    ball: tuple[float, float, float],
    feet: tuple[float, float] = (0.0, 0.0),
    other: float = 0.0,
    envs: slice = slice(None),
    lift: tuple[float, float] = (0.0, 0.0),
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """ball = (x, y, vx); feet = (left, right) force in N on one substep; other = non-foot force.
    lift = the ball's height above rest and vertical speed. Returns (done, reward) of this step."""
    self.set_ball(*ball, z=BALL_RADIUS + lift[0], envs=envs)
    self.ball.data.root_link_lin_vel_w[envs, 2] = lift[1]
    self.feet_forces[:] = 0.0
    self.other_forces[:] = 0.0
    left = self.command.left_column
    self.feet_forces[envs, left, 2, 0] = feet[0]
    self.feet_forces[envs, 1 - left, 2, 0] = feet[1]
    self.other_forces[envs, 0, 1, 0] = other
    self.env.common_step_counter += 1
    done = self.env.termination_manager.compute()
    reward = self.env.reward_manager.compute(dt=self.env.step_dt)
    return done.clone(), reward.clone()

  def term(self, name: str) -> torch.Tensor:
    """A term's contribution to this step's reward (weight and dt included)."""
    return self.env.reward_manager.get_term(name).clone()


def reception(
  script: Script,
  steps: int = 200,
  touch: int = 32,
  s_out: float = 0.5,
  held: tuple[float, float, float] = (0.2, 0.0, 0.2),
  events: dict[int, dict] | None = None,
  on_step: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
  speed: float = 1.0,
  s_first: float | None = None,
) -> int:
  """A level-0 trial: the ball rolls in, the left foot touches it at step `touch` (the ball then going
  at s_first, default s_out), goes at s_out the step after, where it is judged, and then sits at `held`.
  `events` overrides step arguments by index. Returns the terminal step (of env 0)."""
  script.start(speed=speed)
  for k in range(steps):
    kwargs: dict[str, Any]
    if k < touch:
      kwargs = {"ball": (0.6 - 0.01 * k, 0.02, -speed)}
    elif k == touch:
      kwargs = {"ball": (0.2, 0.02, -(s_out if s_first is None else s_first)), "feet": (20.0, 0.0)}
    elif k == touch + 1:
      kwargs = {"ball": (0.2, 0.02, -s_out)}
    else:
      kwargs = {"ball": held}
    merged: dict[str, Any] = {**kwargs, **(events or {}).get(k, {})}
    done, reward = script.step(**merged)
    if on_step is not None:
      on_step(k, done, reward)
    if done[0]:
      return k
  return -1


def outcome(command: R.ReceiveCommand) -> str:
  code = int(command.outcome[0])
  return R.OUTCOMES[code - 1] if code else "running"


def check_rules(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("rules: scripted states and contacts")
  command.cfg.fixed_level = 0
  script = Script(env, command)
  paid: dict[str, list[int]] = {}

  def record(k: int, done: torch.Tensor, reward: torch.Tensor) -> None:
    del done, reward
    for name in ("first_deceleration", "retention", "success", "failure"):
      if script.term(name)[0] != 0:
        paid.setdefault(name, []).append(k)

  def run(**kwargs) -> tuple[str, int]:
    paid.clear()
    end = reception(script, on_step=record, **kwargs)
    return outcome(command), end

  result = run()
  check(
    "clean reception: success at step 70, deceleration paid once at 33, retention from 41",
    result == ("success", 70)
    and paid.get("first_deceleration") == [33]
    and paid.get("success") == [70]
    and paid.get("retention") == list(range(41, 71))
    and "failure" not in paid,
    f"{result}, retention {paid.get('retention', [])[:1]}..{paid.get('retention', [])[-1:]}",
  )
  result = run(events={k: {"ball": (0.2, 0.0, 0.2), "feet": (20.0, 0.0)} for k in range(33, 41)})
  check("the same foot may stay through the grace (8 steps)", result == ("success", 70), str(result))
  result = run(events={k: {"ball": (0.2, 0.0, 0.2), "feet": (20.0, 0.0)} for k in range(33, 42)})
  check(
    "held past the grace: window broken, ends at its last step",
    result == ("control_broken", 70) and "success" not in paid and "retention" not in paid,
    str(result),
  )
  result = run(events={50: {"ball": (0.2, 0.0, 0.9)}})
  check(
    "a break closes retention, not the window",
    result == ("control_broken", 70) and paid.get("retention") == list(range(41, 50)) and paid.get("failure") == [70],
    f"{result}, retention to {paid.get('retention', [0])[-1]}",
  )
  result = run(events={35: {"ball": (0.2, 0.0, 0.2), "feet": (20.0, 0.0)}})
  check("separation and new contact before the window: time-out", result == ("timeout", 199), str(result))
  result = run(events={33: {"ball": (0.2, 0.0, 0.2), "feet": (0.0, 20.0)}})
  check("other foot: time-out", result == ("timeout", 199) and "retention" not in paid, str(result))
  result = run(events={32: {"ball": (0.2, 0.0, -0.3), "feet": (20.0, 20.0)}})
  check(
    "both feet at the first contact: invalid",
    result == ("timeout", 199) and "first_deceleration" not in paid,
    str(result),
  )
  result = run(events={55: {"ball": (0.2, 0.0, 0.2), "feet": (20.0, 0.0)}})
  check("contact again during the window: broken", result == ("control_broken", 70), str(result))
  result = run(s_out=0.97)
  check(
    "natural braking does not count (0.03 m/s in a step)",
    result == ("timeout", 199) and "first_deceleration" not in paid,
    str(result),
  )
  result = run(s_out=0.75)
  check("25 % removed is not enough", result == ("timeout", 199) and "first_deceleration" not in paid, str(result))
  result = run(s_out=0.69)
  check("31 % and 0.31 m/s removed is", result == ("success", 70), str(result))
  result = run(s_out=0.45, speed=0.6)
  check("25 % of a slow ball (0.15 m/s) is not", result == ("timeout", 199), str(result))
  result = run(s_out=0.1, speed=0.54)
  check("incoming below 0.55 m/s does not count", result == ("timeout", 199), str(result))
  result = run(events={32: {"ball": (0.2, 0.0, -0.5), "feet": (1.9, 0.0)}})
  check("under 2 N is not a contact", result == ("timeout", 199), str(result))
  # The speed is judged one step after the first contact.
  result = run(s_first=0.85, s_out=0.5)
  check(
    "damping spread over two steps counts",
    result == ("success", 70) and paid.get("first_deceleration") == [33],
    str(result),
  )
  result = run(s_first=0.97, s_out=0.94, held=(0.2, 0.0, 0.3))
  check(
    "damping only at the third step is too late", result == ("timeout", 199) and not paid.get("success"), str(result)
  )
  result = run(s_first=0.97, s_out=0.94)
  check("natural braking over two steps does not count", "first_deceleration" not in paid, str(result))
  # The braking is paid only if the ball stays down (level 0: apex within 3 cm of its rest height).
  for name, lift, pays in (
    ("ball on the ground: paid", (0.0, 0.0), True),
    ("small rebound, apex 1.4 cm: paid", (0.009, 0.3), True),
    ("taking off, apex 4.2 cm while still 0.9 cm up: not paid", (0.009, 0.8), False),
    ("already 4 cm up and falling: not paid", (0.04, -0.3), False),
  ):
    result = run(events={33: {"ball": (0.2, 0.02, -0.5), "lift": lift}})
    check(
      name,
      paid.get("first_deceleration", []) == ([33] if pays else []) and bool(command.valid_touch[0]),
      f"{result}, paid at {paid.get('first_deceleration', [])}",
    )
  on_ball = {"ball": (0.2, 0.02, -0.5), "feet": (20.0, 0.0)}
  result = run(events={33: on_ball})
  check("the same foot still on the ball at the next step counts", result == ("success", 70), str(result))
  result = run(events={33: {**on_ball, "feet": (20.0, 20.0)}})
  check(
    "second foot at the next step: invalid",
    result == ("timeout", 199) and "first_deceleration" not in paid,
    str(result),
  )
  result = run(events={33: {**on_ball, "other": 3.0}})
  check(
    "another body at the next step: terminal, no credit",
    result == ("other_body", 33) and "first_deceleration" not in paid,
    str(result),
  )
  for at, end, expected in ((198, 236, "success"), (199, 237, "success")):
    result = run(touch=at, steps=260)
    check(
      f"contact at step {at}: judged the step after, window past the 4 s",
      result == (expected, end) and paid.get("first_deceleration") == [at + 1],
      str(result),
    )
  for at, end in ((198, 199), (199, 200)):
    result = run(touch=at, steps=260, s_out=0.97)
    check(f"invalid contact at step {at}: time-out once judged", result == ("timeout", end), str(result))
  # The critic's state: seen from the contact, valid once the grace is over.
  states: dict[int, list[float]] = {}

  def watch(k: int, done: torch.Tensor, reward: torch.Tensor) -> None:
    record(k, done, reward)
    states[k] = R.receive_state(env)[0, :2].tolist()

  reception(script, on_step=watch)
  check(
    "receive_state: pending then seen, valid after the grace",
    states[31] == [0, 0] and states[32] == [1, 0] and states[33] == [1, 0] and states[41] == [1, 1],
    f"{states[32]}, {states[41]}",
  )
  # Reset of one environment while its contact is pending.
  script.start()
  for _ in range(32):
    script.step((0.5, 0.02, -1.0))
  script.step((0.2, 0.02, -0.7), feet=(20.0, 0.0))
  env.reset(env_ids=torch.tensor([0]))
  command._ball_speed_prev[0] = 1.0
  script.step((0.2, 0.02, -0.5))
  credit = script.term("first_deceleration")
  check(
    "partial reset of a pending contact: cleared, the others judged",
    float(credit[0]) == 0
    and bool((credit[1:] > 0).all())
    and not bool(command.touched[0])
    and not bool(command.judged[0]),
    f"env 0 {float(credit[0]):.3f}, env 1 {float(credit[1]):.3f}",
  )
  # A contact that ends the episode at its first step is not judged: no s_out in the logs.
  reception(script, events={32: {**on_ball, "other": 3.0}})
  log = command._episode_log(torch.tensor([0]))
  check("not judged: s_in logged, not s_out", "touch_s_in" in log and "touch_s_out" not in log)

  result = run(events={10: {"ball": (0.5, 0.0, -1.0), "other": 3.0}})
  check(
    "another body, even before the foot: ends at once",
    result == ("other_body", 10) and paid.get("failure") == [10],
    str(result),
  )
  result = run(events={32: {"ball": (0.02, 0.1, -0.5), "feet": (20.0, 0.0)}})
  check(
    "no pin with the foot below the ball",
    result[0] != "pin",
    f"foot 3.8 cm high, ball 7.3 cm: {result}",
  )
  lifted = script.robot.data.body_link_pos_w.clone()
  script.robot.data.body_link_pos_w[:, :, 2] += 0.07
  result = run(events={32: {"ball": (0.02, 0.1, -0.5), "feet": (20.0, 0.0)}})
  check(
    "pin: foot 2 cm above the ball and over it",
    result == ("pin", 32) and "first_deceleration" not in paid,
    str(result),
  )
  result = run(events={33: {"ball": (0.02, 0.1, -0.5), "feet": (20.0, 0.0)}})
  check(
    "pin at the step after the contact: terminal, no credit",
    result == ("pin", 33) and "first_deceleration" not in paid,
    str(result),
  )
  script.robot.data.body_link_pos_w[:] = lifted
  result = run(events={50: {"ball": (4.1, 0.0, 1.0)}})
  check("ball 4 m away: ends at once", result == ("ball_far", 50), str(result))

  # Window limits, each just inside and just outside.
  zone = R.LEVELS[0]["zone_radius"]
  for name, inside, outside in (
    ("zone radius 0.23 m", (0.2 + zone - 0.005, 0.0, 0.2), (0.2 + zone + 0.005, 0.0, 0.2)),
    ("ball speed 0.75 m/s", (0.2, 0.0, 0.74), (0.2, 0.0, 0.76)),
  ):
    results = run(held=inside)[0], run(held=outside)[0]
    check(f"window limit: {name}", results == ("success", "control_broken"), str(results))
  # World drift, from where the ball was touched, the ball held inside the zone at y = -0.2.
  results = tuple(
    run(held=(0.2, -0.2, 0.2), events={32: {"ball": (0.2, y, -0.5), "feet": (20.0, 0.0)}})[0] for y in (0.09, 0.11)
  )
  check("window limit: world drift 0.30 m", results == ("success", "control_broken"), str(results))
  script.robot.data.root_link_lin_vel_w[:, 0] = 0.6
  check("robot speed limit", run()[0] == "control_broken")
  script.robot.data.root_link_lin_vel_w[:] = 0.0

  # Grace and window at each level, and re-contact invalidating at each.
  for index, level in enumerate(R.LEVELS):
    command.cfg.fixed_level = index
    grace, window = level["grace"], level["window"]
    stay = {k: {"ball": (0.2, 0.0, 0.1), "feet": (20.0, 0.0)} for k in range(33, 33 + grace)}
    good = run(s_out=0.4, held=(0.2, 0.0, 0.1), events=stay)
    late = run(s_out=0.4, held=(0.2, 0.0, 0.1), events={**stay, 33 + grace: stay[33]})
    again = run(s_out=0.4, held=(0.2, 0.0, 0.1), events={34: stay[33]})
    end = 32 + grace + window
    check(
      f"level {index}: grace {grace}, window {window}; late or repeated contact fails",
      good == ("success", end) and late == ("control_broken", end) and again == ("timeout", 199),
      f"{good}, {late}, {again}",
    )
  command.cfg.fixed_level = 0

  # A fall on the success step (the fall is read from the real robot).
  def fall_at(step: int) -> tuple[str, int]:
    robot = env.scene["robot"]
    upright = robot.data.default_root_state.clone()
    upright[:, :3] += env.scene.env_origins

    def tip(k: int, done: torch.Tensor, reward: torch.Tensor) -> None:
      record(k, done, reward)
      if k == step - 1:
        tipped = upright.clone()
        tipped[:, 3:7] = torch.tensor([math.cos(0.7), math.sin(0.7), 0.0, 0.0])  # Rolled 80 degrees.
        robot.write_root_state_to_sim(tipped)
        env.sim.forward()

    paid.clear()
    end = reception(script, on_step=tip)
    return outcome(command), end

  result = fall_at(70)
  check("fall on the success step: a fall", result == ("fall", 70) and "success" not in paid, str(result))
  result = fall_at(33)
  check(
    "fall at the step after the contact: no deceleration credit",
    result == ("fall", 33) and "first_deceleration" not in paid,
    str(result),
  )
  result = fall_at(32)
  check(
    "fall at the contact: no deceleration credit",
    result == ("fall", 32) and "first_deceleration" not in paid,
    str(result),
  )
  script.close()
  env.reset()


##
# Returns.
##


def check_returns(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  """The plan's level-0 trajectories. Gaze and motion costs are doubles (scripted rates); the action
  rate, outcome and approach terms are the real ones."""
  print("returns: discounted, gamma 0.99")
  command.cfg.fixed_level = 0
  manager = env.reward_manager
  # Real motion term, joints far beyond their limits: capped.
  robot = env.scene["robot"]
  joints = robot.data.default_joint_pos + 10.0
  robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
  env.sim.forward()
  motion = manager.get_term_cfg("motion_cost")
  check("the motion cost is capped at 1", bool((motion.func(env, **motion.params) == 1.0).all()))
  check("its weight is -1: at most 1 per s", motion.weight == -1.0)
  env.reset()
  script = Script(env, command)
  rates = {"gaze": 0.0, "motion": 0.0}
  saved = {}
  for name, key in (("gaze", "gaze"), ("motion_cost", "motion")):
    cfg = manager.get_term_cfg(name)
    saved[name] = cfg.func, cfg.params

    def double(env: ManagerBasedRlEnv, key: str = key, scale: float = -1.0 / cfg.weight) -> torch.Tensor:
      return torch.full((env.num_envs,), rates[key] * scale)

    cfg.func, cfg.params = double, {}
  speed = 0.75 * math.sqrt(-math.log(0.75))  # exp(-(s / 0.75)^2) = 0.75: 0.30 per s, as in the table.

  def returns(
    action_raw: float, events: dict[int, dict] | None = None, touch: int = 32, held_speed: float = speed
  ) -> tuple[float, float, str, int]:
    """(return without the potential's -Phi(s0), that offset, outcome, terminal step), env 0."""
    total = {"all": 0.0, "approach": 0.0}
    actions = env.action_manager
    offset = 0.0

    def add(k: int, done: torch.Tensor, reward: torch.Tensor) -> None:
      total["all"] += 0.99**k * float(reward[0])
      total["approach"] += 0.99**k * float(script.term("foot_approach")[0])
      # A constant step of the action: its squared change is action_raw.
      actions.action[:, 0] = (k + 2) * math.sqrt(action_raw)
      actions.prev_action[:, 0] = (k + 1) * math.sqrt(action_raw)

    env_reset = script.start

    def start(x: float = 0.6, y: float = 0.02, speed: float = 1.0) -> None:
      nonlocal offset
      env_reset(x, y, speed)
      offset = -float(command.phi[0])
      actions.action[:, 0] = math.sqrt(action_raw)
      actions.prev_action[:, 0] = 0.0

    script.start = start
    end = reception(script, held=(0.2, 0.0, held_speed), events=events, on_step=add, touch=touch)
    script.start = env_reset
    check(
      f"  approach sums to -Phi(s0) ({outcome(command)})",
      abs(total["approach"] - offset) < 1e-4,
      f"{total['approach']:.5f} vs {offset:.5f}",
    )
    return total["all"] - total["approach"], offset, outcome(command), end

  cap = 150.0
  env.action_manager.action[:, 0] = 1000.0
  env.action_manager.prev_action[:] = 0.0
  check("the action rate penalty is capped at 150", bool((R.action_rate_capped(env) == cap).all()))
  check("its weight is -0.005: at most 0.75 per s", manager.get_term_cfg("action_rate").weight == -0.005)

  results: dict[str, list[float]] = {}
  # Start: measured on the 151-iteration policy with its noise (std 1.06), raw action rate 60 and
  # motion 0.57 per s. Worst: every cap reached, 1.85 per s.
  for regime, action_rate, motion_rate in (("std 1.0", 60.0, 0.57), ("worst", 1000.0, 1.0)):
    worst = regime == "worst"
    costs = {"gaze": 0.1, "motion": motion_rate}
    cases: tuple[tuple[str, dict[str, float], dict[str, Any], tuple[float, float]], ...] = (
      (
        "immediate fall or forbidden contact",
        costs,
        {"events": {0: {"ball": (0.6, 0.02, -1.0), "other": 3.0}}},
        (-5.019, -5.037),
      ),
      ("still until the time-out", costs, {"touch": 999}, (-1.815, -3.340)),
      (
        "contact lifting the ball: unpaid, control broken",
        costs,
        {
          "events": {
            33: {"ball": (0.2, 0.02, -0.5), "lift": (0.009, 0.8)},
            41: {"ball": (0.2, 0.0, 0.2), "lift": (0.04, 0.0)},
          }
        },
        (-1.237, -2.135),
      ),
      ("valid contact, control broken", costs, {"events": {50: {"ball": (0.2, 0.0, 0.9)}}}, (-0.485, -1.383)),
      ("successful reception", costs, {}, (1.811, 0.913)),
    )
    for name, case_costs, kwargs, expected in cases:
      rates.update(case_costs)
      value, _, how, end = returns(action_rate, **kwargs)
      want = expected[1] if worst else expected[0]
      results.setdefault(name, []).append(value)
      check(f"{regime}: {name} = {want:+.3f}", abs(value - want) <= 0.005, f"{value:+.4f} ({how}, step {end})")

  rates.update(gaze=0.0, motion=0.0)
  free, *_ = returns(0.0, touch=999)
  check("waiting at no cost is still negative", free < -0.1, f"{free:+.3f}")
  for i, regime in enumerate(("std 1.0", "worst")):
    order = [results[n][i] for n in results]
    check(
      f"{regime}: fall < still < unpaid < partial < success", all(a < b for a, b in zip(order, order[1:], strict=False))
    )
  for name, (func, params) in saved.items():
    manager.get_term_cfg(name).func, manager.get_term_cfg(name).params = func, params

  # The potential: same start, foot forward and back or still, same discounted sum, also over a
  # partial reset that leaves the other environments running.
  feet = script.robot.data.body_link_pos_w
  rest = feet.clone()
  sums = []
  for moves in (False, True):
    feet[:] = rest
    script.start()
    total = torch.zeros(env.num_envs)
    discount = torch.zeros(env.num_envs)
    offset = -command.phi.clone()
    partial = False
    # Past the time-out of the environment reset at step 100.
    for k in range(301):
      feet[:, :, 0] = rest[:, :, 0] + (0.2 * math.sin(k / 5) if moves else 0.0)
      done, _ = script.step((max(0.6 - 0.002 * k, 0.2), 0.02, -1.0))
      total += 0.99**discount * script.term("foot_approach")
      discount += 1
      if k == 199:
        partial = bool(done[1:].all()) and not bool(done[0])
      if k == 100:  # Reset the first environment only.
        env.reset(env_ids=torch.tensor([0]))
        command._ball_speed_prev[0] = 1.0
        total[0] = 0.0
        discount[0] = 0
        offset[0] = -command.phi[0]
    sums.append((total - offset).abs().max().item())
  check(
    "potential: moving or still foot, the discounted sum is -Phi(s0), partial reset included",
    max(sums) < 1e-4 and partial and bool(done.all()),
    f"max error {max(sums):.1e}",
  )
  feet[:] = rest

  script.close()
  env.reset()


##
# Curriculum.
##


def check_curriculum(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("curriculum")
  started = replace(command.cfg, fixed_level=-1, start_level=2).build(env)
  check("start level restores the curriculum", started.global_level == started.level == 2)
  fixed = replace(command.cfg, fixed_level=1, start_level=2).build(env)
  check("fixed level overrides the curriculum start", fixed.global_level == 2 and fixed.level == 1)
  try:
    replace(command.cfg, start_level=3)
  except ValueError:
    check("out-of-range start level is rejected", True)
  else:
    check("out-of-range start level is rejected", False)
  command.cfg.fixed_level = -1
  command.global_level = 0
  env.reset()
  assert isinstance(env.curriculum_manager, CurriculumManager)
  term = env.curriculum_manager.get_term_cfg("receive_levels").func
  assert isinstance(term, R.receive_curriculum)
  term.episodes = term.successes = term.falls = term.up = term.down = 0
  n = env.num_envs
  ids = torch.arange(n)

  def block(successes: int, falls: int = 0) -> None:
    """One block of n finished episodes of the current level, then their reset."""
    command.done[:] = True
    command.outcome[:] = R.TIMEOUT
    command.outcome[:successes] = R.SUCCESS
    command.fell[:] = False
    command.fell[n - falls :] = True
    term(env, ids, "receive", min_episodes=n, demote_blocks=2)
    env.command_manager.reset(ids)

  block(n)
  check("one good block does not promote", command.global_level == 0)
  block(n)
  check("two good blocks promote", command.global_level == 1 and bool((command.episode_level == 1).all()))
  block(n)
  block(n // 2)
  block(n)
  check("a middling block resets the streak", command.global_level == 1)
  block(n)
  block(n)
  block(n)
  check("top level is the last", command.global_level == 2)
  ranges = env.event_manager.get_term_cfg("ball_friction").params["ranges"]
  check("level 2 randomizes the friction", ranges[2] == (0.014, 0.028), str(ranges))
  block(0)
  block(0)
  check("few successes do not demote", command.global_level == 2)
  block(n, falls=n // 2)
  block(n, falls=n // 2)
  check("many falls demote", command.global_level == 1)
  block(0, falls=n // 2)
  block(0)
  block(0, falls=n // 2)
  check("a block with few falls resets the demotion", command.global_level == 1)
  block(0, falls=n // 2)
  block(0)
  block(0)
  check("level 0 is the first", command.global_level == 0)

  before = term.episodes
  command.done[:] = False
  term(env, ids, "receive", min_episodes=10**6)
  check("interrupted episodes do not count", term.episodes == before)
  command.done[:] = True
  command.episode_level[:] = 1
  term(env, ids, "receive", min_episodes=10**6)
  check("episodes of another level do not count", term.episodes == before)
  command.cfg.fixed_level = 1
  command.global_level = 0
  env.reset()
  check("fixed level: that level, no counting", bool((command.episode_level == 1).all()))
  command.cfg.fixed_level = 0
  env.reset()


##
# The real environment.
##


def check_episode(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("episode: real physics, zero action")
  command.cfg.fixed_level = 0
  env.reset()
  obs = env.observation_manager.compute()
  history = obs["actor"]
  assert isinstance(history, torch.Tensor)
  gravity = history[:, 9:18].view(env.num_envs, 3, 3)  # After base_ang_vel's history.
  check("history padded with the first frame at a reset", bool((gravity == gravity[:, :1]).all()))

  # Partial reset while env 1 is mid-trial.
  for _ in range(20):
    env.step(zeros(env))
  command.touch_step[1], command.valid_touch[1], command.held[1] = 15, True, 3
  step1 = int(command.step[1])
  env.reset(env_ids=torch.tensor([0]))
  check(
    "partial reset: env 0 cleared, env 1 untouched",
    int(command.step[0]) == -1
    and int(command.step[1]) == step1
    and int(command.held[1]) == 3
    and bool(command.valid_touch[1])
    and not bool(command.touched[0]),
  )
  env.reset()

  terminal = None
  finite = True
  for _ in range(220):
    _, reward, terminated, truncated, extras = env.step(zeros(env))
    finite &= bool(torch.isfinite(reward).all())
    if terminated.any():
      i = int(terminated.nonzero()[0])
      terminal = i, float(reward[i]), int(command.step[i]), bool(truncated[i]), extras["log"]
      break
  assert terminal is not None
  i, reward, step, truncated, log = terminal
  check("rewards finite", finite)
  check(
    "terminal reward paid, then the trial is reset (termination, reward, reset)",
    reward < -0.4 and step == -1 and not truncated,
    f"env {i}: reward {reward:+.3f}, step after {step}",
  )
  rates = {k: v for k, v in log.items() if k.startswith("Metrics/receive/") and k.endswith("_rate")}
  check(
    "outcomes logged",
    "Metrics/receive/fall_rate" in rates and "Metrics/receive/success_rate" in rates,
    f"{len(log)} keys",
  )


##
# Evaluation.
##


def load_policy(env: ManagerBasedRlEnv, checkpoint: str, device: str) -> Callable:
  runner = MjlabOnPolicyRunner(
    RslRlVecEnvWrapper(env), asdict(booster_k1_receive_football_ppo_runner_cfg()), None, device
  )
  runner.load(checkpoint, map_location=device)
  policy = runner.get_inference_policy(device=device)
  return lambda obs: policy(TensorDict(obs, batch_size=[env.num_envs]))


def quantiles(values: list[float]) -> dict | None:
  if not values:
    return None
  t = torch.tensor(values, dtype=torch.float64)
  return {"n": len(values), "p50": round(float(t.quantile(0.5)), 4), "p90": round(float(t.quantile(0.9)), 4)}


def evaluate(args: argparse.Namespace) -> None:
  env, command = make_env(args.episodes, args.level, args.seed, args.device, corruption=True, auto_reset=False)
  policy = None if args.agent == "zero" else load_policy(env, args.checkpoint, args.device)
  torch.manual_seed(args.seed)
  obs, _ = env.reset(seed=args.seed)  # The first episodes: the same launches for any policy.
  n = env.num_envs
  first = torch.ones(n, dtype=torch.bool, device=env.device)
  names = list(env.reward_manager.active_terms)
  discounted = torch.zeros(n, len(names), device=env.device)
  records: list[dict] = []
  k = 0
  while first.any():
    with torch.inference_mode():
      action = zeros(env) if policy is None else policy(obs)
    obs, _, terminated, truncated, _ = env.step(action.clone())
    scaled = env.reward_manager._step_reward * env.step_dt
    discounted[first] += R.GAMMA**k * scaled[first]
    k += 1
    done = (terminated | truncated).nonzero().flatten()
    for i in done[first[done]].tolist():
      records.append(episode_record(env, command, i, dict(zip(names, discounted[i].tolist(), strict=True))))
      first[i] = False
    if len(done):
      obs, _ = env.reset(env_ids=done)
  summary = summarize(records)
  summary["run"] = {
    "level": args.level,
    "seed": args.seed,
    "episodes": n,
    "agent": args.agent,
    "checkpoint": args.checkpoint,
  }
  name = "zero" if args.agent == "zero" else f"{Path(args.checkpoint).parent.name}_{Path(args.checkpoint).stem}"
  out = Path(args.out or f"logs/receiving/eval_{name}_level{args.level}_seed{args.seed}.json")
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(summary, indent=1))
  print(json.dumps({k: summary[k] for k in ("run", "outcomes", "rates")}, indent=1))
  print(f"written: {out}")


def episode_record(env: ManagerBasedRlEnv, command: R.ReceiveCommand, i: int, returns: dict[str, float]) -> dict:
  touched, seen = bool(command.touched[i]), int(command.first_seen_step[i]) >= 0
  steps = int(command.step[i]) + 1
  tracked = float(command.tracked_steps[i])
  judged = bool(command.judged[i])
  return {
    "outcome": R.OUTCOMES[int(command.outcome[i]) - 1],
    "level": int(command.episode_level[i]),
    "side": "left" if float(command.lateral[i]) >= 0 else "right",
    "abs_angle_deg": math.degrees(abs(float(command.launch_angle[i]))),
    "speed": float(command.launch_speed[i]),
    "touched": touched,
    "valid": bool(command.valid_touch[i]),
    "second_touch": bool(command.second_touch[i]),
    "s_in": float(command.s_in[i]) if touched else None,
    "s_out": float(command.s_out[i]) if judged else None,
    "damped_fraction": 1 - float(command.s_out[i]) / max(float(command.s_in[i]), 1e-6) if judged else None,
    "left_foot": int(command.touch_foot[i]) == command.left_column if touched else None,
    "lateral_face": float(command.lateral_face[i]) >= R.LATERAL_FACE if touched else None,
    "touch_time_s": (int(command.touch_step[i]) + 1) * env.step_dt if touched else None,
    "foot_approach_m": float(command.foot_distance_start[i] - command.foot_distance_touch[i]) if touched else None,
    "foot_travel_m": float(command.foot_travel[i]),
    "window_held_s": float(command.held[i]) * env.step_dt if int(command.held[i]) else None,
    "break_step": int(command.break_step[i]) if bool(command.broken[i]) else None,
    "breaks": [b for b, v in zip(R.BREAKS, command.break_reasons[i].tolist(), strict=True) if v],
    "drift_max_m": float(command.ball_drift_max[i]) if bool(command.valid_touch[i]) else None,
    "zone_distance_m": float(command.zone_distance[i]) if bool(command.valid_touch[i]) else None,
    "seen": seen,
    "seen_before_touch": float(command.visible_pre_steps[i]) > 0,
    "first_seen_s": (int(command.first_seen_step[i]) + 1) * env.step_dt if seen else None,
    "age_at_touch_s": float(command.age_at_touch[i]) if touched and seen else None,
    "filter_pos_err_m": float(command.pos_err_sum[i]) / tracked if tracked else None,
    "filter_vel_err_mps": float(command.vel_err_sum[i]) / tracked if tracked else None,
    "head_at_limit_rate": float(command.head_limit_steps[i]) / max(float(command.vision_steps[i]), 1),
    "steps": steps,
    "cost_per_s": -sum(returns[t] for t in ("gaze", "action_rate", "motion_cost")) / (steps * env.step_dt),
    "cost_capped_rate": float(command.cost_capped_steps[i]) / max(float(command.cost_steps[i]), 1),
    "return": sum(returns.values()),
    "return_terms": returns,
  }


def summarize(records: list[dict]) -> dict:
  def rates(rows: list[dict]) -> dict:
    n = len(rows)
    return {
      "episodes": n,
      "success": sum(r["outcome"] == "success" for r in rows),
      "fall": sum(r["outcome"] == "fall" for r in rows),
      "no_contact": sum(not r["touched"] for r in rows),
      "valid_first_touch": sum(r["valid"] for r in rows),
      "second_touch": sum(r["second_touch"] for r in rows),
    }

  def tertiles(key: str) -> dict:
    ordered = sorted(records, key=lambda r: r[key])
    cut = len(ordered) // 3
    parts = (ordered[:cut], ordered[cut : len(ordered) - cut], ordered[len(ordered) - cut :])
    return {f"{p[0][key]:.2f}..{p[-1][key]:.2f}": rates(p) for p in parts if p}

  keys = [k for k, v in records[0].items() if k not in ("level", "return_terms", "steps")]
  numeric = [k for k in keys if any(isinstance(r[k], float) for r in records)]
  booleans = [k for k in keys if any(isinstance(r[k], bool) for r in records)]
  outcomes = {o: sum(r["outcome"] == o for r in records) for o in R.OUTCOMES}
  broken = [r for r in records if r["break_step"] is not None]
  by_outcome = {}
  for name, count in outcomes.items():
    rows = [r for r in records if r["outcome"] == name]
    if count:
      terms = {t: round(sum(r["return_terms"][t] for r in rows) / count, 4) for t in rows[0]["return_terms"]}
      by_outcome[name] = {"n": count, "return": quantiles([r["return"] for r in rows]), "mean_terms": terms}
  return {
    "outcomes": outcomes,
    "rates": rates(records),
    "quantiles": {k: quantiles([r[k] for r in records if r[k] is not None]) for k in numeric},
    "counts": {
      k: {"true": sum(r[k] is True for r in records), "of": sum(r[k] is not None for r in records)} for k in booleans
    },
    "breaks": {"of": len(broken), **{b: sum(b in r["breaks"] for r in broken) for b in R.BREAKS}},
    "by_side": {s: rates([r for r in records if r["side"] == s]) for s in ("left", "right")},
    "by_angle_deg": tertiles("abs_angle_deg"),
    "by_speed": tertiles("speed"),
    "returns_by_outcome": by_outcome,
  }


##


def check_launcher(env: ManagerBasedRlEnv, command: R.ReceiveCommand) -> None:
  print("launcher: resuming a source run from a pinned iteration")
  path = Path(__file__).resolve().parents[1] / "scripts" / "modal_receiving.py"
  spec = importlib.util.spec_from_file_location("modal_receiving", path)
  assert spec and spec.loader
  launcher = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(launcher)
  with tempfile.TemporaryDirectory() as temp:
    source, own, evals = Path(temp) / "source", Path(temp) / "own", Path(temp) / "eval"

    def checkpoint(root: Path, step: int, level: int) -> Path:
      file = root / "a1" / "checkpoints" / "run" / f"model_{step}.pt"
      file.parent.mkdir(parents=True, exist_ok=True)
      with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("data", "x")
      file.with_suffix(".level").write_text(str(level))
      return file

    for step, level in ((1500, 1), (2100, 1), (2150, 1), (2200, 2), (3000, 2)):
      checkpoint(source, step, level)
    old = launcher.source_checkpoints(source, 2150)
    check("nothing past the pinned iteration", sorted(old) == [1500, 2100, 2150], str(sorted(old)))
    check("with its own level", launcher.checkpoint_level(old[2150]) == 1)
    check("between two checkpoints: the one before", max(launcher.source_checkpoints(source, 2199)) == 2150)
    check("without a pin: the latest", max(launcher.source_checkpoints(source)) == 3000)
    names = [f"/r/artifacts/s17/a1/checkpoints/run/model_{step}.pt" for step in (2100, 2150, 2200)]
    check(
      "the launch reports the same iteration",
      launcher.resume_iteration(names, 2160) == 2150
      and launcher.resume_iteration(names) == 2200
      and launcher.resume_iteration(names, 100) is None,
    )
    # A preemption of the new run: its own checkpoints come after the pinned one.
    for step in (2150, 2200):
      checkpoint(own, step, 2)
    merged = old | launcher.read_checkpoints(own)
    check(
      "a preempted new run resumes its own checkpoints",
      max(merged) == 2200 and own in merged[2200].parents and own in merged[2150].parents,
    )
    evals.mkdir()
    for name in ("None_0", "1500_0", "1500_2", "3000_0", "3000_2"):
      (evals / f"{name}.json").write_text("{}")
    kept = [file.stem for file in launcher.source_evaluations(evals, 2150)]
    check("no evaluation past the pin is imported", kept == ["1500_0", "1500_2", "None_0"], str(kept))
    check("without a pin: all of them", len(launcher.source_evaluations(evals)) == 5)


CHECKS = {
  "launcher": check_launcher,
  "wiring": check_wiring,
  "launch": check_launch,
  "vision": check_vision,
  "rules": check_rules,
  "returns": check_returns,
  "curriculum": check_curriculum,
  "episode": check_episode,
}


def main() -> None:
  parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
  parser.add_argument("--only", nargs="+", choices=list(CHECKS), help="run these checks only")
  parser.add_argument("--eval", action="store_true", help="evaluate a policy instead of checking")
  parser.add_argument("--level", type=int, default=0, choices=(0, 1, 2))
  parser.add_argument("--seed", type=int, default=701)
  parser.add_argument("--episodes", type=int, default=512)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--checkpoint", help="model_*.pt of a reception run")
  parser.add_argument("--agent", choices=("trained", "zero"), default="trained")
  parser.add_argument("--out", help="JSON summary path")
  args = parser.parse_args()
  if args.eval:
    if args.agent == "trained" and not args.checkpoint:
      parser.error("--eval needs --checkpoint (or --agent zero)")
    evaluate(args)
    return
  env, command = make_env(8)
  for name in args.only or CHECKS:
    CHECKS[name](env, command)
  env.close()
  if FAILURES:
    print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
    sys.exit(1)
  print("\nall checks passed")


if __name__ == "__main__":
  main()
