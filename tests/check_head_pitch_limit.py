"""Check the experimental head-pitch limiter of PlayFootball-Flat-K1 on CPU (mdp/actions.py).

  registry   PlayFootball-Flat-K1 has it off, PlayFootball-Flat-K1-PitchLimit on (0.2 rad, 2 rad/s),
             in their training and play configurations
  default    off, the task steps exactly as with mjlab's plain JointPositionAction and without the
             head-pitch reward and metrics (same seeded actions: same joint targets, joint positions,
             observed last action and rewards, bit for bit); the windup cost is 0
  limiter    on, random pitch actions far beyond the joint range, 1 s episodes (auto-resets, the
             robot also falls) and two hand resets of two environments (env.reset(env_ids)): at every
             step, the applied target is inside the bounds, moves at most rate * step_dt from the
             last one, restarts from the measured pitch after a reset without touching the other
             environments, matches the recurrence computed here, and is what last_action and
             action_rate see; the policy's tensor, the yaw and the other joints are left alone
  windup     on: the cost is the squared excess of the policy's target beyond the bounds, and the
             head-pitch metrics (Episode_Metrics/head_pitch_*) are logged at resets, in [0, 1] for shares

  uv run python tests/check_head_pitch_limit.py               # about 1 min
Exits 1 if a check fails.
"""

import dataclasses
import sys

import mjlab  # noqa: F401  (before any humanoid_rl asset module: see humanoid_rl/__init__.py)
import torch

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
  print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
  if not ok:
    FAILURES.append(name)


def make_env(n: int, head_pitch_limit: bool, plain: bool = False, episode_length_s: float | None = None):
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs.mdp.actions import JointPositionActionCfg

  from humanoid_rl.tasks.play_football.config.k1.env_cfgs import booster_k1_play_football_env_cfg

  cfg = booster_k1_play_football_env_cfg(head_pitch_limit=head_pitch_limit)
  cfg.scene.num_envs = n
  if episode_length_s is not None:
    cfg.episode_length_s = episode_length_s
  if plain:  # mjlab's own term, same fields.
    action = cfg.actions["joint_pos"]
    fields = {f.name: getattr(action, f.name) for f in dataclasses.fields(JointPositionActionCfg) if f.init}
    cfg.actions["joint_pos"] = JointPositionActionCfg(**fields)
    del cfg.rewards["head_pitch_windup"]
    cfg.metrics = {}
  return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def check_registry() -> None:
  print("registry")
  from mjlab.tasks.registry import load_env_cfg

  import humanoid_rl.tasks  # noqa: F401
  from humanoid_rl.tasks.play_football.mdp import HeadPitchLimitedJointPositionActionCfg

  for task, on in (("PlayFootball-Flat-K1", False), ("PlayFootball-Flat-K1-PitchLimit", True)):
    for play in (False, True):
      a = load_env_cfg(task, play=play).actions["joint_pos"]
      assert isinstance(a, HeadPitchLimitedJointPositionActionCfg)
      got = (a.head_pitch_limit, a.head_pitch_joint, a.head_pitch_margin, a.head_pitch_rate)
      check(f"{task} play={play}", got == (on, "aahead_pitch_joint", 0.2, 2.0), str(got))


def check_default() -> None:
  print("default: limiter off vs mjlab's JointPositionAction, 4 environments, 60 steps")
  runs = []
  for plain in (False, True):
    torch.manual_seed(0)
    env = make_env(4, head_pitch_limit=False, plain=plain)
    env.reset()
    gen = torch.Generator().manual_seed(1)
    robot = env.scene["robot"]
    trace = []
    windup_zero = True
    for _ in range(60):
      action = 3.0 * torch.randn(4, env.action_manager.total_action_dim, generator=gen)
      _, reward, *_ = env.step(action)
      trace.append(
        (
          robot.data.joint_pos_target.clone(),
          robot.data.joint_pos.clone(),
          env.action_manager.action.clone(),
          reward.clone(),
        )
      )
      if not plain:
        windup_zero &= bool((env.reward_manager._step_reward[:, windup_index(env)] == 0).all())  # noqa: SLF001
    runs.append(trace)
    env.close()
  same = all(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)) for a, b in zip(*runs, strict=True))
  check("bit-identical targets, joint positions, last action and rewards", same)
  check("windup cost is 0 with the limiter off", windup_zero)


def windup_index(env) -> int:
  return env.reward_manager.active_terms.index("head_pitch_windup")


def check_windup() -> None:
  n, steps = 6, 120
  print(f"windup and metrics, limiter on: {n} environments, 1 s episodes, {steps} steps")
  from humanoid_rl.tasks.play_football import mdp

  torch.manual_seed(0)
  env = make_env(n, head_pitch_limit=True, episode_length_s=1.0)
  env.reset()
  robot = env.scene["robot"]
  term = env.action_manager.get_term("joint_pos")
  pi = list(term.target_names).index("aahead_pitch_joint")  # type: ignore[attr-defined]
  jid = robot.joint_names.index("aahead_pitch_joint")
  scale = float(term._scale[0, pi])  # type: ignore[attr-defined]  # noqa: SLF001
  default = robot.data.default_joint_pos[:, jid]
  joint_lo, joint_hi = (float(v) for v in robot.data.joint_pos_limits[0, jid])
  lo, hi = joint_lo + 0.2, joint_hi - 0.2
  weight = env.reward_manager.get_term_cfg("head_pitch_windup").weight
  gen = torch.Generator().manual_seed(3)
  cost_ok, some_excess, keys, shares_ok = True, 0, set(), True
  for _ in range(steps):
    action = torch.zeros(n, env.action_manager.total_action_dim)
    action[:, pi] = 6.0 * torch.randn(n, generator=gen)
    wish = default + scale * action[:, pi]
    excess = wish - wish.clamp(lo, hi)
    _, _, _, _, extras = env.step(action)
    live = env.episode_length_buf > 0
    cost = env.reward_manager._step_reward[:, windup_index(env)]  # noqa: SLF001  (weight * value, per second)
    cost_ok &= bool(torch.allclose(cost[live], weight * excess[live] ** 2, atol=1e-5))
    cost_ok &= bool(torch.allclose(mdp.head_pitch_excess_abs(env)[live], excess.abs()[live], atol=1e-5))
    some_excess += int((excess[live] != 0).sum())
    for k, v in extras["log"].items():
      if k.startswith("Episode_Metrics/head_pitch_"):
        keys.add(k)
        if not k.endswith("excess_abs"):
          shares_ok &= 0.0 <= float(v) <= 1.0
  check("windup cost = weight * excess^2", cost_ok, f"weight {weight}, {some_excess} steps with an excess")
  expected = {f"Episode_Metrics/head_pitch_{m}" for m in ("at_stop", "target_clamped", "excess_abs")}
  check(
    "head-pitch metrics logged at resets, shares in [0, 1]", keys == expected and shares_ok, ", ".join(sorted(keys))
  )
  env.close()


def check_limiter() -> None:
  n, steps = 6, 160
  print(f"limiter on: {n} environments, 1 s episodes, {steps} steps, hand resets of envs 1, 4 at steps 30 and 75")
  from mjlab.envs import mdp

  torch.manual_seed(0)
  env = make_env(n, head_pitch_limit=True, episode_length_s=1.0)
  env.reset()
  robot = env.scene["robot"]
  term = env.action_manager.get_term("joint_pos")
  names = list(term.target_names)  # type: ignore[attr-defined]
  pi, yi = names.index("aahead_pitch_joint"), names.index("aahead_yaw_joint")
  jid = robot.joint_names.index("aahead_pitch_joint")
  scale = float(term._scale[0, pi])  # type: ignore[attr-defined]  # noqa: SLF001
  default = robot.data.default_joint_pos[:, jid]
  joint_lo, joint_hi = (float(v) for v in robot.data.joint_pos_limits[0, jid])
  lo, hi = joint_lo + 0.2, joint_hi - 0.2
  max_step = 2.0 * env.step_dt
  print(f"  joint range [{joint_lo:.3f}, {joint_hi:.3f}] rad, bounds [{lo:.3f}, {hi:.3f}], {max_step:.3f} rad per step")
  eps = 1e-5

  gen = torch.Generator().manual_seed(2)
  expected_last = torch.zeros(n)
  stats = dict(inside=True, rate=True, fresh_start=True, recurrence=True, observed=True, others=True, untouched=True)
  fresh_count = 0
  rate_active = 0
  max_delta = 0.0
  partial_ok = True
  for step in range(steps):
    if step in (30, 75):
      before = expected_last.clone()
      env.reset(env_ids=torch.tensor([1, 4]))
      fresh_flags = env.episode_length_buf == 0
      partial_ok &= bool(fresh_flags[[1, 4]].all()) and not bool(fresh_flags[[0, 2, 3, 5]].any())
    fresh = env.episode_length_buf == 0
    measured = robot.data.joint_pos[:, jid].clone()
    # Big alternating swings past both stops, plus noise; other joints random.
    action = 1.5 * torch.randn(n, env.action_manager.total_action_dim, generator=gen)
    action[:, pi] = (8.0 if (step // 10) % 2 else -8.0) + torch.randn(n, generator=gen)
    policy_action = action.clone()

    expected_last = torch.where(fresh, measured.clamp(lo, hi), expected_last)
    wish = default + scale * action[:, pi]
    expected = torch.minimum(torch.maximum(wish.clamp(lo, hi), expected_last - max_step), expected_last + max_step)
    prev_applied = expected_last.clone()

    env.step(action)

    # Environments reset inside this step: mjlab zeroes their action history (last_action) on reset.
    live = env.episode_length_buf > 0
    applied = term._processed_actions[:, pi]  # type: ignore[attr-defined]  # noqa: SLF001
    sent = robot.data.joint_pos_target[:, jid]
    delta = (applied - prev_applied).abs()
    stats["inside"] &= bool(((applied >= lo - eps) & (applied <= hi + eps)).all())
    stats["rate"] &= bool((delta <= max_step + eps).all())
    # After a reset, the first applied target is within one step of the measured (clamped) pitch.
    if fresh.any():
      fresh_count += int(fresh.sum())
      stats["fresh_start"] &= bool(((applied - measured.clamp(lo, hi)).abs()[fresh] <= max_step + eps).all())
    stats["recurrence"] &= bool(torch.allclose(applied, expected, atol=eps))
    stats["recurrence"] &= bool(torch.allclose(sent[live], applied[live], atol=eps))
    # last_action (observation) and the action history see the applied action.
    raw_applied = (applied - default) / scale
    observed = mdp.last_action(env)
    stats["observed"] &= bool(torch.allclose(observed[live, pi], raw_applied[live], atol=eps))
    stats["observed"] &= bool(torch.allclose(term.raw_action[live, pi], raw_applied[live], atol=eps))  # type: ignore[attr-defined]
    stats["observed"] &= bool((observed[~live] == 0).all())
    others = [i for i in range(action.shape[1]) if i != pi]
    stats["others"] &= bool(torch.equal(observed[live][:, others], action[live][:, others]))
    stats["others"] &= bool(torch.equal(term.raw_action[live, yi], action[live, yi]))  # type: ignore[attr-defined]
    stats["untouched"] &= bool(torch.equal(action, policy_action))
    rate_active += int((delta >= max_step - eps).sum())
    max_delta = max(max_delta, float(delta.max()))
    if step in (30, 75):
      keep = torch.tensor([0, 2, 3, 5])
      # The others continued from their own last target (no restart from their measured pitch).
      partial_ok &= bool(((applied[keep] - before[keep]).abs() <= max_step + eps).all())
    expected_last = applied.clone()

  check("hand reset marks only envs 1 and 4, others continue", partial_ok)
  check("applied target inside [lo + 0.2, hi - 0.2]", stats["inside"])
  check(
    "applied target rate <= 2 rad/s",
    stats["rate"],
    f"max {max_delta / env.step_dt:.3f} rad/s, at the limit {rate_active} times",
  )
  check("restart from the measured pitch after a reset", stats["fresh_start"], f"{fresh_count} restarts")
  check("matches the clamp-then-rate recurrence, and is the joint target sent", stats["recurrence"])
  check("last_action and raw_action show the applied pitch (zero just after a reset)", stats["observed"])
  check("yaw and the other joints are the policy's", stats["others"])
  check("the policy's action tensor is not modified", stats["untouched"])
  check("auto-resets occurred (1 s episodes or falls)", fresh_count > 4, f"{fresh_count} restarts incl. 4 by hand")
  env.close()


def main() -> None:
  check_registry()
  check_default()
  check_limiter()
  check_windup()
  if FAILURES:
    print(f"FAILED: {', '.join(FAILURES)}")
    sys.exit(1)
  print("all checks passed")


if __name__ == "__main__":
  main()
