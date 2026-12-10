"""Widen a play-football checkpoint to the current observations, to train on from it (warm start).

The actor's ball observation went from the noisy ball position (ball_pos, 3 per history step)
to the Kalman estimate (ball_estimate: position then velocity, 6 per history step), so the
actor's first layer takes more inputs. This copies every weight, gives the position part of
ball_estimate the old ball_pos weights, and zero weights to the velocity: the widened policy
acts exactly as the old one did on the same ball position, and learns to use the velocity.

Also widened: the actor's observation normalizer (mean 0, variance 1 for the new inputs; its
running count is that of the whole training, so these will barely move: 1 m/s is a fair scale
for a ball velocity). The optimizer moments are dropped (their shapes changed); its learning
rate, the iteration and the environment step counter (curricula by step) are kept.

  uv run python -m humanoid_rl.tasks.play_football.widen_checkpoint \\
    logs/rsl_rl/k1_play_football/run_2/model_1500.pt logs/rsl_rl/k1_play_football/warm_start
  uv run train PlayFootball-Flat-K1 --env.scene.num-envs 4096 \\
    --agent.resume True --agent.load-run warm_start
"""

import argparse
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import humanoid_rl.tasks  # noqa: F401  (registers the task)

TASK = "PlayFootball-Flat-K1"
SOURCES = {"ball_estimate": "ball_pos"}
"""New actor term -> the old term its first features come from. Other terms are unchanged."""
OLD_DIMS = {"ball_pos": 3}
"""Per history step size of the old terms in SOURCES."""

Layout = list[tuple[str, int]]
"""(term, size per history step), in input order."""


def current_layouts() -> tuple[dict[str, Layout], int]:
  """Actor and critic layouts of the task as it is now, and the history length."""
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  manager = env.observation_manager
  history = cfg.observations["actor"].history_length
  assert history, "the actor group sets its history length"
  assert cfg.observations["critic"].history_length == history
  layouts: dict[str, Layout] = {}
  for group in ("actor", "critic"):
    dims = [math.prod(d) // history for d in manager.group_obs_term_dim[group]]
    layouts[group] = list(zip(manager.active_terms[group], dims, strict=True))
  env.close()
  return layouts, history


def column_map(new: Layout, old: Layout, history: int) -> torch.Tensor:
  """For each new input, the old input it takes, or -1 for a new one. Inputs are laid out term
  by term, each as history steps (oldest first) of its features."""
  old_start, offset = {}, 0
  for name, dim in old:
    old_start[name] = offset
    offset += dim * history
  old_dims = dict(old)
  columns = []
  for name, dim in new:
    source = SOURCES.get(name, name)
    source_dim = old_dims.get(source, 0)
    for step in range(history):
      for feature in range(dim):
        known = feature < source_dim
        columns.append(old_start[source] + step * source_dim + feature if known else -1)
  return torch.tensor(columns)


def widen(values: torch.Tensor, columns: torch.Tensor, fill: float) -> torch.Tensor:
  """values[..., old inputs] -> [..., new inputs], fill where the input is new."""
  out = torch.full((*values.shape[:-1], len(columns)), fill, dtype=values.dtype)
  known = columns >= 0
  out[..., known] = values[..., columns[known]]
  return out


def widen_model(state: dict, new: Layout, old: Layout, history: int) -> dict:
  old_inputs = state["mlp.0.weight"].shape[1]
  expected = sum(d for _, d in old) * history
  assert old_inputs == expected, f"checkpoint has {old_inputs} inputs, old layout {expected}"
  columns = column_map(new, old, history)
  state = dict(state)
  state["mlp.0.weight"] = widen(state["mlp.0.weight"], columns, 0.0)
  state["obs_normalizer._mean"] = widen(state["obs_normalizer._mean"], columns, 0.0)
  state["obs_normalizer._var"] = widen(state["obs_normalizer._var"], columns, 1.0)
  state["obs_normalizer._std"] = widen(state["obs_normalizer._std"], columns, 1.0)
  return state


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("run_dir", type=Path, help="new run directory, for --agent.load-run")
  parser.add_argument("--min-std", type=float, default=0.0, help="raise the action std to at least this")
  args = parser.parse_args()

  layouts, history = current_layouts()
  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  for group in ("actor", "critic"):
    new = layouts[group]
    old = [(SOURCES.get(name, name), OLD_DIMS.get(SOURCES.get(name, name), dim)) for name, dim in new]
    key = f"{group}_state_dict"
    checkpoint[key] = widen_model(checkpoint[key], new, old, history)
    print(f"{group}: {sum(d for _, d in old) * history} -> {sum(d for _, d in new) * history} inputs")

  if args.min_std > 0.0:
    log_std = checkpoint["actor_state_dict"]["distribution.log_std_param"]
    checkpoint["actor_state_dict"]["distribution.log_std_param"] = log_std.clamp(min=math.log(args.min_std))
  print("action std:", checkpoint["actor_state_dict"]["distribution.log_std_param"].exp().numpy().round(2))
  checkpoint["optimizer_state_dict"]["state"] = {}

  args.run_dir.mkdir(parents=True, exist_ok=False)
  out = args.run_dir / f"model_{checkpoint['iter']}.pt"
  torch.save(checkpoint, out)
  print(f"saved {out}")


if __name__ == "__main__":
  main()
