"""Extract presentation curves from a local Trackio snapshot."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean

KICK_LEVEL = "Curriculum/kick_levels/level"
GOALS = "Metrics/kick/goal_scored"
FALL = "Episode_Termination/fell_over"
LOW_BASE = "Episode_Termination/base_too_low"
TIMEOUT = "Episode_Termination/time_out"
RECEIVE_LEVEL = "Curriculum/receive_levels/level"
ACTION_STD = "Policy/mean_std"


def read_run(database, name, first=None, last=None):
  rows = database.execute(
    "SELECT run_id, step, metrics FROM metrics WHERE run_name = ? ORDER BY step",
    (name,),
  ).fetchall()
  if not rows or len({row[0] for row in rows}) != 1:
    raise ValueError(f"{name}: expected one source run")
  points = [(step, json.loads(metrics)) for _, step, metrics in rows]
  steps = [step for step, _ in points]
  if steps != list(range(steps[0], steps[-1] + 1)):
    raise ValueError(f"{name}: missing or duplicate steps in source")
  if first is not None and steps[0] != first:
    raise ValueError(f"{name}: expected first step {first}, got {steps[0]}")
  if last is not None and steps[-1] != last:
    raise ValueError(f"{name}: expected last step {last}, got {steps[-1]}")
  return points


def percentage(values):
  return round(100 * mean(values), 2)


def pitch(database):
  runs = []
  for seed in (42, 43):
    names = {
      "reference": f"reference_seed{seed}_1500it",
      "limiteur": f"pitchlimit_c02r2_1500it_seed{seed}",
    }
    for condition, name in names.items():
      points = read_run(database, name, first=0, last=1499)
      final = [metrics for _, metrics in points[-100:]]
      if any(abs(metrics[KICK_LEVEL] - 2) > 1e-5 for metrics in final):
        raise ValueError(f"{name}: unexpected level in the final window")
      falls = sum(metrics[FALL] + metrics[LOW_BASE] for metrics in final)
      endings = falls + sum(metrics[TIMEOUT] for metrics in final)
      runs.append(
        {
          "seed": seed,
          "condition": condition,
          "run": name,
          "buts": percentage(metrics[GOALS] for metrics in final),
          "chutes": round(100 * falls / endings, 2),
        }
      )
  return runs


def level_changes(points, key):
  changes = []
  for step, metrics in points:
    value = metrics.get(key)
    level = None if value is None else round(value, 3)
    if not changes or changes[-1][1] != level:
      changes.append([step, level])
  return changes


def shooting(database):
  runs = []
  for seed in (42, 43):
    name = f"playfootball_pitchlimit_c02r2_4000it_seed{seed}"
    points = read_run(database, name, first=0, last=3999)
    runs.append(
      {
        "seed": seed,
        "run": name,
        "fin": points[-1][0],
        "niveau": level_changes(points, KICK_LEVEL),
      }
    )
  return runs


def receiving(database):
  # Freeze at the evaluation checkpoint and let the replayed run own the
  # original iteration numbers from 1000 onwards.
  runs = []
  for seed in (17, 29):
    for date, phase, first in (
      ("105021", "initial", None),
      ("131433", "corrigé", 0),
      ("135224", "reprise", 1000),
    ):
      name = f"receive-full-20261223-{date}_s{seed}"
      last = 999 if phase == "corrigé" else 1500
      points = [(step, metrics) for step, metrics in read_run(database, name, first=first) if step <= last]
      std = [
        [step, round(metrics[ACTION_STD], 4)]
        for step, metrics in points
        if ACTION_STD in metrics and (step % 10 == 0 or step in (points[0][0], points[-1][0]))
      ]
      runs.append(
        {
          "seed": seed,
          "phase": phase,
          "run": name,
          "fin": points[-1][0],
          "bruit": std,
          "niveau": level_changes(points, RECEIVE_LEVEL),
        }
      )
  return runs


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("snapshot", type=Path)
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  source = f"{args.snapshot.resolve().as_uri()}?mode=ro"
  with closing(sqlite3.connect(source, uri=True)) as database:
    data = {
      "limiteur": pitch(database),
      "tir": shooting(database),
      "reception": receiving(database),
    }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(
    json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
    encoding="utf-8",
  )


if __name__ == "__main__":
  main()
