"""Launch and follow ReceiveFootball-Flat-K1 on Modal. See logs/modal/LAUNCH.md."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zipfile
from contextlib import suppress
from pathlib import Path

REPO = Path("/opt/receiving")
MOUNT = Path("/receiving")
TASK = "ReceiveFootball-Flat-K1"
VOLUME = "humanoid-receiving"
RATES = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553, "A100": 0.000608}
PHASES = {"smoke": (151, 1500), "pilot": (1200, 4200), "full": (6000, 18000)}
ATTEMPTS = 2
FULL_ATTEMPTS = 25
STARTUP_CLEANUP = 125
LEASE = 240
# At most two physical cores and 8 GiB per function, including subprocesses.
HOST_RATE = 2 * 0.0000131 + 8 * 0.00000222


def git(*args):
  return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[1]), *args])


def plan(args, commit):
  iterations = args.iterations if args.iterations is not None else PHASES[args.phase][0]
  seeds = sorted(int(seed) for seed in args.seeds.split(","))
  timeout = PHASES[args.phase][1]
  if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
    raise ValueError("Provide unique, nonnegative seeds.")
  if args.envs < 1 or iterations < 1:
    raise ValueError("Environments and iterations must be positive.")
  if args.phase == "full" and not args.allow_full:
    raise ValueError("Full requires --allow-full.")
  attempts = FULL_ATTEMPTS if args.phase == "full" else ATTEMPTS
  budget = timeout if args.phase == "full" else attempts * (timeout + STARTUP_CLEANUP)
  ceiling = len(seeds) * budget * (RATES[args.gpu] + HOST_RATE)
  if args.phase == "pilot" and (iterations > 1200 or ceiling > 9):
    raise ValueError(f"Pilot exceeds its compute allocation (US${ceiling:.2f} or >1200 iterations).")
  return dict(
    commit=commit,
    phase=args.phase,
    seeds=seeds,
    envs=args.envs,
    iterations=iterations,
    gpu=args.gpu,
    timeout=timeout,
    budget=budget,
    attempts=attempts,
    from_run=args.from_run,
    from_iteration=args.from_iteration,
    ceiling=round(ceiling, 2),
  )


def training(cfg, seed, name, log_root, checkpoint=None, level=0):
  loaded = checkpoint_index(checkpoint) if checkpoint else 0
  cmd = [
    "uv",
    "run",
    "--no-sync",
    "train",
    TASK,
    "--gpu-ids",
    "[0]",
    "--env.scene.num-envs",
    str(cfg["envs"]),
    "--agent.seed",
    str(seed),
    "--agent.max-iterations",
    str(cfg["iterations"] - loaded),
    "--agent.run-name",
    name,
    "--agent.save-interval",
    "50",
    "--agent.logger",
    "wandb",
    "--agent.upload-model",
    "False",
    "--agent.wandb-project",
    "humanoid-rl",
    "--log-root",
    str(log_root),
  ]
  if cfg["phase"] != "full":
    cmd.extend(("--env.commands.receive.fixed-level", "0"))
  if checkpoint:
    cmd.extend(("--env.commands.receive.start-level", str(level)))
    cmd.extend(
      (
        "--agent.resume",
        "True",
        "--agent.load-run",
        "^" + re.escape(checkpoint.parent.name) + "$",
        "--agent.load-checkpoint",
        "^" + re.escape(checkpoint.name) + "$",
      )
    )
  return cmd


def evaluation(out, level, checkpoint):
  cmd = [
    "uv",
    "run",
    "--no-sync",
    "python",
    "tests/check_receiving.py",
    "--eval",
    "--level",
    str(level),
    "--seed",
    "701",
    "--episodes",
    "512",
    "--device",
    "cuda:0",
    "--out",
    str(out),
  ]
  cmd.extend(("--checkpoint", str(checkpoint)) if checkpoint else ("--agent", "zero"))
  return cmd


def checkpoint_index(path):
  return int(path.stem.removeprefix("model_"))


def publish(source, target, checkpoint=False):
  """Publish a snapshot by rename. Only complete PyTorch ZIP checkpoints are eligible."""
  target.parent.mkdir(parents=True, exist_ok=True)
  partial = target.with_name("." + target.name + ".partial")
  try:
    with source.open("rb") as stream, partial.open("wb") as out:
      # Capture a bounded prefix even while W&B or the log is growing.
      remaining = os.fstat(stream.fileno()).st_size
      while remaining:
        block = stream.read(min(remaining, 1024 * 1024))
        if not block:
          return
        out.write(block)
        remaining -= len(block)
    if checkpoint:
      try:
        with zipfile.ZipFile(partial) as archive:
          if archive.testzip() is not None:
            return
      except (zipfile.BadZipFile, EOFError):
        return
    partial.replace(target)
  finally:
    partial.unlink(missing_ok=True)


def milestones(cfg, seed):
  final = cfg["iterations"] - 1
  if cfg["phase"] == "full":
    steps = sorted({final, *(step for step in (1500, 3000, 4500) if step < final)})
    return [(step, level) for step in steps for level in range(3)]
  steps = [400, 800] if cfg["phase"] == "pilot" else [100]
  result = [(step, 0) for step in sorted({final, *(step for step in steps if step < final)})]
  if cfg["phase"] == "pilot" and seed == cfg["seeds"][0]:
    result.insert(0, (None, 0))
  return result


def stop_process(process):
  if process is not None and process.poll() is None:
    with suppress(ProcessLookupError):
      os.killpg(process.pid, signal.SIGTERM)
    try:
      process.wait(timeout=8)
    except subprocess.TimeoutExpired:
      with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
      process.wait()


class Preempted(InterruptedError):
  """Modal signalled the attempt while its input can be replayed."""


class SeedBudget:
  """Prepay bounded slices, so a dead worker cannot lose unreported GPU time."""

  def __init__(self, ledger, key, cfg):
    self.ledger = ledger
    self.key = key
    self.limit = cfg["budget"] - STARTUP_CLEANUP  # one final rejected invocation
    self.started = time.monotonic()
    self.deadline = self.started
    self.slot = None
    self.before = 0
    for slot in range(1, cfg["attempts"] + 1):
      if self.limit - self.before <= STARTUP_CLEANUP:
        break
      if ledger.put(f"{key}:lease:{slot}", STARTUP_CLEANUP, skip_if_exists=True):
        self.slot = slot
        break
      self.before += ledger.get(f"{key}:lease:{slot}")
    if self.slot is None:
      raise TimeoutError("Seed time budget or attempt limit exhausted.")

  def renew(self):
    now = time.monotonic()
    if self.deadline - now > LEASE - 40:  # headroom for a slow snapshot or cache archive
      return
    if self.deadline != self.started and now >= self.deadline:
      raise TimeoutError("Seed time lease expired.")
    elapsed = now - self.started
    runtime = min(self.limit - self.before - STARTUP_CLEANUP, elapsed + LEASE)
    if runtime <= elapsed:
      raise TimeoutError("Seed time budget exhausted.")
    self.ledger[f"{self.key}:lease:{self.slot}"] = STARTUP_CLEANUP + runtime
    self.deadline = self.started + runtime
    signal.setitimer(signal.ITIMER_REAL, max(0.001, self.deadline - time.monotonic()))


def read_checkpoints(root):
  return {checkpoint_index(p): p for p in sorted(root.glob("*/checkpoints/*/model_*.pt")) if zipfile.is_zipfile(p)}


def checkpoint_level(path):
  sidecar = path.with_suffix(".level")
  return int(sidecar.read_text()) if sidecar.exists() else 0


def source_checkpoints(root, limit=None):
  """A source run's published checkpoints, none beyond a pinned iteration."""
  return {step: path for step, path in read_checkpoints(root).items() if limit is None or step <= limit}


def source_evaluations(folder, limit=None):
  """A source run's evaluations to import: the zero baseline, and none beyond a pinned iteration."""
  steps = ((path, path.stem.split("_")[0]) for path in sorted(folder.glob("*.json")))
  return [path for path, step in steps if limit is None or not step.isdigit() or int(step) <= limit]


def resume_iteration(paths, limit=None):
  """The last checkpoint iteration among Volume paths, none beyond the pinned one; None if there is none."""
  found = (re.search(r"/checkpoints/[^/]+/model_(\d+)\.pt$", path) for path in paths)
  steps = [int(match[1]) for match in found if match]
  return max((step for step in steps if limit is None or step <= limit), default=None)


def seed_task(cfg, run, seed, volume_name):
  import modal

  volume = modal.Volume.from_name(volume_name)
  ledger = modal.Dict.from_name(volume_name + "-attempts")
  root = MOUNT / run
  outputs = root / "artifacts" / f"s{seed}"
  telemetry = root / "telemetry" / f"s{seed}"
  key = f"{run}:{seed}"
  if ledger.get(f"{key}:failed"):
    raise RuntimeError(f"Seed {seed} stopped on a previous error.")
  if (outputs / "complete").exists():
    return "already complete"
  budget = SeedBudget(ledger, key, cfg)
  slot = budget.slot

  def deadline_expired(_signum, _frame):
    raise TimeoutError("Seed time lease expired.")

  signal.signal(signal.SIGALRM, deadline_expired)
  budget.renew()
  name = f"{run}_s{seed}_a{slot}"
  artifacts = outputs / name
  live = telemetry / name
  artifacts.mkdir(parents=True, exist_ok=True)
  live.mkdir(parents=True, exist_ok=True)
  print(f"{name} commit={cfg['commit']}", flush=True)

  # No process writes a large or growing file directly on the Volume.
  work = Path(tempfile.mkdtemp(prefix="receive-"))
  logs = work / "rsl"
  wandb = work / "wandb"
  wandb.mkdir()
  env = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "HF_"))}
  env.update(
    WANDB_MODE="offline",
    WANDB_DIR=str(wandb),
    WANDB_DISABLE_CODE="true",
    HF_HUB_OFFLINE="1",
    PYTHONUNBUFFERED="1",
    MUJOCO_GL="disable",
    OMP_NUM_THREADS="2",
    WARP_CACHE_PATH=str(work / "warp"),
  )
  evals = telemetry / "eval"
  evals.mkdir(exist_ok=True)
  seen = {}
  origin = MOUNT / cfg["from_run"] if cfg["from_run"] else None
  limit = cfg.get("from_iteration")
  old_checks = source_checkpoints(origin / "artifacts" / f"s{seed}", limit) if origin else {}
  checks = old_checks | read_checkpoints(outputs)
  if origin and not checks:
    raise RuntimeError(f"No checkpoint to resume from in {cfg['from_run']}.")
  last = max(checks, default=-1)
  final = cfg["iterations"] - 1
  level = checkpoint_level(checks[last]) if last >= 0 else 0
  metadata = live / ".run.json.partial"
  metadata.write_text(
    json.dumps({**cfg, "seed": seed, "attempt": slot, "resume_iteration": last, "resume_level": level}, indent=2)
  )
  metadata.replace(live / "run.json")
  volume.commit()
  if origin:
    for source in source_evaluations(origin / "telemetry" / f"s{seed}" / "eval", limit):
      target = evals / source.name
      if not target.exists():
        publish(source, target)
  pending = [(step, level) for step, level in milestones(cfg, seed) if not (evals / f"{step}_{level}.json").exists()]
  train = evaluator = None
  current_eval = None
  cache = None
  cache_published = False

  def snapshot(include_cache=True):
    nonlocal cache_published
    sources = [(p, live / p.name) for p in wandb.rglob("run-*.wandb")]
    sources += [(p, live / p.name) for p in work.glob("*.log")]
    sources += [
      (p, artifacts / "checkpoints" / p.parent.parent.name / "params" / p.name) for p in logs.glob("*/*/params/*.yaml")
    ]
    for source, target in sources:
      stat = source.stat()
      signature = stat.st_size, stat.st_mtime_ns
      if seen.get(source) != signature and stat.st_size:
        publish(source, target)
        seen[source] = signature
    for source in logs.glob("*/*/model_*.pt"):
      target = artifacts / "checkpoints" / source.parent.name / source.name
      sidecar = source.with_suffix(".level")
      if not source.is_symlink() and sidecar.is_file() and not target.exists():
        publish(sidecar, target.with_suffix(".level"))
        publish(source, target, checkpoint=True)
        if target.exists():
          checks[checkpoint_index(target)] = target
    volume.commit()
    # The first completed iteration certifies that training compiled its kernels.
    if include_cache and cache and not cache_published and any(logs.glob("*/*/model_*.level")):
      local_cache = work / "warp"
      if local_cache.is_dir():
        try:
          tarball = shutil.make_archive(str(work / "warp-snapshot"), "gztar", root_dir=local_cache)
          publish(Path(tarball), cache)
          volume.commit()
          cache_published = True
        except (Preempted, TimeoutError):
          raise
        except (OSError, RuntimeError, tarfile.TarError) as error:
          print(f"Warp cache publication skipped: {error}", flush=True)

  def spawn(cmd, logfile):
    print(shlex.join(cmd), flush=True)
    with (work / logfile).open("wb") as out:
      # tee keeps Modal logs live without a pipe the supervisor needs to drain.
      return subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", f'"$@" 2>&1 | tee /dev/fd/{out.fileno()}', "receiving", *cmd],
        cwd=REPO,
        env=env,
        pass_fds=(out.fileno(),),
        start_new_session=True,
      )

  def interrupted(signum, _frame):
    raise Preempted(f"Signal {signum}")

  signal.signal(signal.SIGTERM, interrupted)
  signal.signal(signal.SIGINT, interrupted)
  try:
    subprocess.run(["nvidia-smi"], check=True, timeout=15)
    preflight = subprocess.run(
      [
        "uv",
        "run",
        "--no-sync",
        "python",
        "-c",
        "import torch, warp as wp; wp.init(); "
        "assert torch.cuda.is_available() and wp.get_cuda_devices(); "
        "assert torch.ones(1, device='cuda:0').sum().item() == 1; "
        "print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.mem_get_info(0)); "
        "print('warp-version=' + wp.__version__)",
      ],
      cwd=REPO,
      env=env,
      check=True,
      timeout=90,
      text=True,
      stdout=subprocess.PIPE,
    )
    print(preflight.stdout, flush=True)
    version = re.search(r"^warp-version=([\w.+-]+)$", preflight.stdout, re.MULTILINE)
    if version:
      lock = hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest()[:16]
      cache = MOUNT / "warp-cache" / f"{cfg['gpu']}-{version[1]}-{lock}.tar.gz"
      if cache.is_file():
        try:
          shutil.unpack_archive(cache, work / "warp", format="gztar", filter="data")
        except (Preempted, TimeoutError):
          raise
        except (OSError, tarfile.TarError, ValueError) as error:
          print(f"Warp cache restore skipped: {error}", flush=True)
          shutil.rmtree(work / "warp", ignore_errors=True)
    budget.renew()
    if last < final:
      checkpoint = None
      if last >= 0:
        experiment = logs / "k1_receive_football"
        experiment.mkdir(parents=True)
        checkpoint = experiment / checks[last].parent.name / checks[last].name
        checkpoint.parent.mkdir()
        checkpoint.symlink_to(checks[last])
      train = spawn(training(cfg, seed, name, logs, checkpoint, level), "train.log")

    next_snapshot = 0.0
    period = 25 if cfg["phase"] == "smoke" else 115
    finished = False
    while True:
      budget.renew()
      status = train.poll() if train else 0
      if status not in (0, None):
        raise RuntimeError(f"Training exited with code {status}")
      ready = any(
        p.with_suffix(".level").is_file() and not (artifacts / "checkpoints" / p.parent.name / p.name).exists()
        for p in logs.glob("*/*/model_*.pt")
        if not p.is_symlink()
      )
      if time.monotonic() >= next_snapshot or ready or (status == 0 and not finished):
        snapshot()
        next_snapshot = time.monotonic() + period
      if status == 0 and not finished:
        finished = True
        missing = {step for step, _ in pending if step is not None} | {final}
        if missing - checks.keys():
          raise RuntimeError(f"Missing completed checkpoints: {sorted(missing - checks.keys())}")
      if evaluator and evaluator.poll() is not None:
        if evaluator.returncode:
          raise RuntimeError(f"Evaluation {current_eval} exited with code {evaluator.returncode}")
        publish(work / current_eval, evals / current_eval)
        evaluator = None
        snapshot()
      if evaluator is None:
        job = next(((step, level) for step, level in pending if step is None or step in checks), None)
        if job is not None:
          step, level = job
          pending.remove(job)
          current_eval = f"{step}_{level}.json"
          evaluator = spawn(evaluation(work / current_eval, level, checks.get(step)), f"eval_{step}_{level}.log")
      if status == 0 and not pending and evaluator is None:
        if final not in checks:
          raise RuntimeError(f"Missing final checkpoint {final}")
        (outputs / "complete").write_text(name + "\n")
        return name
      time.sleep(3)
  except BaseException as exc:
    if not isinstance(exc, Preempted):
      ledger[f"{key}:failed"] = f"{type(exc).__name__}: {exc}"
    (live / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
    raise
  finally:
    # The allowance is prepaid in every attempt; leave a short best-effort flush on SIGINT.
    signal.setitimer(signal.ITIMER_REAL, 25)
    try:
      stop_process(evaluator)
      stop_process(train)
      snapshot(include_cache=False)
    finally:
      signal.setitimer(signal.ITIMER_REAL, 0)


def tracked_paths(commit):
  paths = git("ls-tree", "-r", "--name-only", "-z", commit, "--", "src", "tests").decode().split("\0")
  return [
    ".python-version",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "scripts/setup.sh",
    "scripts/modal_receiving.py",
    *(p for p in paths if p.endswith(".py")),
  ]


def build_image(modal, archive):
  return (
    modal.Image.debian_slim(python_version=f"{sys.version_info.major}.{sys.version_info.minor}")
    .apt_install("git", "ca-certificates", "libegl1", "libgl1", "libglib2.0-0")
    .pip_install("uv==0.13.3")
    .add_local_file(archive, "/tmp/receiving.tar", copy=True)
    .run_commands(
      f"mkdir -p {REPO} && tar -xf /tmp/receiving.tar -C {REPO} && rm /tmp/receiving.tar",
      f"cd {REPO} && bash scripts/setup.sh && rm -rf third_party/booster_assets/.git",
      f"cd {REPO} && uv sync --locked --extra cu130",
    )
  )


def cpu_probe(volume_name, probe_id, index):
  import modal

  volume = modal.Volume.from_name(volume_name)
  folder = MOUNT / probe_id
  folder.mkdir(exist_ok=True)
  (folder / f"writer-{index}").write_text(str(index))
  volume.commit()
  other = folder / f"writer-{1 - index}"
  for _ in range(60):
    volume.reload()
    if other.exists() and other.read_text() == str(1 - index):
      break
    time.sleep(1)
  else:
    raise RuntimeError(f"CPU writer {index} did not see {other.name} after reload.")

  # GPU is omitted even on the locked CUDA image.
  listed = subprocess.run(
    ["uv", "run", "--no-sync", "list-envs"], cwd=REPO, text=True, stdout=subprocess.PIPE, timeout=70
  )
  print(listed.stdout, flush=True)
  # This mjlab CLI returns the number of listed tasks as its process exit code.
  if TASK not in listed.stdout:
    raise RuntimeError(f"list-envs did not register {TASK} (status {listed.returncode})")
  return index


def require_stopped(app_id):
  apps = json.loads(subprocess.check_output(["modal", "app", "list", "--json", "--limit", "0"]))
  if not any(a.get("app_id") == app_id and a.get("state") == "stopped" for a in apps):
    raise ValueError(f"Stop the source App ({app_id}) and verify its state before launching.")


def launch(args):
  commit = git("rev-parse", "HEAD").decode().strip()
  cfg = plan(args, commit)
  run = args.run or f"receive-{args.phase}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:6]}"
  if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", run):
    raise ValueError("Run IDs accept lowercase ASCII letters, digits and hyphens.")
  if args.from_run and (args.phase != "full" or args.from_run == run or args.cpu_probe):
    raise ValueError("--from-run requires a distinct full GPU run.")
  if args.from_run and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", args.from_run):
    raise ValueError("Invalid source run ID.")
  if args.from_iteration is not None and (not args.from_run or args.from_iteration < 0):
    raise ValueError("--from-iteration takes a nonnegative iteration and requires --from-run.")
  if args.resume and not args.run:
    raise ValueError("--resume requires the original --run.")
  if git("status", "--porcelain", "--untracked-files=all"):
    raise ValueError("Commit or remove worktree changes before launching.")
  print(
    json.dumps({**cfg, "run": run, "volume": args.volume, "detached": not args.cpu_probe}, indent=2),
    flush=True,
  )
  for seed in cfg["seeds"]:
    print(shlex.join(training(cfg, seed, f"{run}_s{seed}_a1", Path("rsl"))))
    for step, level in milestones(cfg, seed):
      print(
        shlex.join(
          evaluation(Path(f"{step}_{level}.json"), level, Path(f"model_{step}.pt") if step is not None else None)
        )
      )
  if args.dry_run:
    return

  import modal

  if args.cpu_probe and not args.volume.startswith("receiving-test-"):
    raise ValueError("Use a dedicated receiving-test-* Volume for the CPU probe.")
  volume = modal.Volume.from_name(args.volume, create_if_missing=True)
  if not args.cpu_probe:
    ledger = modal.Dict.from_name(args.volume + "-attempts", create_if_missing=True)
    if args.resume:
      if ledger.get(f"{run}:config") != cfg:
        raise ValueError("Reprise requires the original commit and all original parameters.")
      require_stopped(ledger.get(f"{run}:app"))
      if ledger.get(f"{run}:manual-resume"):
        raise ValueError("The single manual relaunch for this run was already used.")
    elif ledger.get(f"{run}:config") is not None:
      raise ValueError("Run already exists. Use --resume or choose another ID.")

  if args.from_run:
    source_cfg = ledger.get(f"{args.from_run}:config")
    # A pinned checkpoint is immutable, so the source may still be running (another of its seeds).
    if args.from_iteration is None:
      require_stopped(ledger.get(f"{args.from_run}:app"))
    if not source_cfg or any(source_cfg.get(k) != cfg[k] for k in ("phase", "iterations", "envs")):
      raise ValueError("Source run must have matching phase, iterations and envs.")
    if not set(cfg["seeds"]) <= set(source_cfg["seeds"]):
      raise ValueError(f"Seeds must be among the source run's: {source_cfg['seeds']}.")
    for seed in cfg["seeds"]:
      entries = volume.listdir(f"/{args.from_run}/artifacts/s{seed}", recursive=True)
      step = resume_iteration(("/" + entry.path for entry in entries), args.from_iteration)
      if step is None:
        raise ValueError(f"No published checkpoint for seed {seed} in {args.from_run} to resume from.")
      print(f"seed {seed}: resumes {args.from_run} at model_{step}.pt", flush=True)

  with tempfile.TemporaryDirectory() as temp:
    archive = Path(temp) / "source.tar"
    with archive.open("wb") as out:
      subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "archive", commit, *tracked_paths(commit)],
        stdout=out,
        check=True,
      )
    app = modal.App(run, include_source=False)
    options = dict(
      image=build_image(modal, archive),
      serialized=True,
      volumes={MOUNT: volume},
      cpu=(2, 2),
      memory=(8192, 8192),
      scaledown_window=2,
      retries=0,
      startup_timeout=90,
      single_use_containers=True,
    )
    if args.cpu_probe:
      probe = app.function(**options, timeout=150)(cpu_probe)
      with modal.enable_output(), app.run():
        print(f"CPU app {app.app_id}", flush=True)
        probe_id = uuid.uuid4().hex
        calls = [probe.spawn(args.volume, probe_id, i) for i in range(2)]
        if [call.get() for call in calls] != [0, 1]:
          raise RuntimeError("CPU probe did not see both concurrent writers")
    else:
      remote = app.function(**options, gpu=args.gpu, timeout=cfg["timeout"])(seed_task)
      with modal.enable_output(), app.run(detach=True):
        # Reserve only after the image build succeeds. These puts also exclude concurrent launches.
        key, value = ("manual-resume", True) if args.resume else ("config", cfg)
        if not ledger.put(f"{run}:{key}", value, skip_if_exists=True):
          raise ValueError(f"Another launch already reserved {run}.")
        ledger[f"{run}:app"] = app.app_id
        print(f"Modal app {app.app_id}", flush=True)
        for seed in cfg["seeds"]:
          call = remote.spawn(cfg, run, seed, args.volume)
          print(f"seed {seed}: {call.object_id}", flush=True)


def sync(args):
  import modal

  volume = modal.Volume.from_name(args.volume)
  prefix = f"/{args.run}/telemetry/"
  root = args.folder
  if args.run.startswith("receive-full-") and args.tracker:
    root = root.with_name(root.name + "-raw")
  root.mkdir(parents=True, exist_ok=True)
  signatures_path = root / f".modal-sync-{args.volume}-{args.run}.json"
  signatures = json.loads(signatures_path.read_text()) if signatures_path.exists() else {}
  for entry in volume.listdir(prefix, recursive=True):
    path = "/" + entry.path.lstrip("/")
    if not path.startswith(prefix) or not path.endswith((".wandb", ".json")):
      continue
    target = root / path.removeprefix(prefix)
    signature = [entry.size, entry.mtime]
    if signatures.get(path) == signature and target.is_file():
      continue
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as buffer:
      partial = Path(buffer.name)
      try:
        for chunk in volume.read_file(path):
          buffer.write(chunk)
        buffer.flush()
        if buffer.tell() >= entry.size and (not target.exists() or buffer.tell() >= target.stat().st_size):
          partial.replace(target)
          signatures[path] = signature
      finally:
        partial.unlink(missing_ok=True)
  temp = signatures_path.with_suffix(".tmp")
  temp.write_text(json.dumps(signatures))
  temp.replace(signatures_path)
  if args.tracker:
    import_evaluations(root, args.tracker, args.trackio_dir or args.tracker / "trackio", args.run)


def import_evaluations(root, tracker_dir, database, run):
  spec = importlib.util.spec_from_file_location("launch_and_track", tracker_dir / "launch_and_track.py")
  tracker = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(tracker)
  os.environ["TRACKIO_DIR"] = str(database.resolve())
  metrics = ("success", "fall", "valid_first_touch")

  def rates(path):
    counts = json.loads(path.read_text())["rates"]
    return {key: counts[key] / counts["episodes"] for key in metrics}

  if run.startswith("receive-full-"):
    reader = tracker.wandb_reader()
    for folder in sorted(root.glob("s*")):
      rows = {}
      for path in sorted(folder.glob("*/run-*.wandb"), key=lambda p: int(p.parent.name.rsplit("_a", 1)[-1])):
        history, _ = reader.read_history(path)
        # Keep the first published value at an overlapping global iteration.
        for step, values in history.items():
          rows.setdefault(step, values)
      name = f"{run}_{folder.name}"
      tracker.store(name, rows, f"modal/{name}", quiet=True)

  zero = next(root.glob("s*/eval/None_0.json"), None)
  baseline = rates(zero) if zero else {}
  for folder in sorted(root.glob("s*/eval")):
    for level in range(3):
      rows = {}
      for path in sorted(folder.glob(f"*_{level}.json")):
        step = path.stem.split("_")[0]
        if step == "None":
          continue
        if level == 0 and not baseline:
          configs = folder.parent.glob("*/run.json")
          if any(json.loads(p.read_text())["phase"] == "pilot" for p in configs):
            continue  # Trackio's importer skips existing steps, so wait for the baseline before inserting.
        values = rates(path)
        row = {f"eval/{key}_rate": value for key, value in values.items()}
        for key, value in baseline.items() if level == 0 else ():
          row[f"eval/{key}_delta_vs_zero"] = values[key] - value
          row[f"eval/zero_{key}_rate"] = value
        rows[int(step)] = row
      name = f"{run}_{folder.parent.name}_eval_l{level}"
      tracker.store(name, rows, f"modal/{name}", quiet=True)


def follow(args):
  script = Path(__file__).resolve()
  database = (args.trackio_dir or args.tracker / "trackio").resolve()
  prefix = [
    "uv",
    "run",
    "--no-project",
    "--isolated",
    "--with",
    "trackio==0.47.1",
    "--with",
    "wandb==0.31.2",
    "--with",
    "modal==1.7.1",
    "python",
    "-I",
  ]
  sync_command = shlex.join(
    [
      "python",
      str(script),
      "--volume",
      args.volume,
      "sync",
      args.run,
      str(args.folder.resolve()),
      "--tracker",
      str(args.tracker.resolve()),
      "--trackio-dir",
      str(database.resolve()),
    ]
  )
  command = [
    *prefix,
    str(args.tracker.resolve() / "live_import.py"),
    str(args.folder.resolve()),
    "--trackio-dir",
    str(database),
    "--interval",
    "20",
    "--sync-timeout",
    "90",
    "--sync-cmd",
    sync_command,
  ]
  if args.once:
    command.append("--once")
  with tempfile.TemporaryDirectory() as temp:
    subprocess.run(command, cwd=temp, check=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--volume", default=VOLUME)
  sub = parser.add_subparsers(dest="action", required=True)
  start = sub.add_parser("launch")
  start.add_argument("phase", choices=PHASES)
  start.add_argument("--seeds", default="17,29")
  start.add_argument("--envs", type=int, default=512)
  start.add_argument("--iterations", type=int)
  start.add_argument("--gpu", choices=RATES, default="L4")
  start.add_argument("--run")
  start.add_argument("--resume", action="store_true")
  start.add_argument("--from-run")
  start.add_argument("--from-iteration", type=int, help="Resume the last source checkpoint up to this iteration.")
  start.add_argument("--allow-full", action="store_true")
  start.add_argument("--dry-run", action="store_true")
  start.add_argument("--cpu-probe", action="store_true")
  for name in ("sync", "follow"):
    mode = sub.add_parser(name)
    mode.add_argument("run")
    mode.add_argument("folder", type=Path)
    mode.add_argument("--tracker", type=Path, required=name == "follow")
    mode.add_argument("--trackio-dir", type=Path)
    if name == "follow":
      mode.add_argument("--once", action="store_true")
  args = parser.parse_args()
  try:
    {"launch": launch, "sync": sync, "follow": follow}[args.action](args)
  except ValueError as exc:
    parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
  main()
