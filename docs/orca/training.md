# Training

Reproduce the requested experiment from a known checkout and report the evidence it produced.

- **Inputs** — task, commit, configuration, seed, environment count, iteration budget, runtime, and optional starting checkpoint.
- **Work** — verify the task exists and that the inputs are complete. Run only the local checks or CPU training requested by the user. For a Colab GPU run, prepare the commands and expected outputs for Martin to launch manually. Use W&B offline for an initial check unless online publication was requested.
- **Handoff** — report the exact command, device, exit status, completed iterations, and paths to the logs and checkpoints. Verify a checkpoint can be loaded when practical. Include the W&B run ID if one exists, and distinguish an interrupted run from a completed one.

Pass the run ID or local log path and the effective configuration to Analysis. Preserve the artifacts needed to understand or resume the run.
