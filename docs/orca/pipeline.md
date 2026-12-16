# Pipeline

Maintain the setup, notebook, training entry point, logging, and checkpoint flow for the requested task. Inspect the requested commit and the repository's existing conventions before proposing changes.

- **Inputs** — task name, commit or worktree, target environment, and any requested pipeline change.
- **Work** — check task registration, assets, dependencies, and the effective training configuration. For Colab, document how to check the driver, CUDA, Torch, and Warp on the target runtime. Flag any compatibility that still needs a runtime check.
- **Handoff** — report the commit, an exact command or notebook path, the checks actually run, and the expected log and checkpoint locations.

Get approval before implementing significant changes. Hand off a verified configuration to Training. Leave Colab GPU allocation and training to Martin.
