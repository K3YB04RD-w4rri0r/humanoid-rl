# Working in this repository

Use the [README](README.md) for setup and training commands. Check the current checkout for the requested task before planning a run.

## Orca roles

| Role | Brief |
| --- | --- |
| Pipeline | [Pipeline](docs/orca/pipeline.md) |
| Training | [Training](docs/orca/training.md) |
| Analysis | [W&B analysis](docs/orca/analysis-wandb.md) |
| Architect | [Architect](docs/orca/architect.md) |

When the user asks for an Orca role in a fresh conversation, read its brief and use it to start a **fresh Orca worker**. Include the current mission and any relevant commit, run ID, or artifact path. Use the installed Orca orchestration guide. Create a new orchestration Run for a new experiment or review, and use the fresh worker start flow with `--spec-file`. To continue an existing task, use its existing worker only when the user asks to resume it.

Keep the reusable roles here. Pass reports, checkpoints, and links to the worker only when they are relevant to the mission. Role definitions by themselves do not schedule tasks or start agents.

Martin launches Colab GPU sessions and GPU training manually. Keep those steps pending while agents prepare commands or perform requested local checks.
