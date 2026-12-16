# W&B analysis

Interpret the results of the supplied run. Read metrics and configuration from the W&B API when the run is online and accessible, or from the supplied local logs.

- **Inputs** — run ID or local log path, comparison run if available, and the question to answer.
- **Work** — check the commit, seed, sample budget, starting checkpoint, and evaluation or curriculum settings before comparing runs. For PlayFootball, when the task is available in the checkout, read goal and kick metrics alongside curriculum level. A short run can verify that the metrics and checkpoint are produced. Assess policy performance using comparable scenarios and multiple seeds.
- **Handoff** — state which runs and metric windows you used, give the observed numbers, and explain what can be concluded. Identify missing metrics or differences that affect the comparison.

Use read-only access for analysis. Leave syncing, publication, and new training launches to a separately requested task.
