
## Setup

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/). Training needs Linux and an NVIDIA GPU (driver 580+); running tasks without training works on Linux, macOS and Windows (WSL).

```bash
scripts/setup.sh          # K1 model
uv sync --extra cu130     # Linux + NVIDIA GPU
uv sync --extra cpu       # Linux, no NVIDIA GPU
uv sync                   # macOS
```

## Usage

```bash
uv run list-envs
uv run train Velocity-Flat-G1 --env.scene.num-envs 4096        # --gpu-ids "[1]" for the second GPU
uv run play Velocity-Flat-G1 --checkpoint-file latest          # latest trained policy
uv run play Velocity-Flat-G1 --agent random                    # check a task runs, no training needed
uv run train Getup-Flat-K1 --env.scene.num-envs 4096           # K1 getting up (from booster-mjlab)
uv run train PlayFootball-Flat-K1 --env.scene.num-envs 4096    # K1 kicking a ball into a goal
```

`PlayFootball-Flat-K1` follows Joga's shooting skill ([docs/literature-review.md](docs/literature-review.md)): the policy is commanded a ball velocity towards a goal, and a curriculum moves the ball from a kick in place to about 3 m away, then rolls it through a meeting point the robot must reach, faster and from wider directions. The policy sees the ball through a Kalman filter (position and velocity from noisy positions). TensorBoard shows the curriculum level (`Curriculum/kick_levels/level`) and the goal rate (`Metrics/kick/goal_scored`).

To train the rolling ball from a still-ball checkpoint (older observations), widen it first:

```bash
uv run python -m humanoid_rl.tasks.play_football.widen_checkpoint \
  logs/rsl_rl/k1_play_football/run_2/model_1500.pt logs/rsl_rl/k1_play_football/warm_start
uv run train PlayFootball-Flat-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run warm_start
```

```bash
uv run python src/examples/check_football_assets.py            # ball physics and goal checks (CPU)
uv run python src/examples/check_football_assets.py --view     # the K1, ball and goal in the MuJoCo viewer
CUDA_VISIBLE_DEVICES= uv run train PlayFootball-Flat-K1 --env.scene.num-envs 8 --agent.max-iterations 3  # wiring check on CPU, slow
```
