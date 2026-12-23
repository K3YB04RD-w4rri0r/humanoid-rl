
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

`PlayFootball-Flat-K1` follows Joga's shooting skill ([docs/literature-review.md](docs/literature-review.md)): the policy is commanded a ball velocity towards a goal, and a curriculum moves the ball from a kick in place to about 3 m away, then rolls it through a meeting point the robot must reach, faster and from wider directions. The policy sees the ball through its head camera: a virtual camera boxes the ball as a detector would (25 Hz, 20 ms late, pixel and tilt noise, missed detections), the box is projected to the ground and fed to a Kalman filter (position and velocity), and the policy also gets whether the ball is seen now, was ever seen, and how long ago. It moves its head (22 actions) and pays a cost until it first sees the ball, and while the ball is far and out of view; some episodes start with the ball off to a side, out of view. TensorBoard shows the curriculum level (`Curriculum/kick_levels/level`), the goal rate (`Metrics/kick/goal_scored`) and the vision metrics (`Metrics/kick/vision_*`, `Metrics/kick/head_yaw_abs_mean`).

To train the rolling ball from a still-ball checkpoint of the task without vision (older observations), widen it first. Not for the vision task: its observations (ball 9D, head joints) and actions (22) differ, so it trains from scratch.

```bash
uv run python -m humanoid_rl.tasks.play_football.widen_checkpoint \
  logs/rsl_rl/k1_play_football/run_2/model_1500.pt logs/rsl_rl/k1_play_football/warm_start
uv run train PlayFootball-Flat-K1 --env.scene.num-envs 4096 --agent.resume True --agent.load-run warm_start
```

```bash
uv run python tests/check_football_assets.py            # ball physics and goal checks (CPU)
uv run python tests/check_football_assets.py --view     # the K1, ball and goal in the MuJoCo viewer
uv run python tests/check_ball_vision_loop.py           # head camera, filter, visible -> lost -> found, resets (CPU)
uv run python tests/check_head_pitch_limit.py           # head-pitch limiter: off = unchanged, bounds, rate, resets (CPU)
CUDA_VISIBLE_DEVICES= uv run train PlayFootball-Flat-K1 --env.scene.num-envs 8 --agent.max-iterations 3  # wiring check on CPU, slow
```

Experimental, off by default: a head-pitch limiter keeps the pitch target 0.2 rad inside the joint stops and changes it at most 2 rad/s (`mdp/actions.py`; yaw and the other joints are left alone, `last_action` shows the applied target). `PlayFootball-Flat-K1-PitchLimit` is the task with it on, for training and play; with the base task, `--env.actions.joint-pos.head-pitch-limit True` (and `head-pitch-margin`, `head-pitch-rate`) turns it on in training. Same observations and actions: checkpoints load in both. With it on, a pitch target pushed beyond the bounds costs its squared excess (`Episode_Reward/head_pitch_windup`, weight -1); without that cost the target and its spread drift away. Both tasks log the head pitch: `Episode_Metrics/head_pitch_at_stop` (joint within 0.03 rad of a stop), `head_pitch_target_clamped` and `head_pitch_excess_abs` (target beyond the limiter's bounds, which with the limiter off is what it would cut).
