# Humanoid Football (reinforcement learning)

A simulated humanoid robot that is trained to walk, kick a ball and get up from the ground,
using reinforcement learning in [MuJoCo](https://mujoco.org/).

This is a personal research project and a work in progress. It is a learning project about
physics simulation and reinforcement learning, not a finished or benchmarked system. The code
was written with AI coding assistance (Claude Code) and checked by tests.

## What is in the repository

| Part | What it does |
|---|---|
| `humanoid_football/robot.py`, `scene.py` | Builds the robot (34 motors, about 1.75 m, human proportions) and the pitch, goals and ball in MuJoCo |
| `humanoid_football/*_env.py` | [Gymnasium](https://gymnasium.farama.org/) environments: standing, walking, kicking, getting up |
| `humanoid_football/*_rewards.py` | Reward functions for each skill |
| `humanoid_football/multicritic.py` | PPO variant with several critics, used for the get-up skill |
| `humanoid_football/cmu_mocap.py`, `bvh_mocap.py`, `*_retarget.py` | Reads human motion-capture clips and maps them onto the robot as reference motion |
| `scripts/train.py` | Trains one stage with PPO ([Stable-Baselines3](https://stable-baselines3.readthedocs.io/)) |
| `scripts/gate_*.py`, `scripts/eval_walk.py` | Pass/fail checks that decide whether a trained stage is good enough |
| `chain/stages.json`, `scripts/chain.py` | Runs the stages one after another (walk, kick, get up) |
| `tests/` | Automated tests (pytest) for environments, rewards, motion retargeting and physics |

## Design

Design decisions (body size, joints, motor limits, rules of the game) and the sources for the
numbers are in [DESIGN.md](DESIGN.md). Joint ranges and body segment masses come from published
tables; a few torque limits are estimates and are marked as such there.

## Setup

Requires Python 3.12 and a machine that can run MuJoCo.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_human_mesh.py   # downloads the CC0 human mesh used for the robot's looks
python -m pytest -q                  # run the tests
```

## Train and watch

```bash
# Train the walking stage
PYTHONPATH=. python scripts/train.py --walk --steps 2000000 --name walk-demo

# Watch a trained run in a 3D window (on macOS use mjpython)
PYTHONPATH=. mjpython scripts/view.py --walk --run runs/walk-demo
```

Run `python scripts/train.py --help` for all stage options.

## Status

- Done: robot body, pitch, environments, reward functions, motion retargeting, tests.
- In progress: tuning the walking, kicking and get-up training. Results vary between runs and
  are not published here yet.
- Not built yet: defenders, goalkeepers, full matches and rules such as fouls and offside.

## Credits

- Human motion capture: Carnegie Mellon University Graphics Lab motion-capture database.
- Human body mesh: [MakeHuman](https://github.com/makehumancommunity/makehuman) assets (CC0).
- Physics: [MuJoCo](https://mujoco.org/). Reinforcement learning: Stable-Baselines3 and PyTorch.
