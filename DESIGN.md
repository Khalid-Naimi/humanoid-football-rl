# Humanoid Football Robot: Design Decisions

| # | Topic | Decision |
|---|-------|----------|
| 1 | Size | Adult, ~1.75 m, human proportions |
| 1b | Colours | Red shirt, white shorts, orange ball (cosmetic only, Claude's default) |
| 2 | Joints | Full human: legs with ankles, arms, waist, neck, head. Hands start as simple mittens; fingers added later once walk and kick work |
| 3 | Motors | Realistic, buildable-in-real-life limits (torque, speed, delay), so no cheating strength |
| 4 | Feet | Real foot with joints: ankle plus toe joint (heel, flat sole, toes that bend) |
| 5 | Pitch, ball, goal | Start small training pitch 30x20 m, real goal 7.32x2.44 m, real ball 22 cm; grow to full 105x68 m later (Claude's default, Khalid to confirm) |

**Goal:** design for real life. Khalid may build it if the result is good. Use realistic motors, sensor noise, randomised physics (sim-to-real).

**Later goal:** after football, retrain the same body to fetch and carry things (helpful in normal life). Real build, if any, starts as a ~50 cm copy.

## Steps
1. Finish design chat (feet, pitch/ball/goal)
2. Build robot body file + pitch in MuJoCo
3. Football game wrapper (Gymnasium) with points
4. Train: stand, walk, approach ball, kick, score (PPO)
4b. Then add defenders, goalkeepers, teammates, full match; goal is to make him very good at football
5. Later: fingers, then fetch-and-carry stage

## Status (built)
Steps 1-3 done: robot (32 motors, 1.75 m, ~78 kg), pitch, goals, ball, Gymnasium env with 4 stages. 24 tests pass.
Speed: ~10,000 env steps/s on 8 cores (1M steps ≈ 2 min).

## How to run
- Tests: `.venv/bin/python -m pytest -q`
- Watch (3D window): `PYTHONPATH=. .venv/bin/mjpython scripts/view.py`
- Train: `PYTHONPATH=. .venv/bin/python scripts/train.py --stage 0 --steps 2000000 --name stage0`
- Watch trained: `PYTHONPATH=. .venv/bin/mjpython scripts/view.py --run runs/stage0`
- Picture: `PYTHONPATH=. .venv/bin/python scripts/snapshot.py runs/snapshot.png`
