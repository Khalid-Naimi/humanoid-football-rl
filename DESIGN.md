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

## Real-world numbers (v2, 34 motors)
Added forearm roll (pronate/supinate). Ranges, masses, lengths and torques now come from published data.

| What | Value | Source |
|------|-------|--------|
| Joint ranges | hip 120/20, knee 0-140, ankle 20/50, shoulder 180/60, elbow 0-150, forearm +-80, wrist 70/80, neck 50/60, toe 70/45 deg | CDC Joint ROM Study + standard clinical tables (some from Claude's memory, not rechecked) |
| Segment masses | thigh 10%, shank 4.65%, trunk 49.7%, head+neck 8.1% of 78 kg | Winter / Dempster tables |
| Segment lengths | thigh 0.43, shank 0.43, upper arm 0.326, forearm 0.255, hand 0.19 m | Winter (% of height) |
| Leg torque | hip 200, knee 210 N*m (about 2.6 N*m/kg x 78 kg) | PMC isokinetic studies |
| Other torque | ankle 150, hip abduction 115, waist 200, elbow 70, shoulder 60, wrist 12 | **Claude's estimate, unverified** |

Comparison: Unitree H1 robot peaks are knee 360, hip 220, ankle 59, arm 75-120 N*m, so human-level ankle (150) is stronger than today's real robot ankles.
Still simplified: spine is one 3-axis joint (real: 24 vertebrae), no shoulder blade/collarbone, no fingers yet, hip is 3 hinges.

Sources:
- https://archive.cdc.gov/www_cdc_gov/ncbddd/jointrom/index.html
- https://pmc.ncbi.nlm.nih.gov/articles/PMC4689850/table/T1
- https://bionumbers.hms.harvard.edu/bionumber.aspx?id=109721
- https://unitree.com/h1

## Look (v3)
Human-look meshes (head with face and hair, shaped limbs, calves, hands with 5 fingers, red shirt, white shorts, socks, boots) are generated in code (`humanoid_football/body_mesh.py`), visual only. Physics still uses the hidden simple shapes, so training speed is unchanged. Hand fingers are drawn but do not move yet.
Pictures: `PYTHONPATH=. .venv/bin/python scripts/snapshot_close.py runs/close.png 150`

## Rules
- Out of bounds (stage 1+): ball fully over a line (not in goal) or player's hips over a line ends the episode with -5 points. Stage 0 ignores it.
- Later: fouls, handball, offside, kick-off (not built).
