# Humanoid Football Robot: Design Decisions

| # | Topic | Decision |
|---|-------|----------|
| 1 | Size | Adult, ~1.75 m, human proportions |
| 1b | Colours | Red shirt, white shorts, orange ball (cosmetic only, Claude's default) |
| 2 | Joints | Full human: legs with ankles, arms, waist, neck, head. Hands start as simple mittens; fingers added later once walk and kick work |
| 3 | Motors | Realistic torque limits (done). Speed limits and delay are NOT modelled yet, so no cheating strength is only half true |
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
Steps 1-3 done: robot (34 motors, 1.75 m, ~78 kg), pitch, goals, ball, Gymnasium env with 4 stages. 24 tests pass.
Speed: ~6,000-7,000 env steps/s on 8 cores of an M4 (measured; 1M steps ≈ 2.5 min).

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

## Training research (what the papers use vs what we use)
Caveat: numbers marked * came from a model-made summary of the paper, not verbatim text. Check before relying on them.

| Topic | Research | Ours |
|-------|----------|------|
| Standard humanoid reward (Gymnasium Humanoid-v5, verbatim) | healthy 5.0, forward 1.25, control cost 0.1, contact cost 5e-7, ends if torso z outside 1.0-2.0 | alive 0.5 + upright + height, effort -0.3, fall -10 |
| Control rate and action | 40-50 Hz, joint position targets (DeepMind OP3, Booster T1, Unitree G1) | 50 Hz, position targets (same) |
| Staged training | chase ball, then kick, then self-play; end-to-end from scratch gave degenerate results (DeepMind) | stages 0-3, then rules and opponents |
| Ball speed reward | weight 4.0 capped at 6 m/s (striker paper) | cap 6 m/s (weight 0.5, tune later) |
| Smooth actions | action-rate penalty in every paper (-1.0, -0.1) | added, weight 0.1 |
| Torque penalty | -2e-4 (striker), -2e-7 (RoboNaldo)* | effort -0.3 (normalised) |
| Goal reward | DeepMind +1000 vs 0.05 per-step terms; RoboNaldo burst 300* | +100 |
| PPO | gamma 0.99, lambda 0.95, clip 0.2, entropy 0.001, lr 2e-5 adaptive, 4096 envs* | gamma 0.99, lambda 0.95, clip 0.2, entropy 0.001, 8 envs |
| Training length | DeepMind: 2.4e8 steps get-up, 2e9 soccer (GPU cluster); ours ~1e7-1e8 realistic on this Mac | |
| Robustness (later) | friction 0.5-1.0, joint offset +-2.9 deg, sensor delay 10-50 ms, random pushes (DeepMind) | not added yet |

Conclusion: reward shape is standard, exact weights are tuned per robot, so ours stay "starting guesses" until we watch stage 0 train.

Sources:
- https://gymnasium.farama.org/environments/mujoco/humanoid/
- https://arxiv.org/abs/2304.13653 (DeepMind soccer, OP3)
- https://arxiv.org/abs/2512.06571 (striker skills, reward table)
- https://arxiv.org/abs/2606.11092 (RoboNaldo)

## Watch training live
1. Terminal A (train, saves a viewable robot every 100k steps): `PYTHONPATH=. .venv/bin/python scripts/train.py --stage 0 --steps 5000000 --name stage0`
2. Terminal B (3D window, reloads the newest robot after every try): `PYTHONPATH=. .venv/bin/mjpython scripts/view.py --run runs/stage0`
Start B after the first save appears in `runs/stage0/` (about a minute).

## Look v4: real human mesh (MakeHuman, CC0)
- Body = MakeHuman base mesh (19k points, full skeleton, skin weights), straightened from A-pose to a standing pose, cut per bone and attached to the 34 joints. Joint positions and limb lengths now come from the mesh, so look and physics match.
- (Replaced by v6 below: rigid cut parts and joint balls are gone.)
- Files live in `assets/` (not in git). Get them with `PYTHONPATH=. .venv/bin/python scripts/fetch_human_mesh.py` (checks SHA-256).
- Source: https://github.com/makehumancommunity/makehuman (assets CC0 1.0, confirmed in LICENSE and the file headers).
- Known limits: base mesh is androgynous (chest visible), rigid parts (no soft-tissue bulging), small gaps at extreme waist bends, fingers do not move.

## Clipping fix
- Physics shapes (hidden) are fitted to the mesh; robot parts now collide with each other (arm-torso, arm-leg, leg-leg, hand-body). Arm vs torso needed explicit contact pairs because MuJoCo skips parent-child pairs by default.
- Tests: no contact when standing; arm pushed into the torso sinks less than 3 cm.
- Stage 0 policy trained on the old body must be retrained (new mass and shape).

## Male body (v5)
Gender: male. MakeHuman male shape = base mesh + average of the three male race targets (african, asian, caucasian, young). Files fetched by `scripts/fetch_human_mesh.py` (SHA-256 checked, CC0). Shoulders now wider than hips (test: ratio over 1.6, width over 0.37 m).

## Overnight run (all stages automatic)
`scripts/run_stages.sh` waits for stage 0, then trains stage 1 (40M steps), stage 2 (60M), stage 3 (100M), each resuming the previous one. Estimated 5-7 hours at ~8-10k steps/s (unverified). Kept awake with `caffeinate -i -s` (needs power plugged in, lid open).
- Progress: `cat runs/pipeline.log`
- Latest numbers: `grep -E "ep_len_mean|ep_rew_mean|total_timesteps" runs/stage1_train.log | tail -3`
- Watch: `PYTHONPATH=. .venv/bin/mjpython scripts/view.py --run runs/stage1 --stage 1` (use the stage that is running)
- A robot is saved every 100k steps, so nothing is lost if it stops.
- Stop everything: `pkill -f run_stages.sh; pkill -f scripts/train.py`

## Look v6: smooth skin and loose kit (display only)
- One skin that bends like a real body: MuJoCo `<skin>` with the MakeHuman skin weights, so no gaps at hips, knees, shoulders or neck. No rigid cut parts any more.
- Kit = loose shells over the skin, each its own skin layer: V-neck red jersey with sleeves, baggy white shorts (flare towards the hem), long white socks, black boots, short hair. Hems are cut on exact lines (rim points slide onto the cut, then smoothed) and have thickness.
- Code: `human_skin.py` (layers), `skin_xml.py` (XML), lighting in `scene.py` (tilted lights: the old overhead light put a head-shaped shadow on the chest).
- Safety: `tests/test_physics_fingerprint.py` hashes mass, joints, motors and collision shapes. Looks can change freely, a physics change fails the test (then retraining is needed).
- Not done / known: boots are one black shell with toes; no numbers or badges; hands/fingers move only as one block; shirt does not simulate cloth (it follows the body).

## Kit v9: Morocco 2026 home (PUMA), checked against PUMA's own photos
- References: [PUMA product page](https://eu.puma.com/de/en/pd/morocco-2026-home-jersey-men/783317) (front, back, side-panel close-up) and a leaked photo ([Footy Headlines](https://www.footyheadlines.com/2026/01/morocco-2026-home-kit.html)). Seen: red front, fully red back, green wedge only on each side seam (point at the armpit, wider at the hem), beige embroidered collar and cuffs, round neck.
- Built: red shirt that hangs loose from the chest (not hugging the waist), green side wedges, cream collar tube with a thin green line, cream cuffs, red shorts with a gold line (PUMA lists the shorts as Fast Red / Victory Gold), red socks.
- Not copied on purpose: crest, PUMA and sponsor logos (trademarks), the exact embroidery pattern (plain cream band).
- Code: `human_kit.py` (kit, drape, collar) on top of `human_skin.py` (generic skin and cloth machinery). Test: `tests/test_skin.py` (green only on the sides).
- Known flaws: faint horizontal crease at chest level; hair is a plain cap; boots are one black shape; cloth is not simulated (hangs in the rest pose and follows the joints).


## Walker (Dec 2026): speed-command walking, what failed, what works
- Old football curriculum failed: approach-ball reward made him lunge and fall (stage 1-3 policies). Replaced by a speed-command walker (`walk_env.py`, `walk_rewards.py`, `walk_pose.py`, `scripts/eval_walk.py`), recipe from mjlab's G1 task plus a gait clock (periodic contact schedule) and a procedural reference gait (hips, knees, shoulders).
- Failures on the way (each cost ~35 min of training): hopping (no-fly missing), standing still (too many penalties), leaning back 30 deg (upright reward too weak), PPO updates far too big (approx_kl 2.7; fixed with lr 1e-4, target_kl 0.02, batch 4096, net 256x256), stride clock fixed at 1 Hz capped speed near 0.7 m/s.
- Opus audit (Dec 15): actions were 99% clipped because one action unit spanned the whole joint range, so arms were pressed on the body and knees locked. Fixes: action = default pose + small scale per joint (`walk_pose.py`), bent default pose (knee 0.3, elbow -0.6, flat feet), self-contact penalty (-1 per push above 10 N), reference reward only over hips/knees/shoulders, torso collision shape back to 100% (was 85%; the shirt stuck out 5 cm past it, which looked like clipping). The physics fingerprint was updated on purpose for the torso change.
- Still open: no actuator speed limit or delay, no domain randomisation or pushes, eval only 4 orders, kick (human reference from CMU subject 10 / SoccerKicks) and ball planner not started.

## Kick reference (Dec 15, 2026)
- Source: CMU mocap subject 10 "kick soccer ball" (mocap.cs.cmu.edu/subjects/10; CMU FAQ: data may be copied/modified freely). Files in `assets/cmu10/` (10.asf + 5 AMC clips, 2 MB).
- `cmu_mocap.py` reads ASF/AMC and does forward kinematics (units to metres, z up). `kick_retarget.py` copies limb directions at the robot's own bone lengths and solves 34 joint angles by damped least squares (1.5 cm mean target error); no NVIDIA/GMR needed. `scripts/make_kick_ref.py` picks the best clip that ends standing (10_03: right foot peaks 11.6 m/s, 104 frames = 2.08 s) and writes `assets/kick_ref_r.npz` + mirrored `kick_ref_l.npz` (50 Hz) and a filmstrip `runs/kick_ref.png`.
- Checks: joint-limit share 3.4% (stance ankle at its dorsiflexion limit, elbow straight), max joint speed 29 rad/s, no foot below the floor. Unverified: mirrored left kick looks right; real ball contact timing; whether the robot's motors can reach 11 m/s foot speed.

## Auto-chain and walker status (Dec 15, 2026)
- `scripts/chain.py` (+ `humanoid_football/chain.py`, `chain/stages.json`) runs stages one after another: wait for a running training, train the missing steps (resume after a crash, kill after 30 min without progress), run the gate (exit 0 pass / 1 fail / 2 could not run = retried), add extra training on a fail, go on. Every stage has on_fail=continue (a stop once cost 5 h). Survives low disk (waits) and unexpected errors (restarts itself). Stages can be appended to stages.json while it runs; `init_from` starts a stage from another run's weights with the step count at 0 (`train.py --init`).
- Stages now: walk10 (done, 80M steps: walks 0.5 and 1.0 m/s with 0% falls; fails stand-still 82% - hips sink 0.93 -> 0.88 m then tips back at ~19.5 s, never practised standing > 5 s - and turn error 0.22 rad/s), kick1 (learn to copy the kick, 80M), walk11 (walk10 + whole stand-still episodes, stand reward with height term, sharper turn std; 20M).
- Kick tracking is built (KickEnv); ball contact (C3), fast walking to 2 m/s (B), planner, dribble, score are NOT built yet. See Opus's plan (scratchpad opus_plan/PLAN.md).
- Mac must stay plugged in with the lid open (closing it can sleep the Mac despite caffeinate).

## Football skills wanted (Dec 16, 2026, Khalid)
Goal: a player who handles the ball however it arrives, plus defending. Skills, in build order (each = reference motion or reward + env + gate + one chain stage):
- Ball control: stop and trap (foot, thigh, chest), dribble, turn with the ball.
- Passing: short ground pass, long pass, lofted pass, pass to a moving teammate; any ball arrival speed and direction (random incoming ball in training).
- Shooting: instep drive, side-foot placement, volley, half-volley, first-time shot, chip; random ball position, speed and spin at contact.
- Crosses: low and high cross from the wing to a target area.
- Heading: two levels. Defensive clearance first (any direction away, height and distance only). Aimed header (to score or pass) later and separately: needs a target in the observation and an accuracy reward (distance of ball landing point to target), plus a jump and neck control; neck joints exist and are driven but nothing trains them to be useful yet.
- Defending: chase and close down, jockey (side-step backwards), block, slide or stand tackle, intercept passes (no fouls: contact penalty on the opponent).
- Goalkeeping: stand ready, dive (left/right/high/low), catch or punch, distribution (throw, kick). Needs arms and hands that grab the ball (hands are one block today).
- Team layer: 2D coach brain picks which skill to use and where to be (self-play 1v1, 2v2, 3v3).
Method: one policy per skill family, trained from a human reference where one exists (CMU/SoccerKicks mocap for kicks, headers, tackles, keeper dives; search AMASS/LAFAN1 for more; check each licence before download and ask first), then a skill-chooser on top. Random incoming ball in every skill env so he reacts to "however the ball comes". Order after kick1/walk11: fast walking (B), ball contact (C3), ball control and dribble, passing and shooting variants, defending, keeper, heading, team layer.
Open: hands and neck need real joints for keeper and headers (changes physics fingerprint, forces retraining the walker); sim contact for spin and bounce needs checking.

## Team design (decided Dec 16, 2026, Khalid)
- Every robot runs its own copy of ONE shared player brain (parameter sharing; role such as striker, winger, defender, keeper is an input). Each robot decides alone from what it sees: ball, teammates, opponents, goal, own stamina and skill state. Reason: separate brains per robot train ~11x slower and learn less.
- Player brain picks a skill (pass, cross, dribble, shoot, header, tackle, intercept, keeper actions) and a place to move; the 3D skills execute it.
- Coach brain only sends formation and small tactics (line height, width, pressing, who takes set pieces) as inputs to the players. The player brain makes the final decision and may override.
- Training: fast 2D game, self-play 1v1 then 2v2, 3v3, up to 11v11; skill success chances in 2D come from measured 3D results (e.g. cross accuracy at distance). Reward: goals, plus small shaping (possession, field position). Opponents come from older copies of the brain.
- Tactics stage (added Dec 16, 2026): between the first 2D games and full teams, a stage trains positioning only. Players learn: stay in formation shape, find free space, offer a pass line, cover the player behind a pressing teammate, hold the defensive line and offside, press or drop back depending on ball and coach tactics, recover to position after losing the ball. Skills are idealised here (pass and shot success from measured 3D rates). Gate: beats a fixed-formation scripted team, and keeps shape (distance to assigned zone) while not holding the ball. Then full self-play 3v3 up to 11v11.

## Basics, set pieces and rules (added Dec 16, 2026, Khalid)
Basic skills to add (early, they are needed by every later stage):
- Get up after a fall (and after contact or a slide tackle): fall-recovery skill from lying on back or front, with a gate (stands in under N s from random fallen poses). Also: fall safely, turn on the spot, side-step, back-pedal, stop quickly.
Set pieces (each = its own small training scene; the player brain is told the restart type and chooses between pass, cross, shoot, short or long):
- Kick-off, goal kick, free kick (direct: shoot or pass, with a defender wall), indirect free kick, corner kick (cross to a zone, short corner), penalty kick, throw-in (the thing played with the hands: needs both hands on the ball, overhead throw, both feet on the ground; keeper throw and drop-kick share the arm skill), drop ball.
Rules the game engine enforces (a referee module in the 2D game and the 3D match; players are told the rules through their observation, and breaking them costs reward):
- Out of play: ball over the touchline gives a throw-in, over the goal line gives a goal kick or corner by who touched it last. Goal only if the whole ball crosses the line between the posts.
- Offside: attacker closer to the goal line than the ball and the second-last defender when the ball is played, in the opponent half, and involved in play, gives an indirect free kick. Not offside from goal kick, throw-in, corner.
- Hands: only the goalkeeper may use hands or arms on the ball, and only inside his own box; no back-pass pickup. Outfield handball gives a free kick (penalty in the box). The throw-in is the exception.
- Fouls: tripping, pushing, holding, tackling the player before the ball, dangerous play, charging. Foul gives a free kick, a foul in the box gives a penalty; cards for bad ones (yellow, red, player sent off).
- Other: one keeper per team, kick-off from the centre with the other team outside the circle, restart distance (opponents 9.15 m away from a free kick or corner), 11 players, no second touch at a restart by the same player, advantage rule (later).
- Rewards: breaking a rule = penalty, plus the other team gets the restart; the player brain gets the restart type, who may touch the ball, and offside line as inputs so it can learn them. Rules live in one module (`rules.py`, to be written test-first) used by both the 2D game and the 3D match.
Order: fall recovery goes right after fast walking; set pieces and rules come with the 2D game stage (step 10), with a throw-in arm skill and keeper hands in the body upgrade.

## Adopted plan (Dec 16, 2026): 3v3 first, search-first, new step order
Rules agreed with Khalid:
- Target: 3v3 first. 11v11 is a bonus, not a promise (nobody published it for humanoids on one Mac).
- Search first: before building or training anything, search the web for existing data, code and pretrained weights and start from them (ask Khalid before each download: file, source, size, licence).
- Table rows keep bullets (no sentences); scores and pass bars per step live in the scores table (get-up pass = pelvis >= 0.85 m and head >= 1.5 m held 2 s within 6 s; kick error <= 0.3 m at 3 m; foul detection by rules.py, not a blanket penalty near opponents).
Order (Opus review, Dec 16; tags R reuses walker, B body change, N new env, C code only; hours at 22.7M steps/h, from scratch):
- 0 Code while kick1 trains: 0a body freeze v1 (motor torque-speed limit and delay 0-20 ms, grip actuator on each hand, randomisation hooks, fixed observation layout, new physics fingerprint) B; 0b ball physics (condim 6 rolling friction, air drag and Magnus, bounce 120-165 cm from 2 m) with tests C; 0c chain as dependency graph, regression gates, checkpoint pruning C; 0d rules.py (test-first; offside at the moment of the pass) and skill API (skill id + target + speed) C.
- 1 kick1 (running): prototype only, redo after 0a. 2 loco1 (replaces walk11 and fast walking): stand, turn, side-step, backwards, fast stop, up to 2 m/s, pushes, randomisation (B, 7-11 h). 3 Get up, back and front (N, 5-11 h). 4 kick2: real ball at target (R, 8 h). 5 Receive and first touch, turn with ball (N, 5 h). 6 Dribble (R, 5 h). 7 Pass, cross, shot variants (R, 7 h). 8 Jump (N, 4 h). 9 3D scene with several robots + foul detection (N+C). 10 Pass-and-receive, 2 robots (R, 2-4 h). 11 Defending, jockey, block, standing tackle, intercept (R, 8-13 h); slide tackle optional. 12 Keeper (N, 7-10 h). 13 Header, defensive then aimed (N, 4-6 h). 14 Throw-in arm skill (2 h) and shoot against keeper (2 h). 15 Calibrate: measure every skill's success vs distance, ball speed, nearest opponent (C, ~2 h, redo after any skill change). 16 2D engine on rules.py with calibrated skills. 17 2D 1v1, 2v2, tactics, then 3v3 (11v11 later) with an opponent pool and ratings. 18 Coach brain, scripted first. 19 3D test: plug 2D brain in, 1v1 then 2v2, tune the interface.
- Shared-brain failure modes to design against: all players chase the ball (give the ball reward only to the closest player and fade it out), team-size changes (set encoder), keeper gets its own output head, coach inputs randomised so the brain does not ignore them.
- Sim-fit: 3D fine-tuning of full teams does not fit this Mac; far-away players run as simplified virtual players.

## Step 11b: dribbler vs defender duel (decided Dec 16, 2026; Opus verdict ADD LATER)
Goal: defender learns to read the dribbler's body and stop feints; dribbler learns which feint to use when.
- Comes after step 11 (scripted defending) passes its gate and after step 9 (3D scene with several robots + foul detection). Never co-train from day one.
- Phase A: defender vs scripted dribbler; randomise feint type, timing, size, speed; about 50% plain dribbles so a feint is not a sure signal. Walker frozen.
- Phase B: defender vs a frozen pool of learned dribblers (step-6 dribbler plus one briefly trained against the phase-A defender).
- Phase C (only if the 3D 1v1 test shows defenders beaten by unseen moves): co-train both top layers over frozen skills; opponents ~50% latest, ~50% older copies with a rating per copy; stop if a new version does not beat the old pool.
- Cost guess: A +2-3 h code, 0-2 h train; A+B +5-8 h train, +1 day code; A+B+C +20-35 h train, +2-3 days code. Two robots in 3D run at about half speed (~11M steps/h). Do A+B first (80% of the value, 20% of the cost).
- Anti-collapse: attacker reward only while ball within ~0.6 m of its feet and losing the ball ends the episode; attacker rewarded for getting past the defender's line or into a target zone; timeout counts as a loss for the attacker; defender rewarded by events (win ball, ball out, blocked path, delay), never by closeness; fouls detected by rules.py cost reward and the episode; falls cost both; small walking-reference reward stays. Duel gradients never touch walking muscles: train only a top layer that sends commands to frozen dribble and defend skills (as RoboStriker, arXiv 2601.22517).
- Defender inputs: attacker pelvis position, speed, heading, hip-yaw rate, shoulder line, both feet (on ground or not), ball relative to each attacker foot, plus a history of the last 5-10 frames. Optional extra target: predict the ball position 0.3-0.5 s ahead.
- Feint reward: outcome only (beat the defender with the ball); at most a small fading bonus for defender wrong-way speed that pays only if the attacker then gets past.
- Feint clips: procedural first (pelvis shift 10-15 cm plus shoulder drop then cut, speed change, shield), reusing kick_retarget tooling and the gait clock; step-over later. LAFAN1 has no feints. Free soccer mocap candidate: Anderson Rohr free soccer pack (Gumroad, dribbles and defending; licence not yet read, ask Khalid before downloading). Soccer-X needs a licence form by email.
- Papers: OP3 soccer (arXiv 2304.13653), Feint Behaviors and Strategies (arXiv 2403.07932), RoboStriker (2601.22517), SMPLOlympics (2407.00187), Won et al. 2021 two-player sports.

## Built Dec 16 night (queued in chain/stages.json: kick1, getup1, loco1, walk11)
- getup1: `GetUpEnv` (back/front/side/tumbled/stand/squat starts, action +-1 = joint limits, HoST-style rewards, help force on the pelvis only below 0.78 m). Smoke test: from a squat the policy stands after 600k steps; from lying it does not yet (needs the long run). Gate: 100 tries, pass 90% (back and front 80%).
- loco1: `LocoEnv` starts from walk10 weights (`--init`, sideways-order stats reset). Run to 2 m/s, back-pedal, side-step, turn, pushes, random mass/friction/motor strength, torque-speed limit, 1-step delay. walk10 baseline in the gate: passes stand, 0.5, 1.0, pushes; fails 1.5, 2.0, back, side, turn (what loco1 must learn).
- Opus review fixes applied (clock, action reach, foot friction, assist height, delay obs, one test shove, wider speed tolerance). Not fixed (chain already running with old code): gate error handling and gate timeout in chain.py, progress from log after a crash before first save.
- CI file is `ci/github-actions-tests.yml`; move it to `.github/workflows/tests.yml` once the GitHub token has the `workflow` scope (`gh auth refresh -s workflow`). Local live test window: `scripts/watch_tests.sh`.
- Not built yet: `rules.py` referee, chain dependency graph, BVH reader for LAFAN1.
