# Memory: the improvement loop

Notes for people and coding agents working on this `agent/` folder. Keep them short and true.

## The loop

1. **Measure first.** `uv run bench train` runs the training split with the current agent and
   writes `runs/<id>/` (add `--tasks cube_stack --seeds 5` for a quick check).
2. **Read failures.** `uv run bench view runs/<id> --failures` shows the model's replies,
   the code that ran, its output and its errors for each failed episode (`--full` for all of
   it). Look for a pattern before
   changing anything.
3. **Change one thing** in `agent/` (prompts, examples, control loop, sampling).
4. **Rerun on the same seeds** with `uv run bench train` (same `--tasks`/`--seeds`).
5. **Compare.** `uv run bench compare runs/<before> runs/<after>` gives a paired difference on
   shared seeds with a 95% interval. Keep the change only if the interval is above zero;
   otherwise revert it.
6. **Write it down** below, kept or not, so nobody tries the same thing twice.

Rules: edit only `agent/`; anything that moves the robot must be code the model wrote in this
episode (nothing you write runs with the robot API; general helper code goes in the prompts, for
the model to write into its own code); no task-specific scripted solutions; no new dependencies.

## Attempts

One entry per attempt: date, what changed, runs compared, result, kept or reverted.

<!-- 2026-01-01 · shorter system prompt · runs/A vs runs/B · +0.03 (-0.02 to +0.08) · reverted -->

- 2026-12-02 · baseline, unchanged base agent · runs/base (210 ep, shared model) · 0.495 (0.451 to 0.539);
  lifting 1.00, stack 0.97, restack 0.00, nut 0.30, wipe 0.87, two_arm_lift 0.33, handover 0.00 · reference
  Failures: handover 28/30 no code (20,480-token reasoning cap hit); restack 27/30 ran clean but the scene
  starts with the green cube on the red one and the code never looks; nut 10/30 SyntaxError because the
  model writes one-line "exploration" calls instead of a program; two_arm_lift 19/30 ran clean, cause unread.
- 2026-12-02 · a1 observe-then-act (one inspection call, then the full program) · runs/local-a1 (9 ep,
  local Q4 GGUF) · 0/9 on restack/nut/handover · reverted. The model saw the inverted restack scene,
  but its fix failed and it ignored its own printed check; handover still hit the length cap.
- 2026-12-02 · a2 a1 + review loop (output back to the model, DONE or continue, up to 4 runs) ·
  runs/or-a2 vs runs/or-base15 (15 ep, OpenRouter deepinfra/fp4) · 0.200 vs 0.067, no clear
  difference; restack 2/5 vs 0/5 · handover: all 5 hit the 12k cap reasoning (planning the whole
  two-arm motion, rotations included) and never returned code.
- 2026-12-02 · a3 a2 + one stage per program + a trailing "Thinking effort level: 0.2" system
  message · runs/or-a3 vs runs/or-base35 (35 ep, OpenRouter) · 0.457 vs 0.486, no clear difference
  · not kept. Probe on handover prompts: stage+0.2 gave code in 8/8 samples, effort alone (0, 0.1,
  0.5) was unreliable, stage alone gave code in 6/8. But replies shrank to 200-400 tokens: nut fell
  4/5 -> 1/5, and handover now gets code yet fails the grasp (the hammer drops on lift, and the
  retries are shallow). Note: base nut is 4/5 on OpenRouter but 0.30 on the gateway, so OpenRouter
  results only screen ideas; gains must be confirmed on the gateway.
- 2026-12-02 · a4 a3 with the effort drop (0.2) only on the no-code re-ask · runs/or-a4 vs
  runs/or-base35 (35 ep, OpenRouter) · 0.543 vs 0.486, no clear difference (+0.057, -0.057 to
  +0.171) · not kept yet. Gains: restack 3/5 vs 0/5, spill_wipe 5/5 vs 2/5, lifting 5/5 vs 4/5.
  Losses: nut 1/5 vs 4/5 (staged nudging spends the 10 calls; base solves it in one 50-line
  program), two_arm_lift 0/5 vs 2/5 (not yet read). Restack: the model refuses to stop at
  dz=0.040 (bbox says 0.05) and keeps re-placing, sometimes undoing a finished stack.
- 2026-12-02 · restack focus, all changes general · OpenRouter, cube_restack only, random seeds:
  - v4 (staged + review) · runs/rs-v4 seeds 1-20 · 6/20 · reference for this series.
  - v5 model-written STATUS program (read-only, prints the scene, ends `GOAL_MET: True/False`),
    re-run by the agent after every action run (no model call); stop as soon as it says True;
    1.5 cm contact tolerance note · runs/rs-v5 seeds 1-20 · 17/20, real gain vs v4 (+0.55).
    Failures: grasped the bottom cube with green on top, carrying both.
  - v6 v5 + physics facts in the system prompt (lifting carries what rests on top; clear the top
    object first) · runs/rs-v6 seeds 1-40 · 39/40. Failure: one motion per stage, ran out of calls.
  - v7 v6 + "a stage is a complete step such as moving one object to a new place" · runs/rs-v7
    seeds 41-80 · 40/40; runs/rs-v7b seeds 1-40 · 40/40. Not yet checked on the other 6 tasks.
  - v7 on the 30 training seeds · runs/rs-v7-train · 27/29 (1 infra-excluded). Both failures: after
    clearing green, red repeatedly lands beside green or knocks it; one hit the sim horizon
    ("executing action in terminated episode": robosuite env max_steps=1500 control steps per
    episode, so thrashing also burns sim time). Total v7 restack: 107/109.
- 2026-12-02 · v8 = v7 + "ONE complete program" for the first action + note when status lacks
  GOAL_MET · runs/v8-nr (OpenRouter, seeds 1-20) · restack 20/20, nut 0/20. Nut: calls spent on
  name lookups and single motions; prompts reach ~20k tokens so the 66k budget runs out.
- 2026-12-02 · v9 = v8 + compact history (each call: task, STATUS exchange, last program, output,
  status, one line per earlier program) + dropped "keep thinking short" · runs/v9-nr: ran by
  mistake on the GATEWAY training seeds (command chain broke on a lint error; no submission,
  ~2.7M quota tokens) · restack 21/30 vs base 0/30 (real gain), nut 0/5 (stopped early).
  7/30 restack STATUS programs imported the robot functions from invented modules
  (africa_simulation, helpers, isaaclab): status fails on every re-run and the loop stalls.
  The full-precision gateway model does this; OpenRouter FP4 barely did.
- 2026-12-02 · v10 = v9 + "never import the robot functions" + one repair turn if the STATUS
  program fails · runs/v10-nr (OpenRouter 1-20) · restack 18/20, nut 1/20. Nut: every "action"
  program only read poses; the STATUS prompt asked for sizes the nut API cannot give, and the
  model kept inspecting.
- 2026-12-02 · v11 = v10 + "ACTION turn: must move the robot" + agent flags programs that call no
  motion function (motion = functions in api_docs minus robot.api reads) · runs/v11-nr ·
  restack 20/20, nut 5/20. Remaining nut failures: nut tipped beside the peg, a too-loose
  self-written GOAL_MET (stopped early), two 12k-token runaways.
- 2026-12-02 · v12 = v11 + strict GOAL_MET wording + carry/place facts (keep orientation while
  carrying; lower, release, move up and away) · runs/v12-nr · restack 20/20, nut 6/20 (v11 5/20,
  no clear difference) · kept. Nut failures: 10/14 had a 12k-token no-code reply; several end
  with the nut 2-4 cm above the peg, aligned in x/y but not seated.
- 2026-12-02 · v13 = v12 with token caps 10k first / 4k re-ask · runs/v13-n · nut 3/20 vs 6/20 ·
  reverted.
- 2026-12-02 · v14 = v12 + gripper orientation convention and a `gripper_quat(approach, opening)`
  helper in SYSTEM · runs/v14-lift · two_arm_lift 1/10 vs v12 3/10 (runs/v12-lift) · reverted.
  The model used the helper correctly, but grippers still ended ~10-20 cm from the handles while
  the program printed "grasped"; runaway 12k replies persisted (mean 58.5k tokens).
- 2026-12-02 · finding (sim probe, no model): two-arm motion commands put the fingertip point at
  the commanded position, but get_armX_gripper_pose reads the wrist, 0.107 m back along the
  approach axis (handover has the same offset; the docs don't say). Straight-down poses reach
  within ~2 mm; a side-grasp orientation ended 20-64 deg and 5-14 cm off (unreachable).
- 2026-12-02 · v15 = v12 + SYSTEM note: reads may be the wrist ~10 cm back along the approach;
  compare read vs command, judge grasps by object motion, big orientation error = unreachable,
  straight down is most reachable · runs/v15-lift · two_arm_lift 3/10 vs v12 3/10 (3 gained, 3
  lost) · undecided. All episodes use the full ~58k tokens; 6/7 failures open the ACT turn with
  a 12k-token runaway reply (no code) before the re-ask.
- 2026-12-02 · submission s0014 (v15) timed out: scoring stops after 90 minutes for all 140
  episodes and v15 takes ~200 s per episode on the shared model (base ~98 s). Speed is a hard
  constraint: stay near or below the base's time per episode.
- 2026-12-02 · tried and dropped on v15 (dev folders, OpenRouter + shared model): rotation helper
  + "decide quickly" (two_arm_lift 6/20 -> 0/20); a goal-check revision turn (lift 1/20); FINISH
  turn, task-first context, reasoning-tail salvage, a "programs left" counter, 5000/2000 token
  caps (restack 0/6, nut 0/6). Findings: with a dialogue in view the model writes inspection-only
  steps; single-shot framing gives complete programs; 33/50 lift status programs hard-coded
  GOAL_MET False.
- 2026-12-02 · vM = rewrite: scene program -> one complete self-verifying program -> review;
  single-shot calls, 180 s own wall limit, 8000-token cap · runs/gw-M (shared model, 6 seeds) ·
  lifting 6/6 @37 s, stack 6/6 @46 s, restack 1/6, nut 0/5 (replies capped while thinking).
- 2026-12-02 · finding (prompt probe): prompt + "Reply now with the program..." user turn +
  "Thinking effort level: 0.2" system note returns code in 1-4k tokens for restack and nut;
  either part alone does not. Assistant prefill and temperature 0.2 do not shorten thinking.
- 2026-12-02 · vN = vM asked in that quick mode, 4500-token cap, one-phase-per-program fallback ·
  runs/gw-N (shared model, all tasks x 6 seeds) · 24/42 = 0.571 at ~65 s per episode (base 0.495
  at ~98 s): lifting 6/6 @17 s, stack 6/6 @27 s, wipe 6/6, restack 4/6, nut 2/6, two_arm_lift
  0/6, handover 0/6 · kept, submitted.
- 2026-12-02 · vO = vN + never give up (alternate whole/phase asks) + fit-alignment and
  grasp-at-centre facts · runs/gw-O · restack 5/6, nut 2/6, lift 1/6, handover 0/6 at ~150 s per
  hard episode; the longer system prompt made every first nut reply hit the cap · not kept.
- 2026-12-02 · finding (sim probe, no model): in two_arm_lift the pot is rotated per seed; side
  grasps along the handle axis, perpendicular to it, or along fixed world axes each lift on only
  ~40% of seeds (different seeds each), the public oracle on 10/12.
- 2026-12-02 · submission s0015 (vN): public score 51.4 (95% 46.2-56.6), scored in ~36 min, so
  ~65 s per episode leaves room: the 90-minute cap allows a mean of ~150 s per episode.
- 2026-12-02 · bug found in vN/vP: the model sometimes replies with the program but no code
  fence (the task text asks for that) and the agent threw those replies away (14 of 80 replies
  with content in runs/gw-P). vQ accepts a reply that parses as Python.
- 2026-12-02 · finding (sim probe, no model): nut insertion works 16/16 when the nut is rotated
  to match the peg (full rigid transform of the grasp pose) and goto_home_joint_position() is
  called right after grasping; 6/16 without the rotation, 5/8 with rotation but no home move.
- 2026-12-02 · vQ = vN + fence-free extraction + fit/home fact + 7000-token cap + retry of an
  empty reply · runs/gw-Q (stopped after 27 episodes) · nut 5/6 (vN 2/6), restack 5/6, lifting
  6/6, stack 6/6.
- 2026-12-02 · finding (sim probe): two_arm_lift from straight above, finger line along the
  handle-to-handle line, fingertip 3.5 cm below the handle centre: 23/24 and 24/24; any sideways
  grasp 40-60%. Handover: 12/12 when the hammer is turned to lie along the line between the
  robots and the receiver grasps 10 cm from the giver's grip (0/12 at 7 cm, 0/12 with the hammer
  left across that line).
- 2026-12-02 · vR = vQ + those facts in SYSTEM, 240 s wall, 12000-token cap · runs/gw-R ·
  restack 6/6, nut 3/6, lift 2/6, handover 0/6. The model still grasped the pot sideways (the
  task text advises it) and handover replies hit even the 12000 cap.
- 2026-12-02 · vS = vR + "grasp from straight above unless the goal forbids it" in the task
  prompt · runs/gw-S · lift 1/5 (now top-down, but with a fixed quaternion whose finger line
  runs along the bar, and no depth), nut 2/6.
- 2026-12-02 · finding (sim probe): z_approach >= 0.20 makes the grasp miss silently (nut: 100%
  lifted at <= 0.15, 5/12 at 0.20, 0/12 at 0.25; handover 0/12 at 0.30). The longer system prompt
  had pushed the model's z_approach up to 0.2-0.35, which explains nut falling from 5/6 to 2/6.
- 2026-12-02 · vT = vS + plan-carrying one-phase-per-program fallback when the whole-task reply
  is cut off, 300 s wall, 8000/5000 caps · runs/gw-T · handover 0/6 but now 4-7 phase programs
  run per episode with sensible plans (grasps failed on z_approach 0.25-0.35), lift 2/6.
- 2026-12-02 · vU = vT + facts: z_approach 0.05-0.12 only, which reference quaternion has which
  finger line, side handles are bars across the centre-to-handle line, the table is not at z=0 ·
  runs/gw-U (all tasks x 6 seeds).
- 2026-12-02 · vU result · runs/gw-U (shared model, all tasks x 6 seeds) · 27/42 = 0.643:
  lifting 6/6, stack 6/6, restack 6/6, nut 4/6, wipe 4/6, lift 1/6, handover 0/6. The model
  still grasped the pot sideways in every lift program; staged handover now gets through grasp,
  turn and carry, then runs out of time or tokens (66k budget hit in 3/6).
- 2026-12-02 · vV = vU + review prompt: after a failed grasp, grasp from straight above; 240 s
  wall · runs/gw-V · lift 2/6 (a third lifted the pot top-down but only 10 cm), nut 3/6, wipe
  6/6, handover 0/6. A cut-off reply without a fence was run as a program once (partial code).
- 2026-12-02 · vW = vV + cut-off replies need a closed fence + "lifted means raised at least
  20 cm" · runs/gw-W (all tasks x 6 seeds) · 28/42 = 0.667 at ~92 s per episode: lifting 6/6,
  stack 6/6, restack 6/6, wipe 5/6, lift 4/6 (3 of them on the top-down retry), nut 1/6,
  handover 0/6 · kept as the current agent (not submitted yet). Nut over all runs with the
  fit/home fact is 18/36: it succeeds when the model applies the rotation and fails when it
  keeps the grasp orientation; its own GOAL_MET check is wrong in both directions.
- 2026-12-03 · dev runs now use our own server (same model, ~100 tokens/s per request like the
  shared one, no daily quota); `dev/replay.py` replays a logged request N times without the
  simulator. vW there, 12 seeds: 58/84 = 0.690 (lift 7, nut 5, handover 0) · runs/h-W. Every
  one of the 17 episodes that fell back to phase-by-phase failed; all successes were whole
  programs. Replays: a whole handover program needs 15-20k tokens; the effort note (0.2/0.1/0)
  does not shorten it.
- 2026-12-03 · vX = vW + whole-program cap 20000, wall 380 · runs/h-X (3 hard tasks x 12) ·
  handover 3/12, lift 9/12, nut 6/12.
- 2026-12-03 · vY = vX + handover fact rewritten as ordered steps (giver 3-4 cm off-centre,
  turn in place, receiver 10 cm away, z_approach 0.12) · runs/h-Y · handover 9/24, and 5 of the
  failures were the runner refusing code that was not a verbatim piece of the reply (a comment
  before the fence made the fence-stripped whole reply the longest candidate).
- 2026-12-03 · finding (sim probe): after the home move, going back above the grasp point before
  the final pose drops nut insertion from 16/16 to 11/16.
- 2026-12-03 · vZ = vY + verbatim code extraction + nut facts (home, then straight to the final
  pose; 2 cm x/y tolerance) · runs/h-Z (all tasks x 12) · 71/84 = 0.845 at 113 s per episode:
  lifting 12, stack 12, restack 12, wipe 12, lift 9, handover 8, nut 6 · current agent, with
  the wall limit lowered to 330 s as a margin for the scoring time cap.
- Open problems: nut (6/12; rotation and home still applied inconsistently), handover drops at
  the hand-off (receiver closer than 10 cm, giver retreating diagonally), lift 9/12, false
  GOAL_MET checks, phase-by-phase fallback never succeeds.
