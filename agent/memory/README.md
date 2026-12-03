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
- 2026-12-02 · v1: multi-step loop (read-only inspect block, act block, check block that replies DONE or continues; recover when a reply has no code or does not compile; max_tokens limited by time left; at most 3 repair blocks; staged acting for complex tasks) · runs/base vs runs/v1 (210 pairs) · +0.052 (-0.009 to +0.114) · not kept: no clear difference. cube_restack 0→0.50, nut_assembly 0.33→0.10 (the model splits the work into small blocks and the repair limit stops it before it inserts the nut), two_arm_handover still 0 (it spends all tokens on geometry).
- 2026-12-03 · v2: v1 plus an act prompt that asks for the whole solution in one block (stop early only for a result it cannot predict; do not spend a block on trying names) and up to 7 repair blocks · runs/base vs runs/v2 (210 pairs) · +0.171 (+0.110 to +0.233) · kept. cube_restack 0→0.97, nut_assembly 0.33→0.43, two_arm_handover 0→0.10, cube_lifting 0.93→1.00, two_arm_lift 0.23→0.20. Infra note: episodes hit by gateway 401s, Mac sleep or model wake-ups were moved to runs/_* and rerun.
