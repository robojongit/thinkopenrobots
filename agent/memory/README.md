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

- 2026-11-26 · a1 concise-code system prompt (Python only, brief reasoning) to target handover token exhaustion · runs/base5 vs runs/a1-concise (35 pairs) · overall 0.457→0.400, -0.057 (95% CI -0.200 to +0.086), no clear difference; handover still 5/5 finish=length empty · reverted
- 2026-11-26 · a2 temperature 1.0→0.2 to curb reasoning rambling · runs/base5 vs runs/a2-temp02 (35 pairs) · 0.457→0.429, -0.029 (95% CI -0.143 to +0.086), no clear difference; handover still 5/5 length-empty · reverted
- 2026-11-26 · a3 assistant-turn ```python prefill to force code continuation · runs/base5 vs runs/a3-prefill (5 handover pairs) · 0→0, all 5 finish=length empty reasoning ~65-70k chars; prefill did not prevent reasoning exhaustion · reverted
- 2026-11-26 · a4 max_tokens 20,480→3,072 to force code before reasoning · runs/base5 vs runs/a4-max3k (5 handover pairs) · 0→0, all 5 finish=length empty at 3,072 · reverted
- 2026-11-26 · a5 code-first user suffix · runs/base5 vs runs/a5-suffix (5 handover pairs) · 0→0, all 5 finish=length empty · reverted
- 2026-11-26 · a6 feedback loop v1 (retry empty + repair failed runs, max 3) · runs/base5 vs partial runs/a6-feedback (31 shared pairs, handover incomplete) · 0.457→0.400, -0.057 (95% CI -0.200 to +0.086), no clear difference; nut +0.200 (2 gain/1 loss), two_arm_lift -0.600; run stalled ~12h on repeated model-server wakes, handover 1 timeout (400s, wall, 1 call) + 2 upstream errors. Not kept as v1 · revised to only repair executed-code failures
- 2026-11-26 · a7 feedback loop v2 (only repair executed-code failures; empty replies return) · runs/base5 vs runs/a7-feedback (35 pairs) · 0.457→0.486, +0.029 (95% CI +0.000 to +0.086), no clear difference; only cube_lifting +1 flip, all other tasks flat; repairs made code ok but not task success (nut 3-call still fail, spill repairs fail) · not kept alone
- 2026-11-26 · a8 longest-valid-Python-substring extraction · runs/base5 vs runs/a8-extract (35 pairs) · offline 15/210 invalid base extractions salvaged, 0 lost, but only ~2 with motion · 0.457→0.457, +0.000 (95% CI -0.057 to +0.057), no clear difference · not kept alone
- 2026-11-26 · a9 continue after ok read-only code (motion APIs parsed from docs) · runs/base5 vs runs/a9-continue (35 pairs) · 0.457→0.429, -0.029 (95% CI -0.114 to +0.057), no clear difference; continuation triggered only ~2/35 and produced no task successes · reverted
- 2026-11-26 · a10 verify-then-correct after ok runs (model read-only verification, judge DONE/correction) · targeted restack base5 0/5→3/5 (fails remaining); broadened 35 pairs base5 vs runs/a10-verify-restack · restack +0.600 but two_arm_lift -0.400 (3 base passers final fail after corrections), all else flat · overall 0.457→0.486, +0.029 (95% CI -0.114 to +0.171), no clear difference · revised with conservative judge, not kept
- 2026-11-26 · a11 conservative judge (default DONE unless clear measured violation) · runs/base5 vs runs/a11-verify-conservative (10 restack/lift pairs) · restack 0.400 vs 0, lift 0.000 vs 0.600; overall -0.100 (95% CI -0.400 to +0.200), no clear difference; lift judge still corrected all 5; restack verification often printed measurements then failed on later missing np import, and our loop discarded stdout · not kept; revised to keep partial stdout
- 2026-11-26 · a12 keep partial verification stdout (judge despite later snippet error) · targeted restack 4/5, lift 1/5; broadened 35 pairs vs base5 · restack +0.800, lift -0.400, cube_lifting -0.200 (3/5), others flat · overall +0.029 (95% CI -0.114 to +0.171), no clear difference · not kept; a13 adds grounded-violation gate
- 2026-11-27 · a13 full verify-then-correct grounded judge + partial verification stdout · runs/base vs runs/a13-full (210 pairs) · overall 0.443→0.514, +0.071 (95% CI +0.014 to +0.129), verdict real gain; restack 0.000→0.633 (+19/0), lift 0.233→0.133 (-6/+3), lifting -0.033, stack -0.033, nut +0.033, spill 0.000, handover 0.000; all returned; tokens mean 7914→13022 · kept (first real gain)
