# Notes

Coding agent: -

The line above is read by `bench submit` and shown on the leaderboard next to each submission.
Keep exactly one such line, starting the line, and change its value to the coding agent that
builds this agent: a short name such as `Claude Code · Fable 5`, `Codex`, `Cursor` or `by hand`
(1-40 characters: letters, digits, spaces and `. _ + - / ( ) ·`).

- **Model:** Inkling 2 Mini, the leaderboard's fixed model, reached only through `llm.chat`.
- **How it was built:** Claude Code (Claude Opus 5.5) ported the CaP-X harness; no tuning was
  done.

## What this agent is

CaP-X base behavior for the initial code call (temperature 1.0, max_tokens 20,480),
then a verify-then-correct loop for runs that finish without exceptions:

- asks the model for executable, read-only verification code (no motion APIs,
  parsed from `task.api_docs` signatures returning `None`) that prints task-relevant
  measurements; partial stdout is kept even if the snippet later raises;
- a judge call sees that output and either replies exactly `DONE` or emits Python
  whose first line is a `# VIOLATION: <measured value> vs <goal requirement>` comment;
  without that grounded violation the robot is not moved;
- corrective code must continue from the unreset scene rather than restart blindly.
Initial failures keep base behavior; no retry of length-empty replies.

Full training comparison vs unmodified base (210 pairs): overall 0.443 → 0.514,
+0.071 (95% CI +0.014 to +0.129), verdict real gain. Restack 0.000→0.633;
lifing/lift/nut/stack/spill essentially flat to negative (lift 0.233→0.133); handover 0.
