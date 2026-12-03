# Notes

Coding agent: Claude Code · Opus 5.5

The line above is read by `bench submit` and shown on the leaderboard next to each submission.

- **Model:** Inkling 2 Mini, the leaderboard's fixed model, reached only through `llm.chat`.

## What this agent is

A multi-step loop around the model. Every robot motion comes from code the model writes in
the episode; the agent only builds prompts, extracts code, runs it and feeds output back.

1. Inspect: the model writes a short read-only script that prints the scene state it needs.
2. Act: with that output, the model writes the whole solution in one block, or stops early
   only where it needs a result it cannot predict.
3. Check: the model sees stdout, stderr and the robot state, and replies DONE or writes code
   that continues from the current state (up to 7 repair blocks).

Guards: a reply with no code gets a second call with the end of its reasoning; code that does
not compile gets a fix request; each call's max_tokens is limited by the time left (400 s
budget) and tokens left, and the prompt states that limit. The system prompt gives only
general facts: each block runs in a new process, the scene is not reset, unpack every return
value, do not assume the starting layout, print the final state, treat 1-2 cm mismatches as
measurement error and never undo a result that looks right.
