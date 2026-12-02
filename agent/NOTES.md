# Notes

Coding agent: -

- **Model:** Inkling 2 Mini, the leaderboard's fixed model, reached only through `llm.chat`.

## What this agent is

A status-check-then-act loop (see the docstring of `agent.py`):

1. The model writes a read-only STATUS program that prints the scene state the goal depends on
   and ends with `GOAL_MET: True` or `GOAL_MET: False`. One repair turn if it fails.
2. The model writes one complete action program. After every action run the agent re-runs the
   STATUS program (no model call) and stops as soon as it reports the goal met.
3. Otherwise the model gets its last program, its output, the fresh status and a one-line
   summary per earlier program, and writes the next stage or a fix. Up to 8 runs.

A reply without code is asked again at a lower thinking effort. An action program that calls no
motion function is flagged. The system prompt holds general facts only (fresh process per run,
contact tolerance, stacked objects, carrying and placing, wrist versus fingertip reads).
Nothing is task specific: the instruction and the API docs come from the task at run time.

Attempt log: `memory/README.md`.
