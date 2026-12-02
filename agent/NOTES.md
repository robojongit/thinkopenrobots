# Notes

Coding agent: -

- **Model:** Inkling 2 Mini, the leaderboard's fixed model, reached only through `llm.chat`.

## What this agent is

Look, then solve in one self-checking program (see the docstring of `agent.py`):

1. The model writes a short read-only SCENE program; the agent runs it.
2. Given the task and that printout, the model writes ONE complete program that does the whole
   task and ends by printing `GOAL_MET: True` or `GOAL_MET: False` from final reads. The agent
   stops as soon as a program prints True.
3. Otherwise the agent re-runs the scene program (no model call) and asks for a new complete
   program, showing the last program, its output and the fresh scene. Up to 6 runs.

Every call is single-shot (no dialogue history) and asked in "quick mode" (a "reply now" turn and
a low thinking-effort note), which returns code in 1-4k tokens where the same prompt alone spends
6k+ thinking. If no program comes, the agent asks for only the next phase instead. Scoring has a
total time cap, so the agent keeps its own 180 s wall limit and caps each reply by the time left.
The system prompt holds general facts only (fresh process per run, contact tolerance, stacked
objects, carrying and placing, gripper frame, wrist versus fingertip reads). Nothing is task
specific: the instruction and the API docs come from the task at run time.

Attempt log: `memory/README.md`.
