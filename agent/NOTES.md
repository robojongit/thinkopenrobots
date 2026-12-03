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
   program, showing the last program, its output and the fresh scene. Up to 8 runs.
   A finished program that Python cannot parse gets one short correction call first.
4. If a whole-task reply is cut off by the token cap, the agent switches to one phase per
   program: each program starts with comment lines listing the phases still to do and codes only
   the first one; the next call sees that program, its output and the fresh scene. This fallback
   has not solved an episode yet: every success so far came from a whole program.

Every call is single-shot (no dialogue history) and asked in "quick mode" (a "reply now" turn and
a low thinking-effort note). The whole-program reply may use up to 28000 tokens: the two-arm
tasks need 8-25k tokens of thinking before the model writes a correct program, and a cut-off
reply is lost. The code that runs is always a verbatim piece of the reply (the longest fenced
block, or the whole reply when it has no fence and was not cut off, minus a bare leading
"python" line or a few leading lines of prose); the runner refuses anything else. Scoring has a total time cap, so the agent
keeps its own 350 s wall limit and caps each reply by the time left; easy tasks take 20-70 s,
handover about 200 s.

The system prompt holds general facts only, most of them measured in the simulator with
hand-written probe programs (`dev/simprobe.py`, not part of the submission): fresh process per
run, contact tolerance, stacked objects, carrying and placing, gripper frame and finger line,
scipy quaternion order,
straight-down approaches are the most reachable, grasp a bar 3-4 cm past its centre, keep
`z_approach` at 0.10-0.12, rotate a part to match what it must fit onto, go home after grasping and
from there straight to the final pose, a fitted part ends at the height of the surface, the step order for passing a long object between two
grippers, edge-to-edge coverage when wiping an area, finger line along the line joining two side
handles, carry low, wrist versus fingertip reads. The task prompt repeats, with measured numbers, the two rules the task texts tend
to override: grasp from straight above, and follow a given step order without extra waypoints.
Nothing is task specific: the instruction and the API docs come from the task at run time.

Attempt log: `memory/README.md`.
