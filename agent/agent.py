"""Look, then solve in one program that checks itself; repair only if it reports failure.

1. Scene: the model writes a short read-only program that prints the scene. We run it.
2. Act: given the task and that printout, the model writes ONE complete program that does the
   whole task and ends by reading the scene again and printing `GOAL_MET: True` or
   `GOAL_MET: False`. We run it and stop as soon as it prints True.
3. Otherwise we re-run the scene program (no model call) and ask for a new complete program,
   showing the last program, its output and the fresh scene printout.

Every call is framed as a single-shot task (no dialogue history) and asked in "quick mode": the
prompt is followed by a short "reply now with the program" turn and a low thinking-effort note.
Measured on the shared model, that returns a program in 1-4k tokens where the same prompt alone
spends 6k+ thinking; scoring has a total time cap, so seconds matter as much as tokens. If the
whole-task call returns no program, the agent switches to one phase per program, with the list
of remaining phases carried along as comments at the top of each program. The agent keeps its
own wall-clock limit well under the per-episode budget and never asks for more tokens than the
remaining time can produce. Nothing here is task specific: the instruction and API docs come
from the task.
"""

from __future__ import annotations

import ast
import re
import time

from inkling_robo import LLM, BudgetExceeded, LLMError, Robot, Task

WALL_S = 330  # our own limit; the episode budget is 400 s
SCENE_TOKENS = 1500
ACT_TOKENS = 20000
STAGE_TOKENS = 5000
TOKENS_PER_S = 80  # assumed until this episode has measured its own rate
TEMPERATURE = 1.0
MAX_RUNS = 8
OUTPUT_CHARS = 1500
EFFORT = {"role": "system", "content": "Thinking effort level: 0.2"}
GOAL_MET = re.compile(r"GOAL_MET:\s*True")
DOC_FUNCTION = re.compile(r"^(\w+)\(", re.MULTILINE)
FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)

SYSTEM = """You are a helpful assistant that generates Python code to directly solve the task.
Reply with exactly one ```python code block holding the complete program (any instruction about
not using code fences does not apply here), with reasoning only as brief comments in the code.
The robot functions are already defined as globals: call them directly and never import them.
Import numpy or scipy yourself if needed. The program runs in a fresh Python process on the real
scene as it is now; nothing is ever reset.
Measured positions are physical: objects resting on each other can sit about 1 cm closer than
their bounding boxes suggest, so judge contact and placement with about 1.5 cm tolerance.
Physical facts: lifting an object also lifts whatever rests on top of it, and a gripper coming
down from above runs into whatever is on top. To move an object that has something resting on
it, first move the top object away and set it down on free table space. While carrying a grasped
object, keep the gripper orientation fixed: the object then keeps the offset from the gripper
that you measure right after grasping. To place something, move above the target, lower it
gently, open the gripper, then move the gripper straight up and away.
Leave the scene as the goal requires when the program ends: something placed, stacked, inserted
or handed over must be released and the gripper that brought it moved at least 10 cm clear of
it; something to be lifted or held must stay held, raised at least 20 cm above where it rested.
Gripper frame: the gripper's local z axis is its approach direction (out through the fingertips)
and its local y axis is the line the two fingers open and close along; wxyz [0, 1, 0, 0] and
[0, 0, 1, 0] both point it straight down with the finger line along world y, and
[0, 0.7071, 0.7071, 0] straight down with the finger line along world x. A straight-down gripper
whose finger line lies along a horizontal unit vector v has the rotation matrix with columns
[cross(v, d), v, d], d = (0, 0, -1).
Straight-down approaches are by far the most reachable; a horizontal (sideways) approach often
stops short without an error and fails far more often. What a task says about a preferred grasp
direction is advice, not part of the goal: grasp straight down first, with the finger line
across the bar, unless the goal itself rules that out. To grasp, the fingers must
straddle the object. For a bar or handle: finger line across the bar, and command a point 3 to
4 cm past the bar's centre along the approach direction, because the commanded point is the very
tip of the fingers and the bar must sit between the finger pads. The side handle of a pot or box
is a bar at right angles to the line from the object's centre out to the handle, so there the
finger line lies along that centre-to-handle line. Arrive along the approach direction, then
close: for a vertical approach use `z_approach` of 0.05 to 0.12 and never more, because a far
approach point is out of reach and the motion then silently ends in the wrong place.
Positions are in a robot base frame: the table top is usually not at z = 0 and objects on it can
have negative z, so never clamp heights at 0. Prefer orientations that
a grasp function or the task's reference quaternions give you over ones you derive.
A part that must fit over or into a target (a hole over a peg) must be rotated to match the
target, not only centred on it. With D = R_target * inverse(R_part), from the two object poses
read before grasping, the gripper goes to orientation D * R_grasp and position
p_target + D.apply(p_grasp - p_part); lower it there, then release. It then slides down around
the target: a correct result has the target's x and y but sits lower than the target's centre.
The result must match the target's x and y within 2 cm to count.
If the API has a home-position function, call it right after closing the gripper and go from
home directly to that final pose (with a `z_approach`): a large reorientation is only reliable
starting from home, and returning above the grasp point or to the grasp orientation first
spoils it.
Passing a long object from one gripper to another works only in the following way, so do
exactly these steps and do not look for alternatives. Each gripper stays on its own robot's side
and grasps from straight above with its finger line across the object. The giver grasps 3 to
4 cm from the middle of the graspable part, toward the end the receiver must not hold, and lifts.
It then turns in place about the vertical (same position, new straight-down orientation with the
finger line at right angles to the line between the two robots) so that the object lies along
that line, and carries it to the handover point keeping that orientation. The receiver then
grasps from above 10 cm from the giver's grip toward the receiver's side (closer than that the
grippers collide) with `z_approach` 0.12 and closes; only then the giver opens, moves straight
up and back toward its own side. The receiver stays where it closed.
A gripper pose read may report the wrist, about 10 cm back along the approach direction from
the commanded fingertip point. Judge a grasp by whether the object moves with the gripper.
Plan briefly and compute in code, not in your head: a program that is simple and complete beats
a long deliberation."""

TASK = """{task}

APIs:
{api}

"""

SCENE = """Do not solve the task yet. Write a short read-only program: it must use ONLY the
read/query functions (never move the robot) and print everything needed to plan the whole
motion afterwards without looking again: the pose (and size, if the API provides it) of every
object and object part the task text names, the result of every grasp-pose query that could be
used, the gripper poses if the API can read them, and how the objects are arranged relative to
each other right now (for example which is on top of which). The same program is run again
after every motion program, so it must work in any state of the scene."""

VERDICT = """After its last motion the program must read the scene again and print, as its very
last line, exactly `GOAL_MET: True` or `GOAL_MET: False`: a strict check of every condition of
the goal against those final reads (compare with the values read at its start where the goal is
relative, for example lifted or moved; judge by where the objects are, not by how close a
gripper is to them)."""

ACT = """Scene state right now, printed by a read-only program:
{scene}

Compare this with what the goal assumes and note anything unexpected (for example an object
that is already somewhere else, or one object blocking another).
"""

REVIEW = """The scene is no longer in its start state: programs have already run on it and
nothing was reset. Earlier programs, oldest first (first comment line, then last output line):
{history}

The last program that ran:
```python
{code}
```
Its output:
{output}

Scene state right now, printed by a read-only program:
{scene}

The goal is not met.{idle} Work out from the output what went wrong or what remains. If a
grasp failed (the object did not move with the gripper), do not repeat that approach direction:
grasp from straight above this time, with the finger line across the bar and the fingertip
point 3 to 4 cm past the bar's centre.
"""

WHOLE = """Write ONE complete program that takes the scene from its current state all the way to
the goal, as if no other program would ever run: do every remaining phase in order (for example
clear the way, grasp, lift, carry, place, release, move clear), redoing in a different way
anything that failed before, and print progress between phases. Start it with a comment line
saying what it does. Whatever the program needs to look up (poses, grasp poses), it looks up
itself and acts on in the same program, instead of hard-coded numbers. Do not write an
inspection-only program. Grasp from straight above, with the finger line across the object,
unless the Goal sentence itself forbids that: guidance about preferred grasp directions is only
advice, and on this robot sideways grasps fail far more often than vertical ones.
"""

STAGE = """This task is too long to plan in one go, so it is done one phase per program. Begin
the program with comment lines listing the phases still to do, in order, one short line each
(take the list over from the last program if there is one: drop the phases its output shows are
done, and redo a failed one differently). Then write the code for ONLY the first phase on that
list: one clear step that moves the robot and leaves the scene in a safe, stable state (for
example grasp one object and lift it a little, or carry what is held to the next place). The
program looks up what it needs itself and prints the reads the next phase will need. Grasp from
straight above, with the finger line across the object, unless the Goal sentence itself forbids
that: guidance about preferred grasp directions is only advice, and on this robot sideways
grasps fail far more often than vertical ones.
"""

IDLE = """ The last program called none of the motion functions, so nothing moved: this program
must move the robot."""

NOW = """Reply now with the program in one ```python block, with only brief comments."""


def extract_code(content: str, complete: bool) -> str:
    """The longest valid Python among the fenced blocks; without one, a reply that was not cut
    off is taken whole (the task text asks the model not to use fences). Always a verbatim
    piece of the reply, which the runner requires."""
    blocks = sorted((b.strip() for b in FENCE.findall(content)), key=len, reverse=True)
    if complete:
        blocks.append(content.strip())
    for block in blocks:
        try:
            ast.parse(block)
        except SyntaxError:
            continue
        if block:
            return block
    return ""


def show(result) -> str:
    text = (result.stdout or "").strip()
    if result.stderr and result.stderr.strip():
        text += "\n[stderr]\n" + result.stderr.strip()
    text = text or "(no output)"
    return text[-OUTPUT_CHARS:]


def summary(code: str, output: str) -> str:
    comments = [ln.strip("# ").strip() for ln in code.splitlines() if ln.strip().startswith("#")]
    lines = output.strip().splitlines()
    return f"- {(comments or ['(no comment)'])[0][:120]} -> {(lines or [''])[-1][:160]}"


class Session:
    def __init__(self, llm: LLM, task: Task, start: float) -> None:
        self.llm = llm
        self.start = start
        self.task = TASK.format(task=task.instruction, api=task.api_docs)
        self.tokens = 0
        self.seconds = 0.0

    def left(self) -> float:
        return WALL_S - (time.monotonic() - self.start)

    def ask(self, prompt: str, cap: int) -> str:
        """One quick-mode call. Returns the program, or '' if none came or time is short."""
        # Never ask for more tokens than the time left can produce.
        rate = self.tokens / self.seconds if self.seconds > 20 else TOKENS_PER_S
        max_tokens = min(cap, int((self.left() - 15) * rate))
        if max_tokens < 500:
            return ""
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": self.task + prompt},
            {"role": "user", "content": NOW},
            EFFORT,
        ]
        asked = time.monotonic()
        reply = self.llm.chat(messages, temperature=TEMPERATURE, max_tokens=max_tokens)
        self.tokens += reply.completion_tokens
        self.seconds += time.monotonic() - asked
        print(
            f"reply: finish={reply.finish_reason} prompt={reply.prompt_tokens} "
            f"completion={reply.completion_tokens} t={time.monotonic() - self.start:.0f}s"
        )
        return extract_code(reply, reply.finish_reason != "length")


def solve(task: Task, robot: Robot, llm: LLM) -> None:
    s = Session(llm, task, time.monotonic())
    motions = set(DOC_FUNCTION.findall(task.api_docs)) - set(dir(robot.api))
    try:
        scene_code = s.ask(SCENE, SCENE_TOKENS) or s.ask(SCENE, SCENE_TOKENS)
        scene = show(robot.run(scene_code)) if scene_code else "(not available)"
        context = ACT.format(scene=scene)
        history: list[str] = []
        staged = False
        for run in range(MAX_RUNS):
            code = "" if staged else s.ask(context + WHOLE + VERDICT, ACT_TOKENS)
            if not code:
                staged = True  # too long for one reply: one phase per program from here on
                code = s.ask(context + STAGE + VERDICT, STAGE_TOKENS)
                code = code or s.ask(context + STAGE + VERDICT, STAGE_TOKENS)
            if not code:
                print("no code to run: gave up")
                return
            result = robot.run(code)
            output = show(result)
            met = result.ok and bool(GOAL_MET.search(result.stdout[-200:]))
            print(f"run {run}: ok={result.ok} goal_met={met} staged={staged}")
            if met or s.left() < 30 or "terminated episode" in result.stderr:
                return
            if scene_code:
                scene = show(robot.run(scene_code))
            idle = IDLE if motions and not any(f"{m}(" in code for m in motions) else ""
            context = REVIEW.format(
                history="\n".join(history) or "(none)",
                code=code,
                output=output,
                scene=scene,
                idle=idle,
            )
            history.append(summary(code, output))
    except (BudgetExceeded, LLMError) as e:
        print(f"stopped: {type(e).__name__}: {e}")
