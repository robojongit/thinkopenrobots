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
spends 6k+ thinking; scoring has a total time cap, so seconds matter as much as tokens. If even
that returns no program (the task is too long to plan in one go), the agent falls back to one
phase per program. It keeps its own wall-clock limit well under the per-episode budget and never
asks for more tokens than the remaining time can produce. Nothing here is task specific: the
instruction and API docs come from the task.
"""

from __future__ import annotations

import ast
import re
import time

from inkling_robo import LLM, BudgetExceeded, LLMError, Robot, Task

WALL_S = 180  # our own limit; the episode budget is 400 s
SCENE_TOKENS = 1500
ACT_TOKENS = 4500
STAGE_TOKENS = 2500
TOKENS_PER_S = 80  # assumed until this episode has measured its own rate
TEMPERATURE = 1.0
MAX_RUNS = 6
OUTPUT_CHARS = 2500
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
it; something to be lifted or held must stay held.
Gripper frame: the gripper's local z axis is its approach direction (out through the fingertips)
and its local y axis is the line the two fingers open and close along; wxyz [0, 1, 0, 0] and
[0, 0, 1, 0] both point it straight down. To grasp, the fingers must straddle the object (for a
bar or handle: finger line across the bar) and the gripper should arrive along its approach
direction: go to a pre-grasp point about 10 cm back along that direction, then straight to the
grasp point, then close. `z_approach` makes such a pre-grasp point only for a vertical approach.
Prefer orientations that the task text or a grasp function gives you over ones you derive.
Motion commands place the fingertip point at the position you give, but a gripper pose read may
report the wrist, about 10 cm back along the approach direction. A motion to an unreachable pose
stops short without an error: after an important move, read back and compare (a steady 10 cm
offset along the approach direction is fine; a large orientation difference means the pose was
unreachable, so try another approach direction). Judge a grasp by whether the object moves with
the gripper.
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

The goal is not met.{idle} Work out from the output what went wrong or what remains.
"""

WHOLE = """Write ONE complete program that takes the scene from its current state all the way to
the goal, as if no other program would ever run: do every remaining phase in order (for example
clear the way, grasp, lift, carry, place, release, move clear), redoing in a different way
anything that failed before, and print progress between phases. Start it with a comment line
saying what it does. Whatever the program needs to look up (poses, grasp poses), it looks up
itself and acts on in the same program, instead of hard-coded numbers. Do not write an
inspection-only program.
"""

STAGE = """The whole task is too long to plan in one go, so write the program for only the next
phase: one clear step toward the goal that moves the robot and leaves the scene in a safe,
stable state (for example reach and grasp one object and lift it a little, or carry what is held
to the next place). Start it with a comment line saying what it does, look up what it needs
itself, and print the reads the following phase will need.
"""

IDLE = """ The last program called none of the motion functions, so nothing moved: this program
must move the robot."""

NOW = """Reply now with the program in one ```python block, with only brief comments."""


def extract_code(content: str) -> str:
    """The longest fenced block that is valid Python, else ''. A substring of ``content``."""
    for block in sorted((b.strip() for b in FENCE.findall(content)), key=len, reverse=True):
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
        return extract_code(reply)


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
                staged = True
                code = s.ask(context + STAGE + VERDICT, STAGE_TOKENS)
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
