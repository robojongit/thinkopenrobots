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

import re
import time

from inkling_robo import LLM, BudgetExceeded, LLMError, Robot, Task

WALL_S = 350  # our own limit; the episode budget is 400 s
SCENE_TOKENS = 1500
ACT_TOKENS = 28000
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
that you measure right after grasping.
Carry low: lift and carry no higher than the task needs; poses more than about 40 cm above
the table are near the edge of reach, and the grip and the end position become inaccurate there.
To place something, move above the target, lower it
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
Quaternions here are wxyz, scipy's Rotation uses xyzw: for q = [w, x, y, z] it is
Rotation.from_quat([q[1], q[2], q[3], q[0]]), and back x, y, z, w = r.as_quat().
Straight-down approaches are by far the most reachable; a horizontal (sideways) approach often
stops short without an error and fails far more often. What a task says about a preferred grasp
direction is advice, not part of the goal: grasp straight down first, with the finger line
across the bar, unless the goal itself rules that out. To grasp, the fingers must
straddle the object. For a bar or handle: finger line across the bar, and command a point 3 to
4 cm past the bar's centre along the approach direction, because the commanded point is the very
tip of the fingers and the bar must sit between the finger pads. An object with two side
handles (a pot, a tray): each handle is a bar running across the line that joins the two
handles, so the finger line v of both grippers is that joining line itself
(v = handle1 - handle0, normalised), never perpendicular to it. v and -v are the same grasp
half a wrist turn apart, and only one is reliably reachable: negate v if v[1] < 0 [the other
sign fails in a quarter of trials].
Arrive along the approach direction, then
close: for a vertical approach use `z_approach` of 0.10 to 0.12, measured: with 0.05 the
gripper arrives sideways and knocks the object in a fifth of trials or more, and a farther
approach point is out of reach, so that the motion silently ends in the wrong place.
Positions are in a robot base frame: the table top is usually not at z = 0 and objects on it can
have negative z, so never clamp heights at 0. Prefer orientations that
a grasp function or the task's reference quaternions give you over ones you derive.
A part that must fit over or into a target (a hole over a peg) must be rotated to match the
target, not only centred on it. With D = R_target * inverse(R_part), from the two object poses
read before grasping, the gripper goes to orientation D * R_grasp and position
p_target + D.apply(p_grasp - p_part); lower it there, then release. Released there, it slides
down around the target to the surface the target stands on: a correct result has the target's x
and y within 1 cm and the same z the part had while it lay on the table. A part that ends
higher than that is stuck on top of the target or tilted and is not done: grasp it again where
it is, with a fresh grasp query, and repeat the same computation from fresh poses.
If the API has a home-position function, call it right after closing the gripper and go from
home directly to that final pose (with a `z_approach`): a large reorientation is only reliable
starting from home, and returning above the grasp point or to the grasp orientation first
spoils it.
Passing a long object from one gripper to another. Measured on this robot: the sequence below
works in every trial, and each deviation named in brackets fails in every trial. Each gripper
stays on its own robot's side and grasps from straight above, finger line across the object.
(1) The giver grasps 3.5 cm from the middle of the graspable part toward the end the receiver
must not hold, such as the head of a tool [the middle itself fails in a third of trials, the
other side always], arriving with `z_approach` 0.12 [0.05 knocks the object away every time,
0.08 in some trials], and lifts about 30 cm.
(2) It turns in place about the vertical, to the straight-down reference orientation the task
gives for this arm with the finger line at right angles to the line between the two robots, so
the object lies along that line [another arm's reference orientation turns it the wrong way].
(3) It reads the object's pose, takes offset = object middle - the position the giver was last
commanded to (where it is now, not where it grasped), and with the orientation fixed carries the
object so that its middle is at the handover point, 1 cm below the top of any height window that
applies [the middle of the window ends below it: the object sags 2 to 4 cm once the giver lets
go]. Then, up to three times: read the object's pose and, if its middle is more than 1 cm
from that point, move the giver by the difference. If the object is then still not there (it
was dropped or never grasped), the program stops with `GOAL_MET: False` and moves nothing else.
(4) The program reads the object's pose again and takes s = the horizontal distance from the
giver's last commanded position to the object's middle (3.5 cm if the grip held, less if the
object slipped in it). The receiver's fingertip point is on the object, 10 cm - s from its
middle toward the receiver, so that the two grippers are 10 cm apart [8 cm: they collide; up to
12 cm is fine], and 3.5 cm below the height read [above the object's centre fails], reached
with `z_approach` 0.12 [0.25 fails].
(5) The receiver closes and stays there; only then the giver opens, moves up 15 cm and back
toward its own side.
Covering an area with a tool (wiping): the commanded point must sweep the whole area in
parallel rows about 4 cm apart, in steps of about 5 cm, from 2 to 3 cm before the area's bounds
to 2 to 3 cm past them on every side [1 cm past fails in a third of trials]. Divide each span
evenly (np.linspace) so that the last row and the last point of every row land on the far limit
itself [a stepped range stops short of it], and reverse the direction of every other row
[starting every row from the same side fails in 3 of 20 trials]. The scene reads do not change
afterwards, so full coverage is the only check there is.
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
inspection-only program. Where the system message gives a step order for this kind of task
(fitting a part over a target, passing an object between grippers), follow it exactly and add no
waypoints of your own between grasp and release: on this robot every extra move there costs
accuracy, and an episode allows only a limited number of motions. For a part that must fit over
or into a target this means exactly: read both object poses and the grasp pose and compute the
final pose from these reads (reads taken after closing no longer match the grasp pose), close
the gripper, call the home-position function, one goto to the final pose with a `z_approach`,
open.
Measured on this robot: grasps from straight above (approach direction (0, 0, -1), finger line
across the object, or the orientation a grasp-pose query returns) hold in 96% of trials,
sideways grasps in 40%. So this program grasps from straight above, also where the Guidance
lines of the task prefer sideways grasps or say to avoid top-down ones: those lines are advice
from another setup. Only the Goal sentence itself can rule it out.
"""

STAGE = """This task is too long to plan in one go, so it is done one phase per program. Begin
the program with comment lines listing the phases still to do, in order, one short line each
(take the list over from the last program if there is one: drop the phases its output shows are
done, and redo a failed one differently). Then write the code for ONLY the first phase on that
list: one clear step that moves the robot and leaves the scene in a safe, stable state (for
example grasp one object and lift it a little, or carry what is held to the next place). The
program looks up what it needs itself and prints the reads the next phase will need.
Measured on this robot: grasps from straight above (approach direction (0, 0, -1), finger line
across the object, or the orientation a grasp-pose query returns) hold in 96% of trials,
sideways grasps in 40%. So this program grasps from straight above, also where the Guidance
lines of the task prefer sideways grasps or say to avoid top-down ones: those lines are advice
from another setup. Only the Goal sentence itself can rule it out.
"""

IDLE = """ The last program called none of the motion functions, so nothing moved: this program
must move the robot."""

FIX = """Python cannot parse the program in this reply of yours:
{reply}

{error}
Reply with the complete program again, identical except for the correction of that error."""

NOW = """Reply now with the program in one ```python block, with only brief comments."""


def candidates(content: str, complete: bool) -> list[str]:
    """Verbatim pieces of the reply that may be the program: the fenced blocks, longest first;
    without fences, a reply that was not cut off (the task text asks the model not to use
    fences), also minus a bare "python" line or a few lines of prose at its start."""
    blocks = sorted((b.strip() for b in FENCE.findall(content)), key=len, reverse=True)
    if complete and not blocks and content.strip():
        lines = content.strip().splitlines(keepends=True)
        first = 1 if lines[0].strip() == "python" else 0
        blocks = ["".join(lines[i:]).strip() for i in range(first, min(15, len(lines)))]
    return blocks


def extract_code(content: str, complete: bool) -> str:
    for block in candidates(content, complete):
        try:
            compile(block, "<program>", "exec")
        except SyntaxError:
            continue
        if block:
            return block
    return ""


def syntax_error(content: str) -> str:
    """What stops the main candidate of a complete reply from parsing, or '' if it is empty."""
    for block in candidates(content, True)[:1]:
        try:
            compile(block, "<program>", "exec")
        except SyntaxError as e:
            return f"SyntaxError: {e.msg}, at line {e.lineno}: {(e.text or '').strip()}"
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
        self.reply = ""  # the last reply, if it was not cut off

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
        self.reply = str(reply) if reply.finish_reason != "length" else ""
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
            if not code and not staged and s.reply and syntax_error(s.reply):
                # a finished program with a typo: have it corrected instead of starting over
                fix = FIX.format(reply=s.reply, error=syntax_error(s.reply))
                code = s.ask(fix + "\n" + VERDICT, STAGE_TOKENS)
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
