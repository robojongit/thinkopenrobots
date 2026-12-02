"""Status check, then act, re-checking after every run.

1. Status: the model writes a read-only program that prints the scene state relevant to the goal
   and ends with a line ``GOAL_MET: True`` or ``GOAL_MET: False``. We run it.
2. Act: the model writes one complete program for the whole goal; we run it, then re-run the
   status program, and show the model both outputs. Later turns fix or continue stage by stage.
3. Repeat until the status program reports the goal met, the model says DONE, or the budget
   runs out. Re-running the status program costs no model call; it gives the model fresh
   ground truth every turn and stops us from "fixing" a goal that is already met.

Each call sends only the task, the STATUS exchange and the latest turn, plus a one-line summary
per earlier program: the token budget counts every prompt, and resending the whole history
used it up. A reply without code is answered by asking again at a lower thinking effort.
Nothing here is task specific: the instruction and API docs come from the task.
"""

from __future__ import annotations

import re
import time

from inkling_robo import LLM, BudgetExceeded, LLMError, Robot, Task

WALL_S = 400
MAX_TOKENS = 12000
TEMPERATURE = 1.0
MAX_RUNS = 8
OUTPUT_CHARS = 2500
EFFORT = {"role": "system", "content": "Thinking effort level: 0.2"}
GOAL_MET = re.compile(r"GOAL_MET:\s*True")
DOC_FUNCTION = re.compile(r"^(\w+)\(", re.MULTILINE)
IDLE = """ Your last program called none of the motion functions, so nothing moved; your STATUS
program already prints the scene, so this turn must move the robot."""

SYSTEM = """You control a simulated robot by writing Python code that is executed for you.
Work in turns. Each turn, reply with exactly one ```python code block (any instruction about not
using code fences does not apply here). The robot functions are already defined as globals: call
them directly and never import them. Import numpy or scipy yourself if needed.
Each code block runs in a fresh Python process: variables do not carry over between turns, but
the robot and the objects stay where the previous code left them; nothing is ever reset.
Measured positions are physical: objects resting on each other can sit about 1 cm closer than
their bounding boxes suggest, so judge contact and placement with about 1.5 cm tolerance.
Physical facts: lifting an object also lifts whatever rests on top of it, and a gripper coming
down from above runs into whatever is on top. To move an object that has something resting on
it, first move the top object away and set it down on free table space. While carrying a grasped
object, keep the gripper orientation fixed: the object then keeps the offset from the gripper
that you measure right after grasping. To place something, move above the target, lower it
gently, open the gripper, then move the gripper straight up and away.
Motion commands place the fingertip point at the position you give, but a gripper pose read may
report the wrist instead, about 10 cm back along the approach direction. So after a move, judge
the position by comparing the read with your command (a steady offset along the approach
direction means it arrived), and judge a grasp by whether the object moved with the gripper. If
the read orientation differs a lot from the one you commanded, that pose was unreachable: pick
another orientation (pointing straight down is the most reachable)."""

STATUS = """{task}

APIs:
{api}

Before acting, write a STATUS program. It must use ONLY the read/query functions (never move
the robot) and print:
- the positions (and sizes, if the API provides them) of the objects the goal involves, and how
  they are arranged relative to each other right now (for example which object is on top of
  which);
- as its very last line, exactly `GOAL_MET: True` or `GOAL_MET: False`, from a strict check of
  every condition in the goal: True only when the goal is fully achieved as the instruction
  describes (for example released, resting in its final place, fully inserted), not when it is
  merely close.
We will run this same program again after every action program, so it must work in any state
of the scene (for example after objects moved or fell)."""

ACT = """Output of your STATUS program:
{output}

Compare this with what the goal assumes and note anything unexpected (for example an object
that is already somewhere else, or one object blocking another). This is an ACTION turn: your
STATUS program runs automatically after it, so do not inspect again. Write ONE complete program
that moves the robot and achieves the whole goal from this state: do every phase in order
(for example clear the way, grasp, lift, carry, place, release, move clear), checking between
phases with reads and printing progress. Query poses inside the program instead of hard-coding
numbers."""

STATUS_FIX = """Your STATUS program failed:
{output}

Reply with the corrected STATUS program. Remember that the robot functions are already defined:
do not import them."""

REVIEW = """Your earlier programs, oldest first (first comment line, then last output line):
{history}

Your last program:
```python
{code}
```
Its output:
{output}

Your STATUS program, run again now:
{status}

The goal is not met yet.{idle} Decide what to do next from the current state (nothing was reset)
and write a program that moves the robot: the next stage, or a fix for what went wrong,
starting with a comment line on what it does. Query poses again first and print what it
achieved. If you are certain the goal is in fact met and your STATUS check is wrong, reply with
only the word DONE."""

NO_CODE = """Your reply contained no ```python code block. Reply now with the program in one
```python block, with only brief comments."""

FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(content: str) -> str:
    """The longest fenced block, else the whole reply. Always a substring of ``content``."""
    blocks = [b.strip() for b in FENCE.findall(content)]
    blocks = [b for b in blocks if b]
    if blocks:
        return max(blocks, key=len)
    return content.strip()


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
    def __init__(self, llm: LLM, start: float) -> None:
        self.llm = llm
        self.start = start
        self.head: list[dict] = [{"role": "system", "content": SYSTEM}]

    def left(self) -> float:
        return WALL_S - (time.monotonic() - self.start)

    def ask(self, prompt: str, keep: bool = False) -> str:
        """Ask for code; re-ask once at low effort if the reply has none. Returns code or ''.

        The exchange is sent after ``head``; with ``keep`` it is added to ``head`` for later
        calls (used for the STATUS turn)."""
        messages = [*self.head, {"role": "user", "content": prompt}]
        for attempt in range(2):
            reply = self.llm.chat(
                messages + [EFFORT] * attempt, temperature=TEMPERATURE, max_tokens=MAX_TOKENS
            )
            print(
                f"reply: finish={reply.finish_reason} prompt={reply.prompt_tokens} "
                f"completion={reply.completion_tokens} t={time.monotonic() - self.start:.0f}s"
            )
            if str(reply).strip():
                messages.append({"role": "assistant", "content": str(reply)})
            if not FENCE.search(reply) and "DONE" in reply:
                return ""
            code = extract_code(reply) if FENCE.search(reply) or attempt else ""
            if code:
                if keep:
                    self.head = messages
                return code
            if self.left() < 60:
                return ""
            messages.append({"role": "user", "content": NO_CODE})
        return ""


def solve(task: Task, robot: Robot, llm: LLM) -> None:
    s = Session(llm, time.monotonic())
    motions = set(DOC_FUNCTION.findall(task.api_docs)) - set(dir(robot.api))
    try:
        status_code = s.ask(STATUS.format(task=task.instruction, api=task.api_docs), keep=True)
        result = robot.run(status_code) if status_code else None
        if result is not None and not result.ok:
            status_code = s.ask(STATUS_FIX.format(output=show(result)), keep=True) or status_code
            result = robot.run(status_code)
        status = show(result) if result is not None else "(no status program)"
        print(f"status: {status.splitlines()[-1]}")

        code = s.ask(ACT.format(output=status))
        history: list[str] = []
        for run in range(MAX_RUNS):
            if not code:
                print("no code to run: done or gave up")
                return
            result = robot.run(code)
            status = show(robot.run(status_code)) if status_code else "(no status program)"
            if "GOAL_MET:" not in status:
                status += "\n(This output has no GOAL_MET line: fix the STATUS check in your head.)"
            met = bool(GOAL_MET.search(status))
            print(f"run {run}: ok={result.ok} goal_met={met}")
            if met or s.left() < 90:
                return
            output = show(result)
            idle = IDLE if motions and not any(f"{m}(" in code for m in motions) else ""
            prompt = REVIEW.format(
                history="\n".join(history) or "(none)",
                code=code,
                output=output,
                status=status,
                idle=idle,
            )
            history.append(summary(code, output))
            code = s.ask(prompt)
    except (BudgetExceeded, LLMError) as e:
        print(f"stopped: {type(e).__name__}: {e}")
