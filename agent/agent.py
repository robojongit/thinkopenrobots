"""Multi-step agent: inspect, act, check, repair.

Every robot action comes from code the model writes in this episode. The agent only builds
prompts, extracts code from replies, runs it with ``robot.run`` and feeds the output back.

Steps:
1. Inspect: the model writes a short read-only script that prints the scene state it needs.
2. Act: with the printed state, the model writes the code that does the task.
   If a reply has no code (all tokens spent on reasoning), ask again with the end of that
   reasoning and a request for code now. If the code does not compile, ask for a fix.
3. Check: the model sees the output of its code and either replies DONE or writes code that
   continues from the current state. This repeats while time and tokens allow.

Time is the tightest budget (400 s, and the model writes roughly 90 tokens a second), so each
call's ``max_tokens`` is limited by the time that is left.
"""

from __future__ import annotations

import re
import time

from inkling_robo import LLM, BudgetExceeded, InklingError, Robot, Task

# Episode budget (final values from the rules), with safety margins.
TIME_LIMIT_S = 400.0
TIME_MARGIN_S = 30.0
TOKEN_LIMIT = 66_000
TOKEN_MARGIN = 1_500
CALL_LIMIT = 10
TOKENS_PER_SECOND = 80.0  # conservative model speed, reasoning included

TEMPERATURE = 0.7
INSPECT_MAX_TOKENS = 4_000
ACT_MAX_TOKENS = 14_000
RECOVER_MAX_TOKENS = 6_000
CHECK_MAX_TOKENS = 6_000
MAX_REPAIRS = 7  # code blocks after the first act block; time and calls also limit it
OUTPUT_CHARS = 2_500
REASONING_TAIL_CHARS = 3_000

SYSTEM_PROMPT = """You control a robot in simulation by writing Python code. You work in steps:
you write code, the code runs, you see its printed output, then you write the next step.

How code runs:
- Each code block runs in a NEW Python process with the robot API functions already defined.
  Variables, imports and functions do NOT carry over between blocks: import numpy again and
  read poses again in every block.
- The scene is NOT reset between blocks: each block starts where the last one stopped.
- Only printed output comes back to you. Print what you need to see.

Rules for good code:
- Read each function's "Returns" section and unpack exactly that many values.
- Do not assume the starting layout. Read the poses of every object the goal mentions and
  check how they relate (for example, whether one object rests on another or blocks the
  path) before you plan the motions.
- Positions are in meters. Check signs, frames and quaternion order (wxyz) in the docs.
- Move in safe stages: approach above a target, descend, act, then retreat upward.
- At the end of every block, print the final poses of the objects that the goal is about,
  so that you can check the result.

Answer format: think briefly (time is limited, about 6 minutes for the whole task, and
long thinking runs out of time), then give exactly one code block:
```python
# code
```
"""

INSPECT_ASK = """Step 1 (inspect). Write a SHORT script that only READS and prints the state you
need to plan: object poses, sizes, gripper poses. Do not call any function that moves the
robot in this step. Think very briefly."""

ACT_ASK = """Output of your inspection script:
{output}

Step 2 (act). Write code that achieves the goal. Read the poses again inside the code (do not
paste numbers from above). Print the state at the end.
Write the whole solution in this block when you can. Use the names and values printed
above; do not spend a block only on trying names. Only when one part depends on a result
you cannot predict (for example how an object sits after a grasp), stop after that part and
print what you need; you will see the result and continue in the next block."""

RECOVER_ASK = """You used all your tokens to think and wrote no code. The end of your reasoning was:
...{tail}

Write the code now, with very little further thinking. One ```python block."""

SYNTAX_ASK = """That code does not compile: {error}
Write the corrected code. One ```python block."""

CHECK_ASK = """Your code ran. ok={ok}
stdout:
{stdout}
stderr:
{stderr}
Robot state: {state}

Step 3 (check). Compare the printed final state with the goal.
- Sizes and poses from the API are approximate: a mismatch of 1-2 cm or a few degrees is
  measurement error, not a failure. Never undo a result that already looks right.
- If the goal is met (or you cannot tell and nothing shows a failure), reply with only: DONE
- If it is clearly not met, or the code raised an error, write code that continues from the
  CURRENT state (the scene was not reset) to finish the goal. One ```python block."""

FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(content: str) -> str:
    """The last fenced block, else the whole reply if it compiles. Always a substring."""
    blocks = [b for b in FENCE_RE.findall(content) if b.strip()]
    if blocks:
        return blocks[-1]
    if "```" in content:
        # An unclosed fence (cut by max_tokens): take what follows it.
        after = content[content.rfind("```") :].split("\n", 1)
        return after[1] if len(after) == 2 else ""
    text = content.strip()
    if text and compiles(text) is None:
        return text
    return ""


def compiles(code: str) -> str | None:
    try:
        compile(code, "<model>", "exec")
    except SyntaxError as exc:
        return f"{exc.msg} (line {exc.lineno})"
    return None


def clip(text: str, limit: int = OUTPUT_CHARS) -> str:
    text = (text or "").strip()
    if not text:
        return "(empty)"
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n...[cut]...\n" + text[-half:]


def compact_state(robot: Robot) -> str:
    try:
        state = robot.observe()
    except InklingError as exc:
        return f"(unavailable: {exc})"
    parts = []
    for key, value in state.items():
        try:
            nums = [round(float(v), 3) for v in value]
            parts.append(f"{key}={nums}")
        except (TypeError, ValueError):
            parts.append(f"{key}={value}")
    return "; ".join(parts)


class Session:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.start = time.monotonic()
        self.tokens = 0
        self.calls = 0

    def seconds_left(self) -> float:
        return TIME_LIMIT_S - TIME_MARGIN_S - (time.monotonic() - self.start)

    def ask(self, messages: list[dict], cap: int) -> str | None:
        """One model call, or None when the budget does not allow a useful one."""
        prompt_estimate = sum(len(str(m["content"]).encode()) for m in messages)
        by_time = int((self.seconds_left() - 10) * TOKENS_PER_SECOND)
        by_tokens = TOKEN_LIMIT - TOKEN_MARGIN - self.tokens - prompt_estimate
        max_tokens = min(cap, by_time, by_tokens)
        if self.calls >= CALL_LIMIT or max_tokens < 800:
            print(f"stop: calls={self.calls} max_tokens={max_tokens}")
            return None
        note = (
            f"\n\n(Token limit for this reply, thinking included: {max_tokens}. "
            "A reply cut off by the limit is lost.)"
        )
        last = dict(messages[-1])
        last["content"] = str(last["content"]) + note
        messages = messages[:-1] + [last]
        reply = self.llm.chat(messages, temperature=TEMPERATURE, max_tokens=max_tokens)
        self.calls += 1
        self.tokens += reply.prompt_tokens + reply.completion_tokens
        print(
            f"call {self.calls}: finish={reply.finish_reason} max_tokens={max_tokens} "
            f"prompt={reply.prompt_tokens} completion={reply.completion_tokens} "
            f"t={time.monotonic() - self.start:.0f}s"
        )
        self.last_reasoning = reply.reasoning or ""
        return str(reply)


def get_code(session: Session, messages: list[dict], cap: int) -> str | None:
    """Ask for code; recover from a reply with no code and from code that does not compile.

    On success the reply's code is appended to ``messages`` as the assistant turn.
    """
    reply = session.ask(messages, cap)
    if reply is None:
        return None
    if reply.strip().strip("`*. ").upper() == "DONE":
        return "DONE"
    code = extract_code(reply)
    if not code.strip():
        tail = session.last_reasoning[-REASONING_TAIL_CHARS:]
        retry = messages + [
            {"role": "assistant", "content": reply.strip() or "(no answer)"},
            {"role": "user", "content": RECOVER_ASK.format(tail=tail)},
        ]
        reply = session.ask(retry, RECOVER_MAX_TOKENS)
        if reply is None:
            return None
        code = extract_code(reply)
        if not code.strip():
            return None
    error = compiles(code)
    if error is not None:
        retry = messages + [
            {"role": "assistant", "content": f"```python\n{code}```"},
            {"role": "user", "content": SYNTAX_ASK.format(error=error)},
        ]
        reply = session.ask(retry, RECOVER_MAX_TOKENS)
        if reply is None:
            return None
        code = extract_code(reply)
        if not code.strip() or compiles(code) is not None:
            return None
    messages.append({"role": "assistant", "content": f"```python\n{code}```"})
    return code


def solve(task: Task, robot: Robot, llm: LLM) -> None:
    session = Session(llm)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Task:\n{task.instruction.strip()}\n\nAPIs:\n{task.api_docs.strip()}"
            f"\n\n{INSPECT_ASK}",
        },
    ]
    try:
        code = get_code(session, messages, INSPECT_MAX_TOKENS)
        if code is None or code == "DONE":
            return
        result = robot.run(code)
        print(f"inspect run: ok={result.ok}")
        output = clip(result.stdout + ("\n" + result.stderr if result.stderr else ""))
        messages.append({"role": "user", "content": ACT_ASK.format(output=output)})

        cap = ACT_MAX_TOKENS
        repairs = -1
        while True:
            code = get_code(session, messages, cap)
            if code is None or code == "DONE":
                print(f"end: {code}")
                return
            result = robot.run(code)
            print(f"run: ok={result.ok}")
            messages.append(
                {
                    "role": "user",
                    "content": CHECK_ASK.format(
                        ok=result.ok,
                        stdout=clip(result.stdout),
                        stderr=clip(result.stderr, 1500),
                        state=compact_state(robot),
                    ),
                }
            )
            cap = CHECK_MAX_TOKENS
            repairs += 1
            if repairs > MAX_REPAIRS:
                print("end: repair limit")
                return
    except BudgetExceeded as exc:
        print(f"budget exceeded: {exc}")
    except InklingError as exc:
        print(f"error: {type(exc).__name__}: {exc}")
