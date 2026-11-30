"""Verify-then-correct agent. The initial call follows CaP-X's vanilla harness.

This reproduces what CaP-X's ``capx/envs/launch.py`` does for the 7 RoboSuite privileged configs
(``env_configs/<task>/*_privileged.yaml``). Paths below are in the CaP-X fork at
``harness/capx``.

What CaP-X does per trial for these configs:

1. One model call. The prompt is a system message and one user message whose text is
   ``f"{task_prompt}\\nAPIs:\\n" + "\\n".join(docs)`` (``capx/envs/tasks/base.py:115-121`` and
   ``:139-151``); ``task.instruction`` is that ``task_prompt`` and ``task.api_docs`` that joined
   ``docs``. No in-context examples beyond what the task prompt and the API docstrings contain.
   The query goes through ``_query_initial_code`` (``capx/envs/trial.py:469-498``, no ensemble)
   with ``temperature=1.0`` and ``max_tokens=2048 * 10`` (``capx/envs/launch.py:55-59``), sent
   as ``{model, temperature, max_tokens, messages}`` for a model not in CaP-X's named lists
   (``capx/llm/client.py:232-238``).
2. Code extraction with ``_extract_code`` (``capx/utils/launch_utils.py:165-189``): the text
   after the first "```python\\n" and before the last "```", stripped; with no fences, the whole
   reply. It always returns exactly one block.
3. One execution of that block, then (unlike the base) verification for an ok run: see
   solve() for the read-only check, grounded-violation judge, and one correction.

Deviations, all forced by the leaderboard runner:

- The code runs through ``robot.run`` in a fresh process that has only the task's API functions
  in scope. CaP-X's exec namespace also held ``env``, ``APIS``, ``obs``, ``INPUTS`` and
  ``RESULT`` (``capx/envs/tasks/base.py:153-162``, ``:187-205``); the vanilla prompts never
  mention them, but model code that uses them fails here with a NameError. Persisting variables
  between blocks does not matter: there is only one block.
- A blank extracted block is not sent to ``robot.run`` (which refuses blank code); CaP-X would
  exec the empty string, which does nothing either.
- Model-server errors are not retried here. CaP-X retries 404/5xx answers every ~4 minutes
  (``capx/llm/client.py:246-258``) and reruns a whole trial on a 1000 s timeout
  (``capx/envs/runner.py:39-40``, ``:195-232``); here ``llm.chat`` raises, the episode ends,
  and ``bench train`` reruns episodes that failed because of the model server.
"""

from __future__ import annotations

import re
import time

from inkling_robo import BudgetExceeded, InklingError, LLM, Robot, Task

# capx/envs/tasks/base.py:115-117
SYSTEM_PROMPT = "You are a helpful assistant that generates Python code to directly solve the task."
# capx/envs/launch.py:55-59 (LaunchArgs defaults; the privileged configs do not override them)
TEMPERATURE = 1.0
MAX_TOKENS = 2048 * 10


def build_messages(instruction: str, api_docs: str) -> list[dict]:
    """CaP-X's ``_full_prompt`` (``capx/envs/tasks/base.py:118-121``, ``:139-151``)."""
    complete_prompt = f"{instruction}\nAPIs:\n{api_docs}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "text", "text": complete_prompt}]},
    ]


def extract_code(content: str) -> list[str]:
    """CaP-X's ``_extract_code`` (``capx/utils/launch_utils.py:165-189``), unchanged.

    The result is a substring of ``content``, so ``robot.run`` accepts it.
    """
    fence_start = "```python\n"
    fence_end = "```"
    if fence_start in content:
        content = content[content.find(fence_start) + len(fence_start) :]
    if fence_end in content:
        content = content[: content.rfind(fence_end)]
    return [str(content).strip()]


VERIFY_LIMIT_S = 220.0


def motion_names(api_docs: str) -> set[str]:
    return set(re.findall(r"([A-Za-z_]\w*)\s*\([^\n]*\)\s*->\s*None", api_docs))


def has_motion(code: str, api_docs: str) -> bool:
    names = motion_names(api_docs)
    if names:
        return any(re.search(rf"\b{re.escape(n)}\s*\(", code) for n in names)
    return bool(re.search(r"goto_|gripper", code))


def solve(task: Task, robot: Robot, llm: LLM) -> None:
    """Verify an ok run with model-written read-only code, then correct if needed.

    The task checker only runs after solve() returns, so a clean robot.run() says
    nothing about task success. The verification step must itself be model-written
    code and may call only read functions; the judge can then request one correction.
    Failed initial runs keep base behavior.
    """
    messages = build_messages(task.instruction, task.api_docs)
    started = time.monotonic()
    try:
        reply0 = llm.chat(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        print(f"call 0: finish={reply0.finish_reason} ct={reply0.completion_tokens}")
        code0 = extract_code(reply0)[0]
        if not code0:
            print("no initial code")
            return
        result0 = robot.run(code0)
        print(f"call 0: ok={result0.ok} stdout={result0.stdout[-200:]!r} stderr={result0.stderr[-200:]!r}")
        if not result0.ok or time.monotonic() - started > VERIFY_LIMIT_S:
            return

        messages.append({"role": "assistant", "content": str(reply0)})
        messages.append({
            "role": "user",
            "content": (
                "Your code finished without an exception, but that does NOT mean the task "
                "succeeded; no checker has run. Write Python code only that queries the "
                "current scene with read-only API functions and prints concise measurements "
                "needed to judge whether the task goal is now satisfied (object poses and "
                "relevant relationships/state). It must call no motion/gripper functions. "
                "Do not explain; output executable code only."
            ),
        })
        reply1 = llm.chat(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        print(f"call 1 verify: finish={reply1.finish_reason} ct={reply1.completion_tokens}")
        code1 = extract_code(reply1)[0]
        if not code1 or has_motion(code1, task.api_docs):
            print("verification unusable (empty or contains motion)")
            return
        result1 = robot.run(code1)
        print(f"call 1 verify: ok={result1.ok} stdout={result1.stdout[-500:]!r} stderr={result1.stderr[-200:]!r}")
        # A verification snippet can print all useful measurements and then trip on
        # a later line. Keep the measurements instead of discarding them; only
        # require some stdout to judge from.
        if not result1.stdout.strip() or time.monotonic() - started > VERIFY_LIMIT_S + 100:
            print("verification produced no stdout; skipping judge")
            return

        messages.append({"role": "assistant", "content": str(reply1)})
        messages.append({
            "role": "user",
            "content": (
                f"Verification output:\nstdout:\n{result1.stdout[-3000:]}\n"
                f"stderr:\n{result1.stderr[-1000:]}\n"
                "Judge from these measurements and the task instruction whether the goal is "
                "already satisfied. Default to DONE: if they are consistent with the goal, "
                "even if the pose could be prettier, reply exactly DONE. Only correct when a "
                "measured value clearly violates the stated goal. In that case reply with "
                "executable Python whose FIRST line is a comment of the form "
                "'# VIOLATION: <measured value> vs <goal requirement>', followed by code that "
                "continues from the current unreset scene: re-query state and make only the "
                "corrective motions. Do not refine or restart an already successful "
                "placement/grasp/lift. No prose outside code."
            ),
        })
        reply2 = llm.chat(messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
        print(f"call 2 judge: finish={reply2.finish_reason} ct={reply2.completion_tokens} content={str(reply2)[:120]!r}")
        text2 = str(reply2).strip()
        if text2 == "DONE":
            print("judge: done")
            return
        code2 = extract_code(reply2)[0]
        first_line = next((ln.strip() for ln in code2.splitlines() if ln.strip()), "")
        if not first_line.startswith("# VIOLATION:"):
            # No grounded objection: treat as done rather than risk moving an
            # already-successful scene based on a vague critique.
            print(f"judge: no grounded violation, treating as done ({first_line[:80]!r})")
            return
        result2 = robot.run(code2)
        print(f"call 2 correction: ok={result2.ok} stdout={result2.stdout[-300:]!r} stderr={result2.stderr[-300:]!r}")
    except BudgetExceeded:
        print("budget exhausted")
    except InklingError as exc:
        print(f"inkling error {type(exc).__name__}: {exc}")
