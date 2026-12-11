"""Loop detection: the cycle guard on generated ids and the tool-call loop guards on a transcript.

Two independent guards, both there to end a reply that would otherwise repeat forever:

* the cycle guard (`repeated_cycle`, `reasoning_repeat_coverage`) looks at the generated ids: one
  token repeated, a phrase cycled, or a long periodic tail.  Its cost is bounded - it reads only the
  tail window, never the whole reply.
* the tool-loop guard (`mcp_calls_in_history`, `stuck_in_a_loop`, `looping_tools`) looks at the
  transcript: an MCP client re-sends the whole conversation each round, so a call already answered
  three times, or a tail that keeps retrying, is a loop the per-request guard cannot see.
"""
import collections
import json
import re

# ------------------------------------------------------------------------------------------------ cycle guard
LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)
LOOP_COVERAGE = 0.25             # the share of the last 2,000 words inside 12-word passages seen three times
LOOP_HISTORY_WORDS = 30000       # how far back the passages are counted (bounds the cost of a look)
LOOP_HISTORY_CHARS = 400000      # chars kept of the reasoning: 30000 words fit well inside it, and a
                                 # bound here keeps the per-token append cost constant on a long reply
LOOP_TAIL_CHARS = 2048           # chars at the end of the reasoning also checked for a short period (#1753)
LOOP_TAIL_PERIOD = 64            # a period at most this long in that tail reads as a fully repeated window
# #606 sees one token repeated; a loop can also cycle a whole phrase (a paragraph, a tool call, a table row).
# Every LOOP_CYCLE_CHECK ids the tail is checked for a block of at most LOOP_CYCLE_PERIOD ids repeated
# LOOP_CYCLE_REPEATS times and spanning at least LOOP_CYCLE_MIN ids.  That ends the reply as "length".
LOOP_CYCLE_PERIOD = 512           # a whole paragraph repeated can be 200 ids; 128 missed it (#widen)
LOOP_CYCLE_REPEATS = 3
LOOP_CYCLE_MIN = 96
LOOP_CYCLE_LEAST = 3            # 2 would match "abab" runs; 3 still needs a span of LOOP_CYCLE_MIN ids
LOOP_CYCLE_CHECK = 16
LOOP_RECOVERY_LIMIT = 1          # one resume of a repeated reasoning; after it the cycle guard ends the reply


def repeated_cycle(ids, period=LOOP_CYCLE_PERIOD, repeats=LOOP_CYCLE_REPEATS, least=LOOP_CYCLE_MIN):
    """The length of the shortest block repeated at the end of ids, or 0 when the tail is not a cycle.

    Only whole repeats count, and a single token is left to repeat_stop_tokens.  ``least`` keeps a short
    block from matching on a handful of ids: it must cover that many ids in total.

    A cycle of period p has ids[n-1] == ids[n-1-p] (the last term of the final check), so p is only a
    candidate when the last id appears p back.  The last id's recent occurrences are read from a window
    of at most ``period`` + 1 ids, so a candidate list is built from the tail alone: the cost does not
    grow with the reply, and the answer is the one a scan of every period gives.
    """
    n = len(ids)
    if n < 2:
        return 0
    top = min(period, n)
    last = ids[n - 1]
    # Candidate periods, shortest first: p is possible only when the last id repeats p back.
    candidates = [p for p in range(LOOP_CYCLE_LEAST, top + 1) if ids[n - 1 - p] == last]
    for p in candidates:
        need = max(repeats, -(-least // p))          # ceil(least / p)
        span = p * need
        if span > n:
            continue                                # a longer period needs an even longer tail
        start = n - span
        if all(ids[start + i] == ids[start] for i in range(1, p)):
            continue                                # one token repeated: repeat_stop_tokens' job
        # Element-wise from the tail: the first mismatch rejects p, and most do at once.
        if all(ids[k] == ids[k - p] for k in range(n - 1, start + p - 1, -1)):
            short = next((q for q in range(2, int(p ** 0.5) + 1) if p % q == 0
                          and (all(ids[start + i] == ids[start + (i % q)] for i in range(p))
                               or all(ids[start + i] == ids[start + (i % (p // q))] for i in range(p)))), None)
            if short is None:
                return p                            # not itself a shorter cycle ("abab")
    return 0


def reasoning_repeat_coverage(text):
    """Coverage of recent words by 12-word passages seen at least three times.

    Only reasoning is supplied. The history (the last LOOP_HISTORY_WORDS words) detects repeated verification passes
    separated by long code drafts; the recent window excludes old repetitions.  #1753: a loop can also be one long
    word (a 24k-digit string cycling an 11-digit pattern): the word split makes it a single word and no word count
    grows, and #606's token run never grows either (the tokenizer has no multi-digit tokens), so before the word
    count the last LOOP_TAIL_CHARS chars are checked for a period of at most LOOP_TAIL_PERIOD, and a periodic tail
    reads as full coverage: it is all of the recent output, repeated.
    """
    tail = text[-LOOP_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_HISTORY_WORDS:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


# ------------------------------------------------------------------------------------------------ tool-loop guard
FAILED_TOOL_ANSWER = re.compile(
    r"^\s*(error|failed|failure|invalid|refused|rejected)\b"
    r"|validation failed|failed to connect|not listening|fetch failed"
    r"|does not appear to speak mcp|is not a valid",
    re.IGNORECASE,
)


def _args_key(arguments) -> str:
    """A call's arguments as the guard's key text: JSON with sorted keys when it parses, else the raw text."""
    if isinstance(arguments, str):
        try:
            return json.dumps(json.loads(arguments), sort_keys=True, ensure_ascii=False)
        except ValueError:
            return arguments
    try:
        return json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(arguments)


def mcp_call_key(call) -> tuple[str, str]:
    """A tool call as one key: its name and its canonical arguments.

    The in-request guard and the transcript guard both key on this, so a call a client repeats across requests
    meets the same key the round before it made.  A value that does not serialise (it never comes from a parsed
    tool block) falls back to its repr."""
    return str(call.name), _args_key(call.arguments)


def mcp_calls_in_history(messages) -> dict[tuple[str, str], int]:
    """How many times each MCP call already ran in this conversation: {(name, arguments): count}.

    An MCP client sends every round as a fresh request carrying the whole transcript, so round 4's repeat of
    round 3 never meets round 3 inside one call to run_with_mcp: the loop survives every per-request guard and the
    client hangs.  Reading the transcript back is what lets the guard see the loop the user sees.

    Only calls a tool message really answered count.  A call with no answer never ran here (the client's own tools
    end the turn instead).  An answer that is an error counts too: the 2026-12-06 pi session looped because the
    model wrote `{"action": "status"}` against a blender schema that wanted `{"tool": ...}`, every call came back
    `Validation failed`, the guard skipped every one of them as "not a repeat", and the turn never ended.  A model
    that keeps retrying one broken call is exactly the loop this guard exists to stop."""
    counts: dict[tuple[str, str], int] = {}
    if not messages:
        return counts
    answers: dict[str, str] = {}                  # call id -> its tool message's text
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        text = message.get("content")
        if isinstance(text, list):
            text = " ".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
        answers[str(message.get("tool_call_id") or "")] = str(text or "")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or ():
            if not isinstance(call, dict):
                continue
            fn = (call or {}).get("function")
            if not isinstance(fn, dict):
                continue
            answer = answers.get(str((call or {}).get("id") or ""))
            if answer is None:
                continue
            key = (str(fn.get("name") or ""), _args_key(fn.get("arguments")))
            counts[key] = counts.get(key, 0) + 1
    return counts


def _answer_key(message: dict) -> tuple:
    """An assistant answer as one comparable key: its text and every call it wrote."""
    calls = tuple(sorted(
        (str((call.get("function") or {}).get("name") or ""),
         _args_key((call.get("function") or {}).get("arguments")))
        for call in message.get("tool_calls") or () if isinstance(call, dict)
    ))
    return (str(message.get("content") or "").strip(), calls)


def stuck_in_a_loop(messages, counts=None) -> bool:
    """True when the conversation tail is a tool loop that must end in words.

    Two shapes, both seen on 2026-12-06 with Qwen4:
    * the same answer twice in a row - the model copies itself verbatim instead of
      reading the new tool result, so the next round cannot go anywhere else;
    * three failed tool answers in a row - each error feeds the next attempt
      (blender validation, a dead MCP server) and the turn never ends.

    Only the tail counts: a failure early in a long session is normal work.
    ``counts`` is ``mcp_calls_in_history(messages)`` when the caller already has it.
    """
    # One exact call repeated three times is the exact-repeat guard's case: it drops that tool and keeps the
    # rest.  Ending every tool here would starve a model that is only stuck on one broken call.
    if counts is None:
        counts = mcp_calls_in_history(messages)
    if any(n >= 3 for n in counts.values()):
        return False
    answers = [m for m in messages or []
               if isinstance(m, dict) and m.get("role") == "assistant"]
    if len(answers) >= 2 and _answer_key(answers[-1]) == _answer_key(answers[-2]):
        return True
    failed = 0
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "tool":
            text = message.get("content")
            if isinstance(text, list):
                text = " ".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
            if FAILED_TOOL_ANSWER.search(str(text or "")):
                failed += 1
                if failed >= 3:
                    return True
            else:
                return False
        elif role in ("assistant", "system"):
            continue
        else:
            break
    return False


def looping_tools(messages, tools) -> list:
    """The request's own tools whose exact call already came back three times in this conversation.

    The 2026-12-06 pi loop was a *client* MCP tool: the blender proxy ran it, so run_with_mcp never saw a
    call and the guard above never fired.  The one place the server can end such a loop is the offer: a tool
    the model has already called three times with the same arguments is not put in front of it again, so the
    next answer is words.  Only an exact repeat counts; the same tool with new arguments is not a loop.

    A stuck tail (see ``stuck_in_a_loop``) drops every tool, not just one: a model that
    copies its own answer or keeps retrying failed calls will not leave the loop while
    any tool is still offered."""
    counts = mcp_calls_in_history(messages)
    if stuck_in_a_loop(messages, counts):
        return []
    looping = {name for (name, _args), n in counts.items() if n >= 3}
    if not looping:
        return tools
    return [t for t in tools or [] if str(t.get("name") or "") not in looping]
