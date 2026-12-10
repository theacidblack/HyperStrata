"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

LOGGER = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        self._compile(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_source(cls, source: str) -> "ChatTemplate":
        """The same template from the model's own `tokenizer.chat_template`, without a pack file."""
        self = cls.__new__(cls)
        self._compile(source)
        return self

    def _compile(self, source: str) -> None:
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.filters["from_json"] = json.loads           # a template may read a call's arguments with it
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.effort = effort_spec(source)       # the template's own levels and default, or None (see effort_spec)
        # transformers' {% generation %} marks the assistant's text for training; here it is a
        # block that always renders
        source = re.sub(r"({%-?\s*)endgeneration(\s*-?%})", r"\1endif\2", source)
        self.template = env.from_string(re.sub(r"({%-?\s*)generation(\s*-?%})", r"\1if true\2", source))
        self.caps = self._detect_caps()

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        # Do not use completed empty assistant turns as examples for the next reply. Keep the final message.
        # (#843.  HYPER_KEEP_EMPTY_TURNS=1 renders them as before.)
        messages = [m for i, m in enumerate(messages)
                    if i == len(messages) - 1 or os.environ.get("HYPER_KEEP_EMPTY_TURNS") == "1" or not (isinstance(m, dict) and m.get("role") == "assistant"
                                                      and not _text_of(m.get("content")).strip()
                                                      and not _has_image(m.get("content")) and not m.get("tool_calls"))]
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)

    def _detect_caps(self) -> dict[str, bool]:
        """llama.cpp's capability names, checked at load time against this template and Hyper's tool-call format.
        These are rendering hints, not a guarantee that the model will follow a request."""
        def render(messages, tools=None):
            try:
                return self.render(messages, tools=tools)
            except Exception as exc:                # noqa: BLE001 - a hint only: never stop the server for a probe
                # A template may reject a role or feature (a custom one may fail in any way): the feature is off,
                # discovery still answers for the others, and the start-up goes on.
                LOGGER.debug("chat template capability probe failed: %s", exc, exc_info=True)
                return ""

        user = {"role": "user", "content": "hyper_caps_user"}
        tools = [{"name": f"hyper_caps_call_{i}", "description": "hyper_caps_description",
                  "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
                 for i in range(2)]
        tool_prompt = render([user], tools)

        def calls_supported(count):
            calls = [{"name": f"hyper_caps_call_{i}", "arguments": {"arg": f"hyper_caps_arg_{i}"}}
                     for i in range(count)]
            messages = [user, {"role": "assistant", "content": "",
                               "tool_calls": [{"function": call} for call in calls]}]
            replies = [f"hyper_caps_result_{i}" for i in range(count)]
            messages += [{"role": "tool", "content": reply} for reply in replies] + [user]
            prompt = render(messages, tools)
            # Instructions include example XML and literal tag names, which are not model output. Parse only
            # complete calls to our probe functions, using the same body parser as OutputParser.
            bodies = re.findall(r"<tool_call>\s*(<function=hyper_caps_call_\d+>.*?</function>)\s*</tool_call>",
                                prompt, re.S)
            try:
                parsed = [parse_tool_call(body) for body in bodies]
            except ValueError:
                return False
            return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
                and all(reply in prompt for reply in replies)

        history = [user, {"role": "assistant", "content": "hyper_caps_answer",
                          "reasoning_content": "hyper_caps_reasoning"}, user]
        return {"supports_tools": all(s in tool_prompt for s in
                                      ("hyper_caps_call_0", "hyper_caps_description", "<tool_call>", "<function=")),
                "supports_tool_calls": calls_supported(1),
                "supports_system_role": "hyper_caps_system" in render(
                    [{"role": "system", "content": "hyper_caps_system"}, user]),
                "supports_parallel_tool_calls": calls_supported(2),
                "supports_preserve_reasoning": "hyper_caps_reasoning" in render(history)}


# ------------------------------------------------------------------------------------------------ requests
# The content-part types the readers take as text (a part with no type that has a "text" field reads as text too)
TEXT_PARTS = ("text", "input_text", None)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   TEXT_PARTS)


IMAGE_PARTS = ("image_url", "input_image", "image")

# Thinking levels.  A template that declares its own level list (the Qwen3.8 and Qwen4 templates write one
# in a `reasoning_effort not in (...)` guard) decides both the accepted levels and the default; see
# effort_spec().  A template that declares no such list (Flint, Inkling 2, the Qwen3.8 fine-tune pack) has
# no list to read, so this table is kept as the exact fallback: the same spellings, the same ids, as before.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}

# The names a template may declare as a thinking level, in the order an error message lists them.
LEVEL_NAMES = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "maximum")
_LEVEL_SET = frozenset(LEVEL_NAMES)
_GUARD_RE = re.compile(r"not\s+in\s*[\(\[]([^\)\]]*)[\)\]]")
_LITERAL_RE = re.compile(r"['\"]([a-z]+)['\"]")
_DEFAULT_RE = re.compile(r"reasoning_effort\s*\|\s*default\(\s*['\"]([a-z]+)['\"]")
_SET_DEFAULT_RE = re.compile(r"set\s+reasoning_effort\s*=\s*['\"]([a-z]+)['\"]")


def effort_spec(source: str | None) -> dict | None:
    """The thinking levels a template declares and its own default, read from the template source itself.

    A template with `reasoning_effort not in ('xhigh', 'high', 'low', 'off')` declares exactly those levels:
    a request outside the list is refused.  Its default is the value in `reasoning_effort|default('high')`
    or `set reasoning_effort = 'high'`.  Returns None when the template declares no explicit list; the
    caller then keeps the old EFFORT table unchanged.
    """
    if not source:
        return None
    levels: list[str] = []
    for m in _GUARD_RE.finditer(source):
        names = [n for n in _LITERAL_RE.findall(m.group(1)) if n in _LEVEL_SET]
        if len(names) >= 2:
            levels = names
            break
    if not levels:
        return None
    m = _DEFAULT_RE.search(source) or _SET_DEFAULT_RE.search(source)
    default = m.group(1) if m and m.group(1) in _LEVEL_SET else levels[0]
    return {"levels": tuple(levels), "default": default}


def _known_level(spec: dict, key: str) -> str | None:
    """A client spelling resolved into the template's own levels, or None when the template has no such level."""
    levels = spec["levels"]
    if key in levels:
        return key
    alias = EFFORT.get(key)
    if alias and alias in levels:
        return alias
    # #728: `high` means the top level on templates that spell it `xhigh`.
    if key == "high" and "xhigh" in levels:
        return "xhigh"
    return None


def effort_kwargs(value, spec: dict | None = None) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.

    `spec` is the model's own template spec (ChatTemplate.effort, from effort_spec); with it the accepted
    levels and the default are the template's.  Without one, the old EFFORT table applies unchanged.
    Unknown values are a 400, not a crash.
    """
    if value is None or value == "":
        return {"reasoning_effort": spec["default"]} if spec else {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if spec is None:
        if key not in EFFORT:
            raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high")
        level = EFFORT[key]
        return {"enable_thinking": False} if level is None else {"reasoning_effort": level}
    if key in ("none", "off", "minimal", "disabled", "false"):
        return {"enable_thinking": False}
    level = _known_level(spec, key)
    if level is None:
        names = [n for n in LEVEL_NAMES if n in spec["levels"] or n == "off"]
        use = ", ".join(names[:-1]) + (" or " + names[-1] if len(names) > 1 else "")
        raise ValueError(f"unknown reasoning effort {value!r}: use {use}")
    return {"reasoning_effort": level}


def budget_effort(tokens, spec: dict | None = None) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, else high.

    With a template spec, a level the template does not declare is raised to the nearest one it does."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    level = "low" if n < 2048 else "medium" if n < 8192 else "xhigh"
    if spec and level not in spec["levels"]:
        level = _known_level(spec, level) or _known_level(spec, "high") or spec["default"]
    return {"reasoning_effort": level}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in TEXT_PARTS and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


# The blocks a messages request may carry: text, the image parts, thinking, tool_use and tool_result.
# redacted_thinking is allowed only to be dropped without an error: another server's encrypted reasoning, which
# carries nothing this server can read - the same reason responses.py's _reasoning_text gives for another server's
# encrypted_content.
ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking")


def _check_parts(content, path: str, kinds):
    """A request's content parts (on chat) or content blocks (on messages), looked at while the request is converted.
    A part whose type this server does not read (a file, audio, a document, Anthropic's tool_reference,
    search_result, server_tool_use / web_search_tool_result blocks, ...) is left out of the prompt exactly as it always
    was, with a debug line: real clients (Claude Code, Codex, opencode, Cline, Continue, Open WebUI) send such parts
    next to text the model can answer from, so refusing them would break requests that work.  A "refusal" part is read
    as its text, as /v1/responses does.  Content that is not a list, and a part that is not an object, passes through
    unchanged."""
    if not isinstance(content, list):
        return content
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "refusal":
            if out is content:
                out = list(content)
            out[j] = {"type": "text", "text": part.get("refusal") or ""}
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# #554: the vision markers the same way.  They are special tokens only where the template writes them for an image
# item; the same strings in a message's text (an agent reading chat_template.jinja, a tool result quoting it) became
# the same special ids, so text with <|vision_start|><|image_pad|> before a picture took that picture's embeddings
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# #2026: `</tool_call>` the same way.  A user asking for the string verbatim handed the model the real end-of-call token
# (type 4, matched everywhere); it copied that token into its answer and the reply came back empty.  An assistant
# message keeps its own: a client replaying the model's raw call text sends the tokens the model wrote.
# 0.1.44: `<tool_call>`, `<tool_response>` and `</tool_response>` are type 4 too (ids 248058, 248066, 248070), so a quoted
# one handed the model the real call / tool-result marker in the same way (found by 47Hunter47 in #2026).  The template
# writes the tool-result markers around a tool message itself; only the text inside a message is marked.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # the control tokens' marks start here, clear of the two sets above


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text (`controls`: the tokenizer's CONTROL literals,
    <|im_start|>, <|im_end|>, <|endoftext|>, ...).  The rendered prompt is encoded with those literals parsed, so one
    written inside a message - a file an agent reads, a pasted chat template - opened or ended a turn there.  Longest
    first, as the tokenizer matches them: a literal inside a longer one is not marked before it."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str]):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does for a tool message) keeps that outer pair as the markers - the template tells such a turn from a
    real question by exactly that pair - and only the text inside is marked.  None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark(text[:i - len(o)], tags) + o if first else ""
        tail = c + _mark(text[j + len(c):], tags) if last else ""
        return head + _mark(text[i:j], tags) + tail

    if isinstance(content, str):
        body = content.strip()
        if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
            return wrap(content, True, True)
        return None
    if not (isinstance(content, list) and content and all(isinstance(x, dict) and "text" in x for x in content)):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts):
        return None
    body = "".join(texts).strip()
    if not (len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split across parts: mark it all, as before
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep(x, tags) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """#537: (messages, tools) with every literal <think> / </think> (#554: and vision marker) in their text swapped for
    LITERAL_TAGS' marks (or `tags`': literal_tags() adds the control tokens' texts), and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before."""
    if not _has_tag(messages, tags) and not _has_tag(tools, tags):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    for m in messages:
        m = dict(m)
        content = m.get("content")
        mine = own if m.get("role") == "assistant" else tags
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, mine)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark(content[i:j], own) + "</think>" +
                            _mark(content[j + len("</think>"):], own))
        out.append(m)
    return out, _mark_deep(tools, tags), True


_THINK_MARK_RE = re.compile("|".join(THINK_MARKS))


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    marks = THINK_MARKS if tags is LITERAL_TAGS else {v: k for k, v in tags.items()}
    mark_re = _THINK_MARK_RE if tags is LITERAL_TAGS else re.compile("|".join(map(re.escape, marks)))
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


# Config "env_to_user" (opt-in): opencode writes its <env> block (working directory, today's date) near the START of
# the system message, before ~40K characters of instructions and tool definitions that are the same in every session.
# The prefix cache only reuses a prompt's start, so a new folder or a new day read all of it again (~14K tokens, 8-11 s).
# Moved to the front of the first user message, the system turn (and the tools the template writes into it) is the same
# for every session and the disk prefix cache restores it.  The model still sees the same lines, one turn later.
ENV_TO_USER = False
_ENV_BLOCK = re.compile(r"(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?", re.S)


def _env_to_user(messages: list[dict]) -> list[dict]:
    if not ENV_TO_USER or not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content")
    if not isinstance(sys_text, str):
        return messages
    m = _ENV_BLOCK.search(sys_text)
    if m is None:
        return messages
    for i in range(1, len(messages)):
        if messages[i].get("role") != "user":
            continue
        block = m.group(0).rstrip("\n")
        c = messages[i].get("content")
        if isinstance(c, str):
            nc = block + "\n\n" + c
        elif isinstance(c, list):
            nc = [{"type": "text", "text": block + "\n\n"}] + c
        else:
            return messages
        out = list(messages)
        out[0] = dict(messages[0], content=sys_text[:m.start()] + sys_text[m.end():])
        out[i] = dict(messages[i], content=nc)
        return out
    return messages


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list before the system prompt: one swap moves the shared prefix back thousands of
    tokens and the whole conversation is read again (opencode issue 23571).  A request's first sight of a tool set
    is untouched (so its prompt is byte for byte what the client sent); later requests with the same names in
    another order are put back in that first order.  Duplicate names, or a single tool: left as sent."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always.  A tool's schema -
    "parameters" in the OpenAI shape, "input_schema" in the Anthropic one - is an object when it is there, for the
    same reason: a string or a list passed and raised later instead, on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            # it reached parse_tool_call and the stream parser as the tool's schema, whose .get("properties") raised
            # AttributeError in the request thread - after the 200 and whatever the model had said before the call
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return _stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def _answers_in_call_order(messages: list[dict]) -> list[dict]:
    """Tool answers put in the order of the calls they answer.  A model reads them by position (Gemma's and Qwen's
    templates write no id), so answers sent in another order would be read as each other's.  A run of answers stays
    as it is unless each names a call of the assistant message before it, and each a different one."""
    out, i = [], 0
    while i < len(messages):
        out.append(messages[i])
        ids = [c.get("id") for c in messages[i].get("tool_calls") or []]
        i += 1
        end = i
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        run = messages[i:end]
        named = [t.get("tool_call_id") for t in run]
        if len(run) > 1 and all(ids) and len(set(named)) == len(named) and set(named) <= set(ids):
            run = sorted(run, key=lambda t: ids.index(t["tool_call_id"]))
        out += run
        i = end
    return out


def tool_arguments(raw) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (both APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}; anything else (cut-off or malformed JSON, a list, a
    number) is kept as text under "arguments" instead of refusing the whole conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


def openai_tools(req: dict) -> list[dict] | None:
    """A request's tools in the OpenAI shape.  The legacy `functions` array (pre-2024 clients) is the same list
    without the {"type": "function"} wrapper, so it is read as tools rather than dropped."""
    raw = req.get("tools")
    if not raw and req.get("functions"):
        raw = [{"type": "function", "function": f}
               for f in _object_list(req["functions"], "functions")]
    return [t.get("function", t) if t.get("type") == "function" else t
            for t in _tool_list(raw, "function")] or None


def openai_tool_choice(req: dict):
    """The request's `tool_choice`, or the legacy `function_call` in its place: "auto" / "none" /
    {"name": N} (or a bare function name) become the OpenAI shapes the rest of the server reads."""
    choice = req.get("tool_choice")
    if choice is not None:
        return choice
    legacy = req.get("function_call")
    if isinstance(legacy, str):
        return legacy                                   # "auto" / "none"
    if isinstance(legacy, dict) and isinstance(legacy.get("name"), str):
        return {"type": "function", "function": {"name": legacy["name"]}}
    return None


def openai_to_messages(req: dict, spec=None) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role == "function":                          # legacy: a function's answer is a tool's answer
            role = "tool"
        # an image is read in a user, tool or assistant message; the system prompt takes text only, as _text_of reads
        images = role in ("user", "tool", "assistant")
        content = _check_parts(m.get("content"), f"messages[{i}].content",
                               TEXT_PARTS + IMAGE_PARTS if images else TEXT_PARTS)
        out = {"role": role, "content": _parts_of(content) if images else _text_of(content)}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if role == "tool" and m.get("tool_call_id"):    # which call it answers: a template may name the tool by it
            out["tool_call_id"] = m["tool_call_id"]
        elif role == "tool" and m.get("name"):          # legacy function answer: the call below is named after it
            out["tool_call_id"] = "call_" + str(m["name"])
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                calls.append({"function": {"name": fn.get("name"), "arguments": tool_arguments(fn.get("arguments"))},
                              **({"id": c["id"]} if c.get("id") else {})})
            out["tool_calls"] = calls
        elif m.get("function_call"):                   # legacy: the one call this message made
            fn = m["function_call"] if isinstance(m["function_call"], dict) else {}
            out["tool_calls"] = [{"id": "call_" + str(fn.get("name")),
                                  "function": {"name": fn.get("name"),
                                               "arguments": tool_arguments(fn.get("arguments"))}}]
        messages.append(out)
    tools = openai_tools(req)
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    # `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    kwargs.update(effort_kwargs(given if given is not None and given != "" else reasoning.get("effort"), spec))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    ctk = req.get("chat_template_kwargs") or {}
    for k, v in ctk.items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v, spec))
    # #25: earlier turns keep their thinking (Qwen3.6's template), as llama.cpp's --chat-template-kwargs passes it
    if isinstance(ctk.get("preserve_thinking"), bool):
        kwargs["preserve_thinking"] = ctk["preserve_thinking"]
    return _answers_in_call_order(_env_to_user(_late_system_to_user(messages))), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=2.1.170.bf4;
    cc_entrypoint=sdk-cli; cch=b145e;`.  cch changes on EVERY request and the version's 4th part on every session, so
    the prompt changed ~22K tokens in (after the tool list) on every turn and the conversation cache could only reuse
    up to its last 16K checkpoint: half of every agent prompt was read again.  Both stamps are pinned to f's, as
    llama.cpp does (ggml-org/llama.cpp#21793); only a header at the very start of the system text is touched, and
    only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def anthropic_to_messages(req: dict, think_unasked: bool = True, spec=None) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders a request without "thinking" or a budget without thinking, whatever its effort (#278, the config's
    "anthropic_thinking": "on_request")."""
    messages = []
    system = req.get("system")
    if system:
        messages.append({"role": "system",
                         "content": pin_billing_stamp(_text_of(_check_parts(system, "system", TEXT_PARTS)))})
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        content = _check_parts(m.get("content"), f"messages[{i}].content", ANTHROPIC_BLOCKS)
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_image(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls, parts = [], [], [], []
        for j, block in enumerate(content or []):
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
                parts.append(block)
            elif kind in IMAGE_PARTS:
                parts.append(block)
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": tool_arguments(block.get("input"))},
                              **({"id": block["id"]} if block.get("id") else {})})
            elif kind == "tool_result":
                # A tool's image (Claude Code's Read of a picture) reaches the encoder like a user's, as the OpenAI
                # path's tool messages already do; a text-only result is one string, as before.
                messages.append({"role": "tool", "content": _parts_of(_check_parts(
                    block.get("content"), f"messages[{i}].content[{j}].content", TEXT_PARTS + IMAGE_PARTS)),
                                 **({"tool_call_id": block["tool_use_id"]} if block.get("tool_use_id") else {})})
        if text or calls or reasoning or parts:
            # an image sent beside tool results stays in this turn instead of being dropped
            out = {"role": m["role"], "content": _parts_of(parts) if _has_image(parts) else "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    # 0.1.45: Anthropic's budget_tokens is a real budget, not only a level: the thinking is closed (wrap-up, </think>,
    # the answer) after that many tokens.  A reasoning_budget_tokens of the request's own wins.
    bt = thinking.get("budget_tokens") if isinstance(thinking, dict) and thinking.get("type") != "disabled" else None
    if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 and req.get("reasoning_budget_tokens") is None:
        req["reasoning_budget_tokens"] = bt
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there, and an effort alone does not ask for it. Claude Code's helper calls (a session title, a
        # topic check) ask for none and allow a few dozen tokens, which the model otherwise spent thinking and
        # answered with no text at all; 2.1.282's title call also sends effort high.  The Chat settings' effort
        # still applies: Service.with_shared sets "thinking" with it.  A request that gives its own
        # reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort, spec))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"], spec))
    return _answers_in_call_order(_env_to_user(_late_system_to_user(messages))), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"


def param_end(text: str, final: bool = False) -> int:
    """Where a parameter value in `text` ends: the first `</parameter>` followed (after whitespace) by the next
    `<parameter=` or `</function>` - the same text inside a value (a file that documents the call format, #210) is
    part of the value.  -1: none yet; -2: a candidate whose follower has not arrived (streaming; `final` accepts it)."""
    at = text.find(PARAM_END)
    while at >= 0:
        after = text[at + len(PARAM_END):].lstrip()
        if after.startswith(("<parameter=", FUNC_END)):
            return at
        if not after or "<parameter=".startswith(after) or FUNC_END.startswith(after):
            return at if final else -2
        at = text.find(PARAM_END, at + 1)
    return -1


def call_end(text: str) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:])
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in either API's shape -> ("auto" | "none" | "required" | "named", name).  OpenAI:
    "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat {"type": "function",
    "name": N}; Anthropic: {"type": "auto" | "any" | "none"} and {"type": "tool", "name": N}.  A value it does not
    know is ("unknown", None)."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        return (tool_choice, None) if tool_choice in ("auto", "none", "required") else ("unknown", None)
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                return "named", name
    return "unknown", None


def forced_call(tool_choice, tools: list[dict] | None) -> str | None:
    """`tool_choice` -> the text that opens the call the reply must make, or None (the model decides).
    There is no grammar here: the server writes this opening itself, so the model can only go on with a call.
    "required" / Anthropic "any": any of the tools; a named function: that one.  A value it cannot honour (an
    unknown shape, a name that is not one of the tools, "required" with no tools) is logged and acts as "auto",
    not a 400: a client's odd choice must not stop its request.  "none" is handled by the caller (no tools)."""
    kind, name = tool_choice_of(tool_choice)
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:     # one tool to call: name it, the model cannot invent another
        kind, name = "named", next(iter(names))
    if kind == "required" and names:
        return CALL_START + "\n<function="
    if kind == "named" and name in names:
        return CALL_START + f"\n<function={name}>\n"
    print(f"[hyper] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


PARAM_START = "<parameter="


def function_end(text: str) -> int:
    """Where a `<function=NAME>...</function>` at the start of `text` ends (just past `</function>`), walking its
    parameters with param_end like call_end does; -1: not complete (or not in the call format)."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith(FUNC_START):
        return -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:])
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            return pos + len(FUNC_END)
        else:
            return -1


_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)


def json_tool_call(body: str, schemas: dict) -> ToolCall | None:
    """`{"name": N, "arguments": {...}}` (or "parameters", or the arguments as a JSON string) of a declared tool -> its
    call; anything else -> None.  #2037: the object may sit in a Markdown fence (```json ... ```)."""
    body = body.strip()
    m = _JSON_FENCE.match(body)
    if m:
        body = body[m.end():].rstrip()
        body = body[:-3] if body.endswith("```") else body
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


def param_value(value: str, declared: str | None) -> object:
    """A parameter's text as the type its schema declares: a string as written, anything else JSON-decoded, or the
    text when it is not JSON.  A boolean may come as Python's True / False, which Qwen3.6 writes now and then."""
    if declared == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        pass
    if declared == "boolean" and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return value


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")].strip()      # `<function= capture>`: the model's stray space
    rest = body[body.index(">") + 1:]
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        end = param_end(rest, final=True)
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = param_value(value, (props.get(pname) or {}).get("type"))
    return ToolCall(name=name, arguments=args)


ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"
ARG_VALUE, ARG_VALUE_END = "<arg_value>", "</arg_value>"


def glm_call_name(text: str) -> str | None:
    """A Flint call's name, or None while it is still arriving."""
    at = [i for i in (text.find(ARG_KEY), text.find(CALL_END)) if i >= 0]
    return text[:min(at)].strip() if at else None


def glm_call_end(text: str) -> int:
    """Where a Flint tool call's body ends: the first `</tool_call>` right after the name or an `</arg_value>`, so an
    argument value may contain the tag.  -1: not complete yet."""
    at = text.find(CALL_END)
    while at >= 0:
        before = text[:at].rstrip()
        if before.endswith(ARG_VALUE_END) or ARG_KEY not in before:
            return at
        at = text.find(CALL_END, at + 1)
    return -1


def parse_glm_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...` -> ToolCall (Flint's chat template writes calls this
    way).  Values are typed as in parse_tool_call."""
    name, _, rest = body.partition(ARG_KEY)
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    for part in rest.split(ARG_KEY) if rest else []:
        key, _, tail = part.partition(ARG_KEY_END)
        value = tail.partition(ARG_VALUE)[2]
        end = value.rfind(ARG_VALUE_END)        # the last one: a value may quote the tag
        value = value[:end] if end >= 0 else value
        args[key.strip()] = param_value(value, (props.get(key.strip()) or {}).get("type"))
    return ToolCall(name=name.strip(), arguments=args)


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)
# Inkling 2 writes every segment as `<role><|content_X|>payload<|end_message|>`, with the model's role tag
# `<|message_model|>` before each of its segments (the GGUF's tokenizer.chat_template and the model's
# response_template).  A reply opens with the pair `<|message_model|><|content_thinking|>`; the answer after it is
# `<|message_model|><|content_text|>...`; a turn ends at `<|content_model_end_sampling|>`, the GGUF's eos.
INKLING_ROLE, INKLING_THINK, INKLING_TEXT, INKLING_END = \
    "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>"


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, call_format: str = "function", opened: bool = False):
        # Flint's <arg_key>/<arg_value> calls instead of <function=...>: such a call is announced when its name is
        # complete and its arguments follow whole.  (its name, its end, its parser)
        # What tells a <function=...> call from a quoted one, or recovers one written beside the template's form
        # (a call inside the reasoning, `recover`), reads that form only and is not applied to these.
        self.whole = {"glm_style": (glm_call_name, glm_call_end, parse_glm_tool_call)}.get(call_format)
        self.call_start, self.call_stop = CALL_START, CALL_END
        # tags around the calls that are neither a call nor content.  Inkling writes every segment as
        # `<role><|content_X|>payload<|end_message|>`, so its role and segment tags are not text
        self.inkling = call_format == "inkling"
        self.noise = (INKLING_ROLE, INKLING_TEXT, INKLING_END) if self.inkling else ()
        # Flint opens its reasoning with <think>; Inkling with its role and thinking tags; the plain form's reasoning
        # is opened by the prompt and ends with </think>.  `opened`: this prompt already ended on the opening, so
        # the reply starts inside the reasoning.  Flint's template opens it in the prompt (`opened`) after a tool's
        # answer; otherwise Flint writes it itself.
        self.think_open, self.think_end = ("<think>", THINK_END) if call_format == "glm_style" \
            else (INKLING_ROLE + INKLING_THINK, INKLING_END) if self.inkling else ("", THINK_END)
        # #537 tells a quoted </think> by the line break the end has after it.  Flint's answers follow their end
        # tag at once ('say "Paris."</think>Paris'), so there every end tag ends the reasoning
        self.quotes_end = call_format == "function"
        # the reply may still start with think_open
        self.opening = bool(self.think_open) and not opened
        self.state = "reasoning" if thinking and (opened or not self.think_open) else "content"
        self.buf = ""
        # newlines the answer starts with are dropped
        self.lead = self.state == "content"
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # #804/#1058: calls found inside the reasoning wait here as [raw text, ToolCall | None] until the turn shows
        # they were acts: only whitespace (or more calls) after them, then the end of the turn or `</think>`.  The
        # reasoning text before them is tracked (code fence, inline code, current line) to tell an act from a quote.
        self.pending: list[list] = []
        self.rescued = 0             # calls delivered from the reasoning
        self.refused = 0             # declared calls kept as reasoning text (quoted, or the turn was cut)
        self.turn_end = False        # a complete <tool_call> block with no call: the server ends the turn
        self.fence, self.line, self.ticks = "", "", 0
        # recover (opt-in, the config's "tool_call_recovery"): a declared tool's call written next to the template's
        # form is the call - `<parameter=NAME>` as the opener, JSON inside <tool_call>, a bare <function=NAME> at the
        # start of a line outside code, or a second call in the same <tool_call> (which otherwise merges into one).
        self.recover = recover and not self.whole
        self.bare = False            # the call being read opened with <function= alone (no <tool_call> around it)
        self.batch = False           # the call being finished is followed by another in the same wrapper
        self._reset_scan()

    def _ok_at(self, p: int) -> bool:
        """self.buf[p] would open a call: at the start of a line, outside a code fence and inline code."""
        snap = (self.fence, self.line, self.ticks)
        self._track(self.buf[:p])
        ok = self._opener_ok()
        self.fence, self.line, self.ticks = snap
        return ok

    def _follower(self, after: str) -> str:
        """recover: what a `<tool_call>` followed (after whitespace) by `after` opens: "call" (`<function=`), "param"
        (a declared tool's name written as `<parameter=NAME>`), "json" (`{`), "wait" (not decided yet) or "text"."""
        if after.startswith(FUNC_START):
            return "call"
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                return "wait" if "\n" not in after else "text"
            return "param" if after[len(PARAM_START):gt] in self.schemas else "text"
        if after.startswith("{"):
            return "json" if self.schemas else "text"
        if after.startswith("```") or (after and "```".startswith(after)):
            # #2037: the JSON call inside a Markdown fence (```json ... ```) in the explicit wrapper
            m = _JSON_FENCE.match(after)
            if m:
                rest = after[m.end():]
                if rest.startswith("{"):
                    return "json" if self.schemas else "text"
                return "wait" if not rest else "text"
            return "wait" if "\n" not in after else "text"
        if not after or FUNC_START.startswith(after) or PARAM_START.startswith(after):
            return "wait"
        return "text"

    def _bare_opener(self) -> tuple[int, bool]:
        """recover: the first `<function=` in self.buf that opens a call without the wrapper (start of a line, outside
        code, a declared tool) -> (position, decided); (-1, False) for none.  A name still arriving is undecided."""
        p = self.buf.find(FUNC_START)
        while p >= 0:
            if self._ok_at(p):
                gt = self.buf.find(">", p)
                name = self.buf[p + len(FUNC_START):gt if gt >= 0 else len(self.buf)]
                if gt < 0 and not any(c.isspace() for c in name):
                    return p, False
                if gt >= 0 and name in self.schemas:
                    return p, True
            p = self.buf.find(FUNC_START, p + 1)
        return -1, False

    @property
    def line(self) -> str:
        """Materialize the current line only for a decision, newline, or state snapshot."""
        if self._line_blocks is not None:
            self._line_blocks.extend(self._line_parts)
            self._line_parts = ["".join(self._line_blocks)]
            self._line_blocks = None
        elif len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @line.setter
    def line(self, text: str):
        self._line_parts = [text] if text else []
        self._line_blocks = None

    def _track(self, text: str) -> str:
        """Follow the reasoning text that has gone out: the open code fence, the current line, and the backticks of
        the current paragraph.  Returns the text."""
        # Most token fragments stay on the current line. Fence and paragraph
        # bookkeeping happens only when a newline completes that line.
        if "\n" not in text:
            if text:
                self._line_parts.append(text)
                if len(self._line_parts) == 64:
                    # Release small fragment objects in bounded groups. Completed
                    # blocks are never recopied until the full line is requested.
                    if self._line_blocks is None:
                        self._line_blocks = []
                    self._line_blocks.append("".join(self._line_parts))
                    self._line_parts.clear()
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line = self.line + part if self._line_parts or self._line_blocks else part
                self._line_parts.clear()
                self._line_blocks = None
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                if part:
                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code."""
        return not self.fence and not self.line.strip() and self.ticks % 2 == 0

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after a quote or backtick and followed by anything but a line break, as in `</think>`
        or "</think>...".  The end of the thinking is followed by a line break.  None while the character after the
        tag has not arrived."""
        before = self.buf[i - 1] if i else self.line[-1:]
        if before not in ('"', "'", "`"):
            return False
        if before == "`" and (self.line + self.buf[:i]).count("`") % 2 == 0:
            # An even count closes inline code, so the tag sits outside it: a real end.
            return False
        after = self.buf[i + len(THINK_END):]
        if not after:
            return None
        return after[0] not in "\r\n"

    def _release(self, deliver: bool) -> list[Event]:
        """Settle the calls waiting in self.pending: events for real calls, or all of it back as reasoning text."""
        out = []
        for raw, call in self.pending:
            if call is not None and deliver:
                out.append(Event("tool_call", call=call))
                self.rescued += 1
            elif call is None or not deliver:
                if call is not None:
                    self.refused += 1
                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        return out

    def _reset_scan(self):
        self._call_end_checked = 0   # closing-tag search progress for the current wrapped call
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.stype = None            # the declared type of the parameter in "raw"

    def _wrapped_call_end(self) -> int:
        # Without a closing tag the structural walk cannot finish. Search only
        # newly appended text plus enough overlap for a tag split across feeds.
        # A literal closing tag inside a value needs structural disambiguation:
        # once any candidate appears, keep the original full walk for this call.
        # Recovery can rewrite the buffer, so it always uses the full walk.
        if not self.recover and self._call_end_checked >= 0:
            start = max(0, self._call_end_checked - len(CALL_END) + 1)
            if self.buf.find(CALL_END, start) < 0:
                self._call_end_checked = len(self.buf)
                return -1
            self._call_end_checked = -1
        return call_end(self.buf)

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b]
                self.scall = ToolCall(name=name, arguments={})
                props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                self.sdeclared = {k: (v or {}).get("type") for k, v in props.items()}
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss, self.stype = "raw", self.sdeclared.get(pname)
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end = param_end(rest)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = param_end(rest)
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                args(json.dumps(param_value(value, self.stype), ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        size = len(text)
        for tag in tags:
            if len(tag) <= 1:
                continue
            # Only a suffix beginning with the tag's first character can match.
            # Ordinary token deltas contain no '<': one C-level search replaces
            # checking every possible prefix. Earliest candidate is the longest.
            start = text.find(tag[0], max(0, size - len(tag) + 1))
            while start >= 0 and size - start > best:
                if tag.startswith(text[start:]):
                    best = size - start
                    break
                start = text.find(tag[0], start + 1)
        return best

    def feed(self, delta: str) -> list[Event]:
        if self.turn_end:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "rcall":
                # #804: a `<tool_call>` inside the reasoning, with tools declared.  It is held whole (never streamed
                # as a call) until it ends: a declared name is then a tool call, anything else stays reasoning text.
                body = self.buf[len(CALL_START):]
                end, think = call_end(body), body.find(THINK_END)
                if end >= 0 and (think < 0 or think >= end):
                    call = None
                    try:
                        name = body[:end].strip()[len("<function="):].split(">", 1)[0].strip()
                        if name in self.schemas:
                            call = parse_tool_call(body[:end], self.schemas.get(name))
                    except ValueError:
                        pass
                    raw = self.buf[:len(CALL_START) + end + len(CALL_END)]
                    if call is not None or self.pending:
                        self.pending.append([raw, call])    # settled by what follows it (see __init__)
                    else:
                        out.append(Event("reasoning", self._track(raw)))
                    self.buf = body[end + len(CALL_END):]
                    self.state = "reasoning"
                elif think >= 0:                     # the thinking ended inside it: it never was a call
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf[:len(CALL_START) + think])))
                    self.buf = body[think:]
                    self.state = "reasoning"
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
                    self.state = "reasoning"
                else:
                    return out
            elif self.state == "reasoning":
                if self.pending:
                    # calls wait for what follows: more calls or whitespace keep them, `</think>` makes them acts,
                    # any other text means they were quoted
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        self.pending[-1][0] += self.buf[:len(self.buf) - len(stripped)]
                        self.buf = stripped
                    if not self.buf:
                        return out
                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif self.buf.startswith(THINK_END):
                        out += self._release(True)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf):
                        return out
                    else:
                        out += self._release(False)
                    continue
                i = self.buf.find(self.think_end)
                tool = self.buf.find(CALL_START) if self.schemas and not self.whole else -1
                if tool >= 0 and (i < 0 or tool < i):
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
                        out.append(Event("reasoning", self._track(CALL_START)))
                        self.buf = self.buf[tool + len(CALL_START):]
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (self.think_end, CALL_START) if self.schemas and not self.whole
                                      else (self.think_end,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self._track(self.buf[:len(self.buf) - keep])))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = self._quoted_think_end(i) if self.quotes_end else False
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(Event("reasoning", self._track(self.buf[:i])))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # #537: a quoted `</think>` is reasoning text
                    out.append(Event("reasoning", self._track(self.buf[:i + len(THINK_END)])))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(Event("reasoning", self._track(self.buf[:i])))
                self.buf = self.buf[i + len(self.think_end):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0     # the answer's own text starts here
            elif self.state == "content":
                if self.opening:                                # the model's own opening of its reasoning
                    if self.buf.startswith(self.think_open):
                        self.buf, self.state, self.opening = self.buf[len(self.think_open):], "reasoning", False
                        continue
                    if self.think_open.startswith(self.buf):
                        return out
                    self.opening = False
                for tag in self.noise:
                    self.buf = self.buf.replace(tag, "")
                # A stray </think> in the answer (the template writes one per turn; a model that
                # re-opens its thinking mid-answer leaves the closer in content) is a tag, not text:
                # consume it here instead of leaking it into chat (2026-12-10).
                if self.think_end:
                    self.buf = self.buf.replace(self.think_end, "")
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.call_start)
                b, decided = self._bare_opener() if self.recover and self.schemas else (-1, False)
                if b >= 0 and (i < 0 or b < i):
                    # recover: <function=NAME> alone at the start of a line - the call without its <tool_call>.
                    # Until the name has arrived it is held.
                    j = b
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0 and self.buf[:j].strip():
                        out.append(Event("content", self._track(self.buf[:j])))
                    if not decided:
                        self.buf = self.buf[j:]
                        return out
                    self.buf = self.buf[b:]
                    self.state, self.bare = "call", True
                    continue
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (self.call_start,) + self.noise)
                    if self.recover and self.schemas:            # a line that may be becoming a bare <function=
                        k = self.buf.rfind("\n") + 1
                        tail = self.buf[k:]
                        if tail and FUNC_START.startswith(tail) and self._ok_at(k):
                            j = min(j, k)
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if self.whole:                                  # Flint's opener is a call where it stands
                    if i and self.buf[:i].strip():
                        out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                    self.buf = self.buf[i + len(self.call_start):]
                    self.state = "call"
                    continue
                # #1058: an opener inside a code fence or inline code is text (a quoted example), never a call.  The
                # text before it decides, so streamed and whole outputs agree.  Mid-sentence openers still count.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                # A call is `<tool_call>` and then (after whitespace) `<function=`; the tag with anything else after
                # it is prose that names the format ("I'll use a <tool_call> block") - content, not a malformed call
                # that ends the request.  Until its follower has arrived it is held, like a partial tag.
                after = self.buf[i + len(CALL_START):].lstrip()
                kind = self._follower(after) if self.recover else None
                if kind in ("param", "json"):
                    if i and self.buf[:i].strip():
                        out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                    rest = self.buf[i + len(CALL_START):]
                    if kind == "param":                  # <parameter=NAME> as the opener: the call's <function=NAME>
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + after[len(PARAM_START):]
                    self.buf = rest
                    self.state = "call" if kind == "param" else "json"
                    continue
                if kind == "wait":
                    after = ""
                alt_form = after.startswith(PARAM_START) or after.startswith("{") or after.startswith("```")
                close = self.buf.find(CALL_END, i + len(CALL_START))
                nested = self.buf.find(CALL_START, i + len(CALL_START))
                if nested >= 0 and (close < 0 or nested < close):
                    # Another <tool_call> before any closer.  An empty wrapper (nothing but whitespace
                    # between the tags) is a stray tag, not prose naming the tag: drop it instead of
                    # flushing each of a run of empty wrappers into chat as literal text (2026-12-10).
                    between = self.buf[i + len(CALL_START):nested]
                    if not between.strip():
                        if i:
                            out.append(Event("content", self._track(self.buf[:i])))
                        self.buf = self.buf[nested:]
                    else:
                        out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                        self.buf = self.buf[i + len(CALL_START):]
                    continue
                if (after and not after.startswith(FUNC_START) and not FUNC_START.startswith(after)
                        and not alt_form):
                    if close >= 0:
                        # A complete <tool_call>...</tool_call> with no <function=NAME> (a malformed call, as
                        # "<=name>" from a cut tag) ends the turn: it is never streamed as chat text (W1.1).
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                        bad = self.buf[i:close + len(CALL_END)]
                        self.buf = ""
                        self.turn_end = True
                        print(f"[hyper] malformed tool call block (no <function=NAME>) ended the turn: "
                              f"{' '.join(bad.split())[:120]!r}", flush=True)
                        return out
                    if len(self.buf) - i <= RCALL_MAX:
                        # No closer yet: hold the wrapper until its </tool_call> arrives (then end the turn) or
                        # the reply ends (then finish() puts it out as content, as before).
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                        return out
                if after and not after.startswith(FUNC_START) and not FUNC_START.startswith(after):
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if not after.startswith(FUNC_START):
                    j = i
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
            elif self.state == "json":
                # recover: `{"name": ..., "arguments": {...}}` inside the wrapper is the call once its </tool_call> has
                # arrived and it names a declared tool; anything else is the text it is
                i = self.buf.find(CALL_END)
                if i < 0:
                    return out
                call = json_tool_call(self.buf[:i].strip(), self.schemas)
                if call is None:
                    out.append(Event("content", self._track(CALL_START + self.buf[:i + len(CALL_END)])))
                else:
                    out.append(Event("tool_call", call=call))
                self.buf = self.buf[i + len(CALL_END):]
                self.state, self.lead = "content", call is not None
            elif self.whole:
                # the call is announced when its name is complete; its arguments follow whole when it ends
                name_of, end_of, parse = self.whole
                if self.stream_tools and self.scall is None:
                    name = name_of(self.buf)
                    if name is not None:
                        self.scall = ToolCall(name=name, arguments={})
                        out.append(Event("tool_start", call=self.scall))
                i = end_of(self.buf)
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(self.call_stop):]
                calls = parse(body, self.schemas.get(name_of(body + self.call_stop)))
                calls = calls if isinstance(calls, list) else [calls]     # a parser may return several calls
                if not calls:                                             # nothing a call can be made of
                    out.append(Event("content", self._track(self.call_start + body + self.call_stop)))
                elif self.scall is not None:
                    calls[0].id = self.scall.id
                    out.append(Event("tool_args", json.dumps(calls[0].arguments, ensure_ascii=False),
                                     call=self.scall))
                out.extend(Event("tool_call", call=call) for call in calls)
                self._reset_scan()
                self.state, self.lead = "content", True
            else:
                drop = None
                if self.bare:                       # no wrapper: the call ends at its </function>; a stray
                    i = function_end(self.buf)      # </tool_call> after it is the wrapper's closer, dropped
                    if i >= 0:
                        after = self.buf[i:].lstrip()
                        if after.startswith(CALL_END):
                            drop = len(self.buf[i:]) - len(after) + len(CALL_END)
                        elif after and not CALL_END.startswith(after):
                            drop = 0
                else:
                    i = self._wrapped_call_end()
                    if i >= 0:
                        drop = len(CALL_END)
                    if self.recover:                # a batch in one wrapper: the next call follows this one's
                        f = function_end(self.buf)  # </function> (or opens as <parameter=NAME>)
                        nxt = self.buf[f:].lstrip() if f >= 0 else ""
                        if nxt.startswith(PARAM_START) and self._follower(nxt) == "param":
                            at = len(self.buf) - len(nxt)
                            self.buf = self.buf[:at] + FUNC_START + nxt[len(PARAM_START):]
                            nxt = self.buf[at:]
                        if nxt.startswith(FUNC_START):
                            i, drop, self.batch = f, 0, True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        out += self._scan()
                        out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0 or drop is None:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + drop:]
                batch, self.batch = self.batch, False
                out += self._finish_call(body)
                if batch and out[-1].kind == "tool_call":
                    self.state, self.lead = "call", False

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211).  `reason` is
        how the turn ended: calls waiting from the reasoning become real calls only on a natural stop (None = stop);
        a turn cut by max tokens (or cancelled, or failed) keeps them as reasoning text (#1058)."""
        out = []
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.state == "call" and self.bare and function_end(self.buf) >= 0:
            i = function_end(self.buf)          # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
            self.buf = ""
            out += self._finish_call(body)
            if rest and not CALL_END.startswith(rest):
                out.append(Event("content", self._track(rest)))
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "done":               # only its </tool_call> is missing: the call itself is whole
                out.append(Event("tool_call", call=self.scall))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == self.think_end:   # the output ends on a held end: its end
            self.buf, self.state = "", "content"
        if self.buf:
            # an unfinished call inside the reasoning (#804) is reasoning text, never a call
            kind = {"reasoning": "reasoning", "rcall": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.call_start + self.buf if self.state in ("call", "json") and not self.bare else self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out

    def _finish_call(self, body: str) -> list[Event]:
        """A whole call body in the template's form -> its tool_call event.  With recover, one that still does not
        parse is the text it is instead of an error that ends the request."""
        name = body.strip()[len(FUNC_START):].split(">", 1)[0].strip()
        bare, self.bare = self.bare, False
        try:
            call = parse_tool_call(body, self.schemas.get(name))
        except ValueError:
            if not self.recover:
                raise
            self._reset_scan()
            self.state = "content"
            return [Event("content", self._track(body if bare else CALL_START + body + CALL_END))]
        if self.schemas and call.name not in self.schemas:
            # The model invented a tool the request never declared: not a call, and the turn ends (W1.1).
            self._reset_scan()
            self.state, self.lead = "content", True
            self.turn_end = True
            self.buf = ""
            print(f"[hyper] tool call named an unknown tool ({call.name!r}) ended the turn: it is not in this "
                  f"request's tools", flush=True)
            return []
        if self.scall is not None:
            call.id = self.scall.id
        self._reset_scan()
        self.state, self.lead = "content", True
        return [Event("tool_call", call=call)]

# ------------------------------------------------------------------------------------------------ Inkling 2's blocks
# Inkling 2's reply is a list of typed blocks, each a message of the model that ends with <|end_message|>:
#
#     <|message_model|><|content_thinking|>...<|end_message|>
#     <|message_model|><|content_text|>...<|end_message|>
#     <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
#
# (the GGUF's tokenizer.chat_template and the model's response_template).  The tags are control tokens, but the model
# can write their text with ordinary tokens, so the parser reads text.  Text outside every block is content.
INK_MSG, INK_END, INK_STOP = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
INK_KINDS = {"<|content_thinking|>": "reasoning", "<|content_text|>": "content",
             "<|content_invoke_tool_json|>": "call"}
INK_HEADER_MAX = 512     # a header is the tool's name at most: past this it is not one, and the text goes out as written
INK_TEXT_OPEN = INK_MSG + "<|content_text|>"     # what a prompt ends with so that the reply is text at once

# A call's JSON opens {"name": NAME, "args": {...}}.  The arguments stream while the model writes them, so a client
# shows a file as it is written instead of when the block closes.  The two keys are short: past this many characters
# the body is not this shape, and the call is read whole at the end (the path every other call took before).
INK_CALL_KEY_MAX = 64
_INK_CALL_NAME = re.compile(r'\s*\{\s*"name"\s*:\s*"((?:[^"\\]|\\.)*)"')
_INK_CALL_ARGS = re.compile(r'"\s*(?:args|arguments)\s*"\s*:\s*\{')


def inkling_forced_call(force: str | None) -> str | None:
    """forced_call()'s opening of a call, in Inkling 2's spelling: the header and the JSON up to the arguments.  A
    forced call of no one tool (None here) is left to the model: its header names the tool."""
    if not force:
        return None
    name = force.partition(FUNC_START)[2].partition(">")[0].strip()
    if not name:
        return None
    return INK_MSG + name + '<|content_invoke_tool_json|>{"name":' + json.dumps(name) + ',"args":'


def _held_tail(text: str, tags) -> int:
    """How many characters at the end of `text` may be the start of one of `tags`, and are held until it shows."""
    for n in range(min(len(text), max(len(t) for t in tags) - 1), 0, -1):
        if any(t.startswith(text[-n:]) for t in tags):
            return n
    return 0


def _in_json_string(text: str) -> bool:
    """Whether JSON text that `text` starts ends inside a string."""
    in_str = esc = False
    for c in text:
        if esc:
            esc = False
        elif in_str and c == "\\":
            esc = True
        elif c == '"':
            in_str = not in_str
    return in_str


def _find_all(s: str, tag: str):
    i = s.find(tag)
    while i >= 0:
        yield i
        i = s.find(tag, i + 1)


def _ink_call_end(s: str, final: bool) -> tuple[int, int] | None:
    """Where a call block's body `s` ends, as (index, length of the tag there): the first <|end_message|> or next
    message start outside the JSON's strings; None if there is none yet."""
    ends = sorted([(i, len(INK_END)) for i in _find_all(s, INK_END)] + [(i, 0) for i in _find_all(s, INK_MSG)])
    for i, n in ends:
        if not _in_json_string(s[:i]):
            return i, n
    return ends[0] if ends and final else None


class InklingOutputParser(OutputParser):
    """The parser for Inkling 2's replies.  A call is a call for a tool the request declared (OutputParser's rule);
    any other block is returned as the text it was written as."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, call_format: str = "inkling", opened: bool = False):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=False,
                         call_format="inkling", opened=False)
        self.ink = ""            # the text not read yet
        # between | header | reasoning | content | call.  `opened`: the prompt ended on INK_TEXT_OPEN (a reply that
        # must not think), so the reply starts inside its text block
        self.mode = "content" if opened else "between"
        self.header = ""         # the block's header: a call's tool name
        self.cstream = None      # while a call's arguments stream: its call, the scan cursor and the JSON depth
        self.cstream_off = False  # this call block cannot stream: read it whole, as before

    # The state the server reads (Service._run) for each mode: "reasoning" in a thinking block, "content" between
    # blocks (a forced call's opening goes there once the thinking is closed), "text" inside a text block
    STATES = {"between": "content", "header": "header", "reasoning": "reasoning", "content": "text", "call": "call"}

    @property
    def state(self) -> str:
        mode = getattr(self, "mode", None)
        return self.STATES[mode] if mode is not None else self._state

    @state.setter
    def state(self, value: str):
        self._state = value          # OutputParser.__init__'s; this parser's state is its mode

    @property
    def clean(self) -> bool:
        return not self.ink

    def feed(self, delta: str) -> list[Event]:
        self.ink += delta
        return self._read(False)

    def finish(self, reason: str | None = None) -> list[Event]:
        return self._read(True)

    def _call(self, body: str) -> list[Event]:
        """A call block's body, {"name": NAME, "args": {...}}: the call, or the block as text."""
        raw = INK_MSG + self.header + "<|content_invoke_tool_json|>" + body
        try:
            obj = json.loads(body)
        except ValueError:
            obj = None
        if not isinstance(obj, dict):
            return [Event("content", raw)]
        name = obj.get("name") if isinstance(obj.get("name"), str) else self.header.strip()
        args = obj.get("args", obj.get("arguments", {}))
        if not isinstance(args, dict) or name not in self.schemas:
            return [Event("content", raw)]
        call = ToolCall(name, args)
        out = []
        if self.stream_tools:
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", json.dumps(args, ensure_ascii=False), call=call))
        out.append(Event("tool_call", call=call))
        return out

    def _call_stream(self, body: str) -> list[Event]:
        """The arguments of a call still being written: a tool_start when its name and the args object are known, then
        a piece of the arguments' JSON per feed.  The pieces join to the arguments exactly, so a client shows a file
        as it arrives instead of at the end of the block."""
        if not self.stream_tools or self.cstream_off:
            return []
        if self.cstream is None and not self._call_open(body):
            return []
        if self.cstream["closed"]:
            return []
        return self._call_pieces(body)

    def _call_open(self, body: str) -> bool:
        """Start streaming this body, when it opens with a declared tool's name and the args object.  False while the
        body is still too short to tell; the block then goes out whole from _call at its end."""
        m = _INK_CALL_NAME.match(body)
        if m is None:
            # the name key must be at the front: a body that has grown past it without matching is another shape
            if len(body) > INK_CALL_KEY_MAX or body.lstrip()[:1] not in ("", "{"):
                self.cstream_off = True
            return False
        try:
            name = json.loads('"' + m.group(1) + '"')
        except ValueError:
            self.cstream_off = True
            return False
        if name not in self.schemas:
            self.cstream_off = True
            return False
        a = _INK_CALL_ARGS.search(body, m.end(), m.end() + INK_CALL_KEY_MAX)
        if a is None:
            if len(body) > m.end() + INK_CALL_KEY_MAX:
                self.cstream_off = True
            return False
        # the `{` of the args object is the last character the search matched, and is sent as the first piece
        self.cstream = {"call": ToolCall(name, {}), "pos": a.end(), "depth": 1, "str": False, "esc": False,
                        "closed": False, "out": False}
        return True

    def _call_pieces(self, body: str) -> list[Event]:
        """The arguments' JSON from the scan cursor to the newest text, one event a piece.  Stops at the `}` that
        closes the args object: anything after it is not part of the arguments."""
        st, call, out = self.cstream, self.cstream["call"], []
        if not st["out"]:
            st["out"] = True
            out.append(Event("tool_start", call=call))
            out.append(Event("tool_args", "{", call=call))
        i, n, start = st["pos"], len(body), st["pos"]
        while i < n:
            c = body[i]
            if st["esc"]:
                st["esc"] = False
            elif st["str"]:
                if c == "\\":
                    st["esc"] = True
                elif c == '"':
                    st["str"] = False
            elif c == '"':
                st["str"] = True
            elif c in "{[":
                st["depth"] += 1
            elif c in "}]":
                st["depth"] -= 1
                if st["depth"] == 0:
                    if i + 1 > start:
                        out.append(Event("tool_args", body[start:i + 1], call=call))
                    st["pos"], st["closed"] = i + 1, True
                    return out
            i += 1
        if n > start:
            out.append(Event("tool_args", body[start:n], call=call))
        st["pos"] = n
        return out

    def _call_done(self, body: str) -> list[Event]:
        """The block's end: the finished call, or the whole block as text.  A call whose pieces already went out only
        sends its tool_call, so the client's fragments finish against the same call id."""
        if self.cstream is None:
            return self._call(body.strip())
        st, self.cstream = self.cstream, None
        call = st["call"]
        try:
            obj, _end = json.JSONDecoder().raw_decode(body.lstrip())   # text after the closed object is not the call
        except ValueError:                     # the output ended inside the call: its pieces stay unfinished
            return []
        name = obj.get("name") if isinstance(obj, dict) and isinstance(obj.get("name"), str) else None
        args = obj.get("args", obj.get("arguments")) if isinstance(obj, dict) else None
        if name != call.name or not isinstance(args, dict):
            return []
        call.arguments = args
        return [Event("tool_call", call=call)]

    def _read(self, final: bool) -> list[Event]:
        out: list[Event] = []
        while True:
            s = self.ink
            if self.mode == "between":
                if s.startswith(INK_STOP):
                    self.ink = s[len(INK_STOP):]
                    continue
                if s.startswith(INK_MSG):
                    self.ink, self.mode, self.header = s[len(INK_MSG):], "header", ""
                    continue
                at = min((i for i in (s.find(INK_MSG), s.find(INK_STOP)) if i >= 0), default=-1)
                text = s if at < 0 else s[:at]
                hold = 0 if final or at >= 0 else _held_tail(text, (INK_MSG, INK_STOP))
                text = text[:len(text) - hold]
                if text.strip():                 # written outside a block: the answer's text
                    out.append(Event("content", text))
                self.ink = s[len(text):]
                if at < 0:
                    if final:
                        self.ink = ""
                    return out
                continue
            if self.mode == "header":
                found = [(s.find(tag), tag) for tag in INK_KINDS if s.find(tag) >= 0]
                if not found:
                    if final or len(s) > INK_HEADER_MAX:       # no block follows: the text as it was written
                        out.append(Event("content", INK_MSG + s))
                        self.ink, self.mode = "", "between"
                        if final:
                            return out
                        continue
                    return out
                at, tag = min(found)
                self.header, self.ink, self.mode = s[:at], s[at + len(tag):], INK_KINDS[tag]
                if self.mode == "call":
                    self.cstream, self.cstream_off = None, False
                continue
            # inside a block: its text up to <|end_message|> (or the next message's start, where the end was left out)
            ends = [(i, len(t)) for i, t in ((s.find(INK_END), INK_END), (s.find(INK_MSG), "")) if i >= 0]
            end = min(ends) if ends else None
            if self.mode == "call":
                # a call's JSON can hold the tags' text in a string ("print('<|end_message|>')"): its end is the
                # first tag outside the JSON's strings.  Where every tag is inside one, the JSON has not closed:
                # wait for the rest, and at the end of the reply take the first tag (the call is the text it is)
                end = _ink_call_end(s, final)
                body = s if end is None else s[:end[0]]
                out += self._call_stream(body)
                if end is None and not final:
                    return out
                out += self._call_done(body)
            else:
                text = s if end is None else s[:end[0]]
                hold = 0 if final or end is not None else _held_tail(text, (INK_END, INK_MSG))
                text = text[:len(text) - hold]
                if text:
                    out.append(Event(self.mode, text))
                if end is None:
                    self.ink = "" if final else s[len(text):]
                    return out
            self.ink, self.mode = s[end[0] + end[1]:] if end is not None else "", "between"
            if end is None:
                return out
