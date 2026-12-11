"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine hyper --config hyper.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Image generation (optional, when the config has an "images" section): POST /v1/images/generations (OpenAI's shape,
plus seed and steps) runs stable-diffusion.cpp's sd-cli for Qwen-Image-2.1-Turbo, one job at a time on the GPU the
text engine uses (serve/images.py).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"hyper_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `hyper-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
Requests whose prompt plus max tokens exceed the engine's context are rejected with 400 by default. The opt-in
`truncate_middle` setting can trim an oversized text prompt while keeping its beginning and ending.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`HyperEngine` keeps one `hyper --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import collections
import base64
import hashlib
import codecs
import ctypes
import json
import os
import queue
import re
import select
import signal
import socket
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve.native_template import gguf_chat_template  # noqa: E402
from serve.frontend import (THINK_END, INK_TEXT_OPEN, ChatTemplate, Event, InklingOutputParser, OutputParser,  # noqa: E402
                            anthropic_to_messages, forced_call, images_of, inkling_forced_call,
                            literal_tags, mark_think_literals, openai_to_messages, openai_tool_choice,
                            tool_choice_of, unmark_think_literals)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve import runconfig  # noqa: E402
from serve import models as registry  # noqa: E402
from serve import archs  # noqa: E402
from serve.archs import FAMILY_MODEL_NAMES, MODEL_CARD_SAMPLING, default_model_name, model_card_sampling  # noqa: E402,F401
from serve.model_gate import Cancelled, ModelGate  # noqa: E402
from serve import logit_bias as bias_api
from serve.lab_entry import lab_entry  # noqa: E402
from serve.winjob import child_keys, contain  # noqa: E402
from serve.structured import StructuredOutputError, prepare_format, validated_json  # noqa: E402
from serve import responses as responses_api  # noqa: E402
from serve.responses import ResponsesError, error_body as responses_error_body  # noqa: E402
from serve.dialects import auth_required, api_of, error_body  # noqa: E402
from serve import images as images_api  # noqa: E402
from serve.proc import (  # noqa: E402
    _int_env, _timeout_env, below_normal_priority, cpu_list_text, encoder_args_with_threads,
    encoder_cpus, engine_busy_cpus, listen_problem, no_smt, physical_core_cpus, pin_cpus, pin_from_args, popen,
    threads_argument, write_temporary)
from serve.auth import (  # noqa: E402
    IMAGE_URL_MAX, LOOPBACK_NAMES, METADATA_ADDRESSES, _NoRedirect, _is_ip, _name_in, allowed_hosts_of, api_key_of,
    check_image_url, host_allowed, host_name, host_names_for, ip_address_of, key_list, key_matches, lan_addresses,
    network_path, origin_allowed, origins_of, resolve_host_addresses)
from serve.config import (  # noqa: E402
    BEFORE_LOAD_TIMEOUT_S, PARALLEL_MAX, REPEAT_STOP_TOKENS, SAMPLING_ALIASES, SHARED_KEYS, _dir_writable, alias_list,
    budget_tokens, child_env,
    clean_shared_defaults, effort_end_args, engine_args, engine_binary, engine_exe, engine_silence_s, gpu_list,
    gpu_speed_scores, gpu_vram_mib, hip_env_guard, hip_speed_scores, hip_visible, layer_split_of, layer_split_value,
    learned_profile_args, lift_reasoning_effort_arg, model_settings, ordered_gpus, parallel_args, profile_shape,
    read_config, run_config, sampling_defaults_from_config, split_joined_args, vision_env)
from serve.streaming import (  # noqa: E402
    OPENAI_MAX_STOP, PP_DONE_TAIL, StopMatcher, _is_json, anthropic_collect, anthropic_events, openai_chunks,
    openai_collect, prompt_progress, stop_strings, structured_chunks)
from serve.engine_service import (  # noqa: E402
    ADMIT_MAX_WAIT_S, ADMIT_SHORT_FIRST, CTX_SLACK, DRAFT_HEAD_FAIL, DRAFT_HEAD_HINT, ENGINE_READY_S, ENGINE_REQUEST,
    ENGINE_SILENCE_S, ENGINE_STALL_S, REQUEST_IDLE_FALLBACK_S, EOS_IDS, FATAL_PREFIXES, KEEPALIVE_S, PP_CHUNK_MAX, PP_FLOOR_TOK_S, PP_SLACK,
    QUEUE_BEAT_S, RATE_MIN_SPAN_S, RATE_WINDOW_S, SESSION_WAIT_MAX_S, START_RETRIES, STALL_CPU_EPS_S, STALL_IO_EPS_B,
    TRANSIENT_START_MARKS, VISION_ENCODE_S, VISION_READY_S, ClientGone, ConvCacheLog, Engine, EngineDied,
    EngineNonFinite, EngineSilent, EngineStarting, EngineStuck, GpuBusy, ModelBusy, SessionRefused, HyperEngine,
    SwitchFailed, _BTRACE, _WIN_CRASH, _echoing, add_carry, btrace, carry_leg, conversation_cache_view,
    conversation_slots, cpu_isa_words, echo_requests, engine_crashed, engine_exit_words, engine_frozen,
    experts_loading_words, narrate_start, hyper_engine, parallel_asked, start_exit_note, start_failure_hint,
    start_log_marks, start_log_tail, transient_start_failure, request_idle_s, unload_wait)

from serve import engine_gate as gate  # noqa: E402
from serve.console import (console, note_line, phase_line, read_line,  # noqa: E402
                           request_line, status_line, summary_rows, install as install_console)

IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"




























try:  # orjson is ~11x faster than json on the per-token SSE frames; it stays optional
    import orjson as _orjson
except ImportError:  # pragma: no cover - the stdlib path is the fallback
    _orjson = None


def json_bytes(obj) -> bytes:
    """One SSE payload as bytes: orjson when installed, else the stdlib.

    Both produce valid JSON; orjson is compact (no spaces) and encodes UTF-8
    directly, which is exactly what goes on the wire.  Nothing parses these
    bytes back on this side, so the format difference is invisible to a client.
    """
    if _orjson is not None:
        return _orjson.dumps(obj)
    return json.dumps(obj, ensure_ascii=False).encode()


def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    """#874: where one request's combined image-embeddings file goes.  Every request with images rewrites it (it is
    deleted after the request), which on a disk is steady heavy writing: on Linux it goes to /dev/shm when that has
    room (the engine reads it back at once), on Windows the file is opened short-lived (the cache is not forced out
    to the drive).  Anywhere else, or when /dev/shm is too small (Docker's default is 64 MB), it stays in the encoder's
    own directory, as before."""
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"hyper-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name


# #458: the trailing effort turn ("effort_position": "end"); low is the template's own sentence, medium (which the
# template says nothing for: no xhigh sentence is medium there) says it, since the xhigh one stays at the top
EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"
EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",
               # the template's own xhigh sentence (chat_template.jinja), which #728's recovery swaps for the low one
               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}
VISION_START = "<|vision_start|>"
# The tokens that open a chat turn in each call format's template.  The last one in a prompt begins the reply's
# turn: hyper keeps a checkpoint there (turn_at), which the chat's next request goes on from.  The second one
# ends the first turn: the system prompt with the tools, which "warm_start" keeps.
TURN_OPENERS = {"function": ("<|im_start|>",),
                "glm_style": ("<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>"),
                "inkling": ("<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>")}
WARM_MIN_TOKENS = 2048           # a shorter prompt start is quick to read again: not kept


def inkling_template_kwargs(kwargs: dict) -> dict:
    """Inkling 2's template has one switch, reasoning_effort (a name or a number from 0 to 0.99), written in a system
    message ahead of the conversation; an effort it does not know would stop the render.  Thinking off is "none"."""
    effort = kwargs.get("reasoning_effort")
    known = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    level = "none" if kwargs.get("enable_thinking") is False else \
        effort if effort in known or isinstance(effort, (int, float)) else "high"
    rest = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
    return {**rest, "reasoning_effort": level}
# #606: a reply that repeats one token this many times in a row is ended there ("length"): a model in a loop, or a
# broken state that answers one token forever (an issue saw 36,689 tokens of "!"). The config's "repeat_stop_tokens"
# sets it; 0 turns it off.
ANSWER_ROOM_MIN_CAP = 1024    # 0.1.45: from this max_tokens on, thinking without a budget is closed early enough to leave room to answer
ANSWER_RESERVE_MIN = 512      # #984: the tokens kept for the answer when a thinking budget is cut down to fit max_tokens
# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
# #1053 (opt-in "reasoning_close_retry": true): a reply that ends on its stop token still inside <think>, with no answer
# and no call, is continued once with the thinking closed (the same way the budget's wrap-up closes it)
REASONING_CLOSE = "\n</think>\n\n"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"


def closed_with(text: str, think_end: str) -> str:
    """REASONING_CLOSE or REASONING_WRAP_UP for a model whose thinking ends with think_end (OutputParser).  Gemma 4
    ends it with <channel|>, its answer right after: a </think> there is text inside the thought, and the model
    thought on until max_tokens (Discussion 60)."""
    return text if think_end == THINK_END else text.replace(THINK_END + "\n\n", think_end)
# #728: opt-in handling of reasoning that repeats whole passages (which the single-token guard above cannot see).
# "reasoning_loop_recovery": "stop" ends the reply there; "recover" (or true) goes on from the same output with the
# low-effort instruction in place of the xhigh one.  Both off by default.
HIGH_EFFORT = EFFORT_TEXT["xhigh"]
LOW_EFFORT = EFFORT_TEXT["low"]
from serve.loops import (LOOP_CHECK_EVERY, LOOP_COVERAGE, LOOP_HISTORY_CHARS, LOOP_HISTORY_WORDS, LOOP_TAIL_CHARS,  # noqa: E402
                         LOOP_TAIL_PERIOD, LOOP_CYCLE_PERIOD, LOOP_CYCLE_REPEATS, LOOP_CYCLE_MIN,
                         LOOP_CYCLE_LEAST, LOOP_CYCLE_CHECK, LOOP_RECOVERY_LIMIT, repeated_cycle,
                         reasoning_repeat_coverage)


def focused_recovery_prompt(tok, ids, generated):
    """The prompt's ids with the xhigh effort sentence of the first system message replaced by the low one, then
    every token generated so far.  A splice of token ids: the prompt is never decoded and encoded again, so a literal
    `</think>` or vision marker in it (#537, #554) stays what it was.  None when the sentence is not there as whole
    tokens in the first system message (a user's text never counts).  No answer or end-of-thinking is inserted."""
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in ids:
        return None
    head = ids[:ids.index(end[0])]
    if not tok.decode(head).startswith("<|im_start|>system\n"):
        return None
    old, new = tok.encode(HIGH_EFFORT, parse_special=False), tok.encode(LOW_EFFORT, parse_special=False)
    for i in range(len(head) - len(old) + 1):
        if head[i:i + len(old)] == old:
            return ids[:i] + new + ids[i + len(old):] + list(generated)
    # Qwen4's template says the short line "Reasoning effort is set to <effort>." (chat_template.jinja), not
    # the xhigh sentence above.  Replace that one word and keep the rest of the sentence's tokens.
    short = tok.encode("Reasoning effort is set to ", parse_special=False)
    if not short:
        return None
    for i in range(len(head) - len(short) + 1):
        if head[i:i + len(short)] != short:
            continue
        j = i + len(short)
        n = 0
        while j + n < len(head) and n < 24 and "." not in tok.decode(head[j:j + n + 1]):
            n += 1
        if j + n >= len(head):
            continue
        segment = tok.decode(head[j:j + n + 1])
        fixed = re.sub(r"(?i)\b(xhigh|high|medium|low)\b", "low", segment, count=1)
        if fixed == segment:
            continue
        return ids[:j] + tok.encode(fixed, parse_special=False) + ids[j + n + 1:] + list(generated)
    return None




def loopback_host(host: str) -> bool:
    """Whether a bind address is this PC only: 127.0.0.0/8, ::1, or a name that resolves only to those.  A name that
    does not resolve is not taken as loopback: the safe answer is to require an API key."""
    h = (host or "").strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if not h:
        return False
    try:
        return ip_address_of(h).is_loopback
    except ValueError:
        pass
    if h.lower() == "localhost" or h.lower().endswith(".localhost"):
        return True
    try:
        addrs = resolve_host_addresses(h, None)
    except OSError:
        return False
    return bool(addrs) and all(ip_address_of(a).is_loopback for a in addrs)


def literal_host(host: str) -> str:
    """The one address to bind and to print.  `--host` may be a name (localhost, this PC's name), and a name that
    answers with both ::1 and 127.0.0.1 used to bind whichever the resolver named first, so a client on the other
    address could not connect.  An address, or a name that does not resolve, is returned as given: the bind then
    fails with the OS's own words."""
    h = (host or "").strip()
    if not h:
        return host
    try:
        ip_address_of(h)
        return h
    except ValueError:
        pass
    try:
        addrs = resolve_host_addresses(h, None)
    except OSError:
        return host
    for a in addrs:                                  # the IPv4 answer first, so 127.0.0.1 stays what it was
        if ":" not in a:
            return a
    return addrs[0] if addrs else host

# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
# Reads that had no timeout (#1317).  A blocking read of the image encoder's pipe or of the engine's READY line that
# never returned held the request turn for good: the engine then sat idle in its command loop, so no watchdog could
# fire and every later request queued behind it (the "lost step" class of #481).  Generous on purpose: a cold model
# load, a slow disk or a slow CPU encode is not a hang.  Only a process that says nothing at all for this long is
# ended; the next request starts it again.
# HYPER_ENGINE_READY_S / HYPER_VISION_READY_S / HYPER_VISION_ENCODE_S override them (0 = wait for ever, as before).






# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC reads a
# prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses no CPU time and
# moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a driver stall, a lost
# step), and waiting longer cannot help: it is ended, and the next request starts it again.  An engine that is silent but
# still working is never ended by this, only reported once (the recommendation: engine_silence_s, or this variable).
# HYPER_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs it); without it nothing is ended.
# --batch: new requests take the control lines (one prompt read at a time) short prompts first: a prompt of at most
# HYPER_ADMIT_SHORT_FIRST tokens goes before longer ones (opt-in; unset or 0: whoever gets the lock first), and a
# longer one that waited HYPER_ADMIT_MAX_WAIT_S (default 30) counts as short.  A chat question then waits for the one
# read in progress, not for every agent read that came before it.






# ------------------------------------------------------------------------------------------------ engines


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t

































# Windows NTSTATUS exit codes of a process the system ended (a crash, not an error the engine reported)












# A start that ends at once with the GPU runtime's own failure and none of the engine's lines: on ROCm, a start right
# after the previous engine exited can fail inside the runtime's device/queue set-up while the old process's queues are
# still being torn down ("terminate called after throwing an instance of 'rocr::AMD::hsa_exception'", or an exit with
# nothing in the log).  Such a start is tried again after a short wait (HYPER_START_RETRIES, default 3; 0: never).
























# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267): the process may stay alive and even print DONE, but it must not take another request.


















def vision_start_error(line: str, log=None) -> str:
    """The message when the image encoder answered something other than READY.  #1445: a card in the Exclusive_Process
    compute mode (or one another process holds) refuses the encoder's CUDA context with "busy or unavailable"; that
    cause is named instead of leaving the user the first line of a traceback.  `log` is the encoder's stderr file, whose
    tail is searched too (the CUDA error is printed there)."""
    text = line.strip()
    tail = ""
    try:
        name = getattr(log, "name", None)
        if name:
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                tail = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    if "busy or unavailable" in (text + tail).lower():
        return ("the vision encoder did not start: the GPU refused a second CUDA context (\"CUDA-capable device(s) "
                "is/are busy or unavailable\"). This is usually the compute mode Exclusive_Process: only one process "
                "may use the card, and the engine already holds it. Check with: nvidia-smi --query-gpu=compute_mode "
                "--format=csv; set it back with: sudo nvidia-smi -c DEFAULT (or run the encoder on another card). "
                "First line from the encoder: " + (text or "(none)"))
    if not text:   # it ended without a line (issue 162): the reason is in its stderr, the log's last lines
        last = [ln.strip() for ln in tail.splitlines() if ln.strip()][-6:]
        where = getattr(log, "name", None) or "the model's .log file"
        return ("the vision encoder ended before it was ready; the last lines of " + where + ":\n" + "\n".join(last)
                if last else "the vision encoder ended before it was ready and wrote nothing to " + where)
    return "the vision encoder did not start: " + text


def vision_mode(cfg: dict, args: list | None = None, arch: str | None = None) -> str | None:
    """Which encoder a run uses: "in-engine", "separate", or None (the run has no vision block).

    "in-engine" is chosen when the run config has a vision block, the engine's own arguments list
    `--mmproj`, and the model's architecture has a picture path.  Otherwise the separate encoder
    keeps today's behaviour.  One path per run: this is the only choice.
    """
    if not cfg.get("vision"):
        return None
    args = engine_args(cfg) if args is None else args
    arch = arch if arch is not None else cfg.get("arch")
    if "--mmproj" in (args or []) and archs.vision_support(arch)[0] is not None:
        return "in-engine"
    return "separate"


class Vision:
    """The resident image encoder: `hyper-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root (POSIX: the temp directory again); the
        plain temp directory is the last resort (the encoder's own files are then named relative to it, see `_start`)."""
        if os.name == "nt":
            last = Path(os.environ.get("SystemDrive", "C:") + os.sep)   # the system drive's root
        else:
            last = Path(tempfile.gettempdir())
        for parent in (None, Path.cwd(), last):
            try:
                d = Path(tempfile.mkdtemp(prefix="hyper-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="hyper-vision-"))

    @staticmethod
    def elastic_of(cfg: dict) -> bool:
        """Whether the encoder starts with the first picture and stops after elastic_idle_s without one.  The encoder
        always runs on the CPU, where this is the default ("elastic": false keeps it running): Qwen3.6's encoder holds
        1.08 GiB of RAM and starts in 1 to 2 s."""
        return cfg.get("elastic") is True or "elastic" not in cfg

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        if cfg.get("gpu"):
            # Owner rule: the image encoder runs on the CPU, in RAM, never on the GPU, on every model and every arch.
            # An old config that still says "gpu": true is forced here, and the line says why it was ignored.
            print('[hyper] images: the vision section\'s "gpu": true is ignored: the image encoder runs on the CPU, in '
                  "RAM, never on the GPU", flush=True)
            cfg = {k: v for k, v in cfg.items() if k != "gpu"}
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"])]
        if cfg.get("model"):                            # the text model is only loaded while the encoder still needs it
            args += ["--model", absolute(cfg["model"])]
        if cfg.get("no_model"):                         # the encoder build that needs no text model
            args.append("--no-model")
        # Six threads on the CPU by default: six is the count every covered model measured with.  A vision section's
        # "threads" still wins, and _start caps it to the CPUs the process is actually pinned to.
        self.threads = int(cfg.get("threads") or 6)
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        self.max_size = self.max_size_of(cfg.get("max_size"))   # opt-in: pictures larger than this box are scaled down
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        self.on_cpu = True                             # owner rule: the encoder is CPU-only, on every model and arch
        self.cpus = None                               # the encoder's CPU list, once it runs (see _start)
        self.model_cpus: set[int] = set()              # filled from the run config by start_model: the engine's pin
        self.elastic = self.elastic_of(cfg)
        self.elastic_mib = int(cfg.get("elastic_mib") or 2048)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        if not lazy and not self.elastic:
            self._start()

    def _start(self):
        args, log, env = self.spawn
        # One thread per core.  The CPU set is picked before the spawn, so --threads is capped to it: 2 cores means
        # 2 threads, not 6.
        cores = getattr(self, "threads", 6) or 6
        # A non-elastic encoder runs only while no request holds the engine (requests are serialized, so the engine
        # is idle during an encode), and then it takes every physical core.  An elastic encoder can encode while the
        # engine serves, so it keeps off the cores the model holds: the engine's live affinity first, then the run
        # config's own pin (an elastic encoder can start before the live set is readable).  With neither, every core
        # is treated as shared and the encoder runs below normal priority instead of claiming a core the model may
        # compute on.
        elastic = getattr(self, "elastic", False)
        held = (engine_busy_cpus() or set(getattr(self, "model_cpus", set()))) if elastic else set()
        self.cpus = encoder_cpus(cores, held) if getattr(self, "on_cpu", True) else []
        args = encoder_args_with_threads(args, min(cores, len(self.cpus)) if self.cpus else cores)
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        self.proc = popen("the image encoder", args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, env=env,
                          cwd=self.dir, **child_keys())   # POSIX: its own session, ended when the server dies
        contain(self.proc)
        # Said once, plainly, because which CPUs a process got is otherwise invisible.
        got = pin_cpus(self.proc, self.cpus) if self.cpus else []
        held = (engine_busy_cpus() or set(getattr(self, "model_cpus", set()))) if elastic else set()
        if got:
            self.cpus = got
            also = (f"; the model holds CPU {cpu_list_text(sorted(held))}, and these are not among them"
                    if held else "")
            picked = ("the last cores the model does not use" if elastic else
                      "every physical core, because the engine is idle while a picture is encoded")
            print(f"[hyper] images: the image encoder runs on CPU {cpu_list_text(got)}: {len(got)} logical CPUs, one "
                  f"thread each (no SMT), {picked}{also}", flush=True)
        elif getattr(self, "on_cpu", True):
            # No core to pin: the encoder is not pinned, so it runs below normal and the model's threads win.
            self.cpus = []
            lowered = below_normal_priority(self.proc)
            why = "the model holds every physical core" if elastic else "no physical core could be pinned"
            print(f"[hyper] images: the image encoder is not pinned: {why}, so it runs at "
                  + ("below-normal priority and Windows places its threads" if lowered
                     else "normal priority and Windows places its threads (the priority was not raised: psutil is "
                          "missing or the OS refused)"), flush=True)
        try:
            line = self._readline(VISION_READY_S, "the vision encoder did not start")
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            self.proc, self.stopped = None, True
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            raise RuntimeError(vision_start_error(line, self.spawn[1]))
        self.stopped = False

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()
        self.stopped = True

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.stopped = True
        self._start()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                return Path(path).read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  The URL's address, and that of each redirect (at most 3, followed here rather than by
        urllib), is checked first: this PC, the local network and the cloud metadata services are refused (SSRF).
        One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        opener = urllib.request.build_opener(_NoRedirect)
        current, redirects = url, 0
        while True:
            check_image_url(current)
            try:
                with opener.open(urllib.request.Request(current, headers={"User-Agent": "hyper"}), timeout=60) as r:
                    size = r.headers.get("Content-Length") or ""
                    if size.isdigit() and int(size) > IMAGE_URL_MAX:
                        raise ValueError(too_big)
                    data = r.read(IMAGE_URL_MAX + 1)
                break
            except urllib.error.HTTPError as e:
                location = e.headers.get("Location") if e.headers is not None else None
                if e.code in (301, 302, 303, 307, 308) and location:
                    redirects += 1
                    if redirects > 3:
                        raise ValueError("the image URL redirected more than 3 times") from None
                    current = urljoin(current, location)
                    continue
                raise ValueError(f"the image URL could not be read: {e}") from None
            except (OSError, HTTPException) as e:
                raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def max_size_of(value) -> tuple[int, int] | None:
        """The vision section's "max_size": [W, H] or "WxH" (e.g. [2560, 1440]), or None when it is not set."""
        if value in (None, "", 0, False):
            return None
        try:
            w, h = (value.lower().split("x") if isinstance(value, str) else value)
            w, h = int(w), int(h)
        except (TypeError, ValueError):
            raise ValueError(f'the vision section\'s "max_size" {value!r}: give [width, height], e.g. [2560, 1440]') \
                from None
        if w < 1 or h < 1:
            raise ValueError(f'the vision section\'s "max_size" {value!r}: both sides must be at least 1')
        return w, h

    @staticmethod
    def fit(size: tuple[int, int], box: tuple[int, int] | None) -> tuple[int, int] | None:
        """The size a `size` picture is scaled down to so it fits `box` either way round (its long side within the
        box's long side, its short side within the short one, the aspect ratio kept), or None when it fits as it
        is.  [2560, 1440] takes 3840x2160 to 2560x1440 and a 1440x3200 phone screenshot to 1152x2560."""
        w, h = size
        if not box or w < 1 or h < 1:
            return None
        s = min(max(box) / max(w, h), min(box) / min(w, h))
        return None if s >= 1 else (max(1, round(w * s)), max(1, round(h * s)))

    @staticmethod
    def _too_big(data: bytes, box: tuple[int, int] | None) -> bool:
        """Whether a picture is larger than `box` (read from its header).  False without Pillow or for a file
        Pillow cannot read: the image then goes through as it was, and the encoder's max_tokens still caps it."""
        if not box:
            return False
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                return Vision.fit(im.size, box) is not None
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes, max_size: tuple[int, int] | None = None) -> bytes:
        """The formats hyper-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow).  `max_size` (the
        vision section's "max_size", opt-in): a picture larger than that box either way round is scaled down to
        fit it (Lanczos, aspect ratio kept) and passed on as a PNG; one that fits is untouched."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if ((jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or
                data[:6] in (b"GIF87a", b"GIF89a")) and not Vision._too_big(data, max_size):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        smaller = Vision.fit(im.size, max_size)
        if smaller is not None:
            im = im.resize(smaller, Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call)."""
        raw = source if isinstance(source, bytes) else self.load(source)
        box = getattr(self, "max_size", None)
        data = self.normalize(raw, box) if box else self.normalize(raw)
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)                  # most recently used last
                return self.cache[key]
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            try:
                self.proc.stdin.write(f"ENC {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
            finally:                                                   # #352: also when the encoder's pipe is gone
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):                               # oldest first, but never one still in use
                if len(self.cache) <= 64:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            self.stopped = True
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.stopped = True

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)


class EngineVision:
    """The image encoder inside hyper.exe (--mmproj).  It offers the same small surface the server uses
    from Vision (encode, encode_all, dir, alive, elastic), but its ENC line goes to the engine process
    instead of a second encoder process.  The CPU encode is the engine's own CPU path."""

    def __init__(self, engine, cfg: dict):
        self.engine = engine
        self.dir = Vision.work_dir()
        self.max_size = Vision.max_size_of(cfg.get("max_size"))
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        self.elastic = False          # the engine owns the projector for the whole run
        self.elastic_mib = 0
        self.elastic_idle_s = 0.0
        self.on_cpu = True
        self.cpus = []

    def alive(self) -> bool:
        # The encoder has no process of its own: it lives exactly as long as the engine, which the service
        # watches.  Saying True here keeps the lifecycle code from unloading or restarting the engine per picture.
        return True

    # The engine owns the projector for the whole run; these are no-ops, not engine unloads.
    def restart(self):
        return

    def unload(self):
        return

    def close(self):
        return

    def shutdown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens), the same contract as Vision.encode()."""
        raw = source if isinstance(source, bytes) else Vision.load(source)
        data = Vision.normalize(raw, self.max_size) if self.max_size else Vision.normalize(raw)
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)
                return self.cache[key]
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            if not self.engine.alive():       # a lazy run: the picture is the first request
                self.engine.restart()
            try:
                n = self.engine.encode_image(str(img), str(out))
            finally:
                img.unlink(missing_ok=True)
            self.cache[key] = (out, int(n))
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):
                if len(self.cache) <= 64:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]








































# ------------------------------------------------------------------------------------------------ core
from serve.tokenizing import ByteTokenizer, Detokenizer  # noqa: E402  (defined in serve/tokenizing.py)









# Windows names that open a device whatever their extension or folder (Microsoft, "Naming Files, Paths, and Namespaces")
_WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")}


def slot_filename_problem(name) -> str | None:
    """/slots/0 {"filename": NAME}: why NAME is not one plain file name inside the slot save path, on Linux and on
    Windows alike (None when it is).  No separator (`/`, and on Windows also `\\`), no drive (`D:x`), no stream (`a:b`),
    no device (`NUL.txt`), no trailing dot or space (Windows drops them), no control character, no leading dot
    (temporary files use it).  The Windows rules apply only on Windows: elsewhere `:` and `?` are plain characters."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if len(name.encode("utf-8", "surrogatepass")) > 200:
        return "is too long (at most 200 bytes)"
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return "must not contain control characters"
    if os.name == "nt":
        if any(c in name for c in '/\\:*?"<>|'):
            return "must be a plain file name (no / \\ : * ? \" < > |)"
        if name.startswith("."):
            return "must not start with a dot"
        if name.endswith((".", " ")):
            return "must not end with a dot or a space"
        if name.split(".")[0].rstrip(" ").lower() in _WIN_DEVICES:
            return "names a Windows device"
    elif "/" in name:
        return "must be a plain file name (no /)"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "is not valid Unicode"
    return None


def slot_save_dir(value, base: str | None = None) -> str:
    """The slot save path as one absolute, normalized directory (relative to `base`, else the server's working
    directory), created private to this user when missing.  ValueError for anything else."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("slot_save_path must be a directory path (a string)")
    if any(ord(c) < 32 for c in value):
        raise ValueError("slot_save_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"slot_save_path {path} is not a directory")
    return path


def config_key(path) -> str:
    """#38: a run config's file as the gate (serve/model_gate.py) knows a model: one name for each file."""
    return str(Path(path).resolve())


# The engine's one line at load on the expert profile file: "hyper: expert profile: matched, 2.0 h, 96 hot + 12 used
# slots of 128, weights hot 0.98 used 0.71 partner 0.42", or "another build, cold start", "cold start, no file",
# "unreadable, cold start".  The server repeats it once and keeps the facts for /metrics.
EXPERT_PROFILE_PREFIX = "hyper: expert profile: "
EXPERT_PROFILE_MATCHED = re.compile(
    r"^hyper: expert profile: matched, (?P<age>.+?), (?P<hot>\d+(?:\.\d+)?) hot \+ "
    r"(?P<used>\d+(?:\.\d+)?) used slots of (?P<total>\d+(?:\.\d+)?), weights hot (?P<weight_hot>[0-9.]+) "
    r"used (?P<weight_used>[0-9.]+) partner (?P<weight_partner>[0-9.]+)\s*$")
EXPERT_PROFILE_READ_MAX = 1 << 20       # the load's lines are at the log's head for this start


def _profile_number(text: str):
    """A slot count or a weight as the engine wrote it: an integer when it is all digits, else a float."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def expert_profile_line(line: str) -> dict | None:
    """The engine's expert profile line, parsed into the facts /metrics shows; None for any other line.

    matched:  matched, True, the age in words, the slot counts, and the three weights.
    The other three lines say why no profile was used: state "mismatch", "cold" (no file) or "unreadable"."""
    text = line.strip()
    if not text.startswith(EXPERT_PROFILE_PREFIX):
        return None
    found = EXPERT_PROFILE_MATCHED.match(text)
    if found:
        return {"state": "matched", "matched": True, "age": found.group("age"),
                "hot": _profile_number(found.group("hot")), "used": _profile_number(found.group("used")),
                "total": _profile_number(found.group("total")),
                "weights": {"hot": _profile_number(found.group("weight_hot")),
                            "used": _profile_number(found.group("weight_used")),
                            "partner": _profile_number(found.group("weight_partner"))}}
    payload = text[len(EXPERT_PROFILE_PREFIX):]
    state = ("mismatch" if payload.startswith("another build, cold start") else
             "cold" if payload.startswith("cold start, no file") else
             "unreadable" if payload.startswith("unreadable, cold start") else None)
    if state is None:                    # a line of a newer engine's spelling: not guessed at
        return None
    return {"state": state, "matched": False, "age": None, "hot": None, "used": None, "total": None, "weights": None}


def read_expert_profile(engine) -> dict:
    """The expert profile this engine's load reported: scan its log from this start's offset for the one line, report
    it as one designed `load` line, and return the facts for /metrics.  {"state": "absent"} when the line is not there
    (an older engine)."""
    log = getattr(engine, "log_path", None)
    start = int(getattr(engine, "log_start", 0) or 0)
    text = ""
    if log:
        try:
            with open(log, "rb") as f:
                f.seek(start)
                text = f.read(EXPERT_PROFILE_READ_MAX).decode("utf-8", "replace")
        except (OSError, ValueError):
            text = ""
    for line in text.splitlines():
        view = expert_profile_line(line)
        if view is not None:
            hot, used, total, age = (view.get("hot"), view.get("used"), view.get("total"), view.get("age"))
            if view.get("state") == "matched" and total:
                text = f"profile matched  {hot:,} hot + {used:,} used of {total:,}"
                if age:
                    text += f"   {age}"
            else:
                text = f"profile {view.get('state')}  the experts start cold"
            console.event(status_line("load", text, console.rich()))
            return view
    return {"state": "absent"}




class Service:
    parser_cls = OutputParser                     # the reply parser's class; Inkling 2's is set by _read_tokenizer()
    _force_text = None                            # forced_call's opening in this model's spelling, when it differs

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.expert_profile = read_expert_profile(engine)   # the load's expert profile line, for /metrics and /health
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.drop_oldest = False                      # #17 (opt-in): a conversation too long loses its oldest turns
        self.truncate_middle = False                  # opt-in: keep a prompt's beginning and ending when it will not fit
        self.preserve_thinking = False                # #25 (opt-in): earlier turns keep their thinking in the prompt
        self.reasoning_memory: collections.OrderedDict[str, str] = collections.OrderedDict()   # remember_reasoning()
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        self.answer_room = True                       # 0.1.45: see ANSWER_ROOM_MIN_CAP (the config's "answer_room": false turns it off)
        self.reasoning_close_retry = True            # #1053: close the thinking once when a reply ends inside it
        self.codex_compaction_cache = False           # #924 (opt-in): a Codex compaction is rendered with its conversation's tools
        self.codex_thread_titles = False              # #923 (opt-in): answer Codex's thread-title turns without the engine
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.model_arch = None                        # the config's family ("qwen35moe", "flint", "inkling2"): None = no model-card defaults
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.config_effort = None                     # #1641: the config's "reasoning_effort": the level for requests with none
        self.keep_awake = None                        # #1727 (opt-in): serve.keepawake.KeepAwake, the config's "prevent_sleep"
        self.fifo = threading.Lock()
        self.slot_save_path = None                    # --slot-save-path: /slots/0?action=save|restore (off when None)
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        # #458 (opt-in, the config's "effort_position": "end"): a non-default reasoning effort goes in a short system
        # turn before the answer instead of the top of the prompt, so switching it keeps the cached conversation
        self.effort_end = False
        self.conv_log = ConvCacheLog()                  # #596: the parked conversations, from the engine's log
        self.config_path = None                         # #564: the run config the web page's Settings view edits
        self.config_lock = threading.Lock()
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        # #321: origins that count as Hyper's own page for /settings and MCP tools, e.g. the web app reached through a
        # reverse proxy or tunnel whose Host differs ("https://hyper.example.com"); never a wildcard
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $HYPER_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.tick = 1.0                                  # seconds between live lines (Settings' tick, 1..5)
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        # "parallel" (the engine's batch slots): every running request's own status and rate window; self.status
        # then says busy while any runs and shows the newest one
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        # #332: the API request monitor (/api-monitor) keeps the last 100 requests' prompts and answers in memory,
        # so it is off unless the config's "api_monitor" (or --api-monitor) turns it on
        self.api_monitor = False
        self.api_requests = collections.deque(maxlen=100)  # bounded I/O in memory; no headers or API keys
        self.request_trace = threading.local()
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        # /metrics/prometheus' two throughput gauges need the totals as they stood at the last scrape, because
        # llama.cpp averages them over the window between two scrapes (#2341).
        self.scrape_bucket = (0, 0.0, 0, 0.0)
        from serve.prometheus import Latencies
        self.latencies = Latencies()                     # GET /metrics in Prometheus text: the latency histograms
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self._said_lock = threading.Lock()               # one owner for the once-only notices below
        self._loose_names: set[str] = set()               # model names already reported as not installed
        self.hosted_tools_noted: set[str] = set()         # MCP tools already reported as hosted
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = BEFORE_LOAD_TIMEOUT_S   # #1997: how long the before_load command may run
        self.before_load_ignore_failure = False          # #1997: load even when it fails, without a VRAM check
        self.vram_free_wait_s = 15.0                     # how long a full card is waited on (memory given back)
        self.before_load_strict = False                  # #1997: refuse (503) whenever it fails
        self.vram_reserve = None                         # #533: the last POST /v1/vram reserve (None: the start's)
        self.vram_reserve_asked = False                  # a POST /v1/vram was made (vram_reserve None is then asked)
        self.vision_held = False                         # an elastic encoder holds VRAM the expert cache gave it
        self.last_image_at = 0.0                         # when an image turn last ended (the elastic encoder's idle)
        self.reasoning_loop_recovery = "stop"           # detect a repeated reasoning by default; "recover" is opt-in
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS     # #606: one token this many times in a row ends a reply (0: off)
        self.anthropic_think_unasked = True               # #278: "anthropic_thinking": "on_request" -> False
        self.tool_call_recovery = False                   # opt-in: tool calls in forms next to the template's
        # opt-in "warm_start": the first turn of the last long prompt with tools (an agent's system prompt), kept
        # next to the config and read when the server starts; a request stops that read and goes first
        self.warm_start = False
        self.warm_ids = None                              # the start kept last (keep_start())
        self.warm_stop = threading.Event()                # set: no warm read runs, or the one running is to stop
        self.models_root = ROOT                          # where the installation's run configs are (serve/models.py)
        # "memory_debug": true in the config (or $HYPER_MEMORY_DEBUG): a switch prints the free VRAM around it
        self.memory_debug = bool(os.environ.get("HYPER_MEMORY_DEBUG"))
        self.images = None                                # serve/images.py's ImageGen when the config has "images"
        self.restore_after_load = None                    # a session file an image job saved before it unloaded
        # #37: the command line's options for every model: model_settings()'s overrides, and the keys main() writes
        # into each run config before its engine starts (gpu, replicas)
        self.overrides: dict = {}
        self.cfg_overrides: dict = {}
        self.idle_thread = None                           # start_idle_unload()'s, once one is running
        # #38: every request holds the model it runs on (use_model()); a switch waits until none does.  With
        # "switch_on_request" (opt-in) a request that names another installed model loads that one first.
        self.gate = ModelGate(lambda: config_key(self.config_path) if self.config_path else None)
        self.switch_on_request = False
        self.counter = None                               # counter_for(): ((config, mtime), its counting Service)
        self._read_tokenizer(tokenizer)

    def add_family_stop_ids(self, tokenizer=None) -> None:
        """Add the stop ids a family ends on beyond its tokenizer's (the rows in serve/archs.py).

        A family with no row adds nothing, so its stop set stays exactly its tokenizer's.  Called again once
        the model's architecture is known, because a Service is built before its run config's arch is set.
        The engine ends a reply on the family ids too, not just the server stream.
        """
        tok = self.tok if tokenizer is None else tokenizer
        added = set(archs.family_stop_ids(self.model_arch, getattr(tok, "special_ids", None)))
        if not added:
            return
        self.stop_ids |= added
        engine = getattr(self, "engine", None)
        if engine is not None:
            engine.eos_ids = frozenset(set(getattr(engine, "eos_ids", ()) or ()) | added)

    def _read_tokenizer(self, tokenizer) -> None:
        """What the model's tokenizer says of the model: the texts that stay text inside a message, the tokens that
        end a reply, and how it writes a tool call."""
        self.parser_cls, self._force_text, self.text_open_ids = OutputParser, None, []
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))
        # The stop set is exactly the file's own eos/eot/eom - the same three keys the engine's --eos-ids
        # reads.  Adding <|endoftext|> unconditionally (the old ChatML shortcut) cut Qwen3.6 replies
        # mid-sentence: for that file 248044 is the BOS token, not a stop, and the server stopped on a
        # token the engine would have continued past (2026-12-10).  Qwen4's second stop comes from its
        # family row below, where it belongs.  Only a pack naming none of the three falls back to <|im_end|>.
        special = getattr(tokenizer, "special_ids", None) or {}
        self.stop_ids = {special[k] for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                              "tokenizer.ggml.eom_token_id") if k in special}
        if not self.stop_ids:
            im_end = tokenizer.encode(IM_END, parse_special=True)
            if len(im_end) == 1:
                self.stop_ids = set(im_end)
        if self.stop_ids:
            self.engine.eos_ids = frozenset(self.stop_ids)
        self.add_family_stop_ids(tokenizer)              # serve/archs.py's rows: Qwen4 stops on both end tokens
        # the tokenizer's own tokens under the names a template knows them by (Gemma's starts with bos_token)
        special = getattr(tokenizer, "special_ids", None) or {}
        self.template_tokens = {name: tokenizer.decode([special[key]]) for name, key in (
            ("bos_token", "tokenizer.ggml.bos_token_id"), ("eos_token", "tokenizer.ggml.eos_token_id"))
            if key in special}
        # how the model writes a tool call (serve/frontend.py's OutputParser)
        pre = getattr(tokenizer, "pre", "")
        self.call_format = archs.call_format(pre)
        self.turn_ids = frozenset(t[0] for t in (tokenizer.encode(s, parse_special=True)
                                                 for s in TURN_OPENERS[self.call_format]) if len(t) == 1)
        self.engine.turn_ids = self.turn_ids            # the GEN line's turn_at (HyperEngine.turn_key)
        self.think_open_ids = []
        if self.call_format == "inkling":       # its replies are typed blocks, whatever its template says of tools
            self.parser_cls = InklingOutputParser
            self.text_open_ids = tokenizer.encode(INK_TEXT_OPEN, parse_special=True)
            self._force_text = inkling_forced_call
        if self.call_format == "glm_style":
            self.think_open_ids = tokenizer.encode("<think>", parse_special=True)   # its prompt opens it, or it writes it itself
            # #70: Flint ends its turn with <|user|> and a tool call with <|observation|>, which llama.cpp's converter
            # names eot and eom.  A GGUF can name neither (REAP50-Q3_K_M: eos only), and the reply then runs on.
            # Flint also opens a developer turn; llama.cpp ends a reply at all three.
            for end in ("<|user|>", "<|observation|>", "<|developer|>"):
                ids = tokenizer.encode(end, parse_special=True)
                self.stop_ids |= set(ids if len(ids) == 1 else [])
        # an image in a prompt (prepare()): the token the template writes for it, which stands for each of its rows;
        # the token the template writes before that one, if it writes one; the tokens to put around the rows, if
        # the template leaves that to the program
        # A template that writes the marker alone has no token before it to tell
        # an image's marker from the same text in a message: the first ones are the images (prepare()).
        # Inkling 2's template writes <|content_image|><|unused_200054|> in a block of its own: the rows take the
        # second's place (the marker is set; the encoder is not wired here)
        self.image_marks = ("<|unused_200054|>", "<|content_image|>", None) if self.call_format == "inkling" else \
            (IMAGE_PAD, VISION_START if VISION_START in getattr(self.template, "source", VISION_START) else None, None)
        # #567: a prompt re-encodes only what follows the last special token it shares with a recent prompt (the
        # same ids as a full encode: tools/hyper_tokenizer.py PromptEncoder).  Tokenizers without resume points
        # encode in full.
        self.prompts = None
        if hasattr(tokenizer, "encode_marked") and hasattr(tokenizer, "max_special_len"):
            from hyper_tokenizer import PromptEncoder
            # one kept prompt per conversation the engine's cache can hold (--conversation-cache-slots); the
            # encoder's own default without that setting
            slots = conversation_slots(self.engine)
            self.prompts = PromptEncoder(tokenizer, keep=slots) if slots is not None and slots > 0 \
                else PromptEncoder(tokenizer)

    def force_text(self, force):
        """forced_call's opening of the call the reply must make, in this model's spelling."""
        return self._force_text(force) if self._force_text is not None else force

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def warm_path(self) -> Path:
        """"warm_start"'s file: next to the run config, one per model."""
        config = Path(self.config_path)
        return config.with_name(config.stem + ".warm-start")

    def keep_start(self, ids, seed: bool = False) -> None:
        """"warm_start": keep the prompt's first turn (the system prompt with the tools) for start_warm(), when it is
        long and not the one kept already.  A first turn that leaves the kept one after a long common start (a date
        or a folder written near its end) keeps that common start: it is what the next chat begins with as well, and
        the session file made of it (pin_start()) ends where a chat can go on from.  `seed`: the first turn is the
        config's own ("warm_start": "FILE"); it replaces a kept start that is not a part of it."""
        opens = (i for i, t in enumerate(ids) if t in self.turn_ids)
        next(opens, None)
        end = next(opens, None)                         # the second turn's opener: the first turn ends there
        if end is None:
            return
        first, kept = ids[:end], self.warm_ids or []
        same = len(os.path.commonprefix([kept, first]))
        if seed and WARM_MIN_TOKENS <= same == len(kept):
            return
        if not seed and WARM_MIN_TOKENS <= same < end:
            first = first[:same]
        if len(first) < WARM_MIN_TOKENS or first == kept:
            return
        self.warm_ids = first
        path = self.warm_path()
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(self.warm_ids), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            print(f"[hyper] warm start: {path} could not be written ({e})", flush=True)

    def pin_path(self) -> Path:
        """The kept start as the engine saved it (a session file), next to warm_path().  The name says which start it
        is: another start gets another file."""
        path = self.warm_path()
        return path.with_name(f"{path.name}-{hashlib.sha256(json.dumps(self.warm_ids).encode()).hexdigest()[:16]}.bin")

    def pin_start(self, make: bool = False) -> bool:
        """"warm_start" with an engine that pins (hyper's INFO pinned_tokens, one conversation at a time): the
        kept start is pinned from its session file, and a chat that begins with it goes on from there whatever the
        engine read in between.  `make`: the engine has just read the kept start (start_warm(): there was no file, or
        the engine refused it - another engine version's, another model file's), and the file is written from that
        first.  The caller holds self.fifo.  False: nothing is pinned, and requests read the start as before."""
        info = getattr(self.engine, "info", None) or {}
        if not self.warm_ids or "pinned_tokens" not in info or getattr(self.engine, "batch", False):
            return False
        path = self.pin_path()
        try:
            if make:
                self.engine.session_file("save", str(path))
                for old in path.parent.glob(f"{self.warm_path().name}-*.bin"):
                    if old != path:                     # an earlier start's
                        with contextlib.suppress(OSError):
                            old.unlink()
            elif not path.is_file():
                return False
            r = self.engine.session_file("pin", str(path))
        except (SessionRefused, EngineDied, ValueError, OSError) as e:
            print(f"[hyper] warm start: the kept prompt start is not pinned from {path.name} ({e})", flush=True)
            return False
        print(f"[hyper] warm start: the {r['tokens']}-token prompt start is pinned from {path.name} "
              f"({r['bytes'] >> 20} MiB, {r['ms'] / 1000:.1f} s)", flush=True)
        return True

    def start_warm(self) -> None:
        """"warm_start": read the prompt start keep_start() kept when the server ran last, so that the first request
        that starts with it again reads only what follows.  A request stops the read (run() sets warm_stop); the part
        read stays cached.  An engine that pins takes the start from its session file instead (pin_start()), and
        reads it only to write that file.  "warm_start": "FILE" names a chat request (messages and tools, as
        /v1/chat/completions takes them) whose first turn is the start, for an installation that knows its agent's
        system prompt before the first request."""
        if not self.warm_start or not self.loaded():
            return
        path = self.warm_path()
        try:
            ids = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            ids = None
        except (OSError, ValueError) as e:
            print(f"[hyper] warm start: {path} cannot be read ({e})", flush=True)
            ids = None
        if ids is not None and not (
                isinstance(ids, list) and WARM_MIN_TOKENS <= len(ids) < self.engine.max_context and
                all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids)):
            print(f"[hyper] warm start: {path} is not a kept prompt start; ignored", flush=True)
            ids = None
        self.warm_ids = ids
        if isinstance(self.warm_start, str):
            seed = Path(self.config_path).parent / self.warm_start
            try:
                messages, tools, kwargs = openai_to_messages(json.loads(seed.read_text(encoding="utf-8-sig")))
                self.keep_start(self.encode_prompt(messages, tools, kwargs, store=False), seed=True)
            except FileNotFoundError:                   # the agent writes it later: a start without it, as before
                print(f"[hyper] warm start: {seed} is not there yet", flush=True)
            except Exception as e:                      # whatever is wrong with the file, the server starts
                print(f"[hyper] warm start: {seed} is not a chat request this server can read ({e}); ignored",
                      flush=True)
        ids = self.warm_ids
        if ids is None or len(ids) >= self.engine.max_context:
            return
        stop = self.warm_stop = threading.Event()

        def warm():
            t0, read = time.perf_counter(), 0
            try:
                with self.fifo:
                    if self.pin_start():                # no read: also after a request that came first
                        return
                    if not stop.is_set():
                        print(f"[hyper] warm start: reading the {len(ids)}-token prompt start kept last time",
                              flush=True)
                        # read to the end: the one token comes after the prompt
                        read = sum(t is not None for t in self.engine.generate(ids, 1, {}, stop))
                    took = time.perf_counter() - t0
                    print(f"[hyper] warm start: read {len(ids)} tokens in {took:.1f} s" if read else
                          f"[hyper] warm start: stopped for a request after {took:.1f} s", flush=True)
                    if read:
                        self.pin_start(make=True)
            except Exception as e:                      # the next request starts a dead engine again (run())
                print(f"[hyper] warm start failed: {e}", flush=True)

        threading.Thread(target=warm, name="warm-start", daemon=True).start()

    def models(self) -> list[dict]:
        """GET /api/models: the installation's models (serve/models.py), the one this server answers with marked
        "current" and its status "loaded" or "unloaded"."""
        out = registry.discover(self.models_root)
        mine = os.path.normcase(os.path.realpath(self.config_path)) if self.config_path else None
        for e in out:
            e["current"] = (mine is not None
                            and os.path.normcase(os.path.realpath(e["config"])) == mine)
            if e["current"]:
                e["status"] = "loaded" if self.loaded() else "unloaded"
            elif self.gate.switching == config_key(e["config"]):
                e["status"] = "loading"                   # #38: a switch to it runs now
        return out

    switch_wait_s = 120.0                                # how long a switch waits for a request that is running

    def switch_model(self, name: str) -> dict:
        """POST /api/models/load (and #38's POST /v1/load): answer with the model `name` from now on, once the requests
        that run have finished (up to switch_wait_s; see _switch_to).  KeyError: no such model; ValueError: it cannot
        be used; ModelBusy: requests still ran after switch_wait_s."""
        models = self.models()
        # the same exact rule a request's `model` gets (registry.resolve): an
        # admin switch by a part of a name would load a model nobody asked for
        target = registry.resolve(models, name)
        if target is None:
            raise KeyError(name)
        if target["current"]:
            self.load()
            return {**target, "status": "loaded"}
        if target["status"] == "unavailable":
            raise ValueError(f"{target['id']} cannot be loaded: {target['problem']}")
        try:
            with self.gate.use(config_key(target["config"]), lambda: self._switch_to(target),
                               timeout=self.switch_wait_s):
                pass
        except TimeoutError:
            raise ModelBusy("a request is still running; switch when it has finished") from None
        return next((e for e in self.models() if e["current"]), {**target, "status": "loaded", "current": True})

    def model_config(self, target: dict) -> tuple[dict, dict, object, ChatTemplate]:
        """A registry model's run config as main() reads it (with the command line's --gpu / --replicas), its settings
        (model_settings()), tokenizer and chat template.  ValueError: it cannot be used."""
        try:
            cfg = run_config(target["config"], self.cfg_overrides)
        except SystemExit as e:                           # read_config()'s word for a JSON mistake, with its place
            raise ValueError(f"{target['id']} cannot be loaded: {str(e).removeprefix('[hyper] ')}") from None
        try:
            settings = model_settings(cfg, self.overrides)
        except ValueError as e:
            raise ValueError(f"{target['id']} cannot be loaded: its config: {e}") from None
        tpath = Path(cfg.get("tokenizer") or "")
        tok = load_tokenizer(tpath)
        if tok is None:
            raise ValueError(f"{target['id']} cannot be loaded: its tokenizer is missing ({tpath})")
        if tokenizer_pack_stale(cfg, tpath):
            raise ValueError(f"{target['id']} cannot be loaded: its tokenizer pack is older than the model; "
                             f'rebuild it with: python {Path("tools", "hyper_tokenizer.py")} '
                             f'--gguf "{model_path_of(cfg) or ""}" '
                             f'--out "{tpath.parent}"')
        return cfg, settings, tok, load_chat_template(cfg, tpath)

    def _switch_to(self, target: dict) -> None:
        """The switch, run by the gate (serve/model_gate.py) while no request runs.  One model is in memory at a time:
        the one that is loaded is stopped first (its process ends, which gives back its VRAM, its pinned memory and its
        file mappings), then the new one is started.  A model that does not start leaves the earlier one loaded
        again (SwitchFailed says so).  #37: the new model runs with its own run config's settings (model_settings());
        a config with a bad value is refused (ValueError) before anything is stopped."""
        cfg, settings, tok, template = self.model_config(target)
        if not self.fifo.acquire(timeout=self.switch_wait_s):
            raise ModelBusy("a request is still running; switch when it has finished")
        try:
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued") or self.live_reqs:
                    raise ModelBusy("a request is still running; switch when it has finished")
            old_engine, old_vision, old_name = self.engine, self.vision, self.model
            debug = self.memory_debug or settings["memory_debug"]
            before = self.free_vram_mib() if debug else None
            print(f"[hyper] switching the model: {old_name} -> {target['id']}", flush=True)
            for old in (old_engine, old_vision):          # first: the two models do not fit in memory together
                if old is not None and hasattr(old, "unload"):
                    old.unload()
            freed = self.free_vram_mib() if debug else None
            try:
                cfg["_config_path"] = target["config"]
                engine, vision, sampling_defaults, effort_end, groups = start_model(cfg, tok)
            except (Exception, SystemExit) as e:
                print(f"[hyper] {target['id']} did not start ({e}); starting {old_name} again ...", flush=True)
                try:
                    for old in (old_vision, old_engine):
                        if old is not None and hasattr(old, "restart"):
                            old.restart()
                except Exception as again:
                    raise SwitchFailed(f"{target['id']} did not start ({e}), and {old_name} did not start again "
                                       f"({again}): no model is loaded") from None
                raise SwitchFailed(f"{target['id']} did not start ({e}); {old_name} is loaded again") from None
            for old in (old_engine, old_vision):          # the processes have ended; this closes their logs
                if old is not None and hasattr(old, "close"):
                    try:
                        old.close()
                    except (OSError, RuntimeError):
                        pass
            self.engine, self.tok, self.template, self.vision = engine, tok, template, vision
            self.model = cfg.get("model_name", target["id"])
            self.model_arch = cfg.get("arch") or None
            self.sampling_defaults = dict(sampling_defaults or {})
            self.effort_end = bool(effort_end)
            self._read_tokenizer(tok)
            self.apply_settings(settings)                 # #37: the new model's own settings, not the earlier one's
            self.read_shared(target["config"])
            self.config_path = target["config"]
            # every card of every replica group, as main() counts them (issue #51, #112)
            self.gpu_indices = [c for g in groups for c in g] if groups else gpu_list(cfg)
            self.gpu_index = (self.gpu_indices or [0])[0]
            self.backend = cfg.get("backend")
            # what belonged to the earlier model: its encoder's VRAM, its kept prompt start, and the conversation an
            # image job saved to restore into it at its next load
            self.vision_held, self.last_image_at, self.warm_ids = False, 0.0, None
            if self.restore_after_load:
                with contextlib.suppress(OSError):
                    os.unlink(self.restore_after_load)
                self.restore_after_load = None
            self.conv_log.reset()
            with self.status_lock:
                self.rate.clear()
                self.last_timings = None
            self.last_request_at = time.time()
            if debug:
                print(f"[hyper] memory: {before} MiB of VRAM free with {old_name}, {freed} MiB after it stopped, "
                      f"{self.free_vram_mib()} MiB with {self.model}", flush=True)
            console.event(status_line("info", f"model {self.model}   ctx {engine.max_context:,}", console.rich()))
        finally:
            self.fifo.release()
        self.counter = None                               # counter_for()'s other model may be this one now
        self.start_warm()                                 # the new model's own warm start and idle unload (both take
        self.start_idle_unload()                          # the fifo themselves)

    def requested_model(self, name) -> dict | None:
        """#38 (opt-in, "switch_on_request": true): the installed model a request's `model` names (serve/models.py's
        resolve(): a name, an alias or a config file's name, exactly; the loaded model also by the name it answers
        with), else None.  ValueError for a model that cannot run.  An empty name or none is the loaded model;
        a name no model has is answered by the loaded model: the port is the address, the name a hint."""
        if not self.switch_on_request or not isinstance(name, str):
            return None
        models = self.models()
        if name in self.model_names():
            return next((e for e in models if e["current"]), None)
        target = registry.resolve(models, name)
        if target is not None and target["status"] == "unavailable" and not target["current"]:
            raise ValueError(f"{target['id']} cannot be loaded: {target['problem']}")
        return target

    def unknown_model(self, name) -> str | None:
        """Never refuses a name: the loaded model answers.

        Clients configure one base URL and send whatever name they were built
        with ("any", "default", the folder name).  A name is a routing hint, not
        a claim about what is installed: the name this server answers with or
        any installed model is used, and every other name is served by the
        loaded model.  The first such name is written to the log once, so a
        genuine typo is visible without breaking the request."""
        if not isinstance(name, str) or not name.strip():
            return None
        if self.config_path is None:
            return None                      # no run config: no installed list to judge a name against (mock server)
        low = name.strip().lower()
        if low in (n.lower() for n in self.model_names()):
            return None
        models = self.models()
        if registry.resolve(models, name) is not None:
            return None
        with self._said_lock:
            first = low not in self._loose_names
            self._loose_names.add(low)
        if first:
            console.event(status_line("info", f"model {name.strip()!r} is not installed: {self.model!r} answers it",
                                      console.rich()))
        return None

    @contextlib.contextmanager
    def use_model(self, name, cancel: threading.Event | None = None):
        """#38: hold the model a request runs on for the whole request (the handler's `with`): from before its prompt
        is read with the model's tokenizer to the end of its answer, so no switch comes in between.  With
        switch_on_request, a request naming another installed model (requested_model()) first waits until no request
        runs and loads it.  ClientGone when the client leaves while waiting; the switch's own errors (SwitchFailed,
        GpuBusy, ValueError for a bad config, ...)."""
        target = self.requested_model(name)
        # a named model, the loaded one too: a switch away from it that comes first is followed by one back; any other
        # name, or none: the model loaded at the request's turn
        key = config_key(target["config"]) if target is not None else ModelGate.ANY
        try:
            with self.gate.use(key, lambda: self._switch_to(target), cancel):
                yield
        except Cancelled:
            raise ClientGone() from None

    def counter_for(self, name) -> "Service":
        """#38: the Service that counts a request's tokens (/v1/messages/count_tokens): this one, or - with
        switch_on_request, for a request naming another installed model - one with that model's tokenizer, chat
        template and settings, whose engine is not started.  The last one is kept (a tokenizer holds 70-240 MB) until
        the next switch."""
        target = self.requested_model(name)
        if target is None or target["current"]:
            return self
        key = (target["config"], Path(target["config"]).stat().st_mtime_ns)
        counter = self.counter
        if counter is not None and counter[0] == key:
            return counter[1]
        cfg, settings, tok, template = self.model_config(target)
        other = Service(types.SimpleNamespace(max_context=0), tok, template,
                        model_name=cfg.get("model_name", target["id"]))
        other.model_arch = cfg.get("arch") or None
        other.apply_settings(settings)
        other.read_shared(target["config"])
        try:
            other.effort_end = bool(effort_end_args(cfg, engine_exe(cfg), tok))
        except ValueError as e:
            raise ValueError(f"{target['id']} cannot be loaded: its config: {e}") from None
        self.counter = (key, other)
        return other

    def v1_models(self) -> list[dict]:
        """GET /v1/models: the loaded model under its name and each alias (#297), listed while unloaded when it loads on
        use (like llama-server's router), and the image model.  #38: with switch_on_request every installed model that
        can run, the loaded one first."""
        loaded = self.loaded()
        # created/owned_by are OpenAI's standard model fields; a client that only reads them keeps working.
        # Router extras (status, meta, architecture, aliases, source) stay beside them, for llama.cpp clients.
        created, owner = int(self.started_at), "hyper"
        model = {"id": self.model, "object": "model", "created": created, "owned_by": owner,
                 "status": {"value": "loaded"},
                 "meta": {"n_ctx": self.reported_ctx()},
                 "architecture": {"input_modalities": ["text", "image"] if self.vision is not None else ["text"],
                                  "output_modalities": ["text"]}}
        if not loaded and (self.switch_on_request or self.idle_unload_s or getattr(self.engine, "unloaded", False)):
            model["status"] = {"value": "unloaded"}       # like llama-server's router: listed, loads on use
            loaded = True
        if self.aliases:                                  # #297: the aliases, and each one listed under its own id
            model["aliases"] = list(self.aliases)
        data = [model, *({**model, "id": x, "alias_of": self.model} for x in self.aliases)] if loaded else []
        if self.switch_on_request:
            for e in self.models():
                if e["current"] or e["status"] == "unavailable":
                    continue
                other = {"id": e["id"], "object": "model", "created": created, "owned_by": owner,
                         "source": "preset",                    # llama-server's router: loads on use
                         "status": {"value": "loading" if e["status"] == "loading" else "unloaded"},
                         **({"meta": {"n_ctx": e["context"]}} if e["context"] else {}),
                         "architecture": {"input_modalities": ["text", "image"] if e["multimodal"] else ["text"],
                                          "output_modalities": ["text"]}}
                names = [a for a in e["aliases"] if a != e["id"]]
                if names:
                    other["aliases"] = names
                data += [other, *({**other, "id": x, "alias_of": e["id"]} for x in names)]
        if self.images is not None:                       # the image model: POST /v1/images/generations
            data.append({"id": self.images.model, "object": "model", "created": created, "owned_by": owner,
                         "status": {"value": "loaded"},
                         "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}})
        return data

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        """llama-server's POST /slots/{id}?action=save|restore {"filename": ...}: the conversation the engine holds,
        to or from a file in slot_save_path.  -> (HTTP status, body)."""
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):
            # #465 parallel requests do not hold the FIFO and share the engine's control lines: a session file
            # could interleave with a request being admitted, so the two are not combined (the engine refuses too)
            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)                              # the engine opens it without following a link
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()                  # the idle unload counts this as activity
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if not self.loaded():
                    return error(503, "the model is not loaded")
                # under the FIFO: a model switch replaces the engine there (issue 114: hyper got the command and
                # its reply made the server end it)
                if not getattr(self.engine, "disk_sessions", True):
                    return error(501, "slot save/restore is not available with this model's engine "
                                      f"({Path(str(self.engine.spawn[0])).stem}); hyper has it after "
                                      "0.1.45-poly.9")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from serve.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:                     # the request itself (an invalid command)
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:                                     # never reached the FIFO (an exception while waiting)
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def apply_settings(self, settings: dict) -> None:
        """#37: a model's own settings (model_settings()), at the start and at every switch to it."""
        for key, value in settings.items():
            if key == "aliases":
                self.set_aliases(value)
            else:
                setattr(self, key, value)

    def read_shared(self, config_path) -> None:
        """The Chat settings shared with other apps (POST /settings), kept next to the model's run config as
        hyper-<model>.shared-settings.json: from the last time this model ran."""
        self.shared_path = str(Path(config_path).with_suffix("")) + ".shared-settings.json"
        try:
            self.shared = clean_shared_defaults(json.loads(Path(self.shared_path).read_text(encoding="utf-8")))
            if self.shared:
                print("[hyper] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in self.shared.items()), flush=True)
        except (OSError, ValueError):
            self.shared = {}

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        names = []
        for x in alias_list(aliases):
            if x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    def reported_ctx(self) -> int:
        """The context the endpoints report (/v1/status, /v1/models, /props, /health, /slots, /metrics): the engine's,
        or the last one it reported while it restarts (max_context is 0 until READY, and a client that sizes its
        prompt from it would send nothing, #351).  Reporting only: requests are checked in prepare()."""
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def reasoning_budget(self, req) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens`, else the
        config's.  0 (or less) means no budget, so a request can turn a configured one off.  ValueError (a 400) for
        anything that is not a whole number."""
        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None
        return budget_tokens(self.reasoning_budget_tokens if value is None else value)

    def _vision_down(self) -> bool:
        """The encoder should run and does not (the engine's load starts it again).  An elastic encoder is down
        between pictures by design: it starts in the image turn (_vision_up), not with the engine."""
        return (self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()
                and not getattr(self.vision, "elastic", False))

    def _engine_reserve(self) -> int | None:
        """The VRAM the engine keeps free for other programs outside an elastic encoder's turn: the last POST /v1/vram
        reserve, or 0 when none was asked (the cache grows back to its full size; None would leave the reserve the engine
        started with, a segment or more below the size it had)."""
        return self.vram_reserve if self.vram_reserve_asked else 0

    def _vision_up(self):
        """The image turn's start for an elastic encoder that is not running (the caller holds self.fifo): the expert
        cache first keeps the encoder's elastic_mib of VRAM free on top of the reserve, then the encoder starts (load and
        warm-up, a few seconds).  If the cache cannot shrink (an engine without --vram-elastic, the resident low-RAM mode)
        the encoder starts anyway, as a non-elastic one would.  The encoder always runs on the CPU now, so this only
        starts it: no VRAM is reserved and the expert cache is never shrunk for it (an old GPU config stays safe here)."""
        v = self.vision
        if not getattr(v, "elastic", False) or v.alive():
            return
        if not getattr(v, "on_cpu", False) and hasattr(self.engine, "vram") and self.loaded():
            try:
                out = self.engine.vram((self._engine_reserve() or 0) + v.elastic_mib)
                self.vision_held = True
                print(f"[hyper] images: the expert cache keeps {v.elastic_mib} MiB free for the image encoder "
                      f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left)", flush=True)
            except ValueError as e:
                print(f"[hyper] images: the expert cache did not make room for the image encoder ({e}); starting "
                      "it anyway", flush=True)
        if self.vision_held:
            time.sleep(0.2)          # the driver's free-VRAM counter shows the cache's release a moment later
        free0, t0 = self.free_vram_mib(), time.time()
        v.restart()
        free1 = self.free_vram_mib()
        took = f", {free0 - free1} MiB of VRAM" if free0 is not None and free1 is not None else ""
        print(f"[hyper] images: the image encoder started in {time.time() - t0:.1f} s{took}", flush=True)

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops, and the expert cache takes its VRAM back:
        "down", "busy" (a request holds the turn, or a picture came more recently) or "nothing" (not elastic or not
        holding anything)."""
        v = self.vision
        if not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.last_image_at < v.elastic_idle_s:
            return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            v.unload()
            if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
                out = self.engine.vram(self._engine_reserve())
                print(f"[hyper] images: the image encoder stopped after {v.elastic_idle_s:g} s without a picture; "
                      f"the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                      f"{out.get('expert_cache_full_mib')} MiB)", flush=True)
            self.vision_held = False
            return "down"
        finally:
            self.fifo.release()

    def start_vision_idle(self):
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        print(f"[hyper] images: the image encoder starts with the first picture and stops after {v.elastic_idle_s:g} s "
              "without one; " + ("it runs on the CPU, and its RAM is free in between ('\"elastic\": false' in the vision "
                                 "section keeps it running)" if getattr(v, "on_cpu", False) else
                                 f"while it runs the expert cache keeps {v.elastic_mib} MiB free for it"), flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.elastic_idle_s / 4)))
                try:
                    self._vision_idle_down()
                except Exception as e:                 # tried again at the next turn; the thread keeps running
                    print(f"[hyper] images: stopping the idle image encoder: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's (first) GPU, from the backend's reader - NVML, the amdgpu sysfs files (#301) or
        IOKit on macOS (Metal backend); None when it can't be read (then nothing is refused)."""
        try:
            from serve.telemetry import gpu_reader
            g = gpu_reader(int(getattr(self, "gpu_index", 0) or 0), amd=getattr(self, "backend", None) == "hip")
            if not g.ok():
                return None
            r = g.read()
            if r.get("mem_total") is None or r.get("mem_used") is None:
                return None
            return int((r["mem_total"] - r["mem_used"]) >> 20)
        except Exception:
            return None

    def ensure_loaded(self):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo."""
        if self.loaded() and not self._vision_down():
            return
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[hyper] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why = None
            try:
                if os.name != "nt" and isinstance(cmd, str) and cmd.strip().lower().endswith((".bat", ".cmd")):
                    why = ("it names a Windows batch file (.bat/.cmd), which cannot run here: give a shell command "
                           "or a list")
                else:
                    r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                       stdin=subprocess.DEVNULL)
                    if r.returncode != 0:
                        why = f"it exited with code {r.returncode}"
            except subprocess.TimeoutExpired:
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:
                # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
                # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
                # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
                # refuses, "ignore" always loads.
                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[hyper] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)
                    raise GpuBusy(f"the before_load command failed ({why}): the GPU was not given back, so the "
                                  "model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[hyper] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[hyper] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[hyper] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[hyper] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)
        vision_started = False
        if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
            print("[hyper] starting the vision encoder ...", flush=True)   # the engine sizes its cache
            try:
                self.vision.restart()
            except Exception as e:
                raise EngineDied(f"the vision encoder failed to start: {e}") from e
            vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            console.event(status_line("load", "reloading the model", console.rich()))
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            print(f"[hyper] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        try:
            self.engine.restart()
        except Exception:
            if vision_started:
                self.vision.unload()
            raise
        print("[hyper] the engine is running again", flush=True)
        self.expert_profile = read_expert_profile(self.engine)   # the new start's profile line (also the lazy first one)
        if self.warm_start:                              # the kept prompt start, when its session file is there
            self.pin_start()
        if self.restore_after_load:                      # an image job unloaded it: its conversation comes back
            images_api.restore_session(self)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # #533: the reserve asked for last
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[hyper] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)

    vram_wait_s = 300.0                                  # #533: how long POST /v1/vram waits for a running request

    def vram(self, reserve_mib: int | None) -> dict:
        """#533, POST /v1/vram: keep `reserve_mib` of VRAM free for other programs (None: the reserve the engine
        started with), applied between requests - a request that is running finishes first (up to wait_s).  Only an
        engine started with --vram-elastic (the config's "vram_elastic": true) can do it; it never resizes on its own.
        An unloaded engine applies it when it loads.  -> {"status": ..., and the engine's figures}."""
        if not hasattr(self.engine, "vram"):
            raise ValueError("this engine cannot resize its VRAM use")
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")
        # parallel requests do not hold the fifo: the engine's control lines (a prompt being admitted) are taken too,
        # and the engine refuses a resize while a slot decodes
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
            self.fifo.release()
            raise ModelBusy("a request is still running; try again when it has finished")
        try:
            if not self.loaded():
                self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
                return {"status": "not loaded", "reserve_mib": reserve_mib,
                        "note": "applied when the model loads"}
            # an elastic encoder that runs keeps its VRAM on top of the asked reserve
            out = self.engine.vram((reserve_mib or 0) + self.vision.elastic_mib if self.vision_held else reserve_mib)
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            print(f"[hyper] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} of "
                  f"{out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
            return {"status": "ok", **out}
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        print(f"[hyper] {e}. {note} The next request starts the engine again."
              f"{' Its log: ' + log if log else ''}", flush=True)

    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                loading = time.perf_counter()
                if trace is not None:
                    with self.status_lock:
                        trace["queue_s"] += round(loading - waiting, 3)
                        trace["state"] = "loading"
                try:
                    self.ensure_loaded()
                finally:
                    if trace is not None:
                        with self.status_lock:
                            trace["load_s"] += round(time.perf_counter() - loading, 3)
                            trace["state"] = "queued"
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0       # #1997: POST /unload?wait=1 waits this long for the running turn (wait=<s> to choose)

    def unload_waiting(self, wait_s: float) -> str:
        """#1997: unload(), but a running or queued request is waited for (up to wait_s) instead of answering "busy":
        a peer server that needs this GPU can then free the card on the server's terms.  "busy" after wait_s."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            self.vision_held = False
            print(f"[hyper] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_idle_unload(self):
        """At the start, and after a switch (#37): one thread, started the first time a model has idle_unload_s, that
        unloads whichever model is loaded by its own idle_unload_s (0: that one stays)."""
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[hyper] the model unloads after {self.idle_unload_s} s without requests", flush=True)
        if self.idle_thread is not None:
            return

        def loop():
            while True:
                idle = self.idle_unload_s
                time.sleep(max(1.0, min(30.0, idle / 4)) if idle else 30.0)
                if not self.idle_unload_s:
                    continue
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # tried again at the next turn; the thread keeps running
                    print(f"[hyper] idle unload: {e}", flush=True)
        self.idle_thread = threading.Thread(target=loop, daemon=True)
        self.idle_thread.start()

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[hyper] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self) -> str | None:
        """The thinking level of a request that names none: the Chat settings shared with apps first, then the config's
        "reasoning_effort" (#1641).  Every API reads it here (the Responses API did not: 0.1.44.1)."""
        return self.shared.get("reasoning_effort") or self.config_effort

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        effort = self.effort_default()
        if not s and not effort:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:                       # "thinking" too: under "on_request" an effort alone does not think
                    req["thinking"], req["output_config"] = {"type": "adaptive"}, {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip")
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):
                # #1317: the quick frozen-engine check does not end an engine whose GPU is busy (a long prompt chunk on a
                # slow card keeps the GPU at work while the host thread sleeps)
                self.engine.gpu_busy = lambda: (self.telemetry.snapshot()["now"].get("gpu_util") or 0) >= 10

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating.  With parallel requests:
        the sum of theirs."""
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"]) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def begin_request(self, path, req):
        """#332: a monitor record for this request, or None when the monitor is off (nothing is kept then)."""
        if not self.api_monitor:
            return None
        raw = json.dumps(req, ensure_ascii=False, indent=2)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": raw[:262144], "input_truncated": len(raw) > 262144,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter()}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def request_records(self, request_id=None):
        with self.status_lock:
            records = list(self.api_requests)
            if request_id:
                record = next((r for r in records if r["id"] == request_id), None)
                if record is None:
                    return None
                return {k: v for k, v in record.items() if not k.startswith("_")}
            return [{k: v for k, v in r.items()
                     if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                    | {"wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                    for r in reversed(records)]

    def export_requests(self, max_bytes: int = 8 << 20) -> tuple[str, int, bool]:
        """The retained request records as JSON Lines, newest first, at most max_bytes: -> (text, records, truncated).
        Bounded by the monitor's 100-record deque and by max_bytes, so an export can never grow without a limit."""
        with self.status_lock:
            records = list(self.api_requests)
        lines, total = [], 0
        for record in reversed(records):
            clean = {k: v for k, v in record.items() if not k.startswith("_")}
            line = json.dumps(clean, ensure_ascii=False)
            size = len(line.encode()) + 1
            if total + size > max_bytes:
                return "\n".join(lines) + ("\n" if lines else ""), len(lines), True
            lines.append(line)
            total += size
        return "\n".join(lines) + ("\n" if lines else ""), len(lines), False

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:                          # parallel requests: the newest one's status
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:                                         # #465: the requests running together, slot by slot
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
            # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
            in_slots = sum(1 for x in slots if x["state"] != "idle")
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        if hasattr(self.engine, "replica_view"):        # opt-in replicas: each one's state and requests routed to it
            live["replicas"] = self.engine.replica_view()
        engine = {"model": self.model, "max_context": self.reported_ctx(), "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {})}
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        return {"engine": engine, "expert_profile": dict(self.expert_profile), "live": live,
                "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": conversation_cache_view(engine, hist, totals, parked),
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as hyper:*."""
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
            prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
            prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
            # llama.cpp reads these two gauges from a bucket it resets on every scrape (server_metrics::bucket,
            # "the gauges are averaged over the window between two scrapes"), so an idle server reports 0 rather
            # than its lifetime average. Keep the same window here, or the names lie to llama.cpp dashboards.
            was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
            self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)
        d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
        d_predicted_n, d_decode_s = t["output_tokens"] - was_predicted_n, decode_s - was_decode_s
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
             d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
             d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("hyper:requests_total", "counter", "Requests finished", t["requests"]),
            ("hyper:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("hyper:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("hyper:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]
        return "".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                       for name, kind, help_, value in rows)

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.vision is not None
        return {
            "service": "hyper", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": max(1, int(getattr(self.engine, "batch", 0) or 0))},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images, "available": images, "error": None},
            "image_generation": self.images.status() if self.images is not None else {"enabled": False},
            "activity": {"requests": totals["requests"] + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                         elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def render_prompt(self, messages, tools, kwargs) -> str:
        """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
        thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
        keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
        empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
        if not messages:                               # Qwen's template says so; Gemma 4's and GLM's render a prompt
            raise ValueError("No messages provided.")
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        # said either way: Gemma's template thinks only when told to, the others unless told not to.  The config's
        # preserve_thinking is the default; a request's chat_template_kwargs can still turn it off.
        kwargs = {**self.template_tokens, **({"preserve_thinking": True} if self.preserve_thinking else {}), **kwargs,
                  "enable_thinking": not off}
        if self.call_format == "inkling":
            prompt = self.template.render(messages, tools=tools, **inkling_template_kwargs(kwargs))
            # at effort 0 the model still opens a thinking block now and then: a reply that must not think starts
            # in its text block (the parser is told: _read_tokenizer()'s text_open_ids)
            return prompt + INK_TEXT_OPEN if off else prompt
        if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
            prompt = self.template.render(messages, tools=tools, **kwargs)
            # Flint's template has no switch for thinking and always ends on an open <think>: closing it at once is
            # the empty thinking block the template itself writes into the history
            return prompt + "</think>" if off and prompt.endswith("<think>") else prompt
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
            return full
        tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def encode_prompt(self, messages, tools, kwargs, store: bool = True) -> list[int]:
        """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
        message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
        A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
        the control tokens the template writes are control tokens.  `store=False` (a token count) reuses the kept
        prompts without adding or replacing one."""
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        prompt = self.render_prompt(marked, marked_tools, kwargs)
        plain = ()
        if changed:
            prompt, plain = unmark_think_literals(prompt, self.literals)
        if self.prompts is not None:            # #567: only what follows the last special shared with a recent prompt
            return self.prompts.encode(prompt, plain, store)
        return self.tok.encode(prompt, parse_special=True, plain=plain) if plain else \
            self.tok.encode(prompt, parse_special=True)

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        """The engine's single turn (self.fifo) for an image encode.  #1999: a client that leaves while this request
        waits for it gives its place up (ClientGone), as a queued generation does (#1619)."""
        if cancel is None:
            self.fifo.acquire()
        else:
            while not self.fifo.acquire(timeout=0.25):
                if cancel.is_set():
                    raise ClientGone()
        try:
            yield
        finally:
            self.fifo.release()

    def _note_images_without_encoder(self, messages):
        """Owner order 2026-11-24: a server started without the vision encoder answers a picture, it never 400s.
        Every picture becomes a short note in its place, so a client that sends one (and resends the whole
        conversation every turn) still gets a reply.  A server with an encoder leaves them for the prompt.

        A family that ships no picture projector (Flint) has no picture path at all, so the user's picture is a
        400 through prepare()'s ValueError instead: there is nothing this server could encode it for."""
        projector, why = archs.vision_support(self.model_arch)
        if projector is None and archs.family(self.model_arch):
            if any(m.get("role") != "tool" and isinstance(m.get("content"), list)
                   and any(isinstance(item, dict) and item.get("type") == "image" for item in m["content"])
                   for m in messages):
                raise ValueError(why)
            return 0
        if self.vision is not None:
            return 0
        left = 0
        for m in messages:
            content = m.get("content")
            if m.get("role") == "tool" or not isinstance(content, list):
                continue        # a tool's picture has its own note, below
            for n, item in enumerate(content):
                if isinstance(item, dict) and item.get("type") == "image":
                    content[n] = {"type": "text",
                                  "text": "[image omitted: this server was started without the vision encoder, "
                                          "so the picture cannot be read]"}
                    left += 1
        if left:
            print(f"[hyper] {left} picture{'s' if left != 1 else ''} left out of the prompt: this server was "
                  f"started without the vision encoder", flush=True)
        return left

    def _note_unreadable_tool_images(self, messages, cancel=None):
        """A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no
        image encoder, or the encoder refuses that picture - becomes a short note in its place instead of a 400.
        Clients resend the whole history every turn, so one unreadable tool picture would fail every later request of
        the conversation; a picture the user sends keeps the 400.  A picture that encodes stays in the cache, so the
        prompt's own encode below finds it."""
        fetched = {}                     # a URL's bytes, so prepare() does not download the same picture again
        projector, no_projector = archs.vision_support(self.model_arch)
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                if projector is None and archs.family(self.model_arch):
                    why = no_projector          # a text-only family: a tool's picture is a note, as before
                else:
                    why = "this server has no image encoder" if self.vision is None else None
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = Vision.download(src)   # outside the FIFO, as in prepare()
                        with self._turn(cancel):  # the encoder takes its turn with the requests (see below)
                            self.vision.encode(src)
                    except (ValueError, OSError) as e:
                        why = str(e)
                if why is not None:
                    print(f"[hyper] a picture a tool returned was left out of the prompt: {why}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    def drop_oldest_turns(self, messages, tools, kwargs, ids, max_new):
        """#17 (opt-in, "drop_oldest": true in the config): a conversation the context no longer holds loses its
        oldest turns, a user message with the replies and tool results after it, until the prompt leaves room for
        the answer: what max_tokens asks, at most an eighth of the context, 4,096 tokens when it asks none.  The
        system messages and the last turn stay; a last turn that does not fit is refused as before."""
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        if ctx <= 0:
            return messages, ids
        want = min(max_new if max_new and max_new > 0 else 4096, ctx // 8)
        dropped = 0
        while len(ids) + want + CTX_SLACK > ctx:
            first = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")), None)
            nxt = None if first is None else next(
                (i for i in range(first + 1, len(messages)) if messages[i].get("role") == "user"), None)
            if nxt is None:
                break
            dropped += nxt - first
            messages = messages[:first] + messages[nxt:]
            ids = self.encode_prompt(messages, tools, kwargs)
        if dropped:
            print(f"[hyper] the conversation did not fit the context ({ctx} tokens): its {dropped} oldest messages "
                  f"were left out (drop_oldest)", flush=True)
        return messages, ids

    def truncate_prompt_middle(self, ids, max_new):
        """With "truncate_middle": true, keep the prompt's beginning and ending when text alone exceeds context.

        Leave room for an explicitly requested answer, or one eighth of the context when no answer limit was given.
        Image prompts are excluded by the caller because cutting encoded image embeddings would corrupt their layout.
        """
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        if ctx <= 0:
            return ids
        answer_room = max_new if max_new is not None and max_new > 0 else ctx // 8
        prompt_room = ctx - CTX_SLACK - answer_room
        if prompt_room < 1 or len(ids) <= prompt_room:
            return ids
        keep_start = (prompt_room + 1) // 2
        keep_end = prompt_room - keep_start
        starts = self._message_start_ids()          # a raw cut can split a role block and join two ids
        head = ids[:keep_start]
        if starts:
            head = head[:self._last_boundary(head, starts)]
        tail = ids[-keep_end:] if keep_end else []
        if starts:
            at = self._first_boundary(tail, starts)
            if at is not None:
                tail = tail[at:]
        removed = len(ids) - len(head) - len(tail)
        print(f"[hyper] the prompt did not fit the context ({ctx} tokens): its {removed} middle tokens were "
              f"left out (truncate_middle)", flush=True)
        return head + tail

    def _message_start_ids(self):
        """The token ids a message begins with, or () when the tokenizer has no such token."""
        try:
            enc = self.tok.encode("<|im_start|>", parse_special=True)
        except Exception:
            return ()
        return tuple(enc) if len(enc) == 1 else ()

    @staticmethod
    def _last_boundary(ids, starts):
        """The index of the last message start in ids, or 0 when there is none."""
        n = len(starts)
        for i in range(len(ids) - n, -1, -1):
            if tuple(ids[i:i + n]) == starts:
                return i
        return 0

    @staticmethod
    def _first_boundary(ids, starts):
        """The index a kept tail begins at: the first message start, or None when there is none."""
        n = len(starts)
        for i in range(len(ids) - n + 1):
            if tuple(ids[i:i + n]) == starts:
                return i
        return None

    def forget_prompt(self, ids):
        if self.prompts is not None:
            self.prompts.forget(ids)


    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over."""
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        self._note_images_without_encoder(messages)
        fetched = self._note_unreadable_tool_images(messages, cancel)
        if self.preserve_thinking and kwargs.get("preserve_thinking") is not False:
            messages = self.restore_reasoning(messages)
        ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)
        if self.drop_oldest:
            messages, ids = self.drop_oldest_turns(messages, tools, kwargs, ids, max_new)
            encoded_ids = ids
        if force and kwargs.get("enable_thinking", True) is False:
            # (Inkling 2: the forced call is the reply's block, in place of the text block render_prompt() opened)
            if self.text_open_ids and ids[-len(self.text_open_ids):] == self.text_open_ids:
                ids = ids[:-len(self.text_open_ids)]
            ids = ids + self.tok.encode(force, parse_special=True)
        images = images_of(messages)
        if self.truncate_middle and not images:
            ids = self.truncate_prompt_middle(ids, max_new)
        self.embeddings.path = None
        self.embeddings.keys = None
        if images:
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")
            mark, before, around = self.image_marks

            def one(text):
                return self.tok.encode(text, parse_special=True)[0]

            pad, start = one(mark), one(before) if before else None
            # An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
            # for as long as urlopen waited.
            def fetch(src):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                return fetched[src] if src in fetched else Vision.download(src) \
                    if src.startswith(("http://", "https://")) else src
            images = [fetch(src) for src in images]
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
            self.warm_stop.set()
            with self._turn(cancel):
                self._vision_up()
                try:
                    encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                               else [self.vision.encode(src) for src in images])
                finally:
                    self.last_image_at = time.time()
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.  A template
            # that writes the marker alone (Gemma 4's) leaves nothing to tell the two by: the first ones are the
            # images, and the model's own tokens go around each image's rows here, as llama.cpp puts them.
            literal = self.tok.encode(mark, parse_special=False)
            begin, end = ([one(around[0])], [one(around[1])]) if around else ([], [])
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and (k < len(encoded) if start is None else j > 0 and ids[j - 1] == start):
                    # more pairs than images: text parts that cut both markers apart (the literal marks keep whole ones text)
                    if k == len(encoded):
                        raise ValueError("the prompt and its images do not match")
                    out += begin + [pad] * encoded[k][1] + end
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = out
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: check against the last known context, so the request reaches
            # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        fit = self.fit_max_tokens or self.drop_oldest
        if max_new is None or max_new <= 0 or (fit and room < 1):
            if room < 1:
                # A prompt refused for the context is not kept (#567): the client cannot resend it unchanged.  The
                # other refusals (engine starting, images) keep it: the same prompt comes back and its encode is reused.
                self.forget_prompt(encoded_ids)
                raise ValueError("request exceeds the context window: "
                                 f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                 f"({ctx}); requests are never truncated")
            max_new = room
        elif max_new > room:
            if not fit:
                self.forget_prompt(encoded_ids)
                raise ValueError("request exceeds the context window: "
                                 f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                 f"({ctx}); requests are never truncated. Send a smaller "
                                 f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to the "
                                 "model's hyper-<model>.json to shorten it to the room left (#545)")
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        if images:
            # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
            # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
            # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
            combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
            self.embeddings.path = combined             # first, so a half-written one is found as well
            self.embeddings.pad = pad                   # hyper finds the images' rows by their token
            # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
            # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
            # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
            self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
            write_temporary(combined, [p for p, _ in encoded])
        if req is not None and req.get("hyper_prefix") is not None:
            req["hyper_prefix"] = self.resolve_prefix(req["hyper_prefix"], messages, tools, kwargs, ids, bool(images))
        return ids, kwargs.get("enable_thinking", True) is not False, max_new

    PREFIX_END = "\u0001hyper-prefix-end\u0001"          # marks where a message's shared part ends in the rendered prompt

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        """R1: `"hyper_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
        short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
        I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
        `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
        (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
        {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge across
        the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never refused for
        it).  A malformed field is a 400."""
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('hyper_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                             'N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"hyper_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[hyper] hyper_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())

        def lcp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def head_ids(msgs):
            """The ids the rendered `msgs` start with (a message's trailing marker cut at PREFIX_END when it is there)."""
            marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
            effort = kwargs.get("reasoning_effort")
            off = kwargs.get("enable_thinking") is False        # render_prompt's rule for #458's effort_end
            kw = ({k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
                  if self.effort_end and (off or effort not in (None, "", "xhigh", "high")) else dict(kwargs))
            if self.call_format == "inkling":           # the effort as render_prompt writes it
                kw = inkling_template_kwargs(kwargs)
            kw["add_generation_prompt"] = False
            text = self.template.render(marked, tools=marked_tools, **kw)
            cut = text.find(self.PREFIX_END)
            if cut >= 0:
                text = text[:cut]
            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[hyper] hyper_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                      "prefix must leave at least the last one", flush=True)
                return {}
            head = head_ids(messages[:k])
            n = lcp(head, ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[hyper] hyper_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            head = head_ids(cut)
            n = lcp(head, ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[hyper] hyper_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def drop_embeddings(self) -> None:
        """Delete the combined image file prepare() wrote when no run() took it over (a run deletes its own as it
        ends): a request can end before its answer starts - its client gone, anything raised after prepare() - and
        then nothing else would.  The handler calls this when a request is done."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            Path(path).unlink(missing_ok=True)

    def _note(self, n, evs, st=None, rate=None):
        # One clock read per token: at 8 concurrent streams this lock + clock
        # is the hottest shared path in the server.
        now = time.time()
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = now
                # The read finished: the next read's rate starts from nothing.
                s.pop("_read_pos", None)
                s.pop("_read_t", None)
            (self.rate if rate is None else rate).append((now, n))   # the live rate's window (RATE_WINDOW_S)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                if ev.text:
                    s["tail"] = ((s.get("tail") or "") + ev.text)[-600:]

    def _progress(self, last_print, every: float | None = None, st=None):
        """One designed line every `every` seconds while a request runs.

        `every` is the Settings tick (1 to 5 s) unless a caller names its own.  A terminal
        rewrites the line in place when one request is live, so the screen holds a single
        moving row. A log, a second request, or a redirected stream keeps each line: every
        one has the same columns, so the history still reads as a table."""
        every = self.tick if every is None else every
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        on = console.rich()
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            pos = pr[0] if pr and pr[1] else int(s.get("prompt_tokens", 0) or 0)
            # The read's own rate, from the change since the last line. The absolute position
            # would inflate it whenever a cached prefix is reused: a 14k-token prompt with 109
            # new tokens is not a 14k t/s read.
            with self.status_lock:
                last_pos = self.status.get("_read_pos")
                last_t = self.status.get("_read_t")
                self.status["_read_pos"] = pos
                self.status["_read_t"] = now
            rate = None
            if last_pos is not None and last_t is not None and (now - last_t) >= 0.2 and pos > last_pos:
                rate = (pos - last_pos) / (now - last_t)
            line = read_line(pos, (pr[1] if pr and pr[1] else 0), rate, el, on)
        else:
            # The live rate is a window, not a mean since the first token: use the same rate
            # /metrics shows, keeping a parallel request's own samples.
            samples = list(self.rate)
            for other_st, other_rate in getattr(self, "live_reqs", {}).values():
                if other_st is st:
                    samples = list(other_rate)
                    break
            rate = self._rate_of(s, samples)
            # #984: while a thinking budget applies, the thinking line shows it next to the cap
            budget = s.get("thinking_budget") if s["phase"] == "thinking" else None
            shown = int(budget) if budget else int(s.get("max_tokens") or 0)
            suffix = s.get("tool") or "" if str(s["phase"]).startswith("writing") else ""
            target = self.status if st is None else st
            key = (int(s["generated"]), str(s["phase"]), suffix)
            with self.status_lock:
                if target.get("_progress_key") == key:
                    return last_print          # this phase produced nothing since the last line
                target["_progress_key"] = key
            line = phase_line(str(s["phase"]), int(s["generated"]), shown, rate, el, on,
                              note="", suffix=suffix)
        if on and len(getattr(self, "live_reqs", {})) <= 1:
            console.live(line)
        else:
            console.event(line)
        return now

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None) -> Iterator[tuple[str, object]]:
        """The request's events (see _run); with "prevent_sleep" in the config, the PC stays awake while it runs or waits."""
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        try:
            if not self.preserve_thinking:
                yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force)
                return
            reasoning, text = [], []
            for kind, payload in self._run(ids, thinking, tools, max_new, sampling, cancel, force):
                if kind == "event" and payload.kind in ("reasoning", "content"):
                    (reasoning if payload.kind == "reasoning" else text).append(payload.text or "")
                yield kind, payload
            self.remember_reasoning("".join(text), "".join(reasoning))
        finally:
            if ka is not None:
                ka.release()

    def remember_reasoning(self, text: str, reasoning: str):
        """#25: an answer's thinking, by its text, for a client that sends the answer back without it (the chat page,
        Open WebUI and VS Code's Copilot do): restore_reasoning() puts it back.  The last 512 answers with text."""
        key, reasoning = text.strip(), reasoning.strip()
        if not key or not reasoning:
            return
        self.reasoning_memory[key] = reasoning
        self.reasoning_memory.move_to_end(key)
        while len(self.reasoning_memory) > 512:
            self.reasoning_memory.popitem(last=False)

    def restore_reasoning(self, messages):
        """The earlier answers of `messages` with their thinking where the client left it out and this server wrote
        them (remember_reasoning())."""
        out = []
        for m in messages:
            text = m.get("content") if m.get("role") == "assistant" else None
            if (isinstance(text, str) and not m.get("reasoning_content") and "</think>" not in text
                    and text.strip() in self.reasoning_memory):
                m = {**m, "reasoning_content": self.reasoning_memory[text.strip()]}
            out.append(m)
        return out

    def no_greedy_thinking(self, sampling, thinking):
        """Never sample greedily while thinking: greedy decoding repeats a phrase and cannot leave it.

        A request, a Chat setting or a run config that asks for temperature 0 in thinking mode gets the
        family's card thinking temperature instead, and the substitution is said once.  An instruct request,
        or a family with no card row, is left exactly as it was asked.
        """
        if not thinking:
            return sampling
        # None is not zero: a field nobody set falls back to the card's default downstream, and
        # claiming "temperature 0" for it was a false report. Only an explicit number <= 0 is greedy.
        raw = (sampling or {}).get("temperature")
        if raw is None:
            return sampling
        try:
            asked = float(raw)
        except (TypeError, ValueError):
            return sampling
        if asked > 0.0:
            return sampling
        floor = float(model_card_sampling(self.model_arch, True).get("temperature") or 0.0)
        if floor <= 0.0:
            return sampling
        print(f"[hyper] temperature {asked:g} in thinking mode: using {floor:g}; greedy decoding repeats and "
              f"cannot leave a loop", flush=True)
        return {**(sampling or {}), "temperature": floor}

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
        `force` (forced_call): the opening of the call the reply must make - see prepare()."""
        # a family switch set away from its default changes the mechanism this answer is produced by: say so once
        # per request, rather than answering silently with the other path
        mechanism = archs.mechanism_note(self.model_arch, os.environ)
        if mechanism:
            console.event(status_line("warn", mechanism, console.rich()))
        # the model card's sampling for this thinking state, then the config's block, then the Chat settings shared with
        # apps; the request's own fields win over all of them
        defaults = {**model_card_sampling(self.model_arch, thinking), **self.sampling_defaults, **self.shared}
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        sampling = self.no_greedy_thinking(sampling, thinking)
        # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
        budget = self.reasoning_budget(sampling) if thinking else None
        # Issue 16: a reply as long as the context has left (no max_tokens, or fit_max_tokens) was cut by the context,
        # not by a small cap the client chose, so it gets the answer room however short it is.  Flint in an agent
        # had 416 tokens left in a full 32K context, thought through all of them and gave no answer.
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        by_context = bool(max_new) and ctx > 0 and max_new >= ctx - CTX_SLACK - len(ids)
        if (thinking and not budget and self.answer_room and max_new
                and (max_new >= ANSWER_ROOM_MIN_CAP or by_context)):
            # 0.1.45: max_tokens counts the thinking too.  A client that caps the reply at 8192 (the desktop agent's
            # harness sends max_completion_tokens: 8192 on every request) and a task the model thinks long about got
            # the cut-off in the middle of the thinking and NO answer.  So thinking is closed early enough to leave
            # the answer its quarter of the cap (the budget's wrap-up: a short closing sentence, </think>, the answer).
            # A request with a budget of its own, or one that asked for fewer than ANSWER_ROOM_MIN_CAP tokens, is left
            # as it was.
            budget = max_new - min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if max_new <= 32768:
                # Once per process and value: the cap does not change request to request, and a
                # note repeated under every request is noise.
                console.note(note_line(f"thinking capped at {budget:,} of {max_new:,}", console.rich()))
        if budget and max_new and max_new > 0:
            # #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking, so
            # it has no answer.  Close the thinking early enough to leave room for one.
            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if budget > max_new - reserve:
                print(f"[hyper] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room for "
                      f"the answer (budget {budget})", flush=True)
                budget = max(1, max_new - reserve)
        opened = bool(self.think_open_ids) and ids[-len(self.think_open_ids):] == self.think_open_ids
        if self.text_open_ids:                          # Inkling 2: the prompt opened the reply's text block
            opened = ids[-len(self.text_open_ids):] == self.text_open_ids
            budget = None                               # its thinking is a block of its own: no </think> to close it with
        parser = self.parser_cls(thinking=thinking, tools=tools, stream_tools=True, recover=self.tool_call_recovery,
                                 call_format=self.call_format, opened=opened)
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
        cycle_len = 0                                   # the period of a repeated phrase, when one ended the reply
        thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        def cut(evs):
            """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences)."""
            if stops is None:
                return evs
            out, kind = [], None
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string is sent
                if ev.kind in ("content", "reasoning"):
                    if kind is not None and kind != ev.kind:
                        held = stops.flush()            # a stop string does not run across content and thinking
                        if held:
                            out.append(Event(kind, held))
                    kind = ev.kind
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event(kind, text))
                    continue
                held = stops.flush()                    # a stop string does not run across a tool call
                if held:
                    out.append(Event(kind or "content", held))
                kind = None
                out.append(ev)
            return out
        opening = []                                    # without thinking the prompt ends with the forced opening:
        if force and not thinking:                      # the parser reads it as if the model had written it
            opening, force = parser.feed(force), None
        tail = ""                                       # the last characters written (the newlines before a call)
        answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
        nf_retried = False                              # #879: the request was sent again after non-finite logits
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
        raw_ids = []                                    # generated ids for loop recovery / HYPER_DEBUG
        _raw_keep = bool(self.reasoning_loop_recovery) or bool(os.environ.get("HYPER_DEBUG"))
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
        if emb:                                         # hyper finds the images' rows by their token
            sampling = {**(sampling or {}), "image_pad": self.embeddings.pad}
        self.warm_stop.set()                            # a warm read (start_warm()) gives way
        if self.warm_start and tools and not emb:
            self.keep_start(ids)
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        if emb and img_keys:
            sampling = {**(sampling or {}), "hyper_img_keys": img_keys}   # #2228: sent beside the embeddings file
        original_sampling, boosted = sampling, False   # the request's own sampler, kept for after a recovery
        # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
        # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
        # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
        # so the generated reasoning must not become this request's cached input (#615).
        segments = []
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
        # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=32) if par else self.rate
        with self.status_lock:
            self.status["queued"] += 1
        try:
            # --batch: the engine runs several requests at once (HyperEngine.generate_batched orders them)
            turn = contextlib.ExitStack()
            if not getattr(self.engine, "batch", 0):
                # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
                # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
                # a client that left while queued gives its place up instead of taking the turn only to cancel there
                got = False
                try:
                    while not got:
                        got = self.fifo.acquire(timeout=QUEUE_BEAT_S)
                        if got:
                            turn.callback(self.fifo.release)
                        elif cancel.is_set():
                            break
                        else:
                            yield "ping", None
                except BaseException:                    # the consumer closed us at a ping: no longer queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                    raise
                if not got:                              # cancelled while queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                    yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                                   "reasoning_tokens": 0, "reasoning_recoveries": 0}
                    return
            with turn:
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        if not par:
                            self.status["queued"] -= 1
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                    # #1603: a parallel request stays counted as queued until it is registered as running below -
                    # waiting here for the fifo (an image encode, a /v1/vram resize) left it neither - and one on a
                    # loaded engine has nothing to start, so it does not wait for the fifo at all
                    try:
                        if not par:
                            self.ensure_loaded()
                        elif not (self.loaded() and not self._vision_down()):
                            with self.fifo:
                                self.ensure_loaded()
                    except BaseException:
                        if par:
                            with self.status_lock:
                                self.status["queued"] -= 1
                        raise
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    prompt, thought = ids, 0            # thought: the reasoning tokens so far (the budget's count)
                    for ev in opening:
                        yield "event", ev
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                        gen = self.engine.generate(prompt, max_new - n, sampling, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, max_new - n, sampling, cancel)
                        recover_prompt = None
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        nonfinite = False               # #879: the engine ended this pass on non-finite logits
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # A value the frontend holds back (a tool call's array or object argument is sent
                            # whole, once complete) can keep the stream silent for minutes while tokens are
                            # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                            # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                            last_out = time.perf_counter()
                            for t in gen:
                                if t is None:               # heartbeat while the engine is quiet
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                    continue
                                n += 1
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == parser.think_end:
                                        opens = True    # #537: the held </think> was the end: the call opens there
                                        break
                                    finish = "stop"
                                    if _raw_keep:
                                        raw_ids.append(t)
                                    break
                                if _raw_keep:
                                    raw_ids.append(t)
                                seg.append(t)
                                thinking_n += parser.state in ("reasoning", "rcall")
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    repeated = True     # #606: a degenerate output, not an answer: end it here
                                    break
                                if n % LOOP_CYCLE_CHECK == 0:
                                    # Every section is watched for a phrase cycling.  In reasoning the
                                    # recovery below gets the first chance (it can keep the answer);
                                    # the cycle ends the reply when recovery is off or used up.
                                    cycle_len = repeated_cycle(raw_ids)
                                    if cycle_len and (parser.state != "reasoning" or not self.reasoning_loop_recovery
                                                      or recovery_count >= LOOP_RECOVERY_LIMIT):
                                        repeated = True         # a repeated phrase: degenerate output
                                        break
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                evs = cut(parser.feed(piece))
                                self._note(n, evs, st, rate)
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning" and ev.text:
                                        # Bounded tail only: the coverage check reads the last
                                        # LOOP_HISTORY_WORDS words, so keeping the whole reply
                                        # made every token copy it again (quadratic on a long
                                        # thinking reply - 64K tokens cost 0.7 s of copying).
                                        reasoning_text = (reasoning_text + ev.text)[-LOOP_HISTORY_CHARS:]
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if parser.turn_end:
                                    finish = "stop"
                                    break
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if (self.reasoning_loop_recovery and recovery_count < LOOP_RECOVERY_LIMIT
                                        and parser.state == "reasoning"
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True        # #728: end the reply here, as for a repeated token
                                            break
                                        if not emb:              # "recover": not for a request with pictures
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    if thought >= budget and not parser.buf and not detok.pending():
                                        wrap = True
                                        break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif parser.state == "content" and not parser.buf and not detok.pending():
                                        opens = True
                                        break
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            finish = "error"
                            print(f"[hyper] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP+drain to THIS request's DONE while still holding the
                                #                         fifo, so a stop-token break can't leave the shared engine
                                #                         queue mid-drain for the next request to read as its own DONE
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done))
                        if boosted:                                  # the recovered pass has ended: the answer keeps the request's own sampler
                            sampling = original_sampling
                            boosted = False
                        if nonfinite and not cancel.is_set():
                            # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                            # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                            if n == 0 and not nf_retried:
                                nf_retried = True
                                # the retry reads from token 0: its DONE, not this one's, says what was reused
                                del segments[segments_before:]
                                print("[hyper] the engine's logits became non-finite before the first token (#879); it "
                                      "dropped its cached state: sending the request again once", flush=True)
                                continue
                            if n == 0:
                                finish = "error"
                                print("[hyper] the engine's logits became non-finite again on the retry (#879): the "
                                      "request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(#879); the engine has dropped its cached state - send the "
                                                      "request again")
                            print(f"[hyper] the engine's logits became non-finite after {n} tokens (#879): the reply "
                                  "ends here as \"length\"; the engine dropped its cached state, so the next request "
                                  "reads its prompt from the start", flush=True)
                            finish = "length"
                            break
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1
                            # Only the two settings that keep the same words coming are raised (temperature to at
                            # least 1.0, presence penalty to at least 1.5): a client's top_p and top_k are never
                            # touched, and its own request dict is copied, not changed.
                            want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                    max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                            if want != tuple(float((sampling or {}).get(k) or 0)
                                             for k in ("temperature", "presence_penalty")):
                                sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                                boosted = True
                            prompt = recover_prompt
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[hyper] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != parser.think_end  # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                            # an empty answer.  Close the thinking once and let it answer.
                            # DO NOT re-prefill the prompt: the engine already holds the prefix. Just feed the
                            # </think> to the parser, yield the events, and continue from the engine's state.
                            close_retried = True
                            extra = self.tok.encode(closed_with(REASONING_CLOSE, parser.think_end), parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[hyper] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                for t in extra:
                                    n += 1
                                    if _raw_keep:
                                        raw_ids.append(t)
                                    thinking_n += parser.state in ("reasoning", "rcall")
                                    evs = cut(parser.feed(detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                # Do NOT re-prefill: the engine already holds the prefix. Just yield the closed thinking
                                # and let the engine generate from its own state. Finish the reply on the next pass.
                                prompt = prompt + seg + extra
                                finish = "stop"  # keep it as "stop" so the next gen() call continues naturally
                                break
                        if not (wrap or opens) or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                        # thinking ended, after the blank line the template puts before a call.
                        if wrap:
                            budget = st["thinking_budget"] = None
                            text = closed_with(REASONING_WRAP_UP, parser.think_end) + (force or "")
                        elif self.call_format == "inkling":     # a block of its own: no blank line before it
                            text = force
                        else:
                            text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                        force = None
                        extra = self.tok.encode(text, parse_special=True)
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        if wrap:
                            print(f"[hyper] thinking budget reached ({thought} tokens): wrapping up the thinking",
                                  flush=True)
                        for t in extra:
                            n += 1
                            if _raw_keep:
                                raw_ids.append(t)
                            thinking_n += parser.state in ("reasoning", "rcall")
                            evs = cut(parser.feed(detok.push(t)))
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = prompt + seg + extra
                    if cancel.is_set():
                        finish = "cancel"
                    elif looped:
                        print(f"[hyper] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                              "hyper-<model>.json; remove it to turn this off)", flush=True)
                    elif repeated and cycle_len:
                        print(f"[hyper] the reply repeated a phrase of {cycle_len} tokens at {n} tokens: ended "
                              "as \"length\" (repeat_stop_tokens in hyper-<model>.json; 0 turns this off). If a "
                              "new request with a short prompt does the same, restart the server and report it",
                              flush=True)
                    elif repeated:
                        print(f"[hyper] the reply repeated one token ({self.tok.decode([run_tok])!r}) "
                              f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                              "hyper-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                              "same, restart the server and report it (#606)", flush=True)
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    with self.status_lock:
                        if st.get("busy"):
                            last = request_stats(segments)          # only this request's own DONEs count
                            started = st.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            # #588: the share the GPU read over PCIe (--pcie-frac) or another GPU computed - not in
                            # the hit rate's lookups, which is the VRAM share of the rest (None: an older engine)
                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            seen = prompt_tokens_seen(len(ids), last)   # #471: < len(ids) when cancelled mid-read
                            self.history.append({
                                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and last.get("generated") and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted")})
                            t = self.totals
                            t["requests"] += 1
                            t["prompt_tokens"] += seen
                            t["reused"] += last.get("reused") or 0
                            t["output_tokens"] += n
                            t["prompt_ms"] += last.get("prompt_ms") or 0.0
                            t["decode_ms"] += last.get("decode_ms") or 0.0
                            t["drafts_offered"] += last.get("drafts_offered") or 0
                            t["drafts_accepted"] += last.get("drafts_accepted") or 0
                            ft0 = st.get("first_token")             # this request's own (#465: one per request)
                            self.latencies.observe(ft0 - started if ft0 else None, n,
                                                   (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                            fresh = getattr(self.engine, "last", None)
                            timings = None
                            if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                timings = request_timings(seen, n, last)
                                self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            # The Server page reads one line per finished request out of the run's logs.  When the
                            # engine log is off (the default), nothing else writes that line: the page showed no
                            # requests at all, only the engine's own log ever had them.  Write it here, in the same
                            # words engine_service.echo_requests uses, so the page records every request either way.
                            if timings and not console.rich() and not getattr(self.engine, "log_path", None):
                                print("[hyper] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms "
                                      "prefill %s tok/s decode %s tok/s%s" % (
                                          seen, timings["cache_n"], n, timings["prompt_ms"],
                                          timings["prompt_ms"] + timings["predicted_ms"],
                                          timings["prompt_per_second"] or "-",
                                          timings["predicted_per_second"] or "-",
                                          (", drafts accepted %s of %s" % (timings["draft_n_accepted"], timings["draft_n"])
                                           if timings.get("draft_n") else "")), flush=True)
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            on = console.rich()
                            da = do = 0
                            if last:
                                da = last.get("drafts_accepted") or 0
                                do = last.get("drafts_offered") or 0
                            cache_hit = (min(1.0, int(last.get("reused") or 0) / len(ids))
                                         if last.get("reused") is not None and len(ids) else None)
                            for line in summary_rows(da, do, hit_rate, cache_hit, None, on):
                                console.event(line)
                            if finish == "length" and parser.state in ("reasoning", "rcall") and by_context:
                                console.event(status_line(
                                    "warn", f"no answer: the context ended while thinking, {max_new} tokens left; "
                                            "raise --max-context or set \"drop_oldest\": true", console.rich()))
                            elif finish == "length" and parser.state in ("reasoning", "rcall"):   # #530
                                console.event(status_line(
                                    "warn", "no answer: max tokens ended while thinking; a thinking budget "
                                            "(reasoning_budget_tokens) leaves room to answer", console.rich()))
                            if os.environ.get("HYPER_DEBUG") and raw_ids:
                                print(f"[hyper] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
        for ev in cut(parser.finish(finish)):
            yield "event", ev
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[hyper] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
                  f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
        if stops is not None and stops.hit is None and stops.held:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string after all
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        yield "done", done


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """#471: the prompt tokens a request got through - all of them, unless the engine's DONE line says a cancel stopped
    its prompt read part-way (then the reused ones plus those read).  /metrics' history and totals count these, so a
    cancelled read is neither recorded as the whole prompt nor given a rate from tokens it never read.  An engine
    before 0.1.36 does not say (no `prompt_read`): the whole prompt, as before."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))






def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (HyperEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    if last.get("prompt_read") is not None and last.get("finish") != "cancel":
        # #1870: the engine says how many prompt tokens it read: the slot's own session may have held the rest
        # (not the conversation cache), so the rate is not made of tokens it never read
        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def request_stats(segments: list[dict]) -> dict:
    """Keep input/cache accounting at the original API boundary and total native work across continuations."""
    if not segments:
        return {}
    result = dict(segments[-1])
    for key in ("reused", "prompt_read", "chunk"):
        if key in segments[0]:
            result[key] = segments[0][key]
        else:
            result.pop(key, None)
    for key in ("prompt_ms", "decode_ms", "generated", "drafts_offered", "drafts_accepted",
                "hits", "lookups", "offloaded", "ram_blobs", "file_blobs", "file_mb", "experts_streamed"):
        if any(segment.get(key) is not None for segment in segments):
            result[key] = sum(segment.get(key) or 0 for segment in segments)
    return result


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set HYPER_DEBUG=1 to enable."""
    if not os.environ.get("HYPER_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[hyper] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
from serve.loops import mcp_call_key, mcp_calls_in_history, stuck_in_a_loop, looping_tools  # noqa: E402


def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's).

    A model that is looping writes the same call again and again.  The third identical (name, arguments) in this
    request is not run: it becomes one error result and the turn stops, instead of the same tool being read for a
    fourth, fifth and twentieth time.

    The history is read too.  An MCP client (pi, the web app) sends each round as its own request with the whole
    conversation, so the per-request guard above never sees round 4 as round 3's repeat: the client's own loop is
    the one that hangs, and it hangs forever.  A call that already came back in this conversation is therefore
    counted from the transcript as well, and the third copy stops the turn the same way.  A call whose answer is a
    tool error is not a repeat: a client that retries a broken tool once more is doing something else."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    seen = mcp_calls_in_history(messages)
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        refused = None
        for c in calls:
            key = mcp_call_key(c)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= 3:                           # the third identical call: refuse it and stop the turn
                refused = c
                break
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[hyper] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if refused is not None:
            print(f"[hyper] tool {refused.name}: refused, the same call ran twice in this turn (repeats=3); "
                  "turn ends", flush=True)
            yield "mcp", {"event": "result", "id": refused.id, "ok": False, "repeated": True, "chars": 0,
                          "truncated": False, "ms": 0,
                          "text": "error: this exact call was already made twice in this turn and was not run again; "
                                  "the turn stopped instead of running it a third time"}
            for c in calls[calls.index(refused) + 1:]:
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            done = {**done, "finish": "stop"}
            break
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        try:
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel)
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
# The engine's last PP line stops short of the prompt: up to `--short-read` tokens (generate.cpp's `short_read`, 64 by
# default) are read through the verify windows instead of the batched path, so the batched path never reports the whole
# prompt.  A PP that close to the end says the prompt is read.  It matters because a prompt shorter than one `--prefill`
# chunk sends exactly one PP, that one: a client would see a bar that appears already full.  Such a line is dropped, and
# the answer's first token ends the progress for the client anyway.












# ------------------------------------------------------------------------------------------------ Anthropic




# ------------------------------------------------------------------------------------------------ HTTP
CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (read into memory)
CHAT_BODY_MAX = 64 << 20                    # the most a chat API's JSON body may hold: 64 connections never hold 16 GiB
CHAT_BODY_PATHS = ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses")


def chat_body_cap(path: str, content_type: str) -> int | None:
    """The limit for a chat API's JSON body (64 MiB), else None.

    The body is held in memory while it is parsed, and up to 64 connections run
    at once: the 256 MiB general limit would let those hold about 16 GiB.  Only
    the request is capped; a streamed answer is untouched."""
    if path not in CHAT_BODY_PATHS or not (content_type or "").lower().startswith("application/json"):
        return None
    return CHAT_BODY_MAX


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; HYPER_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(os.environ.get("HYPER_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


class BadBody(Exception):
    """A request body that cannot be read (a malformed or oversized chunked body): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------------------------------------ request guard
_TRACEBACK_LOCK = threading.Lock()
_TRACEBACK_DEPTH = 0
_TRACEBACK_ARMED = False


def _traceback_watch_arm(seconds: float) -> None:
    """#2062: arm faulthandler's repeating stack dump for the life of a request.

    The dump goes to sys.stderr (the server's and the engine's log), never to a client.  It is one process-wide
    timer, so it is armed once for the first live request and cancelled with the last one."""
    global _TRACEBACK_DEPTH, _TRACEBACK_ARMED
    with _TRACEBACK_LOCK:
        _TRACEBACK_DEPTH += 1
        if _TRACEBACK_ARMED:
            return
        try:
            import faulthandler
            faulthandler.dump_traceback_later(max(30.0, float(seconds)), repeat=True, file=sys.stderr)
            _TRACEBACK_ARMED = True
        except (ImportError, AttributeError, RuntimeError, ValueError):
            pass


def _traceback_watch_disarm() -> None:
    global _TRACEBACK_DEPTH, _TRACEBACK_ARMED
    with _TRACEBACK_LOCK:
        _TRACEBACK_DEPTH = max(0, _TRACEBACK_DEPTH - 1)
        if _TRACEBACK_DEPTH or not _TRACEBACK_ARMED:
            return
        try:
            import faulthandler
            faulthandler.cancel_dump_traceback_later()
        except (ImportError, AttributeError, RuntimeError):
            pass
        _TRACEBACK_ARMED = False


class RequestGuard:
    """#2062: one request's idle deadline, from the moment its answer starts until the handler lets it go.

    The request thread can wedge in a place the engine's own watchdogs cannot see: the finalize path (STOP drain,
    parser flush, FIFO release) and the response write.  A client that stops reading makes `wfile.write` block
    while the streaming consumer is suspended at a `yield`, still inside the engine's single turn: no engine line
    is read again and no watchdog fires.  This guard watches the request as a whole: every event handed to the
    writer is a progress mark (`tick`), so a slow client that keeps reading is never cut off, and a client that
    accepts nothing, or a finalize step that never returns, fires after engine_silence_s of no progress.

    On fire it logs one sentence, cancels the request and shuts the connection down, which makes a blocked write
    raise OSError at once.  The streaming consumer then closes its generator (STOP + drain), releases the FIFO and
    opens its slots, so the next request runs with no manual restart.  A bounded write/deadline is preferred to a
    thread kill: the process, the engine and its GPU state stay untouched."""

    def __init__(self, handler, idle_s: float):
        self.handler = handler
        self.idle_s = max(0.5, float(idle_s))
        self._last = time.monotonic()
        self._stop = threading.Event()
        self._thread = None
        self.fired = False

    def tick(self) -> None:
        self._last = time.monotonic()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._watch, name="hyper-request-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _watch(self) -> None:
        interval = min(1.0, self.idle_s / 4.0)
        while not self._stop.wait(interval):
            if time.monotonic() - self._last < self.idle_s:
                continue
            self.fired = True
            self._fire()
            return

    def _fire(self) -> None:
        print(f"[hyper] the request made no progress for {self.idle_s:.0f} s - its client stopped reading, or the "
              "server stalled while finishing it. The request is ended now and the engine's turn is freed for the "
              "next one.", flush=True)
        cancel = getattr(self.handler, "cancel", None)
        if cancel is not None:
            cancel.set()
        self.handler.close_connection = True
        connection = getattr(self.handler, "connection", None)
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)   # unblocks a write that is already waiting on the client
            except OSError:
                pass


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                       # a connection is kept for the client's next request
        # The read timeout: how long a kept-alive connection may sit quiet between
        # requests before it is closed.  A request in progress is guarded separately
        # (RequestGuard), so this only bounds an idle pooled connection: long enough
        # that an agent thinking between calls keeps its connection, short enough
        # that abandoned ones do not pile up (HYPER_HTTP_IDLE_S changes it).
        timeout = max(30, _int_env("HYPER_HTTP_IDLE_S", 600))

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        cancel = None                                       # set when this request's client hangs up (_watch_client)
        held = None                                         # #38: what the request holds until it ends (its model)
        body_read = False                                   # whether a handler took this request's body
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def setup(self):
            # Nagle holds a small write until the last frame is acknowledged: an SSE
            # token is small, so it cost up to 40 ms of latency per frame on both
            # Windows and Linux.  TCP_NODELAY sends each write at once; the SSE
            # coalescing above already keeps the write count low, so this only
            # removes the delay.  Best effort: a socket option never fails a request.
            # setup runs before self.connection exists, so the socket is self.request.
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            super().setup()

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            # Everything a request sets must be cleared here: a kept-alive
            # connection serves many requests on one handler.
            self.answer_started = False
            self._streaming = False
            self.record = None
            self.cancel = None
            self.watch_done = None
            self.body_read = False
            self.held = contextlib.ExitStack()
            super().handle_one_request()
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None,
                          chat_cap: bool = False) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early; `chat_cap` says the limit is a chat
            body's own cap, for the sentence."""
            parts, total = [], 0
            if deadline is not None and keep:
                raise ValueError("a deadline is only for a drain: a kept body must be complete")
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, including the final blank line
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"a chat request's JSON body is limited to {limit >> 20} MiB" if chat_cap
                                   else f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            full = body_limit()
            cap = chat_body_cap(self.path.split("?")[0].rstrip("/"), self.headers.get("Content-Type", ""))
            chat_cap = cap is not None and cap < full
            limit = cap if chat_cap else full
            if self._chunked():
                return self._read_chunked(limit, chat_cap=chat_cap)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                if chat_cap:
                    raise BadBody(413, f"a chat request's JSON body is limited to {limit >> 20} MiB; this one is "
                                       f"{length / (1 << 20):.1f} MiB")
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(HYPER_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[hyper] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or HYPER_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching Hyper under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (hyper-<model>.json) or to "
                             f"the HYPER_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before."""
            origin = self.headers.get("Origin")
            if svc.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[hyper] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            # A stream (SSE) has no length and ends by closing, so it says close; a
            # plain response keeps the connection for the client's next request
            # (HTTP/1.1 keep-alive), so an agent harness reuses one socket instead of
            # a TCP handshake per call.  Either way the client is told up front, so a
            # pooled client never puts a request on a socket that is about to close.
            if self.close_connection or getattr(self, "_streaming", False):
                self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone:
                        self._note(outcome="disconnected")
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="hyper-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _arm_guard(self):
            """#2062: start this request's idle guard and the stack-dump timer once its answer is about to start.

            Armed here, after the model is loaded and the prompt prepared, so a slow load is not mistaken for a
            stalled request; disarmed in _post's finally on every path, normal or error."""
            if getattr(self, "_guard", None) is not None:
                return
            idle = request_idle_s(getattr(svc, "engine", None))
            self._guard = RequestGuard(self, idle)
            self._guard.start()
            _traceback_watch_arm(idle)

        def _tick_guard(self):
            guard = getattr(self, "_guard", None)
            if guard is not None:
                guard.tick()

        def _disarm_guard(self):
            guard = getattr(self, "_guard", None)
            if guard is None:
                return
            self._guard = None
            guard.stop()
            _traceback_watch_disarm()

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None):
            if self.record is not None:
                with svc.status_lock:
                    self.record["http_status"] = code
                    raw = json.dumps(obj, ensure_ascii=False, indent=2)
                    self.record.update(response=raw[:262144], response_truncated=len(raw) > 262144)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _bytes(self, code, body: bytes, ctype: str, headers=None):
            """A raw-body answer (a file, HTML, prometheus text): the one place the header order lives."""
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, svc.api_key):
                return True
            # Each dialect answers a 401 in its own shape (dev/docs/API.md); OpenAI's type is authentication_error.
            api = api_of(self.path)
            self._json(401, error_body(api, 401, "missing or wrong API key",
                                       kind="authentication_error" if api == "openai" else None))
            return False

        def do_HEAD(self):
            # Health and model probes commonly use HEAD.  It follows the GET route
            # table, but _json/_bytes above suppress the body for this command.
            if self.path.split("?")[0].rstrip("/") not in ("/health", "/api/health", "/v1/models", "/models", "/props", "/slots"):
                self._json(404, {"error": {"message": "not found"}})
                return
            self.do_GET()

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            # The route table (serve/dialects/routes.py) says what is keyed: one check here, before any branch.
            # /api/requests exists only with the monitor on, so it is not keyed (it answers 404) when it is off.
            need = auth_required("GET", path)
            if path == "/api/requests" and not svc.api_monitor:
                need = False
            if need and not self._authorized():
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                self._bytes(200, f.read_bytes(), "font/woff2", {"Cache-Control": "max-age=86400"})
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                self._bytes(200, f.read_bytes(), types[ext], {"Cache-Control": "no-cache"})
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    self._bytes(200, svc.prometheus().encode(), "text/plain; version=0.0.4; charset=utf-8")
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        self._bytes(200, prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode(),
                                    prometheus.CONTENT_TYPE)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    query = parse_qs(urlsplit(self.path).query)
                    if query.get("export", [""])[0] in ("1", "jsonl"):
                        # a bounded copy of what is retained: <= 100 records and <= 8 MiB, newest first
                        text, count, truncated = svc.export_requests()
                        self._bytes(200, text.encode(), "application/x-ndjson",
                                    {"Content-Disposition": f'attachment; filename="hyper-monitor-{int(time.time())}.jsonl"',
                                     "X-Monitor-Records": count, "X-Monitor-Truncated": "true" if truncated else "false"})
                        return
                    request_id = query.get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          # the monitor is on: prompts and answers are kept in memory
                                                          "prompts_retained": True,
                                                          "export": "/api/requests?export=1",
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self._bytes(200, body, "text/html; charset=utf-8")
            elif path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key),
                                 "image_generation": svc.images is not None, "api_monitor": svc.api_monitor,
                                 "expert_profile": svc.expert_profile.get("state", "absent"),
                                 "loaded": svc.loaded(), "service": "hyper"})
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                self._bytes(200, f.read_bytes(), "image/png", {"Cache-Control": "private, max-age=86400"})
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    self._json(200, {"object": "list", "data": svc.v1_models()})
            elif path.startswith("/v1/models/"):
                if self._authorized():
                    model_id = unquote(path[len("/v1/models/"):])
                    found = next((m for m in svc.v1_models() if m.get("id") == model_id), None)
                    if found is None:
                        self._json(404, {"error": {"message": f"model {model_id!r} not found", "type": "invalid_request_error", "code": "model_not_found"}})
                    else:
                        self._json(200, found)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against Hyper forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path in ("/api/models", "/api/models/current"):
                if self._authorized():
                    models = svc.models()
                    current = next((e for e in models if e["current"]), None)
                    if path == "/api/models":
                        self._json(200, {"models": models, "current": current["id"] if current else None})
                    else:
                        self._json(200, {"model": current, "name": svc.model, "loaded": svc.loaded()})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                self._post()
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self._json(e.status, error_body(api_of(self.path), e.status, str(e)))
            except TimeoutError:                              # P1-2: a body that stalled past Handler.timeout
                self.close_connection = True
                try:
                    self._json(408, error_body(api_of(self.path), 408, "the request body was not sent in time (30 s)"))
                except OSError:
                    pass

        def _post(self):
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            api = api_of(path)                          # whose error shape this route answers in (dev/docs/API.md)
            # The route table says what is keyed.  An unlisted POST keeps the old default: keyed (the check
            # came before the path was known), then 404.
            need = auth_required("POST", path)
            if (need is None or need) and not self._authorized():
                return
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path in ("/api/models/load", "/api/models/unload"):
                self._models_post(path)
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from Hyper's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except GpuBusy as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                return
            try:
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path.startswith("/v1/responses/"):        # retrieve/delete/cancel/compact: nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        # #38: with switch_on_request another installed model's name loads it (and is not loaded to
                        # unload); any other name is not found, as before
                        other = svc.requested_model(req.get("model"))
                        if other is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                        if not other["current"]:
                            if path == "/v1/load":
                                svc.switch_model(other["id"])
                            self._json(200, {"status": "loaded" if path == "/v1/load" else "not loaded",
                                             **svc.v1_status()})
                            return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        self._json(200, svc.vram(r))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses",
                            "/v1/messages/count_tokens"):
                    # a name is a routing hint: the loaded model answers every
                    # name this server does not have (unknown_model logs it once)
                    problem = svc.unknown_model(req.get("model"))
                    if problem:
                        print(f"[hyper] 404 unknown model: {req.get('model')!r}", flush=True)
                        self._json(404, error_body(api_of(path), 404, problem, code="model_not_found"))
                        return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    self.record = svc.begin_request(path, req)
                    # #38: the request holds its model to its end (no switch comes between its prompt and its answer);
                    # with switch_on_request a request naming another installed model loads it first.  Its client is
                    # watched from here (#430 #431, #1999), so a client that leaves while it waits gives up its place.
                    self.cancel = threading.Event()
                    self._watch_client(self.cancel)
                    self.held.enter_context(svc.use_model(req.get("model"), self.cancel))
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                else:
                    self._json(404, error_body(api, 404, "not found"))
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                print(f"[hyper] 503: {e}", flush=True)
                self._json(503, error_body(api, 503, str(e)))
            except ValueError as e:
                print(f"[hyper] 400 invalid request: {e}", flush=True)
                self._json(400, error_body(api, 400, str(e)))
            except ModelBusy as e:
                self._json(409, error_body(api, 409, str(e),
                                           kind={"openai": "model_busy", "responses": "server_error"}.get(api),
                                           code="model_busy" if api == "responses" else None))
            except StructuredOutputError as e:
                self._json(502, error_body(api, 502, str(e), kind="structured_output_failed" if api != "anthropic" else None,
                                           code="structured_output_failed" if api != "anthropic" else None))
            except SwitchFailed as e:                        # #38: the model the request named did not start
                self._json(503, error_body(api, 503, str(e)))
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, error_body(api, 503, str(e)),
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[hyper] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                self._json(400, error_body(api, 400, f"the request is malformed ({type(e).__name__}: {e})"))
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, error_body(api, 503, f"{e}; the next request restarts it"))
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, error_body(api, 503, str(e)))

            except ClientGone:                               # #1999: the client left while the request was prepared
                self._note(outcome="disconnected")
            except OSError:
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            finally:
                self._disarm_guard()                         # #2062: cancel this request's guard and stack dump
                if self.held is not None:
                    self.held.close()                        # #38: the model is free to switch
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one sd-cli job in the GPU's turn."""
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[hyper] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[hyper] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            self._json(200, gen.response(images, job, figures, f"{scheme}://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**model_card_sampling(svc.model_arch, True), **svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "HyperStrata " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _models_post(self, path):
            """POST /api/models/load {"model": name}: switch to that model (Service.switch_model).
            POST /api/models/unload: stop the one that is loaded; the next request, or a load, starts it again."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 <= length <= 65536:
                self._json(400, {"error": {"message": "send a JSON object of at most 64 KiB"}})
                return
            raw = self.rfile.read(length) if length else b""
            if not self._own_page("the model can be switched"):
                return
            try:
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                self._json(400, {"error": {"message": "send a JSON object"}})
                return
            if path.endswith("/unload"):
                try:
                    r = svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            name = req.get("model")
            if not isinstance(name, str) or not name.strip():
                self._json(400, {"error": {"message": 'send {"model": "<name>"}; GET /api/models lists the names'}})
                return
            try:
                self._json(200, {"status": "loaded", "model": svc.switch_model(name)})
            except KeyError:
                self._json(404, {"error": {"message": f"no model named {name!r}",
                                           "models": [e["id"] for e in svc.models()]}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "busy", "message": str(e)}})
            except ValueError as e:
                self._json(422, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except (SwitchFailed, GpuBusy, EngineStuck, RuntimeError, OSError) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from Hyper's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, runconfig.view(cfg, svc.config_path))

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from Hyper's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = json.loads(body or b"{}")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    new, changed = runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except runconfig.ConfigBusy as e:            # Windows: the file is open in another program
                self._json(409, {"error": {"type": "server_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[hyper] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from Hyper's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[hyper] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[hyper] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self._note(http_status=200)
            self._streaming = True                        # an SSE stream ends by closing (end_headers says close)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            self._cors()
            self.end_headers()

        # The SSE write path.  wfile is unbuffered (one write is one send()), so a
        # frame leaves in one syscall and flush() is a no-op.  Frames are written
        # through, never held: a token must reach the client the moment the engine
        # yields it, and holding it for a later frame would stall the last token of
        # a burst when the engine goes quiet.
        def _sse_out(self, data: bytes | None) -> None:
            """Write one SSE frame (None is a keep-alive comment, already a frame)."""
            if data is not None:
                self.wfile.write(data)

        def _sse_flush(self) -> None:
            """Kept for the stream tails: the write path is unbuffered, nothing is held."""
            self.wfile.flush()

        def _sse_event(self, name: str, obj) -> None:
            """One named SSE event: `event: <name>` then its JSON payload."""
            self._sse_out(f"event: {name}\n".encode() + b"data: " + json_bytes(obj) + b"\n\n")

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            items = self._guarded(items)
            if self.record is None:
                return items
            return self._captured(items, api)

        def _guarded(self, items):
            """#2062: a progress mark for the request guard on every event handed to the writer.

            A stalled response write suspends this iterator, so no further mark arrives and the guard's idle
            deadline runs out.  A client that is merely slow keeps pulling events and is never cut off."""
            try:
                for item in items:
                    self._tick_guard()
                    yield item
            finally:
                items.close()

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        updates = {}
                        for name, value in (("output", content), ("reasoning", reasoning)):
                            if value:
                                combined = self.record[name] + value
                                updates[name] = combined[:262144]
                                updates[name + "_truncated"] = self.record[name + "_truncated"] | (len(combined) > 262144)
                        if usage:
                            updates["usage"] = usage
                        if timings:
                            updates["timings"] = timings
                        if updates:
                            with svc.status_lock:
                                self.record.update(updates)
                    yield item
            finally:
                items.close()

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req, svc.template.effort)
            self._no_local_images(messages)
            tools = looping_tools(messages, tools)   # a call already answered three times is not offered again
            choice = openai_tool_choice(req)         # tool_choice, or a legacy function_call
            if tool_choice_of(choice)[0] == "none":  # as the Responses route: no tools are offered
                tools = None
            force = svc.force_text(forced_call(choice, tools))   # a bad value is a 400 before anything is sent
            n = req.get("n")
            if isinstance(n, int) and n > 1:
                raise ValueError("n > 1 is not supported: one completion is returned")
            messages, validator = prepare_format(req.get("response_format"), messages)
            if validator is not None and (tools or req.get("hyper_mcp")):
                raise ValueError("structured response_format with tools/MCP is not supported")
            svc.load()
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("hyper_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}   # #592: a second line of defence
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
            if validator is not None:
                chunks = structured_chunks(chunks, validator)
            chunks = self._capture(chunks, "openai")
            self._arm_guard()
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self._sse_out(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self._sse_out(b"data: " + json_bytes(c) + b"\n\n")
                self._sse_out(b"data: [DONE]\n\n")
                self._sse_flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self._note(error=err["error"])
                self._sse_out(b"data: " + json_bytes(err) + b"\n\ndata: [DONE]\n\n")
                self._sse_flush()
            except StructuredOutputError as e:
                err = {"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": str(e)}}
                self._note(error=err["error"])
                self._sse_out(b"data: " + json_bytes(err) + b"\n\ndata: [DONE]\n\n")
                self._sse_flush()
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self._note(error=err["error"])
                self._sse_out(b"data: " + json_bytes(err) + b"\n\ndata: [DONE]\n\n")
                self._sse_flush()

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self._sse_event(e['type'], e)
                self._sse_flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            try:
                ids, thinking, tools, max_new, asm, validator, req = self._responses_prepare(req, cancel)
            except ClientGone:
                self._note(outcome="disconnected")
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))

            def check(text, finish):
                return validated_json(text, validator, finish)

            def events():
                yield from asm.start()
                done = None
                for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel):
                    if kind == "ping":
                        yield None
                    elif kind == "event":
                        yield from asm.feed(x)
                    elif kind == "done":
                        done = x
                        if x.get("timings"):
                            self._note(timings=x["timings"])    # the monitor's speed, as for Anthropic
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done, check)
            items = self._capture(events(), "responses")
            self._arm_guard()
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except EngineDied as e:
                    return self._json(503, responses_error_body(f"{e}; the next request restarts it", "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self._sse_event(e['type'], e)
                self._sse_flush()

            try:
                for e in items:
                    if e is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self._sse_out(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                self._sse_flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                items.close()
            except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, f"{e}; the next request restarts it", "server_error", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(e)
                self._sse_flush()
            except OSError:
                pass

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            tools = looping_tools(messages, tools)   # a call already answered three times is not offered again
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()},
                                              svc.template.effort)
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages, with_tools=bool(tools))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            with svc._said_lock:                              # said once per tool, not per request
                fresh = set(skipped) - svc.hosted_tools_noted
                svc.hosted_tools_noted.update(fresh)
            if fresh:
                print(f"[hyper] /v1/responses: left out the hosted tools {', '.join(sorted(fresh))} "
                      f"(this server cannot run them)", flush=True)
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:   # the shared Chat settings
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load()
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = responses_api.prompt_tools(req, tools) if svc.codex_compaction_cache else tools
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0, req=req,
                                                          cancel=cancel)
                except ValueError:
                    if shown is tools:
                        raise
                    shown = tools                            # too long with the kept tools: the request as sent
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0, req=req,
                                                          cancel=cancel)
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                          "reasoning.encrypted_content" in include, validator is not None)
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            counter = svc.counter_for(req.get("model"))     # #38: another installed model's, its engine not started
            req = counter.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, counter.anthropic_think_unasked,
                                                        counter.template.effort)
            stop_strings(req)                                 # the same 400 as the request itself would get
            check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            self._json(200, {"input_tokens": len(counter.encode_prompt(messages, tools, kw, store=False))})

        def _anthropic(self, req):
            svc.load()
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked,
                                                        svc.template.effort)
            self._no_local_images(messages)
            tools = looping_tools(messages, tools)   # a call already answered three times is not offered again
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # Anthropic's {"type": "none"}: no tools offered
                tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))   # "any" / {"type": "tool", "name": N}
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel, force=force, note=self._note)
            events = self._capture(events, "anthropic")
            self._arm_guard()
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self._sse_out(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self._sse_event(name, e)
                self._sse_flush()
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self._note(error=err["error"])
                self._sse_out(b"event: error\ndata: " + json_bytes(err) + b"\n\n")
                self._sse_flush()
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self._sse_out(b"event: error\ndata: " + json_bytes(err) + b"\n\n")
                self._sse_flush()

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: a burst of 30-40 clients at once got "connection reset by peer" on the
    # first ones (measured on 4 x R9700, also with one request at a time); the requests wait in the server, not the kernel
    # (HYPER_HTTP_BACKLOG overrides it)
    request_queue_size = max(5, int(os.environ.get("HYPER_HTTP_BACKLOG") or 256))
    # P1-2: a thread per connection with no cap could be exhausted by idle or very slow clients.  At most this many
    # connections are served at once; one above it gets a 503 and the socket is closed (HYPER_HTTP_MAX_CONNECTIONS
    # changes it).
    max_connections = max(4, _int_env("HYPER_HTTP_MAX_CONNECTIONS", 64))

    def __init__(self, server_address, *args, **kwargs):
        # S3: an IPv6 literal (--host ::1) binds the IPv6 address: the family is chosen before the socket is made.
        # The default host stays 127.0.0.1, so a plain start is IPv4 as it was.
        host = str(server_address[0]) if server_address else ""
        if ":" in host:
            self.address_family = socket.AF_INET6
        self._conns = threading.BoundedSemaphore(self.max_connections)
        super().__init__(server_address, *args, **kwargs)

    def process_request(self, request, client_address):
        if not self._conns.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._conns.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conns.release()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)

    def server_close(self):
        # the hardware sampler serve() started for this server stops with it (test isolation: every Service a test
        # started used to leave its sampler running, 21 of them after test_responses, which slowed test_parallel's timing)
        tel = getattr(getattr(self, "svc", None), "telemetry", None)
        if tel is not None and hasattr(tel, "close"):
            tel.close()
        super().server_close()


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[hyper] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + f"Close other programs, or pick a smaller model in the lab ({lab_entry()}).", flush=True)


def warn_budget_over_ram(args) -> str | None:
    """#1080: an explicit `--resident-budget-gib N` bigger than the RAM this PC has free (or than its total beside
    ~6 GB for everything else) pushes experts into swap or the file tier: decode that is "dead slow" until the number is
    removed.  A warning at start, never a refusal (recommend, never force).  -> the sentence printed, or None."""
    try:
        budget = float(args[list(args).index("--resident-budget-gib") + 1])
    except (ValueError, IndexError):
        return None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, free = vm.total / 2**30, vm.available / 2**30
    except Exception:  # noqa: BLE001 - psutil is optional here
        return None
    if budget <= free and budget <= total - 6:
        return None
    msg = (f"WARNING: the RAM budget for experts is {budget:g} GiB (--resident-budget-gib), but this PC has "
           f"{free:.0f} GiB free of {total:.0f} GiB: what does not fit goes to swap or is read from disk, which can make "
           "decoding very slow. Lower it (setup sizes it for this PC) or remove the argument to let the engine choose.")
    print("[hyper] " + msg, flush=True)
    return msg


DESKTOP_FREE_MIB = 2048          # #560 #516: below this, an AMD card that also drives a Linux desktop can run out
DESKTOP_RESERVE_MIB = 3072       # what kept KDE/Wayland alive beside a full expert cache in both reports


def linux_desktop(env=None) -> bool:
    """A graphical session on Linux (Wayland or X): its compositor, browser and apps take VRAM after the model has."""
    env = os.environ if env is None else env
    return os.name != "nt" and sys.platform != "darwin" and bool(env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"))


def desktop_vram_note(backend, vram_free_mib, args: list, desktop: bool) -> str:
    """#560 #516: on Linux, when the desktop needs VRAM the AMD card does not have, amdgpu moves GPU memory (the expert
    cache, ~24 GB) to system RAM, which the experts already fill - the OOM killer then ends the compositor.  The
    default reserve (700 MiB) is sized for a card without a desktop.  A recommendation, nothing changes: "" when it
    does not apply."""
    if backend != "hip" or not desktop or not isinstance(vram_free_mib, int) or vram_free_mib >= DESKTOP_FREE_MIB:
        return ""
    try:
        reserve = int(args[args.index("--vram-reserve-mib") + 1]) if "--vram-reserve-mib" in args else 700
    except (ValueError, IndexError):
        reserve = 700
    if reserve >= DESKTOP_RESERVE_MIB:
        return ""
    return (f"[hyper] note: {vram_free_mib} MiB of VRAM free with the model loaded. If this AMD card also drives your "
            "desktop and the desktop or apps crash after the start (the driver moves the expert cache to RAM and "
            "the OOM killer ends the session), keep more VRAM free: ./setup.sh --vram-reserve-mib "
            f"{DESKTOP_RESERVE_MIB} (remembered; the expert cache gets "
            f"{(DESKTOP_RESERVE_MIB - reserve) / 1024:.1f} GB less, a few % of speed)")
























class _OsLock:
    """A held OS lock.  close() releases it, and the OS also releases it when this process ends."""

    def __init__(self, resource, close):
        self._resource, self._close = resource, close

    def close(self) -> None:
        resource, self._resource = self._resource, None
        if resource is not None:
            self._close(resource)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:                            # noqa: BLE001 - closing at exit must never raise
            pass


def _lock_windows(path: str):
    """CreateFileW with FILE_SHARE_DELETE plus a one-byte LockFileEx lock.  The byte lock is the exclusive part; the
    share mode still lets a folder be removed while the server runs, and the lock ends with this process."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    k32.LockFileEx.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                               wintypes.DWORD, ctypes.POINTER(_Overlapped))
    sharing = 0x1 | 0x2 | 0x4                         # FILE_SHARE_READ | WRITE | DELETE
    handle = k32.CreateFileW(path, 0xC0000000, sharing, None, 4, 0x80, None)   # GENERIC_READ|WRITE, OPEN_ALWAYS
    if not handle or handle == wintypes.HANDLE(-1).value:
        return None                                  # no writable folder: start as before, without the lock
    locked = k32.LockFileEx(handle, 0x1 | 0x2, 0, 1, 0,             # FAIL_IMMEDIATELY | EXCLUSIVE_LOCK
                            ctypes.byref(_Overlapped()))
    if not locked:
        error = ctypes.get_last_error()
        k32.CloseHandle(handle)
        raise OSError(error, "the lock file is held by another start")
    return _OsLock(handle, k32.CloseHandle)


def foreign_config_root(cfg: dict) -> str:
    """The first absolute root a run config names that this PC does not have.

    A config written on another machine keeps that machine's absolute paths.
    The model file is the user's own and is not checked; the lab-owned keys are.
    Returns ``"<key> <path>"`` or "" when every named root is local.
    """
    values = [(key, cfg.get(key)) for key in ("cwd", "exe")]
    for key, value in values:
        text = str(value or "").strip()
        if not text:
            continue
        windows_style = bool(re.match(r"^[A-Za-z]:[\\/]", text))
        if not (
            os.path.isabs(text)
            or windows_style
            or text.startswith(("/", "\\"))
        ):
            continue
        if os.path.exists(text):
            continue
        return f"{key} {text}"
    return ""


def lock_run_config(path: str):
    """Hold an exclusive lock beside the run config for this process's lifetime, so two starts cannot both pass the
    port probe and then race for the port.  The lock is an open handle, so the OS drops it when this process ends - a
    crash leaves the empty file, never a stale lock.  Raises OSError when another start holds it; None when the folder
    does not let a lock file be made (start anyway)."""
    lock = str(path) + ".lock"
    if os.name == "nt":
        return _lock_windows(lock)
    try:
        f = open(lock, "a+b")
    except OSError:
        return None
    try:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise
    return _OsLock(f, lambda file: file.close())


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
















# #1819: llama.cpp clients call the repetition penalty and its window repeat_penalty / repeat_last_n; they are the
# same settings as repetition_penalty / penalty_last_n (the /props answer already reports them under those names)






def model_path_of(cfg: dict) -> str | None:
    """The model file a run config names: its `model` key, else `--model` in its engine args.

    Lab configs carry the path in `args` only, so a reader that looks at `cfg["model"]` alone
    silently misses the file and falls back to a cache."""
    model = cfg.get("model")
    if model:
        return str(model)
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    for i, arg in enumerate(args):
        text = str(arg)
        if text == "--model" and i + 1 < len(args):
            return str(args[i + 1])
        if text.startswith("--model="):
            return text.split("=", 1)[1]
    return None


def tokenizer_pack_stale(cfg: dict, tpath: Path) -> bool:
    """True when the pack's vocab was built before the model file it must describe.

    A fine-tune can change its vocabulary, pre-tokenizer or special ids while keeping the family.
    Serving it with an older pack would tokenize with another model's pieces, so the pack is rebuilt
    (the lab does it) or the start is refused with the command that fixes it."""
    model = model_path_of(cfg)
    if not model:
        return False
    try:
        return (tpath / "vocab.json").stat().st_mtime < Path(model).stat().st_mtime
    except OSError:
        return False


def load_chat_template(cfg: dict, tpath: Path) -> ChatTemplate:
    """The model's own template, read from its GGUF; the pack copy when the GGUF has none.

    A fine-tune or distill can change `tokenizer.chat_template` without changing its family or
    tokenizer.  The GGUF is therefore the source, and a pack built before that field was extracted
    cannot render a request with another model's turns.  The bundled template is Qwen's: it may
    stand in for a Qwen model, never for Flint or Inkling 2 - those are refused when the GGUF and
    the pack both have none.

    ValueError: a non-Qwen family with no template; the sentence names the family, the missing file
    and the pack."""
    native = gguf_chat_template(model_path_of(cfg))
    if native:
        return ChatTemplate.from_source(native)
    tpl = tpath / "chat_template.jinja"
    if tpl.exists():
        return ChatTemplate(tpl)
    family = archs.family(cfg.get("arch"))
    if archs.needs_native_template(cfg.get("arch")):
        raise ValueError(f"the {family} model has no chat template: {tpl} is missing and its GGUF has none; "
                         f"rebuild the tokenizer pack ({tpath}) or set tokenizer.chat_template in the model")
    return ChatTemplate(ROOT / "serve/chat_template.jinja")


def load_tokenizer(tpath: Path):
    """The tokenizer of a model's tokenizer directory (tools/hyper_tokenizer.py wrote it), or None when the
    directory has none."""
    if not (tpath / "vocab.json").exists():
        return None
    import hyper_tokenizer as ST
    return ST.Tokenizer.from_dir(tpath)




def start_engine_with_gate(cfg: dict, exe: str, effort_end: list[str] | None, lazy: bool,
                           env: dict) -> HyperEngine:
    """Start the engine; if it names a flag it will not take, remove that flag and try again.

    The engine's message is the only input.  An error that names no option, or
    names one this gate keeps, is raised unchanged.  Each removal is written to
    the run config and to a `.gate.json` note; the lab applies the note to the
    launcher so the next start is clean.
    """
    cfg_path = cfg.get("_config_path")
    removed: list[str] = []
    last_reason = ""
    for attempt in range(gate.GATE_MAX_TRIES):
        try:
            engine = HyperEngine(exe, engine_args(cfg) + (effort_end or []), cwd=cfg.get("cwd"),
                                  log=cfg.get("log"), env=env, lazy=lazy)
        except EngineDied as e:
            flag, why = gate.removal_from_error(str(e))
            if not flag or not gate.remove_flag(cfg, flag):
                if removed:
                    gate.write_gate_result(cfg, cfg_path, removed, why or last_reason)
                raise
            removed.append(flag)
            last_reason = why
            gate.save_config(cfg_path, cfg)
            gate.write_gate_result(cfg, cfg_path, removed, why)
            print(f"[hyper] engine gate: the engine rejected {flag} ({why}); removed it from the launcher and "
                  f"trying again ({min(attempt + 2, gate.GATE_MAX_TRIES)} of {gate.GATE_MAX_TRIES})", flush=True)
            continue
        if removed:
            gate.write_gate_result(cfg, cfg_path, removed, last_reason)
            print(f"[hyper] engine gate: the model started after removing {', '.join(removed)}; the launcher no "
                  f"longer carries {'it' if len(removed) == 1 else 'them'}", flush=True)
        cfg.pop("_config_path", None)
        return engine
    gate.write_gate_result(cfg, cfg_path, removed, last_reason)
    raise EngineDied("the engine still did not start after removing " + ", ".join(removed))


def boot_failure_line(err: BaseException, cfg: dict | None = None) -> str:
    """One sentence for a model that did not start: what failed, the engine's last line, and where its log is.

    start_model()'s EngineDied already carries the engine's log tail, so the sentence is read from it rather
    than repeating the wall of text."""
    text = [x.strip() for x in str(err).strip().splitlines() if x.strip()]
    what = (text[0] if text else type(err).__name__).split(" (see ")[0].rstrip(" .")
    said = [x for x in text[1:] if not x.startswith("(") and x != "the engine log's last lines:"]
    log = (cfg or {}).get("log")
    where = f"the log is {log}" if log else "the run config sets no \"log\" file"
    last = f"the engine's last line: {said[-1]}; " if said else "the engine wrote nothing to its log; "
    return f"the model did not start: {what}; {last}{where}"


def gdn_mma_env(cfg: dict, env: dict, say: bool = True) -> dict:
    """The tuned Qwen path's HYPER_GDN_MMA=1, in the engine's environment only.

    The lab used to set it; a run config started by anything else did not get the tuned kernels.  Flint and
    Inkling 2 keep their own path: they never receive it."""
    if archs.family(cfg.get("arch")) != "qwen36":
        return env
    if str(env.get("HYPER_GDN_MMA", "")).strip():
        return env                                   # the caller's own choice wins
    env["HYPER_GDN_MMA"] = "1"
    if say:
        print("[hyper] the tuned Qwen path: HYPER_GDN_MMA=1 is set for the engine (it was not in the "
              "environment)", flush=True)
    return env


def start_model(cfg: dict, tok, lazy: bool = False):
    """A run config's engine, started (with `lazy`: left for the first request to start), and its vision encoder:
    (engine, vision, sampling defaults, the engine's arguments for an effort at the end or None, and the replica
    card groups).  SystemExit for
    a config that cannot be used, RuntimeError for an engine that does not start."""
    vision = None
    vcfg = None
    mode = vision_mode(cfg, engine_args(cfg) if "args" in cfg else None, cfg.get("arch"))
    env = gdn_mma_env(cfg, child_env(cfg))
    sampling_defaults = sampling_defaults_from_config(cfg)
    if sampling_defaults:
        # The config's sampling on one quiet line: the values, not a sentence about them.
        short = {"temperature": "temp", "presence_penalty": "presence", "frequency_penalty": "freq",
                 "repetition_penalty": "repeat", "penalty_last_n": "last_n"}
        pretty = "  ".join(f"{short.get(k, k)} {v:g}" if isinstance(v, (int, float)) else f"{short.get(k, k)} {v}"
                           for k, v in sampling_defaults.items())
        console.event(status_line("info", f"sampling  {pretty}", console.rich()))
    if cfg.get("vision"):
        # relative paths are the config's cwd's, as for the engine below
        vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                for k, v in cfg["vision"].items()}
        if vcfg.get("gpu"):
            # Owner rule: the encoder runs on the CPU, in RAM, never on the GPU.  An old config is forced here, before
            # the elastic decision below (on the CPU, elastic is the default).
            print('[hyper] images: the vision section\'s "gpu": true is ignored: the image encoder runs on the CPU, in '
                  "RAM, never on the GPU", flush=True)
            vcfg["gpu"] = False
        if mode == "in-engine":
            print("[hyper] images: the engine encodes pictures in its own process (--mmproj); no separate encoder "
                  "is started", flush=True)
        else:
            print("the vision encoder starts with the first picture (elastic) ..." if Vision.elastic_of(vcfg) else
                  "loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)
            vision = Vision(vcfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                            env=vision_env(cfg, env), lazy=lazy)
            # the engine's pin, as the run config states it: the encoder must never be given one of those cores
            vision.model_cpus = pin_from_args(list(cfg.get("args") or []))
    console.event(status_line("load", "the first request loads the model" if lazy else
                              "reading the weights   the first start takes a minute or two", console.rich()))
    warn_budget_over_ram(engine_args(cfg) if "args" in cfg else [])      # #1080
    if layer_split_of(cfg):
        try:
            split = layer_split_value(cfg)          # #644: before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[hyper] config {e}")
        print(f"[hyper] layer split across GPUs {gpu_list(cfg)} ({split})", flush=True)
    elif len(gpu_list(cfg)) > 1:
        print(f"[hyper] GPUs {gpu_list(cfg)}: the later card(s) serve as the peer expert tier (--peer-device)",
              flush=True)
    exe = engine_exe(cfg)
    try:
        silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
    except ValueError as e:
        raise SystemExit(f"[hyper] config {e}")
    try:
        effort_end = effort_end_args(cfg, exe, tok)  # #458
    except ValueError as e:
        raise SystemExit(f"[hyper] config {e}")
    from serve import replicas as rp
    try:
        groups = rp.gpu_groups(cfg)
    except rp.ReplicaConfigError as e:
        raise SystemExit(f"[hyper] config {e}")
    if groups:
        engine = start_replicas(cfg, groups, exe, effort_end or [], lazy)
    else:
        engine = start_engine_with_gate(cfg, exe, effort_end, lazy, env)
    engine.silence_s = silence                      # an attribute of its own: restart() keeps it
    warn_tight_ram(engine.info.get("arena_mib"))
    note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                             linux_desktop()) if not groups else None
    if note:                                        # #560 #516: before --open starts a browser on that card
        print(note, flush=True)
    if mode == "in-engine":
        if getattr(engine, "batch", 0):
            # A batch slot writes while another request prepares: one engine pipe cannot carry both safely, so the
            # separate encoder keeps the pictures there.  The engine still holds the projector it was asked for.
            print("[hyper] images: batch mode keeps the separate image encoder; the engine's own encoder needs one "
                  "request at a time", flush=True)
            vision = Vision(vcfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                            env=vision_env(cfg, env), lazy=lazy)
            vision.model_cpus = pin_from_args(list(cfg.get("args") or []))
        else:
            vision = EngineVision(engine, vcfg)
    return engine, vision, sampling_defaults, effort_end, groups
def start_replicas(cfg: dict, groups: list[list[int]], exe: str, effort_end: list[str], lazy: bool):
    """Opt-in data-parallel replicas (serve/replicas.py): one HyperEngine per card group, each with its own cards, log
    and CPU cores, started together; the ReplicaEngine in front spreads the requests."""
    from serve import replicas as rp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    print(f"[hyper] {n} replicas on the cards {' | '.join(','.join(map(str, g)) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, a conversation back to its own",
          flush=True)
    engines: list = [None] * n
    errors: list = []

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        try:
            engines[i] = HyperEngine(exe, engine_args(rc) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=gdn_mma_env(rc, child_env(rc), say=(i == 0)), lazy=lazy,
                                      cpus=cpus[i] if cpus else None)
        except BaseException as e:        # noqa: BLE001
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    warn_budget_over_ram(engine_args(rc0) if "args" in rc0 else [])
    if os.environ.get("HYPER_REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:        # noqa: BLE001
                    pass
        i, e = errors[0]
        raise SystemExit(f"[hyper] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    return rp.ReplicaEngine(engines, load_tokens=load)


def check_request_sampling(req) -> None:
    """A request's sampling field of the wrong JSON type ("temperature": "0.7", "top_k": 40.0, "seed": true) is a 400
    that names the field, as the same value is through POST /settings or the run config.  Unchecked, the value
    replaced the configured default in run()'s merge and sampling_keys dropped it, so the reply was greedy.  Only
    types are checked: a number (int or float, never bool) for temperature, top_p, min_p and the three penalties; an
    integer (never bool or float) for top_k, penalty_last_n and seed.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 is clamped, a seed <= 0 is unset), and an absent or null field is not checked."""
    if isinstance(req, dict):      # #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
        if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
            req["repetition_penalty"] = req["repeat_penalty"]
        rl = req.get("repeat_last_n")
        if req.get("penalty_last_n") is None and isinstance(rl, int) and not isinstance(rl, bool) and rl > 0:
            req["penalty_last_n"] = rl      # 0 and -1 (off / the whole context) keep the engine's default window
    for key, integer in (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                         ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                         ("penalty_last_n", True), ("seed", True)):
        value = (req or {}).get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():      # some clients send numbers as strings: read and used
            try:
                num = float(value)
                num = int(num) if integer and num == int(num) else (num if not integer else None)
                if integer and num is None:
                    raise ValueError
                if not integer and re.fullmatch(r"\s*[+-]?\d+\s*", value):
                    num = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}") from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")


def shutdown(svc: Service, httpd=None, hub=None) -> None:
    """Ctrl+C / SIGTERM: stop serving, then end the engine and the vision encoder that run now - after a switch not the
    ones the server started with (#37) - and the MCP servers Hyper started.  `svc`/`httpd` may be None while the
    server is still starting, so a SIGTERM in that window still ends whatever has started."""
    engine, vision = (getattr(svc, "engine", None), getattr(svc, "vision", None)) if svc is not None else (None, None)
    closers = [httpd.shutdown if httpd is not None else None, getattr(engine, "close", None),
               vision.shutdown if vision else None, hub.close if hub is not None else None]
    for close in filter(None, closers):
        try:
            close()
        except KeyboardInterrupt:                       # a second Ctrl+C: don't wait for the engine to free its memory
            if getattr(engine, "proc", None):
                engine.proc.kill()
            try:
                if vision is not None:
                    vision.shutdown()                   # the encoder holds RAM until it ends too
            except (OSError, KeyboardInterrupt):
                pass
            try:
                if hub is not None:
                    hub.close()                         # and the MCP servers Hyper started
            except (OSError, KeyboardInterrupt):
                pass
    if engine is None:
        return
    try:
        from serve import cache_drop
        cache_drop.drop_after_exit(engine)               # opt-in (HYPER_DROP_CACHE_ON_EXIT=1), default unchanged
    except Exception as e:  # noqa: BLE001 - never block the exit
        print(f"[hyper] could not release the model files' cache: {e}", flush=True)


def tick_seconds(value) -> float:
    """The Settings tick: whole seconds from 1 to 5, default 1 for anything else."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = 1
    return float(max(1, min(5, n)))


def main() -> int:
    install_console()          # one tag column and one wrap width on a terminal; a piped log keeps its bytes
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "hyper"], default="mock")
    ap.add_argument("--config", help="hyper engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("HYPER_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $HYPER_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--detach", action="store_true",
                    help="start in the background, outside this shell's process tree, print its pid and exit; the "
                         "server keeps running after the terminal closes (Windows: it leaves the console's job "
                         "where the job allows it)")
    ap.add_argument("--detach-log", default=None, metavar="FILE",
                    help="with --detach: where the background server writes its output (default: "
                         "server-detached-<port>.log in the current directory)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas (opt-in): cut the \"gpu\" list into N equal groups and run one engine on "
                         "each, requests spread over them (also \"replicas\" in the config: a number, or "
                         "[{\"gpus\": [0, 1]}, {\"gpus\": [2, 3]}])")
    ap.add_argument("--switch-on-request", action="store_true",
                    help="list every installed model (each hyper-<model>.json beside the config) in /v1/models, and "
                         "load the one a request names, the loaded one stopped first (also \"switch_on_request\": "
                         "true in the config; default: every request is answered by the loaded model)")
    ap.add_argument("--tick", type=int, default=None, metavar="SECONDS",
                    help="seconds between live progress lines, 1 to 5 (also \"tick\" in the config; default 1)")
    a = ap.parse_args()
    if a.detach and os.environ.get("HYPER_DETACHED_CHILD") != "1":
        from serve.detach import detach_self
        return detach_self(a.port, sys.argv, a.detach_log, a.config)
    cfg_overrides = {}                                  # #37: written into every model's config, this one's and a switch's
    if a.replicas is not None:
        cfg_overrides["replicas"] = a.replicas
    if a.gpu is not None:
        cfg_overrides["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    cfg = run_config(a.config, cfg_overrides) if a.config else dict(cfg_overrides)
    if a.config and isinstance(cfg, dict):
        # V-OS-02: a config copied from another PC parses, but its absolute
        # roots are not on this one.  Name the first one in plain words.
        foreign = foreign_config_root(cfg)
        if foreign:
            print(
                f"[hyper] this run config was written on another PC: {foreign} "
                f"is not on this one; pick or write a config for this PC",
                file=sys.stderr,
                flush=True,
            )
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    a.host = literal_host(a.host)                       # a name: bind the one address it resolves to, and print it
    if ("HYPER_API_KEY" in os.environ and not os.environ["HYPER_API_KEY"].strip()) or             any(x == "--api-key" and i + 1 < len(sys.argv) and not sys.argv[i + 1].strip() or x.strip() == "--api-key="
                for i, x in enumerate(sys.argv)):
        # #213: an empty key would switch authentication off without a word
        print("[hyper] an API key was given but it is empty: set a key, or leave --api-key / HYPER_API_KEY out",
              file=sys.stderr)
        return 2
    try:
        key = api_key_of(a.api_key or cfg.get("api_key", ""))
    except ValueError as e:
        print(f'[hyper] {e}: set a key, or leave --api-key / HYPER_API_KEY / "api_key" out', file=sys.stderr)
        return 2
    if not loopback_host(a.host) and not key:            # P0-1: reachable from other devices with no key
        print(f"[hyper] refusing to listen on {a.host} without an API key; use 127.0.0.1, or set an API key",
              file=sys.stderr, flush=True)
        return 2
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if a.config:                                        # ... and one start per run config (the probe closed its socket)
        try:
            run_lock = lock_run_config(a.config)        # held until main() returns; the OS drops it if this process dies
        except OSError as e:
            ap.error(f"another Hyper start is already using {Path(a.config).name} ({e}); stop it first")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tpath = Path(a.tokenizer)
    if a.engine == "hyper" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if a.engine == "hyper" and tokenizer_pack_stale(cfg, tpath):
        ap.error(f"the tokenizer pack is older than the model ({tpath}); rebuild it with: "
                 f'python {Path("tools", "hyper_tokenizer.py")} --gguf "{model_path_of(cfg) or ""}" '
                 f'--out "{tpath.parent}"')
    tok = load_tokenizer(tpath) or ByteTokenizer()
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    overrides = {"fit_max_tokens": a.fit_max_tokens or None, "idle_unload_s": a.idle_unload,
                 "min_free_vram_mib": a.min_free_vram_mib, "before_load": a.before_load}
    try:
        settings = model_settings(cfg, overrides)       # #37: the model's own settings, read again at every switch
    except ValueError as e:
        raise SystemExit(f"[hyper] config {e}")
    # #96 / S2: SIGTERM (docker stop, systemd, a closed session) takes Ctrl+C's path: the engine and the vision encoder
    # are ended here, wherever the signal arrives - during startup too, when there is not yet a Service to ask.  It is
    # installed before the engine starts, so a stop during the minutes of loading does not leave it running.
    # SIGINT keeps Python's own handler, so Ctrl+C and a second Ctrl+C work as before.
    stopping = {"svc": None, "httpd": None, "hub": hub}

    def on_sigterm(signum, frame):
        try:
            why = signal.Signals(signum).name
        except ValueError:
            why = "SIGTERM"
        print(f"\n[hyper] stopping ({why}) ...", flush=True)
        try:
            shutdown(stopping["svc"], stopping["httpd"], stopping["hub"])
        finally:
            print("[hyper] stopped", flush=True)
        raise SystemExit(0)                             # no traceback; atexit (the MCP servers) still runs

    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        if hasattr(signal, "SIGHUP"):                   # a closed terminal on Linux takes the same path
            signal.signal(signal.SIGHUP, on_sigterm)
    except (ValueError, OSError, AttributeError):         # not the main thread, or the signal not settable here
        pass
    if a.engine == "hyper":
        if not cfg:
            ap.error("--engine hyper needs --config")
        cfg["_config_path"] = a.config
        try:
            engine, vision, sampling_defaults, effort_end, groups = start_model(
                cfg, tok, a.lazy or cfg.get("lazy_load") is True)
        except EngineDied as e:                    # a bad model file, a rejected start, a crash: one sentence, no traceback
            print(f"[hyper] {boot_failure_line(e, cfg)}", file=sys.stderr, flush=True)
            return 2
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
    try:
        template = load_chat_template(cfg, tpath)
    except ValueError as e:
        print(f"[hyper] {e}", file=sys.stderr, flush=True)
        return 2
    svc = Service(engine, tok, template,
                  model_name=default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults)
    stopping["svc"] = svc                               # from here a SIGTERM ends the engine and the vision encoder
    svc.model_arch = cfg.get("arch") or None
    svc.add_family_stop_ids()                           # the arch is known only now: its stop row applies here
    svc.overrides, svc.cfg_overrides = overrides, cfg_overrides
    svc.apply_settings(settings)
    svc.tick = tick_seconds(a.tick if a.tick is not None else cfg.get("tick", 1))
    if a.engine != "hyper":                            # the mock engine: no model card's sampling
        svc.model_arch = None
    if cfg.get("images"):                               # image generation (serve/images.py), set up by setup --images
        icfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "diffusion_model", "vae", "llm", "out_dir") and isinstance(v, str)
                    and not os.path.isabs(v) else v)
                for k, v in cfg["images"].items()}
        try:
            svc.images = images_api.ImageGen(icfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None)
        except ValueError as e:
            raise SystemExit(f"[hyper] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[hyper] image generation: missing {', '.join(gone)} - requests fail until setup --images has run "
                  "again", flush=True)
        print(f"[hyper] image generation: {svc.images.model} {icfg.get('quant') or ''} on "
              f"{icfg.get('backend') or '?'} (POST /v1/images/generations; GPU policy {svc.images.policy})", flush=True)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[hyper] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from serve.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)      # #1727: opt-in, Windows only
    if svc.config_effort:                               # #1641: the thinking level of requests that name none
        print(f"[hyper] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
              "Chat settings shared with other apps, can set its own)", flush=True)
    if svc.aliases:
        print(f"[hyper] model aliases: {', '.join(svc.aliases)}", flush=True)
    svc.api_key = key
    if not svc.api_key and "api_key" in cfg:             # #569: written, but empty: the server has none (a warning, not a stop)
        print("[hyper] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("HYPER_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[hyper] config {e}")
    if svc.allowed_hosts:
        print("[hyper] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[hyper] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    if svc.api_monitor:
        print("[hyper] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[hyper] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[hyper] {e}")
        print(f"[hyper] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[hyper] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it
    budget = svc.reasoning_budget({})                   # #123: a default thinking budget for every request
    if budget:
        print(f"[hyper] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
              flush=True)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    if a.engine == "hyper" and groups:                 # replicas: every card of every group
        svc.gpu_indices = [c for g in groups for c in g]
        svc.gpu_index = svc.gpu_indices[0]
    svc.backend = cfg.get("backend")                    # "hip": the AMD cards' readings come from sysfs (#301)
    if a.config:
        svc.config_path = a.config                      # #564: the web page's Settings view
        svc.models_root = Path(a.config).resolve().parent   # the other models' configs are beside this one
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.read_shared(a.config)
    switch = cfg.get("switch_on_request", False)        # #38: opt-in, read from the config the server starts with
    if not isinstance(switch, bool):
        raise SystemExit(f"[hyper] config \"switch_on_request\" must be true or false, not {switch!r}")
    svc.switch_on_request = a.switch_on_request or switch
    if svc.switch_on_request:
        names = [e["id"] for e in svc.models() if e["status"] != "unavailable"]
        print(f"[hyper] switch_on_request: a request naming another installed model loads it ({len(names)} in "
              f"/v1/models: {', '.join(names)})", flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[hyper] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Hyper started end with it
    svc.start_warm()                                    # before serve(): a first request finds its stop event
    try:                                                # the probe closed its socket: another start can take the port now
        httpd = serve(svc, host=a.host, port=a.port)
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    stopping["httpd"] = httpd                           # a SIGTERM now stops serving before it ends the engine
    svc.start_idle_unload()
    svc.start_vision_idle()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    on = console.rich()
    console.event(status_line("ready", f"http://{here}:{a.port}/v1   ctx {engine.max_context:,}"
                               f"{'   images on' if vision else ''}"
                               f"{'   API key required' if svc.api_key else ''}", on))
    console.event(status_line("chat", f"http://{here}:{a.port}/", on))
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Hyper " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
        else:
            print("       nothing arrives? a firewall on this PC may block TCP port " + str(a.port)
                  + ": allow that port, or start this one with a different --port", flush=True)
    if a.open and cfg.get("open_browser") is not False:   # #609: the config's "open_browser": false wins (an older
        import webbrowser                                  # run-<model>.bat still passes --open)
        webbrowser.open(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/")
    try:
        while True:
            time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        print("\n[hyper] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
        shutdown(svc, httpd, hub)
        print("[hyper] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
