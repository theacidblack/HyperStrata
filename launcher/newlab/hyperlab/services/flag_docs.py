"""One plain sentence per flag and editor field, in ASD-STE100 style.

The engine's ``--help`` text is written for the command line and is often too
long for a table cell.  This module is the editor's own wording: one idea per
sentence, active voice, present tense.  Every sentence is short enough for the
WHAT IT DOES cell at 80 columns, so a row never ends in a cut-off word.  It
covers every flag :mod:`hyperlab.services.flags` can offer an arch, plus the
editor field keys that stand in front of a flag.  A missing entry falls back to
one safe sentence so a row is never blank.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The most characters a sentence may take.  The WHAT IT DOES cell is 38
#: columns at the smallest supported terminal (80 wide), so a longer sentence
#: would be cut and its end would never be read.
MAX_DOC_CHARS = 36

#: Field key or flag name -> one sentence.  The order of the two tables below
#: follows the editor's reading order so a reviewer can check it quickly.
FIELD_DOCS: dict[str, str] = {
    "name": "Launcher name in the model list.",
    "gguf": "The model file this launcher runs.",
    "family": "Sets the preset and KV formats.",
    "vision": "Picture encoder on or off.",
    "mmproj": "Picture projector file for vision.",
    "ctx": "Tokens the model can hold.",
    "kv": "KV cache format; q4_0 is default.",
    "kv_whole": "Loads the whole KV cache at start.",
    "kv_rotate": "Improves q4_0 by turning KV heads.",
    "draft": "Separate draft head file on or off.",
    "window": "Tokens one round can check.",
    "draft_vocab": "Draft picks among the first N ids.",
    "draft_model": "Separate file that proposes tokens.",
    "batch_mtp": "Each answer checks its own draft.",
    "tail_skip": "Leaves out experts; results change.",
    "expert_policy": "Fixed margin, not an adaptive cache.",
    "expert_stage_mib": "Adaptive only; 0 is off.",
    "expert_admit": "v2 amortizes a copy over uses.",
    "expert_adapt_every": "Tokens between two cache re-rates.",
    "expert_hit_target": "Hit rate the cache steers toward.",
    "expert_half_min": "Shortest memory, in written tokens.",
    "expert_half_max": "Longest memory, in written tokens.",
    "expert_half_step": "Largest step one re-rate may take.",
    "expert_admit_margin": "Fixed admission margin; 0 measured.",
    "expert_margin": "Margin a newcomer must beat in v1.",
    "expert_stage_min_share": "Stage budget used even when unsure.",
    "temp": "Higher temperature gives variety.",
    "top_p": "Nucleus cut: keeps likely tokens.",
    "top_k": "Keeps the N most likely tokens.",
    "min_p": "Minimum probability to keep a token.",
    "batch": "Prompt tokens read in one batch.",
    "threads": "CPU threads for experts in RAM.",
    "swaps": "Experts copied to VRAM per reply.",
    "ram_experts": "RAM kept for experts outside VRAM.",
    "port": "The server port this launcher uses.",
    "vram_reserve": "VRAM left free for the desktop.",
    "stage_mib": "VRAM the staging buffer holds.",
    "stage_read_mib": "Staging limit during a prompt read.",
    "preserve_thinking": "Keeps earlier thinking in a prompt.",
    "presence": "Penalty for a token already sent.",
}

FLAG_DOCS: dict[str, str] = {
    "--max-context": FIELD_DOCS["ctx"],
    "--kv": FIELD_DOCS["kv"],
    "--kv-whole": FIELD_DOCS["kv_whole"],
    "--kv-rotate": FIELD_DOCS["kv_rotate"],
    "--threads": FIELD_DOCS["threads"],
    "--cpu-cores": "Keeps work on whole CPU cores.",
    "--cpu-threads": "Work stays on the named CPUs.",
    "--expert-swaps": FIELD_DOCS["swaps"],
    "--ram-experts-mib": FIELD_DOCS["ram_experts"],
    "--lock-experts": "Locks out-of-VRAM experts in RAM.",
    "--no-gpu-experts": "Keeps every expert on the CPU.",
    "--expert-profile": "Counts expert use to pick the cache.",
    "--vram-reserve-mib": FIELD_DOCS["vram_reserve"],
    "--vram-pool": "Claims VRAM once and pools it.",
    "--layer-split": "Splits layers across CUDA cards.",
    "--any-node": "Lets CPU threads use any NUMA node.",
    "--prompt-batch": FIELD_DOCS["batch"],
    "--stage-mib": FIELD_DOCS["stage_mib"],
    "--stage-ahead": "Copies experts before routing.",
    "--stage-read-mib": FIELD_DOCS["stage_read_mib"],
    "--phase-swap": "VRAM the cache frees for a read.",
    "--cpu-share": "Experts the CPU computes at once.",
    "--window": FIELD_DOCS["window"],
    "--draft": "Uses a separate draft head file.",
    "--mtp": "Uses the model's own nextn block.",
    "--mtp-guesses": "Tokens the active block guesses.",
    "--ngram": "Uses the suffix lookup drafter.",
    "--ngram-guesses": "Tokens the n-gram drafter guesses.",
    "--ngram-match": "Shortest repeat the lookup trusts.",
    "--draft-model": FIELD_DOCS["draft_model"],
    "--draft-vocab": FIELD_DOCS["draft_vocab"],
    "--no-graphs": "Runs kernels one by one, no graph.",
    "--batch": "Writes N answers at once.",
    "--slots": "Another name for --batch.",
    "--batch-mtp": FIELD_DOCS["batch_mtp"],
    "--eos-ids": "Token ids that end a reply.",
    "--prompt-cache": "Checkpoints kept, 63 MiB each.",
    "--prompt-cache-every": "Saves a checkpoint every N tokens.",
    "--conversation-cache-mib": "RAM held for parked conversations.",
    "--conversation-cache-slots": "Most parked conversations at once.",
    "--conversation-cache-min-tokens": "Shorter chats are not parked.",
    "--conversation-cache-min-free-mib": "Parks only while this RAM is free.",
    "--pinned-session": "A session kept for the whole run.",
    "--tail-skip": FIELD_DOCS["tail_skip"],
    "--skip-weight": "Skips experts a window weighs low.",
    "--cache-bias": "Biases routing toward VRAM experts.",
    "--expert-policy": FIELD_DOCS["expert_policy"],
    "--expert-stage-mib": FIELD_DOCS["expert_stage_mib"],
    "--expert-admit": FIELD_DOCS["expert_admit"],
    "--expert-adapt-every": FIELD_DOCS["expert_adapt_every"],
    "--expert-hit-target": FIELD_DOCS["expert_hit_target"],
    "--expert-half-min": FIELD_DOCS["expert_half_min"],
    "--expert-half-max": FIELD_DOCS["expert_half_max"],
    "--expert-half-step": FIELD_DOCS["expert_half_step"],
    "--expert-admit-margin": FIELD_DOCS["expert_admit_margin"],
    "--expert-margin": FIELD_DOCS["expert_margin"],
    "--expert-stage-min-share": FIELD_DOCS["expert_stage_min_share"],
    "HYPER_POLICY_STATS": "One policy line per request.",
    "HYPER_CARD_ROUTING": "Reports card-routed experts; off.",
    "HYPER_QWEN4_PLE": "Qwen4 per-layer embedding; off A/B.",
    "HYPER_QWEN4_QSA": "Qwen4 indexer: 0 off, 1 sparse.",
    "--ple-cache-mb": "Qwen4 PLE row cache in RAM, MiB.",
    "--qsa-top": "Qwen4 QSA blocks picked per layer.",
    "--mtp-min-p": "Drops a draft peak below this share.",
    "--mtp-top-p": "Nucleus for the draft's confidence.",
    "--mtp-temperature": "Sharpens a guess, not the target.",
    "--mtp-max-depth": "Ceiling on draft rows; 1 to 3.",
    "HYPER_EXPERT_CACHE": "v2 second-generation cache; unset is v1.",
    "HYPER_HEATMAP_EVERY": "Heat map written every N tokens; 0 at unload only.",
    "HYPER_QWEN4_DOORBELL": "Router doorbell; 0 is the old sync.",
    "HYPER_QWEN4_SEL_ASYNC": "Selection doorbell; miss falls back.",
    "HYPER_QWEN4_CPU_POST": "Post CPU experts; join at moe_add.",
    "HYPER_QWEN4_CACHE_DECAY": "Learns placement during generation.",
    "HYPER_QWEN4_HEAD_SUBSET": "Draft head scores only candidates.",
    "HYPER_QWEN4_PLE_SPLIT": "PLE split; gather stays the control.",
    "HYPER_QWEN4_PLE_LATENCY": "Warm PLE rows on the prefault pool.",
    "HYPER_PLE_RAM": "Warm the mapped PLE table into OS RAM; off streams from NVMe.",
    "HYPER_QWEN4_KEEPWARM": "Keeps VRAM warm while idle.",
    "HYPER_QWEN4_CACHE_FLOOR": "Never shrinks below the safe floor.",
    "HYPER_QWEN4_PHASE_WARM": "Keeps the cache on a small prompt.",
    "HYPER_QWEN4_KV_ASYNC": "Appends host KV through the ring.",
    "HYPER_QWEN4_PREFILL_STAGE": "One expert plan before a chunk's copy.",
    "HYPER_QWEN4_PREFILL_ROOM": "Prefill swing and staging lend take their room.",
    "HYPER_QWEN4_CPU_PIPE": "CPU expert sum uses two host buffers.",
    "HYPER_QWEN4_RING_GUARD": "Deferred KV row appends only if kept.",
    "HYPER_QWEN4_MIXED_ROUTE": "Any resident expert routes on the card.",
    "HYPER_QWEN4_DEVICE_ROUTE": "A full layer routes and sums on the card.",
    "HYPER_QWEN4_MISS_PROMOTE": "Promote a miss at the miss itself.",
    "HYPER_QWEN4_STEP_DRAIN": "One step drain, not three.",
    "HYPER_QWEN4_ATTN_FAST": "One merge CTA a head row.",
    "HYPER_QWEN4_HOST_PATH": "Sampler keeps the k best, no heap.",
    "HYPER_QWEN4_CPU_DOWN": "Native down kernel on the host; moves bits.",
    "HYPER_QWEN4_ADAPT_WINDOW": "Live draft gear; 0 fixes window.",
    "HYPER_QWEN4_DRAFT_MAX": "Draft rows ceiling; never above 3.",
    "HYPER_QWEN4_GR_FAST": "Float4 routed sum and tail write.",
    "HYPER_QWEN4_PICK_SPLIT": "Splits the pick's max across blocks.",
    "HYPER_QWEN4_SPEC_COST": "Prices verify width by round time.",
    "HYPER_QWEN4_HC_MERGE_INJECT": "Forms b from the raw gate rows.",
    "HYPER_QWEN4_PLE_EARLY_ISSUE": "PLE rows issued before the embed.",
    "HYPER_QWEN4_PROMPT_EVENT_SYNC": "Prompt drains wait on one event.",
    "HYPER_QWEN4_GRAPH_SPLIT": "Split graph ask; one capture stays.",
    "HYPER_QWEN4_VERIFY_DEVICE_HITS": "Hit plan on card; host plan stays.",
    "HYPER_QWEN4_QSA_MULTI": "Multi-CTA select ask; one CTA stays.",
    "HYPER_QWEN4_BRAIN_STATS": "One conductor line a request.",
    "HYPER_QWEN4_BRAIN_READERS": "Budget priced at the pool's count.",
    "HYPER_QWEN4_BRAIN_EVICT_ROOM": "Reserves evict room inside the cap.",
    "HYPER_QWEN4_EXPERT_FETCH": "Admits CPU experts by usual rules.",
    "HYPER_QWEN4_MOE_PERSISTENT": "One persistent launch a group.",
    "HYPER_QWEN4_DFLASH2": "DFlash2 ask; block-40 draft stays.",
    "HYPER_QWEN4_DMTP": "DMTP ask; block 40 still drafts.",
    "HYPER_QWEN4_MULTI_SEG_BATCH": "One capture a slot; per-row stays.",
    "HYPER_QWEN4_PLE_CACHE_ROWS": "PLE row cache rows; 0 keeps it.",
    "HYPER_QWEN4_AUTO_EXPERT_PROFILE": "Loads the bundled expert profile.",
    "HYPER_QWEN4_KV_SNAPSHOT_PACK": "Packs saved rows; 7,326 B/tok.",
    "HYPER_QWEN4_GDN_AB_UNROLL": "Unrolled GDN a/b body; same maths.",
    "HYPER_QWEN4_LIN_PATH": "Prints a line a dense GEMM path.",
    "HYPER_QWEN4_BASINKV_GATHER": "One fused KV gather a chunk.",
    "HYPER_QWEN4_PREFILL_CPU_SHARE": "CPU workers a prompt may use.",
    "HYPER_QWEN4_PREFILL_CPU_SHARE_NT": "Caps the share at N experts a chunk.",
    "HYPER_QWEN4_ROWS_PATH": "One line a prompt's expert down dispatch.",
    "HYPER_QWEN4_ROWS_DOWN": "Fused rows-down; exact 1, dead until wired.",
    "HYPER_QWEN4_Q81_EPILOGUE": "MoE act + Q8_1 image in one launch; exact 1.",
    "HYPER_QWEN4_CAPTURE_PROBE": "C-1 capture legality probe; exact 1.",
    "HYPER_QWEN4_PREFILL_CHUNK": "Prompt rows a call reads; 1024 default.",
    "HYPER_QWEN4_GPU_GROUP": "GPU hist shadow; no launch moves.",
    "HYPER_SSM_A_SIGN": "Mamba A sign: normal/flipped.",
    "--attn-requant": "Experimental: requant attention.",
    "--loop-bf16": "Experimental: loop in BF16.",
    "--temperature": FIELD_DOCS["temp"],
    "--top-k": FIELD_DOCS["top_k"],
    "--top-p": FIELD_DOCS["top_p"],
    "--min-p": FIELD_DOCS["min_p"],
}

DOCS: dict[str, str] = {**FIELD_DOCS, **FLAG_DOCS}


# --- the full description table ---------------------------------------
#
# One :class:`FlagDoc` per flag name and per environment name the engine
# reads.  The editor's value picker draws a row from it: what the row does,
# its unit and range, the standard, and where that standard came from.  The
# sentence in ``what`` is the picker's own line; the shorter cell sentence
# lives in ``FLAG_DOCS`` above.  A fact the code does not state is ``PENDING``.


@dataclass(frozen=True)
class FlagDoc:
    """Every fact the value picker shows about one row, as data."""

    what: str
    unit: str = "text"
    minimum: float | None = None
    maximum: float | None = None
    standard: str = "PENDING"
    why: str = "PENDING"
    channel: str = "argv"
    sent: bool | str = "PENDING"
    saved: bool | str = "PENDING"
    choices: dict[str, str] = field(default_factory=dict)


_COMPILED = "the engine's compiled default, as recorded in the flag registry."
_RESOLVED = "the engine resolves this word at run time; no fixed number is compiled."


def _number(value: str) -> bool:
    try:
        float(str(value))
        return True
    except (TypeError, ValueError):
        return False


def _cli(
    what: str,
    *,
    unit: str = "text",
    minimum: float | None = None,
    maximum: float | None = None,
    standard: str = "PENDING",
    why: str = "",
    choices: dict[str, str] | None = None,
) -> FlagDoc:
    """A command-line flag the launcher writes into the run config."""
    return FlagDoc(
        what=what,
        unit=unit,
        minimum=minimum,
        maximum=maximum,
        standard=standard,
        why=why or (_COMPILED if _number(standard) else _RESOLVED),
        channel="argv",
        sent=True,
        saved=True,
        choices=choices or {},
    )


def _settings(what: str, *, standard: str, why: str) -> FlagDoc:
    """A flag whose value comes from the Settings page, not the launcher row."""
    return FlagDoc(
        what=what,
        unit="cpus",
        standard=standard,
        why=why,
        channel="argv",
        sent=True,
        saved=False,
    )


def _run(what: str, *, standard: str, why: str) -> FlagDoc:
    """A flag the run itself writes; the launcher only reads it."""
    return FlagDoc(
        what=what,
        unit="path",
        standard=standard,
        why=why,
        channel="argv",
        sent=True,
        saved="PENDING",
    )


def _test(what: str, *, unit: str = "text", choices: dict[str, str] | None = None) -> FlagDoc:
    """A test-only flag: never passed by a run, never saved."""
    return FlagDoc(
        what=what,
        unit=unit,
        standard="none",
        why="these rows exist for test commands only; a run never writes them.",
        channel="argv",
        sent=False,
        saved=False,
        choices=choices or {},
    )


def _env(
    what: str,
    *,
    unit: str = "switch",
    standard: str = "unset",
    why: str = "unset is the engine's default, so the launcher writes nothing.",
    row_set: bool = False,
    lab_set: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
    choices: dict[str, str] | None = None,
) -> FlagDoc:
    """An environment variable.  A row-set one is saved; the others are not."""
    return FlagDoc(
        what=what,
        unit=unit,
        minimum=minimum,
        maximum=maximum,
        standard=standard,
        why=why,
        channel="env",
        sent=True if (row_set or lab_set) else False,
        saved=True if row_set else False,
        choices=choices or {},
    )


_ON = "the arm runs."
_OFF = "runs its control path."

DOC_ENTRIES: dict[str, FlagDoc] = {
    # CONTEXT
    "--max-context": _cli(
        "Tokens the attention caches hold; a longer context reads and writes "
        "more slowly and uses more VRAM.",
        unit="tokens",
        standard="8192",
    ),
    "--kv": _cli(
        "The K and V cache format; q4_0 is the smallest and fastest, q8_0 "
        "and fp16 keep more precision and cost more VRAM.",
        standard="q4_0",
        why="the tested default; q4_0 is the target format.",
        choices={
            "q4_0": "the default; about 6336 bytes a token on Qwen.",
            "q8_0": "more precision, about twice the KV bytes.",
            "fp16": "full precision, about 3.6 times the q4_0 bytes.",
        },
    ),
    "--kv-whole": _cli(
        "Gives the attention caches the whole context at load; off grows "
        "them as the conversation needs.",
        unit="switch",
        standard="off",
        why="off is the compiled default; whole costs the full cache at load.",
        choices={
            "on": "reserve the whole context's KV at load; no growth later.",
            "off": "grow the KV on demand; less VRAM at load.",
        },
    ),
    "--kv-rotate": _cli(
        "Turns each KV head by an orthonormal Hadamard so q4_0 keeps more of "
        "it; off stores the head as written.",
        unit="switch",
        standard="off",
        choices={
            "on": "rotate the KV heads; q4_0 keeps more precision.",
            "off": "store the heads as written.",
        },
    ),
    # CPU
    "--threads": _cli(
        "CPU threads for the experts that are not in VRAM; more threads can "
        "serve more experts at once and use more CPU.",
        unit="threads",
        standard="auto",
        why="auto fits the thread count to the card and the CPU.",
    ),
    "--cpu-cores": _settings(
        "Keeps the process on whole physical cores, such as 0-7 or 1,3-5.",
        standard="off",
        why="the Settings page owns the value; off puts no affinity mask on.",
    ),
    "--cpu-threads": _settings(
        "Keeps work on the named logical processors, such as 0-11.",
        standard="off",
        why="the Settings page owns the value; off puts no affinity mask on.",
    ),
    # EXPERTS
    "--expert-swaps": _cli(
        "Experts on their way into VRAM while an answer is written; more "
        "swaps overlap more copies and use more VRAM. Blank is the engine "
        "default: every resident slot may be in flight at once.",
        unit="experts",
        standard="",
    ),
    "--ram-experts-mib": _cli(
        "RAM held for the experts outside VRAM; auto keeps the most used.",
        unit="MiB",
        standard="auto",
        why="auto sizes the RAM pool from the card and the model.",
    ),
    "--lock-experts": _cli(
        "Locks the out-of-VRAM experts in RAM so nothing drops them.",
        unit="switch",
        standard="off",
        choices={
            "on": "lock those pages; the OS cannot page them out.",
            "off": "let the OS page them as it sees fit.",
        },
    ),
    "--no-gpu-experts": _cli(
        "Keeps every routed expert on the CPU; VRAM holds only the rest.",
        unit="switch",
        standard="off",
        choices={"on": "compute experts on the CPU.", "off": "compute them on the GPU."},
    ),
    "--expert-profile": _run(
        "Expert use counts: read to choose the cache, written on exit.",
        standard="the pack",
        why="the run config names the profile file; the pack is the default place.",
    ),
    "--vram-reserve-mib": _cli(
        "VRAM left free beside the expert cache; auto follows the card and "
        "keeps 128 MiB at least.",
        unit="MiB",
        standard="auto",
        why="auto follows the card; the registry states 128 MiB at least.",
    ),
    "--vram-pool": _cli(
        "Claims the card's VRAM once at load and moves it between caches.",
        unit="switch",
        standard="off",
        choices={"on": "one pool serves every cache.", "off": "each cache claims its own."},
    ),
    "--layer-split": _cli(
        "Splits the model's layers across CUDA cards, as auto, 20 or 20,30.",
        unit="cards",
        standard="first card",
        why="no split is configured by default, so one card holds the layers.",
    ),
    "--any-node": _cli(
        "Lets the CPU threads run on any NUMA node; off keeps one node.",
        unit="switch",
        standard="off",
        choices={"on": "place threads anywhere.", "off": "keep threads on one node."},
    ),
    # PROMPT
    "--prompt-batch": _cli(
        "Prompt tokens read at a time; each costs about 1.4 MiB of VRAM, and "
        "a bigger batch reads a prompt faster.",
        unit="tokens",
        standard="1024",
    ),
    "--stage-mib": _cli(
        "VRAM the experts outside the cache pass through in one batch.",
        unit="MiB",
        standard="128 / 2048",
        why="128 MiB for an answer's batch, 2048 MiB for a prompt read.",
    ),
    "--stage-ahead": _cli(
        "From N tokens, a batch copies the experts it will need before it "
        "routes; 0 turns the early copy off.",
        unit="tokens",
        standard="1024",
    ),
    "--stage-read-mib": _cli(
        "A prompt read of several batches grows the staging buffer to N MiB.",
        unit="MiB",
        standard="2048",
    ),
    "--phase-swap": _cli(
        "P,D: free VRAM the expert cache gives up for a prompt read and fills "
        "back for the answer; 0,0 keeps the cache still.",
        unit="MiB",
        standard="off",
        why="off is the compiled default; a pair turns the swap on.",
    ),
    "--cpu-share": _cli(
        "Share of those experts the CPU computes meanwhile; 0 keeps every "
        "expert on the GPU.",
        unit="share",
        minimum=0,
        standard="auto",
        why="auto fits the share to the card and the CPU.",
    ),
    # DRAFT
    "--window": _cli(
        "The most tokens that go through the model at once; a longer window "
        "lets a drafter guess further ahead.",
        unit="tokens",
        standard="8",
    ),
    "--draft": _cli(
        "Uses a separate draft head file to guess tokens; off runs no draft.",
        unit="switch",
        standard="off",
        choices={"on": "guess with the draft file.", "off": "no separate draft head."},
    ),
    "--draft-model": _cli(
        "A file of the same model to take the draft block from.",
        unit="path",
        standard="in the model",
        why="no separate draft file is set, so the model's own block is used.",
    ),
    "--mtp": _cli(
        "Uses the model's own MTP block as a drafter; off runs no MTP guess.",
        unit="switch",
        standard="on",
        choices={"on": "guess with the MTP block.", "off": "no MTP block in the loop."},
    ),
    "--mtp-guesses": _cli(
        "Tokens the block guesses each round: auto picks 1 to 7 from the "
        "measured keep rate, a number pins it, 0 is off.",
        unit="tokens",
        minimum=0,
        maximum=7,
        standard="auto",
        why="auto follows the measured keep rate; a number pins the depth.",
    ),
    "--draft-vocab": _cli(
        "The block guesses among the vocabulary's first N ids; 0 uses all.",
        unit="ids",
        minimum=0,
        standard="131072",
    ),
    "--ngram": _cli(
        "Uses the suffix or n-gram lookup drafter; off runs no lookup guess.",
        unit="switch",
        standard="on",
        choices={"on": "guess from the prompt's own repeats.", "off": "no lookup drafter."},
    ),
    "--ngram-guesses": _cli(
        "Tokens the n-gram drafter fills each round: auto picks 1 to 7, a "
        "number pins it, 0 is off.",
        unit="tokens",
        minimum=0,
        maximum=7,
        standard="auto",
        why="auto follows the measured keep rate; a number pins the depth.",
    ),
    "--ngram-match": _cli(
        "Shortest repeat the n-gram drafter trusts; 0 never guesses.",
        unit="tokens",
        minimum=0,
        standard="3",
    ),
    # DECODE
    "--no-graphs": _cli(
        "Launches a token's kernels one by one instead of a CUDA graph; the "
        "graph is faster.",
        unit="switch",
        standard="off",
        choices={"on": "launch kernels separately.", "off": "replay one captured graph."},
    ),
    "--batch": _cli(
        "N answers written together, each with its own state.",
        unit="slots",
        minimum=0,
        standard="0",
    ),
    "--slots": _cli(
        "The same as --batch: N answers written together.",
        unit="slots",
        minimum=0,
        standard="0",
    ),
    "--eos-ids": _cli(
        "Token ids that end a reply.",
        unit="ids",
        standard="the file's",
        why="the tokenizer's own end ids are used unless a list is given.",
    ),
    # CACHE
    "--prompt-cache": _cli(
        "Checkpoints kept of a conversation, about 63 MiB each on Qwen3.6.",
        unit="slots",
        minimum=0,
        standard="6",
    ),
    "--prompt-cache-every": _cli(
        "Saves a checkpoint every N prompt tokens; 0 saves none.",
        unit="tokens",
        minimum=0,
        standard="2048",
    ),
    "--conversation-cache-mib": _cli(
        "RAM held for parked conversations, so several can take turns.",
        unit="MiB",
        minimum=0,
        standard="0",
    ),
    "--conversation-cache-slots": _cli(
        "The most parked conversations at once.",
        unit="slots",
        minimum=0,
        standard="4",
    ),
    "--conversation-cache-min-tokens": _cli(
        "A conversation shorter than this is not parked.",
        unit="tokens",
        minimum=0,
        standard="1024",
    ),
    "--conversation-cache-min-free-mib": _cli(
        "Parks only while this much physical RAM stays free.",
        unit="MiB",
        minimum=0,
        standard="2560",
    ),
    "--pinned-session": _cli(
        "A session file whose conversation stays for the whole run.",
        unit="path",
        standard="none",
        why="no session is pinned unless a file is named.",
    ),
    # TUNING
    "--tail-skip": _cli(
        "Leaves out experts a window ranks at place N+1 or later; results "
        "change and speed can rise.",
        unit="experts",
        minimum=0,
        standard="0",
    ),
    "--skip-weight": _cli(
        "Leaves out experts a window weighs under F of their weight; results "
        "change and speed can rise.",
        unit="share",
        minimum=0,
        standard="0",
    ),
    "--cache-bias": _cli(
        "Adds F to a router score for each expert that is in VRAM; placement "
        "only, results do not change.",
        unit="share",
        standard="0",
    ),
    "--expert-policy": _cli(
        "classic keeps the fixed margin; adaptive learns it from the session; "
        "placement only, the cache never changes a result.",
        standard="classic",
        why="classic is the compiled default and the tested policy.",
        choices={
            "classic": "the fixed admission margin.",
            "adaptive": "learn the margin from the session.",
        },
    ),
    "--expert-stage-mib": _cli(
        "MiB of VRAM for experts the adaptive cache expects next; 0 is off "
        "and adaptive only.",
        unit="MiB",
        minimum=0,
        standard="0",
    ),
    "--expert-adapt-every": _cli(
        "Written tokens between two cache re-rates; 0 keeps 256, and a low "
        "value follows a changing task sooner.",
        unit="tokens",
        minimum=0,
        standard="0",
        why="0 keeps the compiled 256-token re-rate period.",
    ),
    "--expert-hit-target": _cli(
        "The hit rate, in percent, the cache steers toward; 0 is off and "
        "adaptive only.",
        unit="percent",
        minimum=0,
        standard="0",
    ),
    "--expert-half-min": _cli(
        "The shortest half-life in written tokens; 0 keeps 128, adaptive only.",
        unit="tokens",
        minimum=0,
        standard="0",
        why="0 keeps the compiled 128-token floor.",
    ),
    "--expert-half-max": _cli(
        "The longest half-life in written tokens; 0 keeps 4096, adaptive only.",
        unit="tokens",
        minimum=0,
        standard="0",
        why="0 keeps the compiled 4096-token ceiling.",
    ),
    "--expert-half-step": _cli(
        "The most one step may move the half-life, as a share of its value; "
        "0 keeps 0.25, adaptive only.",
        unit="share",
        minimum=0,
        standard="0",
        why="0 keeps the compiled 0.25 step.",
    ),
    "--expert-admit-margin": _cli(
        "A fixed v2 admission margin, 1 or more; 0 derives it from the hit "
        "rate, adaptive only.",
        unit="share",
        minimum=0,
        standard="0",
    ),
    "--expert-margin": _cli(
        "The v1 eviction margin; 0 keeps 1.25, adaptive only.",
        unit="share",
        minimum=0,
        standard="0",
        why="0 keeps the compiled 1.25 margin.",
    ),
    "--expert-stage-min-share": _cli(
        "The percent of the stage budget always usable whatever the "
        "prediction confidence; 0 keeps 25 and needs --expert-stage-mib.",
        unit="percent",
        minimum=0,
        standard="0",
        why="0 keeps the compiled 25 percent floor.",
    ),
    "--expert-admit": _cli(
        "The adaptive cache's admission rule: v1 compares one miss with one "
        "copy, v2 amortizes the copy over measured uses; empty keeps v1.",
        standard="",
        why="empty is the compiled default and selects v1.",
        choices={
            "v1": "one CPU miss against one copy.",
            "v2": "the copy spread over the expert's measured uses.",
        },
    ),
    "--batch-mtp": _cli(
        "With --batch and a draft block, each answer checks its own guess.",
        unit="switch",
        standard="off",
        choices={"on": "check each answer's guess.", "off": "run one answer at a time."},
    ),
    # INKLING
    "--attn-requant": _cli(
        "Requantizes the attention matrices to q5_0, q4_0 or iq4_nl.",
        standard="the file's",
        why="the file's own attention quant is kept unless one is named.",
        choices={
            "q5_0": "5-bit attention weights.",
            "q4_0": "4-bit attention weights.",
            "iq4_nl": "an IQ4 non-linear attention quant.",
        },
    ),
    "--loop-bf16": _cli(
        "The loop controllers' matrices in BF16, not F32; smaller and faster "
        "on the card.",
        unit="switch",
        standard="off",
        choices={"on": "BF16 controller matrices.", "off": "F32 controller matrices."},
    ),
    # QWEN4
    "--ple-cache-mb": _cli(
        "MiB kept in RAM for Qwen4's per-layer embedding row cache; 0 keeps "
        "the engine's default.",
        unit="MiB",
        minimum=0,
        standard="0",
        why="0 keeps the engine's compiled row-cache size.",
    ),
    "--qsa-top": _cli(
        "Qwen4 QSA blocks the indexer selects each layer; 512 is the "
        "selection buffer's maximum and 0 keeps the engine's default.",
        unit="slots",
        minimum=0,
        maximum=512,
        standard="0",
        why="0 keeps the engine's compiled selection width.",
    ),
    "--idx-kv": _cli(
        "Qwen4 QSA indexer cache storage: q4_0 is the default, q8_0 and f16 "
        "cost more VRAM.",
        standard="q4_0",
        choices={
            "q4_0": "the default; the smallest indexer cache.",
            "q8_0": "more precision, more indexer VRAM.",
            "f16": "full precision, the most indexer VRAM.",
        },
    ),
    "--mtp-min-p": _cli(
        "MTP drops a guess whose share of the draft mass is under this.",
        unit="share",
        minimum=0,
        maximum=1,
        standard="0.05",
    ),
    "--mtp-top-p": _cli(
        "MTP takes the draft confidence over this nucleus; a lower value "
        "keeps fewer candidates.",
        unit="share",
        minimum=0,
        maximum=1,
        standard="0.95",
    ),
    "--mtp-temperature": _cli(
        "MTP sharpens a guess; the target sampler is untouched.",
        unit="temperature",
        minimum=0,
        maximum=4,
        standard="0.7",
    ),
    "--mtp-max-depth": _cli(
        "MTP ceiling on draft rows: base 1 to 2, 3 only while acceptance and "
        "decode rate hold on the 2 s clock.",
        unit="slots",
        minimum=1,
        maximum=3,
        standard="3",
    ),
    # SAMPLING
    "--temperature": _cli(
        "Sampling temperature for --tokens; a higher value gives more variety "
        "and less repeatability.",
        unit="temperature",
        standard="greedy",
        why="greedy is the compiled default; no temperature is applied.",
    ),
    "--top-k": _cli(
        "Keeps the N most likely tokens for --tokens; 0 keeps every token.",
        unit="tokens",
        minimum=0,
        standard="0",
    ),
    "--top-p": _cli(
        "Nucleus cut for --tokens: keeps the smallest set whose mass reaches "
        "this share.",
        unit="share",
        standard="1",
    ),
    "--min-p": _cli(
        "Minimum probability for --tokens: a token under this share is dropped.",
        unit="share",
        standard="0",
    ),
    # TEST ONLY
    "--images": _test("With --tokens: the prompt's pictures."),
    "--image-pad": _test(
        "The token whose runs in --tokens are the pictures' places.", unit="ids"
    ),
    "--dump-layers": _test(
        "Prints a checksum of every layer's stages to stderr.",
        unit="switch",
        choices={"on": "print a checksum a layer.", "off": "print no checksum."},
    ),
    "--top-probs": _test(
        "With --tokens: prints the N most likely ids of every step.", unit="tokens"
    ),
    "--follow": _test("With --tokens: writes these tokens in place of the ones picked."),
    "--check-batch": _test(
        "Answers K prompts alone and then together, compared.", unit="tokens"
    ),
    "--seed": _test("Sampling seed for --tokens.", unit="seed"),
    # ENVIRONMENT
    "HYPER_ROUTE_TAIL_SKIP": _env(
        "In place of --tail-skip; 0 turns it off.",
        unit="experts",
        standard="unset",
    ),
    "HYPER_FREEZE_EXPERTS": _env(
        "Holds the expert split still, so a repeat answer is bit for bit.",
        choices={"on": "freeze the split.", "off": "let the split move."},
    ),
    "HYPER_BATCH_MTP": _env(
        "The same as --batch-mtp.",
        choices={"on": "check each answer's guess.", "off": "no batch guess check."},
    ),
    "HYPER_GDN_MMA": _env(
        "Qwen3.6 prefill through chunked GDN MMA; decode is unchanged.",
        standard="1",
        why="the lab sets 1 for this row, so the fast prefill is on.",
        lab_set=True,
        choices={"on": "chunked GDN MMA prefill.", "off": "the plain prefill."},
    ),
    "HYPER_REQUEST_LINES": _env(
        "Also prints the machine-readable request line a tray or a script "
        "parses; the lab reads its own summary without it.",
        choices={"on": "print the request line.", "off": "print the summary only."},
    ),
    "HYPER_HOLD_EXPERTS": _env(
        "0 turns off holding the experts outside VRAM in RAM after the load.",
        unit="switch",
        standard="unset",
    ),
    "HYPER_WARM": _env(
        "The load's page warm: prefetch or twopass; unset reads and touches "
        "each window.",
        unit="text",
        choices={
            "prefetch": "prefetch each window before touching it.",
            "twopass": "read every window twice.",
        },
    ),
    "HYPER_POLICY_STATS": _env(
        "Prints one expert-policy line per request: hit rate, staging, cost "
        "and swaps.",
        choices={"on": "print the line.", "off": "print nothing extra."},
    ),
    "HYPER_CARD_ROUTING": _env(
        "Also reports card-routed experts to the policy; off, only when all "
        "experts are in VRAM.",
        choices={"on": "report card-routed experts.", "off": "hide that count."},
    ),
    "HYPER_EXPERT_CACHE": _env(
        "v2 takes the second-generation cache; unset is the engine's v1 default.",
        standard="unset",
        why="unset is the engine's default, so the launcher writes nothing unless the row picks v2.",
        row_set=True,
        choices={"v2": "the second-generation cache.", "unset": "the v1 cache."},
    ),
    "HYPER_HEATMAP_EVERY": _env(
        "Qwen4 writes the expert heat map every N written tokens during a run; "
        "0 or unset writes it only at unload.",
        unit="tokens",
        minimum=0,
        standard="0",
        why="0 is the engine default; the row writes nothing, so a normal run writes at unload only.",
        row_set=True,
    ),
    "HYPER_EXPERT_ADMIT": _env(
        "Inside v2, admission is an expected-value decision in the engine's "
        "measured units; unset keeps the margin.",
        unit="text",
        standard="unset",
    ),
    "HYPER_EXPERT_PREFETCH": _env(
        "Inside v2, predicted copies go through a fixed pool of pinned "
        "buffers, each with its own copy stream.",
        choices={"on": "use the pinned prefetch pool.", "off": "copy without the pool."},
    ),
    "HYPER_EXPERT_PREFETCH_SLOTS": _env(
        "The prefetch pool's size; the default is 4 and the most is 8.",
        unit="slots",
        minimum=1,
        maximum=8,
        standard="unset",
        why="unset keeps the compiled 4-slot pool.",
    ),
    "HYPER_SPEC_FIXED": _env(
        "Makes every speculative decision independent of measured time: "
        "every guess the window allows is taken, for a repeatable answer.",
        choices={"on": "take every allowed guess.", "off": "decide on measured time."},
    ),
    "HYPER_QWEN4_PLE": _env(
        "Qwen4's per-layer embedding table; off runs block 1 without it as an "
        "A/B rollback.",
        standard="on",
        why="on is the engine's compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "use the PLE table.", "off": "run block 1 without it."},
    ),
    "HYPER_QWEN4_QSA": _env(
        "Qwen4's QSA indexer: 0 off, 1 sparse above 2048 tokens, 2 mask at "
        "any length, 3 mask with dense selection.",
        unit="mode",
        minimum=0,
        maximum=3,
        standard="1",
        why="1 is the compiled default; the row writes the chosen mode.",
        row_set=True,
        choices={
            "0": "the indexer is off.",
            "1": "sparse above 2048 tokens.",
            "2": "mask at any length.",
            "3": "mask kernel with dense selection.",
        },
    ),
    "HYPER_QWEN4_TAIL_FUSE": _env(
        "Qwen4's layer tail write-back and the next block's grouped norm in "
        "one launch.",
        standard="auto",
        why="auto keeps the compiled arm; 0 runs its control.",
        choices={"on": "fuse the two launches.", "off": "run them separately."},
    ),
    "HYPER_QWEN4_HC_FUSED": _env(
        "Qwen4's fused hyper-connection read; 0 restores the five separate "
        "calls.",
        standard="auto",
        why="auto keeps the compiled arm; 0 runs the five-call control.",
        choices={"on": "one fused read.", "off": "five separate calls."},
    ),
    "HYPER_QWEN4_SELECT_CAPTURE": _env(
        "Qwen4's one-CTA-per-row selector inside a captured graph.",
        standard="auto",
        why="auto keeps the compiled arm; 0 runs the control.",
        choices={"on": "capture the selector.", "off": "leave it outside the graph."},
    ),
    "HYPER_QWEN4_HEAD_TILE": _env(
        "Qwen4's layer head, one output row a block.",
        standard="auto",
        why="auto keeps the compiled arm; 0 runs the control.",
        choices={"on": "one row a block.", "off": "the control tiling."},
    ),
    "HYPER_QWEN4_ADAPT_WINDOW": _env(
        "Live draft gear; 0 restores the fixed window.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "adapt the draft window.", "off": "keep a fixed window."},
    ),
    "HYPER_QWEN4_DOORBELL": _env(
        "Router doorbell: removes 40 host waits a token; 0 restores the old "
        "sync.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "remove the 40 waits.", "off": "the old per-step sync."},
    ),
    "HYPER_QWEN4_SEL_ASYNC": _env(
        "Selection doorbell: removes the 11 QSA host waits; a miss falls back.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "remove the 11 waits.", "off": "wait after each selection."},
    ),
    "HYPER_QWEN4_CPU_POST": _env(
        "Posts CPU experts at the router and joins them at moe_add.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "post early, join at moe_add.", "off": "run them in place."},
    ),
    "HYPER_QWEN4_CACHE_DECAY": _env(
        "Learns expert placement during generation with a 32-token half-life.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "decay the learned placement.", "off": "keep it fixed."},
    ),
    "HYPER_QWEN4_HEAD_SUBSET": _env(
        "The draft head scores only the candidate rows, capped at 64.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "score the candidate rows only.", "off": "score every row."},
    ),
    "HYPER_QWEN4_PLE_SPLIT": _env(
        "PLE issue/collect split; the gather stays the control arm.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "split issue and collect.", "off": "the gather path."},
    ),
    "HYPER_QWEN4_PLE_LATENCY": _env(
        "Warms PLE rows on the prefault pool; the first chunk keeps gather.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "warm the rows ahead.", "off": "warm nothing ahead."},
    ),
    "HYPER_PLE_RAM": _env(
        "Preloads the read-only PLE mapping into the OS file cache on machines with spare RAM; "
        "pages stay evictable and are never a private or VRAM copy.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "warm the mapping at open.", "off": "stream pages on demand."},
    ),
    "HYPER_QWEN4_KEEPWARM": _env(
        "Keeps VRAM resident while idle so a later request does not re-upload.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "stay resident when idle.", "off": "release on idle."},
    ),
    "HYPER_QWEN4_CACHE_FLOOR": _env(
        "Never shrinks the expert cache below the decode-safe floor of 1536 "
        "slots.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "hold the 1536-slot floor.", "off": "allow a smaller cache."},
    ),
    "HYPER_QWEN4_PHASE_WARM": _env(
        "Keeps the expert cache on a small incremental prompt instead of "
        "swapping it out; 0 restores the per-read swap.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "keep the cache; no swap.", "off": "the per-read swap."},
    ),
    "HYPER_QWEN4_KV_ASYNC": _env(
        "Appends host KV one call later through the ring instead of blocking "
        "the token; 0 takes the blocking append.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "append through the ring.", "off": "the blocking append."},
    ),
    "HYPER_QWEN4_PREFILL_STAGE": _env(
        "Builds the prompt chunk's whole-chunk expert plan once, before its "
        "first copy; 0 asks layer by layer.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={"on": "plan the whole chunk once.", "off": "ask layer by layer."},
    ),
    "HYPER_QWEN4_PREFILL_ROOM": _env(
        "A prefill phase swap and the read's staging lend may take the room "
        "they ask for instead of being capped at the 1536-slot cache floor; "
        "the floor is re-applied when the read ends.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "take the room asked for; re-apply the floor at read end.",
            "off": "cap it at the 1536-slot floor.",
        },
    ),
    "HYPER_QWEN4_CPU_PIPE": _env(
        "The CPU expert sum uses two host buffers, so a GPU copy of one "
        "layer's sum and the next layer's worker writes never touch the same "
        "bytes.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "two buffers; the copy and the writes never share bytes.",
            "off": "keep one buffer.",
        },
    ),
    "HYPER_QWEN4_RING_GUARD": _env(
        "A deferred KV ring row is appended only if it is a kept position of "
        "the live window generation; a stale or unkept row is dropped.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "append only a kept row; drop a stale or unkept one.",
            "off": "restore the unchecked append.",
        },
    ),
    "HYPER_QWEN4_MIXED_ROUTE": _env(
        "A layer with any resident expert routes on the card, dispatches the "
        "resident picks from the card's own slot table, zeroes each miss's "
        "weight there, and hands the host only the misses; the router fence "
        "leaves the step.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "route on the card; the host gets only the misses.",
            "off": "restore the host route and its fence.",
        },
    ),
    "HYPER_QWEN4_DEVICE_ROUTE": _env(
        "A layer whose every routed expert has a VRAM slot keeps its picks and "
        "weights on the card and sums there.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "route, dispatch and sum a full layer on the card.",
            "off": "restore the host route for that layer.",
        },
    ),
    "HYPER_QWEN4_MISS_PROMOTE": _env(
        "A missed expert is asked for at the miss itself instead of at the "
        "next eval's follow, so the copy starts a layer earlier.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask at the miss.",
            "off": "ask at the next eval's follow.",
        },
    ),
    "HYPER_QWEN4_STEP_DRAIN": _env(
        "The step drains once, through events and per-step buffers, instead of "
        "three full stream drains.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "one drain a step.",
            "off": "restore the three full drains.",
        },
    ),
    "HYPER_QWEN4_ATTN_FAST": _env(
        "The split attention's merge plans one CTA a head row instead of two "
        "CTAs for 2,048 outputs, and skips the scratch round trip.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "the fixed merge plan.",
            "off": "keep the two-CTA merge and the scratch round trip.",
        },
    ),
    "HYPER_QWEN4_HOST_PATH": _env(
        "The sampler keeps the k best in one traversal with no heap, instead of "
        "building a heap and popping it.",
        unit="switch",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "one traversal, no heap.",
            "off": "restore the heap of the k best.",
        },
    ),
    "HYPER_QWEN4_CPU_DOWN": _env(
        "A host-served expert's down projection runs the native kernel instead "
        "of ggml-cpu's vec_dot.  It moves the last bits (relative 1e-5), so it "
        "is off by default.",
        unit="switch",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "native down kernel on the host.",
            "off": "keep ggml-cpu's vec_dot.",
        },
    ),
    "HYPER_QWEN4_DRAFT_MAX": _env(
        "Hard ceiling on draft rows; 4 or more is never proposed.",
        unit="slots",
        minimum=1,
        maximum=3,
        standard="3",
        why="3 is the registry's stated default ceiling.",
        row_set=True,
    ),
    # The arms the 2026-12-10 audit added to the registry.  Each default is the
    # row's own, printed by --defaults; none changes a result, only placement,
    # launch shape or instrumentation.  An arm whose engine seam has no
    # pipeline yet names that in its sentence and keeps today's path.
    "HYPER_QWEN4_GR_FAST": _env(
        "Qwen4's MoE routed sum and hyper-connection tail write run a float4 a "
        "channel (GR_FAST); 0 keeps the scalar kernels.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "float4 routed sum and tail write.",
            "off": "the scalar kernels.",
        },
    ),
    "HYPER_QWEN4_PICK_SPLIT": _env(
        "Qwen4 splits a fused pick row's max and tie scan across that row's "
        "blocks and merges the partials in id order; histogram, cut and draw "
        "stay in one block.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "split the max and tie scan across blocks.",
            "off": "keep the one-block pick.",
        },
    ),
    "HYPER_QWEN4_SPEC_COST": _env(
        "Qwen4 prices each verify width by its own measured round time and "
        "drafts on only while a wider window could pay; it chooses which rows "
        "are verified, so no token changes.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "price the verify width by round time.",
            "off": "keep the acceptance-only gear.",
        },
    ),
    "HYPER_QWEN4_HC_MERGE_INJECT": _env(
        "Qwen4 writes the hyper-connection branch with b = 2*sigmoid(raw/4) "
        "from the read's raw gate rows, in the fused write-back; 0 keeps the "
        "stored b.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "form b from the read's raw gate rows.",
            "off": "keep the stored b.",
        },
    ),
    "HYPER_QWEN4_PLE_EARLY_ISSUE": _env(
        "Qwen4 issues a call's PLE rows at the top of the forward, before the "
        "embed and layer 0, in one bounded ahead batch; 0 issues them at "
        "layer 0's head.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "issue the rows at the top of the forward.",
            "off": "issue them at layer 0's head.",
        },
    ),
    "HYPER_QWEN4_PROMPT_EVENT_SYNC": _env(
        "Qwen4 waits the prompt's staging and rows streams on one event "
        "ordered against st_, in place of three whole-stream drains; the "
        "other host drains stay.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "wait the two streams on one event.",
            "off": "keep the whole-stream drains.",
        },
    ),
    "HYPER_QWEN4_GRAPH_SPLIT": _env(
        "Qwen4 asks for a pre-router graph and a post graph with the host's "
        "CPU experts between them; the cut is not cuttable yet, so today's "
        "single capture stays.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask for the split capture.",
            "off": "keep today's single graph.",
        },
    ),
    "HYPER_QWEN4_VERIFY_DEVICE_HITS": _env(
        "Qwen4 asks for a resident expert group's hit plan to be built on the "
        "card; the grouped launches still read the host array, so the plan "
        "stays on the host.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask for the card-side hit plan.",
            "off": "keep the host plan.",
        },
    ),
    # The prefill S2 arms: the rows-path instrument (off, exact word 1) and the
    # prompt-chunk widen (numeric, 1024 to 4096).  Both defaults are the ones
    # --defaults prints with the variable unset.
    "HYPER_QWEN4_ROWS_PATH": _env(
        "Qwen4 prints one line an expert down dispatch of a prompt's routed "
        "rows - the site, the launch's matrices, the rows its activation "
        "covers, its widest expert and the path taken - for the first 64 "
        "dispatches of a process, then one suppress line; it changes no "
        "arithmetic, allocation or launch.",
        unit="switch",
        standard="off",
        why="off is the compiled default; only the exact word 1 arms it.",
        row_set=True,
        choices={
            "on": "print the dispatch line, capped at 64 a process.",
            "off": "print nothing; one cached bool read a dispatch.",
        },
    ),
    "HYPER_QWEN4_ROWS_DOWN": _env(
        "Qwen4 runs the down GEMM over a prompt class's grouped rows, one "
        "expert a grid slice, with each expert's exact row count instead of "
        "the class's padded tile width; it is dead until the rows.cpp switch, "
        "so today's two down launches stay.",
        unit="switch",
        standard="off",
        why="off is the compiled default; only the exact word 1 arms it.",
        row_set=True,
        choices={
            "on": "arm the exact-row rows-down launch.",
            "off": "keep today's two down launches.",
        },
    ),
    "HYPER_QWEN4_Q81_EPILOGUE": _env(
        "Qwen4 runs the routed MoE act and Q8_1 image in one launch: the fused "
        "kernel writes the Q8_1 image directly and h_ is not written. A GELU "
        "layer and a width that is not a multiple of 32 keep today's act + "
        "quantize pair byte for byte, as does an unset variable.",
        unit="switch",
        standard="off",
        why="off is the compiled default; only the exact word 1 arms it.",
        row_set=True,
        choices={
            "on": "run the fused act + Q8_1 epilogue launch.",
            "off": "keep today's act + quantize pair, byte for byte.",
        },
    ),
    "HYPER_QWEN4_CAPTURE_PROBE": _env(
        "Qwen4 arms the C-1 capture legality probe: the seam records a probe "
        "event after the whole pre launch on the same stream and outside any "
        "capture, so a set landed event with an unset probe is the stale pick "
        "the replay would read; a clean probe is one of the default-on criteria.",
        unit="switch",
        standard="off",
        why="off is the compiled default; only the exact word 1 arms it.",
        row_set=True,
        choices={
            "on": "arm the C-1 capture legality probe.",
            "off": "leave the probe off; unset, empty and every other word do.",
        },
    ),
    "HYPER_QWEN4_PREFILL_CHUNK": _env(
        "Qwen4 reads a prompt in N-token calls, N from 1024 to 4096; over "
        "1024 it wins over --prompt-batch and chunk-auto, and a value "
        "outside 1024..4096 is refused by name.",
        unit="tokens",
        minimum=0,
        standard="1024",
        why="1024 is the compiled default; 0 or unset keeps today's chunk.",
        row_set=True,
    ),
    "HYPER_QWEN4_GPU_GROUP": _env(
        "Qwen4 runs the F3 S1 GPU histogram shadow: the card counts the routed "
        "picks beside the host's count_routed_ids() and the two are compared, "
        "with a mismatch counter and one stderr line; observe only, the host "
        "counts still group and no launch moves.",
        unit="switch",
        standard="off",
        why="off is the compiled default; only the exact word 1 arms it.",
        row_set=True,
        choices={
            "on": "count on the card and compare with the host.",
            "off": "no shadow count, no launch.",
        },
    ),
    "HYPER_QWEN4_QSA_MULTI": _env(
        "Qwen4 asks for the long-context decode select and its block score "
        "over several CTAs a query; this build carries the arm and both "
        "pipelines, and an eager call of 1..8 consecutive rows hands its own "
        "positions to the pair at_; the arm is off by default, so today's "
        "one-CTA select stays.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask for the multi-CTA select.",
            "off": "keep the one-CTA select.",
        },
    ),
    "HYPER_QWEN4_BRAIN_STATS": _env(
        "Qwen4 prints one line a request with the conductor's ticks, routed "
        "uses and hits, preloads, evicts and budget; it never plans, so the "
        "answer is unchanged.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "print the conductor line a request.",
            "off": "print nothing extra.",
        },
    ),
    "HYPER_QWEN4_BRAIN_READERS": _env(
        "Qwen4 prices the conductor's copy budget at the pool's own reader "
        "count instead of one; unset keeps the one-reader budget.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "price the budget at the pool's reader count.",
            "off": "price it at one reader.",
        },
    ),
    "HYPER_QWEN4_BRAIN_EVICT_ROOM": _env(
        "Qwen4 reserves the evict block's room inside the tick's cap, so a "
        "full view still emits evictions; unset asks the planner for all of "
        "it.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "reserve the evict room inside the cap.",
            "off": "ask the planner for all of it.",
        },
    ),
    "HYPER_QWEN4_EXPERT_FETCH": _env(
        "Qwen4 admits CPU-served experts to VRAM on the ordinary rules "
        "(ADAPT_FETCH); 0 refuses an expert cheaper to serve than to "
        "copy.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "admit on the ordinary rules.",
            "off": "refuse an expert cheaper to serve than copy.",
        },
    ),
    "HYPER_QWEN4_MOE_PERSISTENT": _env(
        "Qwen4 runs a decode expert group in one persistent launch over a "
        "device queue (gate/up, SwiGLU and down); 0 keeps the slots sequence "
        "launch.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "one persistent launch a group.",
            "off": "the slots sequence launch.",
        },
    ),
    "HYPER_QWEN4_DFLASH2": _env(
        "Qwen4 asks the session draft seam for DFlash2 drafting; slice "
        "1 carries the arm only, so today's block-40 MTP draft still runs.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask for DFlash2 drafting.",
            "off": "keep the block-40 MTP draft.",
        },
    ),
    "HYPER_QWEN4_DMTP": _env(
        "Qwen4 asks the same draft seam for the DMTP block drafter; slice 1 "
        "carries the arm only, so block 40 still drafts.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask for the DMTP block drafter.",
            "off": "keep block 40's draft.",
        },
    ),
    "HYPER_QWEN4_MULTI_SEG_BATCH": _env(
        "Qwen4 asks for one capture and launch over every active --batch "
        "slot's window, each slot its own segment; the segment-aware kernel "
        "is not ported, so today's per-row launches run.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "ask for one capture over every slot.",
            "off": "keep the per-row launches.",
        },
    ),
    "HYPER_QWEN4_PLE_CACHE_ROWS": _env(
        "Qwen4 caps the PLE row cache at N rows, converted at the table's "
        "stride and clamped to the 608 MiB default budget; 0 or unset keeps "
        "--ple-cache-mb.",
        unit="rows",
        minimum=0,
        standard="0",
        why="0 is the registry's default; the row writes nothing and "
        "--ple-cache-mb decides.",
        row_set=True,
    ),
    "HYPER_QWEN4_AUTO_EXPERT_PROFILE": _env(
        "Qwen4 auto-loads the bundled profiles/qwen4exp-40x256.prof when no "
        "--expert-profile is given, at 40 or 41 layers and 256 experts; 0 "
        "keeps the cold start.",
        standard="on",
        why="on is the compiled default; unset loads, an exact 0 keeps the cold start.",
        row_set=True,
        choices={
            "on": "load the bundled profile.",
            "off": "keep the cold start.",
        },
    ),
    "HYPER_QWEN4_KV_SNAPSHOT_PACK": _env(
        "Qwen4 saves conversation rows without the pooled indexer padding "
        "(7,326 against 7,920 B/tok) and expands them back on load; 0 keeps "
        "today's snapshot byte for byte.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "save the unpacked rows.",
            "off": "keep today's snapshot byte for byte.",
        },
    ),
    "HYPER_QWEN4_GDN_AB_UNROLL": _env(
        "Qwen4 runs the GDN a/b loop's unrolled n==2048 body, arithmetic "
        "unchanged; 0 keeps today's runtime loop.",
        standard="on",
        why="on is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "run the unrolled body.",
            "off": "keep the runtime loop.",
        },
    ),
    "HYPER_QWEN4_LIN_PATH": _env(
        "Qwen4 prints one line a dense projection decision (type, shape, "
        "tokens, path) for the first 64 of a process; it changes no "
        "arithmetic and no launch.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "print a line a decision.",
            "off": "print nothing.",
        },
    ),
    "HYPER_QWEN4_BASINKV_GATHER": _env(
        "Qwen4 runs one fused gather a chunk over the host KV tier's claims, "
        "then ring fixups; it needs a page-locked arena, else today's copies "
        "stay.",
        standard="off",
        why="off is the compiled default; the row writes 1 or 0.",
        row_set=True,
        choices={
            "on": "one fused gather a chunk.",
            "off": "keep the per-block copies.",
        },
    ),
    "HYPER_QWEN4_PREFILL_CPU_SHARE": _env(
        "Qwen4 sets the CPU workers a prompt may use, clamped to the machine "
        "and the one pool; 0 keeps the auto count, one a physical core.",
        unit="threads",
        minimum=0,
        standard="32",
        why="32 is the registry's default; the row writes the chosen count.",
        row_set=True,
    ),
    "HYPER_QWEN4_PREFILL_CPU_SHARE_NT": _env(
        "Qwen4 lets the CPU share take only the experts at most N of a "
        "chunk's tokens routed to, cheapest first, chunks up to 6144; 0 or "
        "unset keeps the unbounded share.",
        unit="tokens",
        minimum=0,
        standard="0",
        why="0 is the registry's default; the row writes nothing and the "
        "share stays unbounded.",
        row_set=True,
    ),
    "HYPER_QWEN4_GRAPH_PRUNE": _env(
        "Drops a captured graph exec the row band stops reaching.",
        standard="off",
        why="off is the compiled default; the row is not saved.",
        choices={"on": "prune a dead graph exec.", "off": "keep every captured exec."},
    ),
    "HYPER_QWEN4_GRAPH_LOG": _env(
        "Prints one line a captured graph exec: new, replay or prune.",
        standard="off",
        why="off is the compiled default; the row is not saved.",
        choices={"on": "print a line each exec.", "off": "print nothing."},
    ),
    "HYPER_QWEN4_IDX_TC": _env(
        "Scores the indexer through tensor cores; 0 is the plain-dot control.",
        standard="off",
        why="off is the compiled default; the row is not saved.",
        choices={"on": "score through tensor cores.", "off": "plain dot products."},
    ),
    "HYPER_QWEN4_ACTIVATION": _env(
        "Builds the activation signature the brain reads; 0 is the control.",
        standard="on",
        why="on is the compiled default; the row is not saved.",
        choices={"on": "build the signature.", "off": "skip it."},
    ),
    "HYPER_QWEN4_MTP_QSA": _env(
        "The MTP drafter's row selects through QSA; 0 keeps it dense.",
        standard="on",
        why="on is the compiled default; the row is not saved.",
        choices={"on": "select the drafter's rows.", "off": "score every row."},
    ),
    "HYPER_QWEN4_IDX_ROTATE": _env(
        "Rotates the indexer keys by Hadamard for q4_0; 0 is the control.",
        standard="on",
        why="on is the compiled default; the row is not saved.",
        choices={"on": "rotate the indexer keys.", "off": "keep them as written."},
    ),
    "HYPER_QWEN4_IDX_TIER": _env(
        "Raw indexer keys in the host tier; 0 keeps them in VRAM.",
        standard="auto",
        why="auto keeps the compiled choice; 0 forces the VRAM tier.",
        choices={"on": "keep the raw keys in host RAM.", "off": "keep them in VRAM."},
    ),
    "HYPER_AUTOTUNE_EXPERTS": _env(
        "Sizes the expert cache from the probe; 0 is the pre-autotune sizing, "
        "which keeps the KV in VRAM.",
        standard="on",
        why="on is the compiled default; 0 runs the old sizing.",
        row_set=True,
        choices={"on": "size the cache from the probe.", "off": "keep the old sizing."},
    ),
    "HYPER_PLE_WARM_ROWS": _env(
        "PLE rows filled only by the compute gather.",
        standard="auto",
        why="auto keeps the compiled arm; the row is not saved.",
        choices={"on": "fill rows from the gather only.", "off": "use the warm path."},
    ),
    "HYPER_EXPERT_OVERLAP": _env(
        "Overlaps an expert's copy with the CPU serve of another.",
        standard="on",
        why="on is the compiled default; the row is not saved.",
        choices={"on": "overlap copy and serve.", "off": "run them in turn."},
    ),
    "HYPER_EXPERT_LAYER_COMPLETE": _env(
        "Admits a whole layer or none of it, so no shrink takes a piece.",
        standard="off",
        why="off is the compiled default; the row is not saved.",
        choices={"on": "admit whole layers only.", "off": "admit part of a layer."},
    ),
    "HYPER_KV_HOST": _env(
        "Lets the solver keep the KV in the host tier; 0 forces the "
        "VRAM-only KV.",
        standard="auto",
        why="auto keeps the compiled choice; 0 forces VRAM.",
        row_set=True,
        choices={"on": "allow a host-tier KV.", "off": "force the KV into VRAM."},
    ),
    "HYPER_BRAIN": _env(
        "The conductor drives the expert predictor; it needs --ram-experts-mib "
        "above 0.",
        standard="on",
        why="on is the compiled default (owner order 2026-12-10, a main feature); "
        "off disarms it. The row is not saved.",
        row_set=True,
        choices={"on": "let the conductor drive the predictor.", "off": "no conductor."},
    ),
    "HYPER_SCHEDULE": _env(
        "The transfer scheduler times each layer's moves and reorders them.",
        standard="off",
        why="off is the compiled default; the row is not saved.",
        row_set=True,
        choices={"on": "time and reorder the moves.", "off": "keep the move order."},
    ),
    "HYPER_SSM_A_SIGN": _env(
        "Qwen3.6 Mamba A sign, normal or flipped, when the file's sign "
        "disagrees with the arch's convention.",
        unit="text",
        standard="unset",
        row_set=True,
        why="unset leaves the file's own sign.",
        choices={
            "normal": "the arch's own sign convention.",
            "flipped": "the opposite sign, for a file that disagrees.",
        },
    ),
}

#: The rows added for the picker round.  A key outside the two registries is
#: allowed only when it is named here, so a typo cannot invent a row.
NEW_KEYS: tuple[str, ...] = (
    "--mtp-min-p",
    "--mtp-top-p",
    "--mtp-temperature",
    "--mtp-max-depth",
    "HYPER_QWEN4_DOORBELL",
    "HYPER_QWEN4_SEL_ASYNC",
    "HYPER_QWEN4_CPU_POST",
    "HYPER_QWEN4_CACHE_DECAY",
    "HYPER_QWEN4_HEAD_SUBSET",
    "HYPER_QWEN4_PLE_SPLIT",
    "HYPER_QWEN4_PLE_LATENCY",
    "HYPER_QWEN4_KEEPWARM",
    "HYPER_QWEN4_CACHE_FLOOR",
    "HYPER_QWEN4_ADAPT_WINDOW",
    "HYPER_QWEN4_DRAFT_MAX",
)


def entry(name: str) -> FlagDoc:
    """The full entry for one row, never None so the picker cannot crash."""
    found = DOC_ENTRIES.get(str(name or ""))
    if found is not None:
        return found
    return FlagDoc(what=DOCS.get(str(name or ""), "PENDING"))


def has_entry(name: str) -> bool:
    """Whether the table holds a real entry for this name."""
    return str(name or "") in DOC_ENTRIES


def _lookup(name: str, key: str) -> str:
    """The documented sentence for a field key first, then a flag name."""
    for candidate in (key, name):
        text = DOCS.get(str(candidate or "")) if candidate else ""
        if text:
            return text
    return ""


def describe(name: str, key: str = "") -> str:
    """One sentence for a flag or field, never an empty string."""
    text = _lookup(name, key)
    if text:
        return text
    label = str(name or key or "this setting").strip()
    return f"{label} changes how the model runs and uses the engine default."


def is_documented(name: str, key: str = "") -> bool:
    """Whether ``describe`` returns a specific sentence, not the fallback."""
    return bool(_lookup(name, key))


__all__ = [
    "DOCS",
    "MAX_DOC_CHARS",
    "FIELD_DOCS",
    "FLAG_DOCS",
    "DOC_ENTRIES",
    "FlagDoc",
    "NEW_KEYS",
    "describe",
    "entry",
    "has_entry",
    "is_documented",
]
