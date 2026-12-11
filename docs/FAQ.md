# FAQ

Short answers to the questions new users ask most often. Each answer links to
the page that owns the detail.

## Will it run on my PC?

Very likely, if you have an NVIDIA card (compute capability 6.0 or newer),
8 GB of VRAM, and 32 GB of RAM — that combination is what the engine was
built for. With 16 GB of RAM it still runs, just more slowly. No NVIDIA card,
or a Mac: unfortunately not; the engine is CUDA-only and says so up front.
Which cards are proven so far is listed honestly in
[GPU_LANES.md](GPU_LANES.md) (RTX 30 has a recorded run today; the rest are
being measured).

## GPU or CPU? What if my card is too small?

There is no CPU-only engine. The engine runs on the card or it stops with a
sentence naming why; it does not fall back to the CPU quietly. A 35B-class
model does not fit in 8 GB of VRAM, so experts stream between RAM and VRAM
during inference. That is slower than a large card. It is also the design:
the 8 GB card is the target machine, not a minimum.

## Which file do I download? What is a quant?

One GGUF file (15–25 GB) from Unsloth on Hugging Face; start with the Q4_K_M
file in the [README table](../README.md#models). Think of a quant as
compression, like MP3 bitrate for a model: Q4_K_M is the sweet spot most
people land on, and bigger files (Q8) sound a touch better while taking
more room. If a file arrives split (`-00001-of-00002.gguf` …), put every
part in one folder — the launcher uses part 1 and finds the rest.

## Do I need the mmproj file?

Only for pictures. Text models run without it; the launcher is then text-only.
Flint has no picture path at all. MTP/draft heads come inside the model file
for Qwen3.6 and Cyber-Tiel — no separate file needed.

## Why is the context 131072, and what does it cost?

The shipped setting is 131072 tokens with a q4_0 KV cache (~6.3 KB per token).
Context is memory: at 128K the cache is a large share of the working set, which
is why the target PC is 32 GB RAM, not 16. Changing context down is possible
by hand but not the tested shape; see [ENGINE.md](ENGINE.md).

## It was fast, then slowed down after minutes. Broken?

Almost always heat or battery, not a broken engine. Laptops throttle under
sustained load, and Windows cuts GPU power on battery plans (even loading a
model can take several times longer unplugged). Plug in, keep the vents
clear, and judge the speed after the machine has warmed up for a few
minutes. If it is fast cold and slow two minutes later on AC power with a
cool chassis, save the log lines and send them in — see
[SUPPORT.md](SUPPORT.md). That is a real bug report, and we want it.

## The engine stopped at start

Four refusals, each one sentence with both numbers printed:

- **Card newer than the build** — rebuild for your lane, or set
  `HYPER_ALLOW_PTX_JIT=1` to accept fallback paths with a warning.
- **Driver older than the build** — update the NVIDIA driver.
- **Card is not a lane** — rebuild for the card's own lane
  ([GPU_LANES.md](GPU_LANES.md)).
- **Not enough free VRAM** — close other GPU apps, or pick a smaller quant.

The lab also warns before starting when the model is larger than your RAM.

## How long does the first build take? Is the lab stuck?

The first build is a full compile on every core (about 20 minutes on the
reference rig, less with the compiler cache warm); later builds are
incremental — seconds when nothing changed. The first lab start also makes a
~210 MB Python environment and can look frozen for a few minutes; it prints
nothing while working. If the Build screen ever says BUILDING after the log
ends, that is a bug — report it with `hyper-lab\logs\build.log` attached.

## Do I need internet?

Once: Python packages on first lab start, and the model download itself.
After that, everything is local. Source builds fetch one pinned llama.cpp
archive at configure time.

## Will an update break my setup?

Updates resolve your saved launchers against the new engine: your flags are
never silently changed — missing core flags are added at new defaults
(logged), flags the engine no longer lists are dropped (logged), and your
model/context/sampling stay untouched. Up to three engine builds are kept, so
going back is one pick. What changed is listed per engine in its `UPDATES.md`
and on the Versions screen.

## Port 8080 is busy

One server at a time. Stop the running model with `x` in the lab, or close the
old server window; the port frees within about a minute.

## Can my other programs use it?

Yes: `http://127.0.0.1:8080/v1` speaks the OpenAI and Anthropic APIs. Any
client can name the loaded model, another installed launcher, or `any` — the
loaded model answers. The model does not switch per request unless
`switch_on_request` is set in the server config; the lab never sets it.

## Where do I report a problem?

[SUPPORT.md](SUPPORT.md) names the diagnostics to include: the engine log
line for the run, `hyper-lab\logs\build.log` for a build failure, and the
exact refusal sentence if the engine stopped at start.
