# Qwen4 tuning knobs: auto is the default

Every knob below is automatic. Unset means the engine measures this machine (probe), places
every memory class (solver), names the fit (roomy / tight / degraded / refused), and applies
the result itself (autotune). No flag is needed to make this engine fast; a flag exists only to
override the automatic choice, or to run a control arm for an A/B.

Override syntax: `HYPER_X=1` to force on, `HYPER_X=0` to force off, unset = auto.
Anything retired is deleted, not hidden behind a flag that nobody sets.

## Automatic, no arm needed

| what | decided by | evidence line in the log |
| --- | --- | --- |
| VRAM reserve | `net_load::card_reserve_mib`, clamp(total/64, 128, 768) | `net-load fit:` |
| expert pool size | solver + fit | `experts resident N of M (X percent)` |
| prefetch depth | fit's `recommended_prefetch_depth` | same line |
| draft depth | fit's `recommended_guess_depth` | `drafts N of M` |
| batch sizes | balancer | `net-load fit:` |
| KV in VRAM or host | solver; host tier when the placement wants VRAM for experts | `KM host KV tier:` |
| indexer raw tier | solver, above ~262k only | `indexer raw tier:` |
| calibration | cached per device + model hash | `autotune cache: hit/miss` |

## Arms that exist only for an A/B

Each is ON by default once its result is bit-identical or measured; `=0` is the control.

| arm | default | what the control arm does |
| --- | --- | --- |
| `HYPER_QWEN4_SELECT_CAPTURE` | auto (on) | one-CTA-per-row selector inside a captured graph |
| `HYPER_QWEN4_HEAD_TILE` | auto (on) | one output row a block for the layer head |
| `HYPER_QWEN4_HC_FUSED` | auto (on) | five separate hyper-connection calls |
| `HYPER_QWEN4_ADAPT_WINDOW` | auto (on) | a fixed draft window |
| `HYPER_PLE_WARM_ROWS` | auto | rows filled only by the compute gather |
| `HYPER_AUTOTUNE_EXPERTS` | auto (on) | the pre-autotune expert sizing |
| `HYPER_QWEN4_SELECT_CAPTURE` | see above | - |

## Controls that are not performance

| arm | default | meaning |
| --- | --- | --- |
| `HYPER_BRAIN` | off | the conductor drives the predictor |
| `HYPER_QWEN4_ACTIVATION` | on (with the brain) | no signature built, no loop line, no depth seed |
| `HYPER_SCHEDULE` | off | deadline scheduler orders the copies |
| `HYPER_HEATMAP` | on when a profile path exists | `0` is the control arm, changes no byte |
| `HYPER_KV_HOST` | auto via the solver | `0` forces the VRAM-only KV |
| `HYPER_QWEN4_IDX_ROTATE` | on for q4_0 | `0` is the control arm |
| `HYPER_QWEN4_IDX_TIER` | auto | `0` keeps raw indexer keys in VRAM |

## Rules

1. A default is the fast point on the target hardware. A flag never makes the engine fast; it
   overrides a decision that was already made.
2. An arm ships ON only when its result is bit-identical to the control, or when a same-binary
   A/B cleared the 5 percent band. Otherwise it ships OFF and PENDING.
3. A retired arm is deleted in the change that retires it, with its comment and its test.
4. The launcher preset carries no tuning flags. Its `notes` field states that auto is the
   default and names the file a real override goes in.
