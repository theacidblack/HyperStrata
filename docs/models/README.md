# Model pages

One page per family. A page is a dossier: what the model is, what it can do, how it scores, what
it is good and bad at, and what to know before tuning or extending its engine. It is not a run
guide; the run instructions are the last section.

Every factual line carries its source: the GGUF field, a repo path, or a model card URL with the
date read. Benchmarks are quoted, never invented, and always marked "as published". Anything we
have not measured ourselves is not presented as our result.

## The sections, in this order

1. **Identity** - family, GGUF arch string, file naming, shard count, total size, quant variants
   seen, release date, publisher, licence, parameter count, active parameter count.
2. **Architecture** - total blocks, per-layer type and count, attention shape (heads, KV heads,
   head width), expert count and routing, hidden width, FFN width, norm type, rope and its
   sections, activation, and any block that is not a normal trunk layer.
3. **Features** - vision (in the file, in an mmproj, or absent), MTP (yes or no, and whether our
   engine has it), tool calling, reasoning efforts and their names, modalities, max context.
4. **Tokenizer and template** - vocabulary size, declared pre-tokenizer, the markers the template
   uses, and the traps (a merge rule, an effort name).
5. **Benchmarks** - published scores with the source and the date, in a table, plus a line saying
   what was not reproduced here. If no reliable published set exists, say so.
6. **What it is good for** - the tasks it fits, the tasks it does not, and the hardware regime it
   needs. Plain words, no marketing.
7. **Tuning** - the knobs that matter for this family and why, with the values we ship and the
   ones that are known dead ends.
8. **Engine development notes** - the unit file, the traits that would silently break a copy of
   another arch, the tests that pin them, and the parts not implemented.
9. **Status** - PROVEN / PENDING / REFUSED, measured numbers only.
10. **Run it** - the lab path and the preset.

## Two things called ngram

Two different things share the name. Keep them apart on every page.

- **Repeat lookup** is an engine decode trick. It matches the text being generated against recent
  text and proposes the tokens that came after. Flags: `--ngram-match` (older name `--lookup`),
  `--ngram-guesses` and `--window`. It loads no weights, and it cannot make a wrong answer because
  every proposal is checked.
- **PLE n-gram table** is model weights inside the Qwen4 file: 160,003,584 rows of bigram and
  trigram hashed per-layer embeddings, 16 rows a token, 10.73 GiB, streamed from NVMe. It is part
  of the model. Missing it makes the model worse; no lookup flag reads it or changes it.

## The four families

| page | family | arch string |
| --- | --- | --- |
| `qwen36.md` | Qwen3.6 35B-A3B and its distills, including Cyber-Tiel | `qwen35moe`, alias `clover_moe`; distill alias `tiel36` |
| `flint.md` | Flint 40B-A2.5B | `flint` |
| `inkling2.md` | Inkling-2-Mini | `inkling2` |
| `qwen4.md` | Qwen4 35B-A3B | `qwen4exp` |

There are four arches, not one page per model file. A distill of a family gets its section inside
that family's page, because it shares the arch unit; `tiel.md` is such a page and belongs to
Qwen3.6.

A new arch gets a page before it gets a launcher row.
