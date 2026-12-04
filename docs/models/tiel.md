# Cyber-Tiel Coder 35B-A3B

Back to [MODELS.md](../MODELS.md).

Cyber-Tiel Coder is a community re-quant of an abliterated Ornith-1.5-35B-A3B, which is a
Qwen3.6-family model. It is a fine-tune of that family, not a separate arch: the engine reads it
through `qwen35moe`, in the same unit as Qwen3.6, and the lab selects it with the `tiel36` preset.

Everything about it - the file facts, the header keys, the tensor map, the measured numbers, the
tuning and the traps - lives on the family page:

[Qwen3.6-35B-A3B, section Cyber-Tiel Coder](qwen36.md#cyber-tiel-coder)

This page stays only as a pointer so a link to `tiel.md` still lands somewhere true.
