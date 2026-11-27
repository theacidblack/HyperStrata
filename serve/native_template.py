"""serve/native_template.py - the model's own Jinja chat template, read from its GGUF.

The tokenizer pack's `chat_template.jinja` is a cache.  The model answers for itself:
`tokenizer.chat_template` in the GGUF metadata is the source, and it wins over the cache.
A pack built before the field was extracted, or copied from another model, cannot change how
a request is rendered.
"""
from __future__ import annotations

import sys
from pathlib import Path


def gguf_chat_template(model_path) -> str | None:
    """`tokenizer.chat_template` from the model's GGUF, or None when the file or field is absent."""
    if not model_path:
        return None
    path = Path(str(model_path))
    if not path.is_file():
        return None
    tools = Path(__file__).resolve().parents[1] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    try:
        from gguf_reader import GGUFFile
        template = GGUFFile(path).metadata.get("tokenizer.chat_template")
    except Exception:
        return None
    return template or None
