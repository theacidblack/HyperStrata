# experimental-speed-projection (not used by this fork)

This folder came from upstream PolyStrata. It holds a 480 KB control vector for
Qwen3.8-Flash-Next and the settings its authors selected.

**This fork does not use it.** The engine `hyper` does not load a control vector and does not take
the `--experimental-speed-projection` flag. The lab does not pass the flag. No supported model on
[the model list](../../docs/MODELS.md) uses this file.

The file is kept because it came from upstream. Do not add it to a launcher.

## What the upstream feature did

The upstream engine removed one direction from the residual stream after layers 4 to 44. The
package describes the vector as a refusal-direction projection: the model declined far fewer
requests on its test set. Removing refusals removes a safety behaviour, so the output is the
user's responsibility. It also moved the model's predictions slightly on ordinary text.

## Licence

The vector was made from Qwen3.8-Flash-Next activations, so the Qwen Community License 1.0 of that
model applies to it. It was made for the original Qwen3.8-Flash-Next, not for another model.
