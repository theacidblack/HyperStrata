# Example launchers

One-click Windows launchers for Qwen3.6-35B-A3B. Each launcher starts the server on
`127.0.0.1:8080` and opens the page.

The launchers hold no absolute path. They find the engine and the tokenizer at run time,
next to this folder. You set one line, the model file, and nothing else.

## Before you start

- Run the PolyStrata setup once. It installs the engine and the tokenizer pack.
- Download a Qwen3.6 GGUF model file.
- For pictures, download the matching `mmproj` file as well.

## How to use a launcher

1. Open the launcher you want in Notepad.
2. Change the `MODEL` line to the full path of your model file.
3. Save the file.
4. Double-click the launcher.

The server is ready when the window shows `ready:` and the page opens.

For a launcher with `Vision` in its name:

1. Change the `MMPROJ` line to the matching `mmproj` file.
2. Change the `MODEL` line to the model file.

Close the server window to stop the server and the engine.

## The launchers

| launcher | context | pictures |
| --- | --- | --- |
| `Run-Qwen3.6-131K.bat` | 131072 tokens | no |
| `Run-Qwen3.6-262K.bat` | 262144 tokens | no |
| `Run-Qwen3.6-131K-Vision.bat` | 131072 tokens | yes |
| `Run-Qwen3.6-262K-Vision.bat` | 262144 tokens | yes |

Start with 131K. Use 262K only when your prompts need it: the cache is larger and the
card holds fewer experts.

## What the launcher does

1. Finds the engine next to this folder.
2. Finds the tokenizer pack the setup made for this model.
3. Writes a run config in the temp folder.
4. Checks port 8080.
5. Starts the server and opens the page.

The run config is written at every start. Do not edit it: edit `settings\template.json`
only when you change the engine arguments for all launchers.

## If the launcher stops

| message | what to do |
| --- | --- |
| `set the MODEL line` | The model line still holds the placeholder text. Set it. |
| `missing model file` | The path in the `MODEL` line is wrong. |
| `no strata-poly engine found` | Run the setup, or build the engine. |
| `no tokenizer folder found` | Run the setup for this model, or set the `TOKENIZER` line. |
| `the run config was not written` | Read the PowerShell message in the window. |

## The tokenizer line

The launcher looks for a pack whose name starts with `qwen36-ud`, then any `qwen36` pack,
then any pack. It prints the folder it picked.

When you have several different models installed, set the `TOKENIZER` line yourself to
your model's tokenizer folder. The wrong tokenizer gives broken reply text.

## One server at a time

Port 8080 holds one server. A launcher that finds a stale entry cleans it. A launcher that
finds a loaded model opens the page instead of starting a second server.
