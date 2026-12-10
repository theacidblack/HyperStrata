# Install it on Linux, step by step

This page is for Ubuntu 24.04 on x86-64 with one NVIDIA card. The lab, the screens and the keys are
the same as on Windows; the commands, the CUDA package and the paths differ. The Windows page is
[INSTALL.md](INSTALL.md).

The short path is [QUICKSTART.md](QUICKSTART.md). This page is the same path with every package and
download named.

## Get and update HyperStrata

The one path is in [INSTALL.md](INSTALL.md#get-and-update-hyperstrata); this is the same path on
Linux. Download the `cuda12` or `cuda13` bundle for your card, unzip it into a folder you own, then
run `./hyper_lab.sh` (once: `chmod +x hyper_lab.sh`). A prebuilt bundle needs only the NVIDIA driver
and `python3` with `python3-venv`: no CUDA toolkit and no compiler. Bundles are not signed yet, so no
public bundle is published today; until one is, build from source with
`sudo apt install build-essential cmake ninja-build python3 python3-venv`, then press `B` in the lab.
Update from Settings > Update (source and rebuild, or source and ready engine), or drop a `.zip` on
the Build page. Stop the model with `X` first: a running engine holds `build/hyper`.

## What the PC needs

| item | what you need |
| --- | --- |
| system | Linux, x86-64; the steps below name Ubuntu 24.04 |
| card | NVIDIA, compute 6.0 or newer (lanes `60`, `61` and `70` need CUDA 12.x and are PENDING) |
| driver | the distribution driver package, or the NVIDIA driver |
| CUDA toolkit | version by card; the one table is [GPU_LANES.md](GPU_LANES.md) |
| C++ toolchain | `build-essential` (GCC) |
| CMake | 3.24 or newer |
| Ninja | `ninja-build`, always on Linux |
| Python | `python3` and `python3-venv`, 3.11 or newer |
| disk | 10 GB for the build, plus about 25 GB for a model |
| network | once, for the pinned source archive and the pinned Python packages |

aarch64 is refused. Lane 121 (GB10) is REFUSED: custom kernels are needed for this card, and they do
not exist. Use an x86-64 host.

## Where the code comes from

The tree that holds the lab is the development branch, `dev`. The public repository's default
branch is `main`, and its Download ZIP gives an older program with no `hyper_lab.sh` and no
`launcher/`. Bundles are not signed yet, so until the development branch is published the source
tree on `dev` is the only public download of the program this page describes. A collaborator with
access checks out `dev`.

A shallow clone is enough: the build fetches one pinned source archive, and nothing in the lab reads
git history. Keep the tree in a folder you own, not in a system path. The lab writes data beside the
tree and builds inside it. A release bundle needs no clone at all, only the unzip in the section
above.

## Step 1. Install the NVIDIA driver

Use the distribution tool:

```sh
sudo ubuntu-drivers autoinstall
sudo reboot
```

Or open **Software & Updates**, **Additional Drivers**, choose the NVIDIA driver, and apply it.

Check:

```sh
nvidia-smi
```

The command prints the card and the driver version. If it is not found, the driver is not
installed.

## Step 2. Install the CUDA toolkit

The version depends on the card. The one table is [GPU_LANES.md](GPU_LANES.md): lanes `60`, `61`
and `70` need CUDA 12.x, lanes `75` to `90` take 12.x or 13.x, and lanes `100` and up need CUDA
13.0 or newer.

The recipe below installs CUDA 13.0 from the NVIDIA apt repo, the same one the project's Linux CI
uses. Change the version in the last two lines for a CUDA 12 lane.

```sh
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y --no-install-recommends cuda-toolkit-13-0
```

Then put the toolkit on PATH for this shell and the ones that follow:

```sh
export PATH=/usr/local/cuda-13.0/bin:$PATH
```

Add that line to your shell profile if you build by hand. The lab scans `/usr/local/cuda-*` and
`CUDA_PATH`; it does not look in `/usr/bin`. A distro `nvidia-cuda-toolkit` package therefore is
not seen by the lab, even when `nvcc --version` works in your shell. Use the NVIDIA repo.

Check:

```sh
nvcc --version
```

## Step 3. Install the build packages

```sh
sudo apt install build-essential cmake ninja-build python3 python3-venv
```

Check:

```sh
cmake --version
ninja --version
python3 --version
```

CMake must be 3.24 or newer, and Python 3.11 or newer. `python3-venv` is a separate package on
Ubuntu; without it the first `./hyper_lab.sh` stops and prints the same command.

The lab also pins `cmake` and `ninja` inside its private Python environment. The apt packages are
still the ones the lab finds first, so install them.

## Step 4. Get the tree

Check out branch `dev` and put the tree in a folder you own, for example `$HOME/HyperStrata`. The
lab writes its data in a folder named `hyper-lab` beside the tree, and both folders need write
rights. Keep the tree out of a system path and out of a read-only mount: the build writes
`build-hyper*` inside the tree.

## Step 5. First run

```sh
chmod +x hyper_lab.sh
./hyper_lab.sh
```

The `chmod` is only needed when a copy lost the executable bit.

The first run creates a private Python environment before the lab window appears. It is about
210 MB, in `hyper-lab/venv` beside the tree. It installs about 35 pinned
packages, so it needs network once and usually takes a few minutes. The console prints nothing
while it works. Later starts skip this step. To force a clean package install later, delete that
folder and start the lab again.

The first screen is a short checklist with its own keys: `B` opens Build and starts a build, `e`
opens Build without starting, `s` opens Setup, `t` creates a second Python under `hyper-lab`, and
`esc` closes. `Enter` closes the card without doing anything. The normal path does not need `t`.

## Step 6. Build the engine

1. Go to the Build page. The facts line shows the card, the lane and `nvcc`.
2. Press `B` to build. The log fills with configure and build lines.
3. When it ends, the row says the engine is installed. The engine is `build/hyper`.

The first build downloads one pinned llama.cpp archive, about 36 MB, then compiles the whole engine
for your card. Later builds reuse what they can. To build by hand instead, see
[BUILD.md](BUILD.md) section 5.

The lab builds for the card it finds. The engine start line names the lane; a mismatch stops with
one sentence. The lab's Build facts line is the other place to confirm the lane.

## Step 7. Add a model folder

The engine ships with no model. A model is one GGUF file, 15 to 25 GB. The tested files and their
download links are in [MODELS.md](MODELS.md). Put the file, or the parts of a split file, in a
folder of your own, for example `/models`.

1. `Tab` to Models.
2. Press `o` to open Setup.
3. Press `a` to add a folder, `t` to type a path, or `b` to browse.
4. `Enter` scans it. Files the engine cannot run are counted as skipped.
5. `s` saves. Press `o` again to add a second folder.

## Step 8. Run it and talk to it

`Tab` to Launchers, choose the model, press `Enter`. The first start writes the tokenizer pack and
takes a little longer. When the model is ready, the Server page opens by itself.

- Press `o` on the Server page. The chat page opens in your browser.
- Or type `http://127.0.0.1:8080/` in any browser.
- Any OpenAI or Anthropic client uses the same server at `http://127.0.0.1:8080/v1`.

The shipped context setting is 131072 tokens. The longest session recorded on the reference machine
reached 71,274 tokens; a full 128K run is unproven, and every 128K cell in [BENCH.md](BENCH.md) is
PENDING.

## Step 9. Stop

- `X` stops the model. It asks first.
- `Q` quits the lab. It asks, and it stops the model the lab started.
- Closing the terminal without `Q` can leave a server on port 8080. Stop it with `X` first.

## Where your files are

| what | where |
| --- | --- |
| the program | the folder that holds `hyper_lab.sh` |
| the engine | `build/hyper` inside that folder |
| the build folders | `build-hyper*` inside that folder |
| your models | the folder you chose in step 7 |
| the private Python | `hyper-lab/venv`, about 210 MB; `LAB_HOME` moves it |
| logs, run configs, packs, settings, engine backups | `hyper-lab` beside the tree; `LAB_HOME` moves it |
| the optional `hyperlab` command | `~/.local/bin/hyperlab` |

## Linux notes

- The lab's picture encoder is Windows only. The engine builds without it on Linux, and a text
  model works normally.
- One server owns `127.0.0.1:8080`. The lab has no port control, so two lab copies cannot serve at
  the same time.
- The build is native to the PC and to the lane you name. A binary from another machine is not
  portable.
- The lab reads the CPU topology and can pin the engine to cores. The same core picker is in
  Settings, `c`.

## If something goes wrong

| what you see | what it means | what to do |
| --- | --- | --- |
| `python3 -m venv failed` | `python3-venv` is missing | `sudo apt install python3-venv`, then run the lab again |
| `CMake is missing; install CMake 3.24 or newer so the build can configure` or `Ninja is missing; install it ... or use the Visual Studio generator` | they are not on PATH | `sudo apt install cmake ninja-build`, then open the lab again |
| `the distribution has no CUDA toolkit: install cuda-toolkit-13-0 inside <distro>`, or `no installed CUDA toolkit can build arch ...` | the toolkit is not in `/usr/local/cuda-*` or `CUDA_PATH` | install it from the NVIDIA repo, or set `CUDA_PATH` |
| the configure refuses lane 60, 61 or 70 | CUDA 13 has no code for Pascal or Volta | install a CUDA 12.x toolkit |
| the configure refuses lane 100 or higher | the toolkit is older than 13.0 | install CUDA 13.0 or newer |
| `ldd build/hyper` prints `not found` | the runtime library is not beside the binary | copy `libcublas.so*` beside it, or set `LD_LIBRARY_PATH` to the toolkit `lib64` |
| port 8080 is in use | an old server is alive | stop it; the port can stay held for about 60 s |
| the engine stops with `this engine was built for sm_120` or `sm_XX is not a lane this engine builds for` | the bundle or build does not match this card | take the other CUDA major for the card, or rebuild with the card's lane |
| `git pull` refuses with "the clone has uncommitted changes; commit or stash them" | the working tree is dirty | commit or stash the edits, or install the newer source as a `.zip` through Settings > Update |
| an update cannot replace `build/hyper` | the model is still running and holds it | stop the model with `X`, then update again |

## Next

- [QUICKSTART.md](QUICKSTART.md): the one-page path.
- [BUILD.md](BUILD.md): the manual build on Linux and Windows.
- [MODELS.md](MODELS.md): every tested file.
- [MAINTENANCE.md](MAINTENANCE.md): update, move, run two copies, uninstall.
- [SUPPORT.md](SUPPORT.md): where to report a bug.
