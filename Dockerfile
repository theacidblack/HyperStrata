# syntax=docker/dockerfile:1
#
# HyperStrata / Strata engine, built natively with CMake on the CUDA devel image.
#
# The engine is compiled during docker build. The image carries the engine binary and
# the Python server; it does not carry a model. A model file, its tokenizer pack and a
# run config are mounted under /data and named on the command line.
#
# Build:
#   docker build -t strata .
#   docker build -t strata --build-arg CUDA_ARCHITECTURES=89 .        # RTX 40 only, faster build
#
# Run (host needs a recent NVIDIA driver and nvidia-container-toolkit):
#   docker run --rm --gpus all \
#     -p 8080:8080 \
#     --ulimit memlock=-1 \
#     -v strata-data:/data \
#     strata python -m serve.server --engine strata --config /data/run.json --port 8080 --host 0.0.0.0
#
# The run config is the same JSON the lab writes (serve/runconfig.py): exe, args, cwd,
# tokenizer, model_name. Point "exe" at /opt/strata/build/hyper, the copy made below.
# Add an API key before exposing the port to a network: --api-key, or STRATA_API_KEY.
#
# Linux pins experts and staging buffers, so the container needs a high memlock limit:
# --ulimit memlock=-1 (or at least the model's pinned size).

FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 LANG=C.UTF-8
ENV PATH="/opt/strata/.venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl libatomic1 libgomp1 \
        python3 python3-venv unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/strata
COPY . .

# docker build has no GPU, so `native` cannot be resolved here: the architectures are
# named explicitly and the runtime picks the matching cubin. CMake refuses anything
# below 75. The first configure downloads the pinned llama.cpp tarball (no git needed).
ARG CUDA_ARCHITECTURES=75;80;86;89;90;100;103;120

RUN cmake -S . -B build-hyper \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON \
        -DGGML_NATIVE=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    && cmake --build build-hyper --target hyper --parallel "$(nproc)"

# The engine beside the tree, at the path a run config points at. The CMake install
# tree (cuBLAS beside hyper, $ORIGIN rpath) is a second option; the image keeps this
# one so the server finds the same layout as a source checkout.
RUN mkdir -p build \
    && cp build-hyper/hyper build/hyper \
    && rm -rf build-hyper

RUN python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --upgrade pip \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt

VOLUME ["/data"]
EXPOSE 8080

# /health is answered before the API key gate. The port opens once the model is
# loaded, so the start period is generous.
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD curl -fs "http://127.0.0.1:${PORT:-8080}/health" || exit 1

# serve/ is a package (serve/__init__.py) and server.py has a __main__, so
# `python -m serve.server` is a supported entry point. The default serves the mock
# engine on the exposed port; a real run passes the line shown at the top of this file.
CMD ["python", "-m", "serve.server", "--port", "8080"]
