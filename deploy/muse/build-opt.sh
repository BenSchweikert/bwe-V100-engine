#!/bin/bash
# Builds this tree into <repo>/build with the CUDA 12.8 toolchain image (sm_70, V100).
# Targets: llama-server test-backend-ops llama-bench. The web UI is always embedded: its assets are built once in a
# node container into tools/ui/dist (the toolchain has no npm); scripts/ui-assets.cmake takes dist first.
# Rebuild the UI: rm -rf tools/ui/dist. Toolchain image: docker build -t local/bwe-toolchain:12.8 deploy/muse/toolchain
set -e
SRC=$(cd "$(dirname "$0")/../.." && pwd)
UI=$SRC/tools/ui
if [ ! -f "$UI/dist/index.html" ]; then
  docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -e LLAMA_UI_OUT_DIR=/ui/dist -v $UI:/ui -w /ui node:22-bookworm-slim sh -c \
    "set -e; for i in 1 2 3; do npm ci --no-audit --no-fund --fetch-retries=5 >/tmp/npm.log 2>&1 && break; tail -3 /tmp/npm.log; sleep 10; done; test -d node_modules/.bin; npm run build >/dev/null"
  test -f "$UI/dist/index.html"
fi
docker run --rm --user $(id -u):$(id -g) -v $SRC:/src -w /src local/bwe-toolchain:12.8 bash -c "
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
 -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 -DGGML_NATIVE=OFF -DGGML_CUDA_CUB_3DOT2=ON \
 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined -DLLAMA_CURL=OFF >/dev/null
cmake --build build --target llama-server test-backend-ops llama-bench -j 16 ${*}"
