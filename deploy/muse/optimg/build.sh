#!/bin/bash
# Runtime image from <repo>/build (llama-server + libs) and the Muse draft vocabulary ranking.
# Usage: deploy/muse/optimg/build.sh [tag]   (default local/bwe-v100:muse-opt)
set -e
SRC=$(cd "$(dirname "$0")/../../.." && pwd); cd "$(dirname "$0")"
rm -rf bin; mkdir bin
cp -L $SRC/build/bin/llama-server bin/; cp -P $SRC/build/bin/*.so* bin/
cp ../draft-vocab-muse.txt .
docker build -q -t ${1:-local/bwe-v100:muse-opt} .
rm -rf bin draft-vocab-muse.txt
