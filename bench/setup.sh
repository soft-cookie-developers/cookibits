#!/usr/bin/env bash
# Fetch the pinned harnesses and build the benchmark images.
#
#   bench/setup.sh
#
# Reads bench/versions.env and bench/bench.env. Sources go to
# $COOKIBITS_BENCH_ROOT/src, the polyglot exercises to
# $COOKIBITS_BENCH_ROOT/aider/polyglot-benchmark. Builds two images:
# aider's polyglot image, and the Cookibits bench image on top of it.

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/versions.env"
. "$HERE/bench.env"
ROOT=$COOKIBITS_BENCH_ROOT
SRC=$ROOT/src

# checkout <repo> <ref> <dir>: clone once, then pin to ref.
checkout() {
    local repo=$1 ref=$2 dir=$3
    [ -d "$dir/.git" ] || git clone --quiet "$repo" "$dir"
    git -C "$dir" fetch --quiet --tags origin
    git -C "$dir" -c advice.detachedHead=false checkout --quiet "$ref"
    echo "$(basename "$dir") at $(git -C "$dir" rev-parse --short HEAD)"
}

mkdir -p "$SRC" "$ROOT/aider" "$ROOT/runs" "$ROOT/cache"
checkout "$LCB_REPO" "$LCB_COMMIT" "$SRC/lcb"
checkout "$AIDER_REPO" "$AIDER_TAG" "$SRC/aider"
checkout "$POLYGLOT_REPO" "$POLYGLOT_COMMIT" "$SRC/polyglot"
rm -rf "$ROOT/aider/polyglot-benchmark"
git -C "$SRC/polyglot" archive --prefix=polyglot-benchmark/ HEAD | tar -x -C "$ROOT/aider"

docker build --file "$SRC/aider/benchmark/Dockerfile" --tag "$AIDER_IMAGE" "$SRC/aider"

context=$ROOT/build
rm -rf "$context"
mkdir -p "$context"
cp "$HERE/docker/Dockerfile" "$context/"
cp -r "$HERE/cookibits_bench" "$context/"
git -C "$SRC/lcb" archive --prefix=lcb/ HEAD | tar -x -C "$context"
docker build --tag "$BENCH_IMAGE" \
    --build-arg AIDER_IMAGE="$AIDER_IMAGE" \
    --build-arg DATASETS_VERSION="$DATASETS_VERSION" \
    --build-arg OPENAI_VERSION="$OPENAI_VERSION" \
    --build-arg PEBBLE_VERSION="$PEBBLE_VERSION" \
    --build-arg ANTHROPIC_VERSION="$ANTHROPIC_VERSION" \
    --build-arg EVALPLUS_VERSION="$EVALPLUS_VERSION" \
    --build-arg JINJA2_VERSION="$JINJA2_VERSION" \
    --build-arg LCB_DATASET_REVISION="$LCB_DATASET_REVISION" \
    "$context"

docker image ls --format '{{.Repository}}:{{.Tag}} {{.Size}}' "$AIDER_IMAGE"
docker image ls --format '{{.Repository}}:{{.Tag}} {{.Size}}' "$BENCH_IMAGE"
