#!/usr/bin/env bash
# Run one benchmark step in the bench container.
#
#   bench/run.sh livecodebench generate <run> [args]   network on, requests to the gateway
#   bench/run.sh livecodebench evaluate <run> [args]   network off, runs generated code
#   bench/run.sh livecodebench extend <run> [args]     continue answers cut off by the context
#   bench/run.sh evalplus generate <run> --dataset humaneval|mbpp --profile instruct|thinking|thinking-medium|thinking-low
#   bench/run.sh evalplus evaluate <run>
#   bench/run.sh aider <run> [threads [aider args]]     aider polyglot, diff format, 2 tries
#   bench/run.sh aider-stats <run>
#
# Raw output goes to $COOKIBITS_BENCH_ROOT/runs/<run>. Rerunning the same
# command resumes: finished requests are kept, failed ones are retried.

set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/versions.env"
. "$HERE/bench.env"
ROOT=$COOKIBITS_BENCH_ROOT

usage() { sed -n '3,13p' "$0" >&2; exit 2; }
[ $# -ge 2 ] || usage

# Generated programs run inside these containers, so both are memory capped,
# and grading containers have no network.
common=(
    --rm --memory=12g --memory-swap=12g
    -v "$ROOT:/data"
    -e HF_HOME=/data/cache/hf
    -e XDG_CACHE_HOME=/data/cache
)
# Containers that run as the invoking user get a writable home under the
# bench root. Aider's container keeps root's home: rustup, cargo and the
# other toolchains are configured there.
as_user=(--user "$(id -u):$(id -g)" -e HOME=/data/home)
with_gateway=(
    --network host
    -v "$COOKIBITS_BENCH_KEY_FILE:/run/bench.key:ro"
    -e COOKIBITS_BENCH_KEY_FILE=/run/bench.key
    -e COOKIBITS_BENCH_URL="$COOKIBITS_BENCH_URL"
    -e COOKIBITS_BENCH_MODEL="$COOKIBITS_BENCH_MODEL"
    -e COOKIBITS_BENCH_CONCURRENCY="$COOKIBITS_BENCH_CONCURRENCY"
    -e COOKIBITS_BENCH_CONTEXT="$COOKIBITS_BENCH_CONTEXT"
)
if [ -n "${COOKIBITS_BENCH_CHAT_TEMPLATE:-}" ]; then
    with_gateway+=(
        -v "$COOKIBITS_BENCH_CHAT_TEMPLATE:/run/chat_template.jinja:ro"
        -e COOKIBITS_BENCH_CHAT_TEMPLATE=/run/chat_template.jinja
    )
fi
isolated=(--network none -e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1)

mkdir -p "$ROOT/home" "$ROOT/cache" "$ROOT/runs"

python_suite() {
    local module=$1 command=$2 run=$3; shift 3
    local net
    case $command in
        generate|extend) net=("${with_gateway[@]}") ;;
        evaluate) net=("${isolated[@]}") ;;
        *) usage ;;
    esac
    # LiveCodeBench opens its few-shot files by path relative to its repo root.
    docker run "${common[@]}" "${as_user[@]}" "${net[@]}" --workdir /opt/lcb "$BENCH_IMAGE" \
        /opt/bench-venv/bin/python -m "cookibits_bench.$module" "$command" --run-dir "/data/runs/$run" "$@"
}

# Aider's harness runs as root inside its image (the toolchains live under
# /root), so files it writes are handed back to the invoking user afterwards.
aider_run() {
    local run=$1 threads=${2:-$COOKIBITS_BENCH_CONCURRENCY}
    shift $(( $# < 2 ? $# : 2 ))
    local settings=$ROOT/runs/$run/aider-model-settings.yml
    mkdir -p "$ROOT/runs/$run"
    # Thinking mode with the model card's sampling. Aider prompts carry the
    # exercise files and earlier test output, so half the context goes to them.
    # The benchmark sends non-streaming requests and aider's default client
    # timeout is 600 s, shorter than a long thinking answer under concurrency.
    # Match the 3600 s used by cookibits_bench/client.py and the gateway.
    cat > "$settings" <<EOF
- name: openai/$COOKIBITS_BENCH_MODEL
  edit_format: diff
  use_temperature: 1.0
  extra_params:
    timeout: 3600
    max_tokens: $((COOKIBITS_BENCH_CONTEXT / 2))
    top_p: 0.95
    presence_penalty: 0.0
    extra_body:
      top_k: 20
      min_p: 0.0
      chat_template_kwargs:
        enable_thinking: true${COOKIBITS_BENCH_REASONING_EFFORT:+
        reasoning_effort: $COOKIBITS_BENCH_REASONING_EFFORT}
EOF
    trap 'docker run --rm -v "$ROOT/aider:/benchmarks" "$BENCH_IMAGE" chown -R "$(id -u):$(id -g)" /benchmarks' EXIT
    docker run "${common[@]}" "${with_gateway[@]}" \
        -v "$ROOT/aider:/benchmarks" \
        -e AIDER_DOCKER=1 -e AIDER_BENCHMARK_DIR=/benchmarks \
        -e OPENAI_API_BASE="$COOKIBITS_BENCH_URL" \
        "$BENCH_IMAGE" sh -c 'OPENAI_API_KEY=$(cat /run/bench.key) exec ./benchmark/benchmark.py "$@"' aider \
        "$run" --model "openai/$COOKIBITS_BENCH_MODEL" --edit-format diff \
        --read-model-settings "/data/runs/$run/aider-model-settings.yml" \
        --exercises-dir polyglot-benchmark --tries 2 \
        --threads "$threads" "$([ -n "$(ls -d "$ROOT"/aider/*--"$run" 2>/dev/null)" ] && echo --cont || echo --new)" "$@"
}

# Runs as root like aider_run: the harness reads its own git commit, and git
# refuses the root-owned /aider checkout for any other user. It only reads
# results and prints to stdout, so nothing needs handing back.
aider_stats() {
    local run=$1 dir
    dir=$(ls -d "$ROOT"/aider/*--"$run" | head -1)
    docker run "${common[@]}" --network none -v "$ROOT/aider:/benchmarks:ro" \
        -e AIDER_BENCHMARK_DIR=/benchmarks "$BENCH_IMAGE" \
        ./benchmark/benchmark.py --stats "/benchmarks/$(basename "$dir")" \
        | tee "$ROOT/runs/$run/aider-stats.txt"
}

case $1 in
    livecodebench|evalplus)
        [ $# -ge 3 ] || usage
        module=$1; [ "$module" = evalplus ] && module=evalplus_suite
        shift; python_suite "$module" "$@" ;;
    aider) shift; aider_run "$@" ;;
    aider-stats) aider_stats "$2" ;;
    *) usage ;;
esac
