# Benchmark runtime: aider's polyglot image (Python 3.11, C++, Go, Java, JS,
# Rust toolchains) plus the LiveCodeBench and EvalPlus harnesses.
#
# setup.sh passes the pinned values from versions.env; the defaults below
# only keep a bare `docker build` well formed.
ARG AIDER_IMAGE=aider-benchmark:v0.86.2
FROM ${AIDER_IMAGE}

ARG DATASETS_VERSION
ARG OPENAI_VERSION
ARG PEBBLE_VERSION
ARG ANTHROPIC_VERSION
ARG EVALPLUS_VERSION
ARG JINJA2_VERSION
ARG LCB_DATASET_REVISION
ENV LCB_DATASET_REVISION=${LCB_DATASET_REVISION}

# The harnesses get their own environment. Aider pins numpy 1.x and its own
# huggingface_hub, while datasets needs a newer pyarrow and hub, so sharing
# aider's system site-packages would break one side or the other.
#
# LiveCodeBench declares vllm and torch as dependencies for local inference.
# Only its API prompts and evaluator are used here, so it is installed without
# them and its runtime needs are listed explicitly.
ENV BENCH_VENV=/opt/bench-venv
COPY lcb /opt/lcb
RUN python3 -m venv "$BENCH_VENV" \
 && uv pip install --python "$BENCH_VENV/bin/python" --no-cache-dir --no-deps -e /opt/lcb \
 && uv pip install --python "$BENCH_VENV/bin/python" --no-cache-dir \
      "datasets==${DATASETS_VERSION}" \
      "openai==${OPENAI_VERSION}" \
      "pebble==${PEBBLE_VERSION}" \
      "anthropic==${ANTHROPIC_VERSION}" \
      "evalplus==${EVALPLUS_VERSION}" \
      "jinja2==${JINJA2_VERSION}"

COPY cookibits_bench /opt/cookibits_bench/cookibits_bench
ENV PYTHONPATH=/opt/cookibits_bench
