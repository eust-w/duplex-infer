#!/usr/bin/env bash
# Everything in the main tables of docs/benchmark.md, for one server. Needs two GPUs.
#   SERVERS=sglang bash bench/compare.sh
cd "$(dirname "$0")/.."
bash bench/salty_job.sh
TP=2 bash bench/salty_job.sh DeepSeek-R1-Distill-Qwen-7B
WEIGHTS=real bash bench/salty_job.sh DeepSeek-V2-Lite-Chat
TP=2 WEIGHTS=same LAYERS=6 bash bench/salty_job.sh DeepSeek-V3
[ "$SERVERS" = vllm ] && exit
echo RESULT expert-parallel
export ARGS=--expert-parallel SGLANG_ARGS="--ep-size 2"
TP=2 WEIGHTS=real bash bench/salty_job.sh DeepSeek-V2-Lite-Chat
TP=2 WEIGHTS=same LAYERS=6 bash bench/salty_job.sh DeepSeek-V3
