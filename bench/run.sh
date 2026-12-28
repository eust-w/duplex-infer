#!/usr/bin/env bash
# Ships the working tree inside the job command (no storage mount) and runs a command there.
# Usage: run.sh <job-name> <shell command>
#   IMAGE  container image          ACCEL  e.g. NVIDIA-A800-SXM4-80GB:2, or none          MEM  e.g. 128Gi
#   CPU    4 are enough for one GPU; take 8 to 16 for several GPUs, checks that compile, or load by many people
#   VOLUME  storage to mount, e.g. personal:/models:/models
# vllm/vllm-openai:v0.35.0 has everything the benchmarks need except SGLang: see install_sglang.sh.
set -eu
cd "$(dirname "$0")/.."
CODE=$(COPYFILE_DISABLE=1 tar cJ --options xz:compression-level=9 --no-xattrs --no-mac-metadata --exclude __pycache__ duplex_infer bench tests | base64 | tr -d '\n')
# A single argument may have 128 KB, so squeeze and split; not every image has the xz program.
UNPACK="import sys, tarfile; tarfile.open(fileobj=sys.stdin.buffer, mode='r|xz').extractall('.')"
submit() { salty run "${IMAGE:-pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel}" --name "$1" \
  $([ "${ACCEL:-}" = none ] || echo "-a ${ACCEL:-NVIDIA-GeForce-RTX-5090:1}") ${VOLUME:+-v "$VOLUME"} --cpu "${CPU:-4}" --memory "${MEM:-32Gi}" -- \
  bash -c "mkdir -p /tmp/dx && cd /tmp/dx && printf %s \"\$@\" | base64 -d | python3 -c \"$UNPACK\" && export PYTHONPATH=/tmp/dx && $2" \
  run "${PIECES[@]}"; }
PIECES=()
for ((i = 0; i < ${#CODE}; i += 120000)); do PIECES+=("${CODE:i:120000}"); done
# An unconfirmed submission is picked up again by repeating the identical command.
for _ in 1 2 3 4; do submit "$@" && exit 0; [ $? = 10 ] || exit 1; sleep 3; done; exit 10
