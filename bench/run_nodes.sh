#!/usr/bin/env bash
# Like run.sh, but runs bench/node.py on several machines. Usage: run_nodes.sh <job-name> <nodes> <arguments of node.py>
# torchrun only starts scripts that are in the image, so Python's own timeit.py runs the command.
set -eu
cd "$(dirname "$0")/.."
CODE=$(COPYFILE_DISABLE=1 tar cJ --options xz:compression-level=9 --no-xattrs --no-mac-metadata --exclude __pycache__ duplex_infer bench | base64 | tr -d '\n')
JOB=$1 NODES=$2; shift 2
RUN="mkdir -p /tmp/dx && cd /tmp/dx && echo $CODE | base64 -d | python3 -c \"import sys, tarfile; tarfile.open(fileobj=sys.stdin.buffer, mode=chr(114) + chr(124) + chr(120) + chr(122)).extractall()\" && exec python3 bench/node.py $*"
salty run --launcher torchrun --nodes "$NODES" -a "${ACCEL:-NVIDIA-A800-SXM4-80GB:1}" --cpu 16 --memory "${MEM:-100Gi}" \
  --name "$JOB" "${IMAGE:-vllm/vllm-openai:v0.35.0}" -- "${TIMEIT:-/usr/lib/python3.14/timeit.py}" -n 1 -r 1 \
  "import os, subprocess; int(os.environ['LOCAL_RANK']) or subprocess.run(['bash', '-c', '''$RUN'''], check=True)"
