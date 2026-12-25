#!/usr/bin/env bash
# Runs inside a GPU container: benchmarks DuplexInfer, then the vLLM or SGLang found in the
# image, on the same GPU, one server at a time.
#   WEIGHTS=random (default)  all servers use random weights; only config and tokenizer are fetched
#   TP=2                      tensor parallelism, for all servers
#   WEIGHTS=same              random weights too, but the same ones for all; see fetch.py
#   LAYERS=6                  with "same", only that many layers of a model too large for the GPUs
#   ARGS=--quantize           more options for duplex-infer
#   SGLANG_ARGS=              and for SGLang
#   How the first requests fare is printed as NAME-cold; the real runs come after it
#   SERVERS="sglang"          only these of duplex-infer, vllm and sglang
#   WEIGHTS=real              downloads the checkpoint and also prints sample answers
set -u
cd "$(dirname "$0")/.."
MODEL=${1:-DeepSeek-R1-Distill-Qwen-1.5B}
WEIGHTS=${WEIGHTS:-random} TP=${TP:-1} SERVERS=${SERVERS:-duplex-infer vllm sglang}
wanted() { [[ " $SERVERS " == *" $1 "* ]]; }
DIR=/tmp/models/$MODEL
export PYTHONPATH=$PWD PIP_ROOT_USER_ACTION=ignore
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
PY=$(command -v python3 || command -v python)
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
$PY -c "import aiohttp, safetensors, tokenizers as t; assert hasattr(t.Tokenizer, 'token_to_id')" 2>/dev/null \
  || $PY -m pip install -q 'tokenizers<1' aiohttp safetensors 2>&1 | grep -i error
$PY bench/fetch.py "$MODEL" "$DIR" "$WEIGHTS" || exit 1
echo "RESULT ready after ${SECONDS}s"

serve() {  # name port command...
  NAME=$1 PORT=$2; shift 2
  "$@" >/tmp/$NAME.log 2>&1 & SERVER=$!
  for _ in $(seq 600); do
    $PY -c "import urllib.request as u;u.urlopen('http://127.0.0.1:$PORT/health',timeout=2)" 2>/dev/null && return 0
    kill -0 $SERVER 2>/dev/null || break
    sleep 1
  done
  echo "FAILED to start $NAME"; tail -40 /tmp/$NAME.log; return 1
}
bench() { $PY bench/bench.py "$@" --name $NAME --url http://127.0.0.1:$PORT --model-dir "$DIR" 2>&1 | tail -15; }
suite() {
  [ "$WEIGHTS" = real ] && { bench sample; bench sample --temperature 0.6 --top-p 0.95; }
  # Some servers compile or allocate during the first batches of a size, so other prompts go first.
  local name=$NAME; NAME=$name-cold; bench half --seed 1000; NAME=$name
  bench half; bench duplex "$@"
  NAME=$NAME-sampled; bench half --temperature 0.6 --top-p 0.95 --concurrency 64
}
stop() { kill $SERVER; wait $SERVER 2>/dev/null; sleep 5; }

OURS= THEIRS=
[ "$WEIGHTS" = random ] && OURS=--random-weights THEIRS="--load-format dummy"
if wanted duplex-infer && serve duplex-infer 8100 $PY -m duplex_infer.server "$DIR" --kv-memory-gb "${KV_GB:-8}" --tensor-parallel $TP $OURS ${ARGS:-}; then
  suite --native
  grep -iE "error|Traceback" -A15 /tmp/duplex-infer.log | head -40
  stop
fi
if wanted vllm && $PY -c "import vllm; print('RESULT vllm', vllm.__version__)" 2>/dev/null; then
  serve vllm 8200 vllm serve "$DIR" --port 8200 --max-model-len 8192 --gpu-memory-utilization 0.85 \
    --max-num-seqs 128 --tensor-parallel-size $TP $THEIRS && { suite; NAME=vllm-warm; bench duplex --warm; stop; }
fi
if wanted sglang && $PY -c "import sglang; print('RESULT sglang', sglang.__version__)" 2>/dev/null; then
  serve sglang 8300 $PY -m sglang.launch_server --model-path "$DIR" --port 8300 --context-length 8192 \
    --mem-fraction-static 0.85 --max-running-requests 128 --tp-size $TP $THEIRS ${SGLANG_ARGS:-} \
    && { suite; NAME=sglang-warm; bench duplex --warm; stop; }
fi
for s in $SERVERS; do
  # The default list means "whatever the image has"; a chosen one has to be there.
  [ "$SERVERS" = "duplex-infer vllm sglang" ] || [ -e /tmp/$s.log ] || { echo "FAILED: $s is not installed"; exit 1; }
done
echo JOB_DONE
