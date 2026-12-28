#!/usr/bin/env bash
# Runs inside a GPU container: guessing ahead, LoRA and 4-bit weights, next to vLLM where it applies.
#   features_job.sh [quote] [lora] [int4] [awq] [gptq] [mtp] [eagle] [split]     SERVERS="ours vllm" (default) or "sglang"
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD
M=/tmp/models BASE=DeepSeek-R1-Distill-Qwen-1.5B BIG=DeepSeek-R1-Distill-Qwen-7B AWQ=Qwen2.5-1.5B-Instruct-AWQ
OURS="python3 -m duplex_infer.server --port 8100 --kv-memory-gb 8"
VLLM="vllm serve --port 8100 --max-model-len 8192 --gpu-memory-utilization 0.85 --max-num-seqs 128"

SGLANG="python3 -m sglang.launch_server --port 8100 --context-length 8192 --mem-fraction-static 0.85 --max-running-requests 128 --model-path"

run() {  # name, model dir, server command, then benchmarks from stdin
  local name=$1 dir=$2; shift 2
  [[ " ${SERVERS:-ours vllm} " == *" ${name%%-*} "* ]] || return
  "$@" >/tmp/$name.log 2>&1 & local pid=$!
  until python3 -c "import urllib.request as u;u.urlopen('http://127.0.0.1:8100/health',timeout=2)" 2>/dev/null; do
    kill -0 $pid 2>/dev/null || { echo "FAILED to start $name"; grep -v "^INFO" /tmp/$name.log | head -60; tail -25 /tmp/$name.log; return; }
    sleep 1
  done
  while read -r args; do python3 bench/bench.py $args --name $name --url http://127.0.0.1:8100 --model-dir $dir 2>&1 | tail -12
    # guesses made and accepted so far
    curl -s http://127.0.0.1:8100/metrics | grep -E 'guessed|confirmed|draft_tokens_total|accepted_tokens_total' | grep -v '^#' | xargs echo COUNT
  done
  kill $pid; wait $pid 2>/dev/null; sleep 5
}

want=" ${*:-quote lora int4 awq gptq mtp eagle split} "
if [[ $want == *" quote "* ]]; then
  python3 bench/fetch.py $BASE $M/$BASE real
  D=$M/$BASE Q="quote --concurrency 1 16 64"
  run ours $D $OURS $D <<<"$Q"
  run ours-guessing $D $OURS $D --speculative 8 <<<"$Q
half --concurrency 1 64"
  run vllm-guessing $D $VLLM $D --speculative-config '{"method":"ngram","num_speculative_tokens":8,"prompt_lookup_max":3,"prompt_lookup_min":3}' <<<"$Q
half --concurrency 1 64"
  run sglang-guessing $D $SGLANG $D --speculative-algorithm NGRAM --speculative-num-draft-tokens 8 <<<"$Q
half --concurrency 1 64"
fi
if [[ $want == *" lora "* ]]; then
  D=$M/random-$BASE; python3 bench/fetch.py $BASE $D random
  python3 - $D /tmp/adapter <<'P'
import json, os, sys, torch
from safetensors.torch import save_file
c, out = json.load(open(sys.argv[1] + "/config.json")), sys.argv[2]
h, m, kv = c["hidden_size"], c["intermediate_size"], c["num_key_value_heads"] * c["hidden_size"] // c["num_attention_heads"]
shape = {"self_attn.q_proj": (h, h), "self_attn.k_proj": (h, kv), "self_attn.v_proj": (h, kv), "self_attn.o_proj": (h, h),
         "mlp.gate_proj": (h, m), "mlp.up_proj": (h, m), "mlp.down_proj": (m, h)}
t = {}
for i in range(c["num_hidden_layers"]):
    for n, (a, b) in shape.items():
        k = f"base_model.model.model.layers.{i}.{n}.lora_"
        t[k + "A.weight"], t[k + "B.weight"] = torch.randn(16, a) * 0.01, torch.randn(b, 16) * 0.01
os.makedirs(out, exist_ok=True)
save_file(t, out + "/adapter_model.safetensors")
json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 16, "lora_alpha": 16, "bias": "none",
           "target_modules": [n.split(".")[1] for n in shape]}, open(out + "/adapter_config.json", "w"))
P
  H="half --model a --concurrency 1 16 64"
  run ours-lora $D $OURS $D --random-weights --lora a=/tmp/adapter --lora b=/tmp/adapter <<<"$H"
  run vllm-lora $D $VLLM $D --load-format dummy --enable-lora --max-loras 2 --max-lora-rank 16 --lora-modules a=/tmp/adapter b=/tmp/adapter <<<"$H"
  run sglang-lora $D $SGLANG $D --load-format dummy --enable-lora --lora-paths a=/tmp/adapter b=/tmp/adapter <<<"${H/--model a/--model $D:a}"
fi
if [[ $want == *" int4 "* ]]; then
  D=$M/random-$BIG; python3 bench/fetch.py $BIG $D random
  run ours-bf16 $D $OURS $D --random-weights <<<"half"
  run ours-int4 $D $OURS $D --random-weights --quantize <<<"half"
fi
for kind in awq gptq; do
  [[ $want == *" $kind "* ]] || continue
  model=$AWQ; [ $kind = awq ] || model=${AWQ/AWQ/GPTQ-Int4}
  D=$M/$model; python3 bench/fetch.py Qwen/$model $D real
  run ours-$kind $D $OURS $D <<<"sample
half"
  run ours-$kind-kept $D $OURS $D --keep-unpacked <<<"sample
half"
  run vllm-$kind $D $VLLM $D <<<"sample
half"
  run sglang-$kind $D $SGLANG $D <<<"sample
half"
done
if [[ $want == *" mtp "* ]]; then
  D=$M/MiMo-7B-RL; python3 bench/fetch.py XiaomiMiMo/MiMo-7B-RL $D real
  A="ask --concurrency 1
ask --concurrency 16
ask --concurrency 64"
  run ours $D $OURS $D <<<"$A"
  run ours-mtp $D $OURS $D --speculative 8 <<<"$A
quote --concurrency 1 16 64"
  run vllm-mtp $D $VLLM $D --trust-remote-code --speculative-config '{"method":"mtp","num_speculative_tokens":1}' <<<"$A
quote --concurrency 1 16 64"
  run sglang $D $SGLANG $D --trust-remote-code <<<"$A"
  run sglang-mtp $D $SGLANG $D --trust-remote-code --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 <<<"$A"
fi
if [[ $want == *" eagle "* ]]; then
  D=$M/Qwen3-8B; python3 bench/fetch.py Qwen/Qwen3-8B $D real; python3 bench/fetch.py AngelSlim/Qwen3-8B_eagle3 $D-eagle draft
  A="ask --concurrency 1
ask --concurrency 16
ask --concurrency 64"
  run ours $D $OURS $D <<<"$A"
  run ours-eagle $D $OURS $D --draft-model $D-eagle --speculative 3 <<<"$A"
  run vllm-eagle $D $VLLM $D --speculative-config '{"method":"eagle3","model":"'$D-eagle'","num_speculative_tokens":3}' <<<"$A"
  run sglang $D $SGLANG $D <<<"$A"
  run sglang-eagle $D $SGLANG $D --speculative-algorithm EAGLE3 --speculative-draft-model-path $D-eagle \
    --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 <<<"$A"
fi
if [[ $want == *" split "* ]]; then  # needs two GPUs; up to four for all
  D=$M/random-$BIG; python3 bench/fetch.py $BIG $D random
  for o in "" "--prefill-gpu" "--prefill-gpu 2" "--tensor-parallel 2" "--tensor-parallel 2 --prefill-gpu" "--tensor-parallel 2 --prefill-gpu --prefill-size 1" "--prefill-gpu --prefill-size 2" "--tensor-parallel 4"; do
    need=2; case $o in "--prefill-gpu 2") need=3;; "--prefill-gpu --prefill-size 2" | *" --prefill-size 1") need=3;; *" 2 --p"* | *" 4") need=4;; esac
    [ $(nvidia-smi -L | wc -l) -lt $need ] && continue
    run ours"${o// /-}" $D $OURS $D --random-weights $o <<<"half
half --input 2048 --concurrency 16 64
duplex --native"
  done
fi
echo JOB_DONE
