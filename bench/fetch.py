"""Fetch a checkpoint from ModelScope. Usage: fetch.py <[org/]name> <dir> <random|same|real|draft|voice>

"random" fetches no weights. "same" writes random ones to disk, for a fair comparison of mixtures of
experts: servers that each make up their own do not spread tokens over equally many experts."""
import json
import os
import sys
import time
import urllib.request

import torch

name, out, weights = sys.argv[1:]
BASE = f"https://www.modelscope.cn/models/{name if '/' in name else 'deepseek-ai/' + name}/resolve/master/"
os.makedirs(out, exist_ok=True)
ready = os.path.join(out, f".{weights}")
if os.path.exists(ready):
    sys.exit()


def get(file, optional=False):
    """Resumable download. A chunk is kept only if the server says it starts where we left off."""
    path = os.path.join(out, file)
    for attempt in range(60):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        headers = {"User-Agent": "curl/8", **({"Range": f"bytes={have}-"} if have else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + file, headers=headers), timeout=30) as r:
                span = r.headers.get("Content-Range")  # "bytes first-last/total"
                start = int(span.split()[1].split("-")[0]) if span else 0
                total = int(span.rsplit("/")[-1]) if span else int(r.headers.get("Content-Length") or -1)
                if start not in (0, have):
                    raise OSError(f"asked for byte {have}, got {span}")
                with open(path, "ab" if start else "wb") as f:
                    while chunk := r.read(1 << 16):
                        f.write(chunk)
            if total in (-1, os.path.getsize(path)):
                if file.endswith(".json"):
                    with open(path, encoding="utf-8") as f:
                        json.load(f)
                return True
        except urllib.error.HTTPError as e:
            if e.code == 404 and optional:
                return False
            print(file, e, flush=True)
            if e.code == 416:  # nothing left to send: complete, unless it does not parse
                if not file.endswith(".json"):
                    return True
                os.remove(path)
        except ValueError as e:
            print(file, "is corrupt, starting over:", e, flush=True)
            os.remove(path)
        except OSError as e:
            print(file, repr(e)[:120], flush=True)
        time.sleep(min(2 * attempt, 20))
    sys.exit(f"giving up on {file}")


if weights == "voice":  # Moshi: no two releases name their files alike
    api = BASE.replace("/models/", "/api/v1/models/").replace("resolve/master/", "repo/files?Revision=master")
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "curl/8"}), timeout=30) as r:
        names = [f["Path"] for f in json.load(r)["Data"]["Files"]]
    for f in names:
        if "/" not in f and (f.endswith((".safetensors", ".model")) or f == "config.json"):
            get(f)
    open(ready, "w").close()
    sys.exit()
get("config.json")
for f in ("tokenizer.json", "tokenizer_config.json"):
    get(f, optional=weights == "draft")
get("generation_config.json", optional=True)
if "auto_map" in json.load(open(os.path.join(out, "config.json"))):  # code that other servers want to run
    kind = json.load(open(os.path.join(out, "config.json")))["model_type"]
    for f in (f"configuration_{kind}.py", f"modeling_{kind}.py"):
        get(f, optional=True)
if weights in ("real", "draft"):
    if get("model.safetensors.index.json", optional=True):
        index = json.load(open(os.path.join(out, "model.safetensors.index.json")))
        for f in sorted(set(index["weight_map"].values())):
            get(f)
    elif not get("model.safetensors", optional=True):
        get("pytorch_model.bin")
elif weights == "same":
    from safetensors.torch import save_file

    from duplex_infer.model import RandomWeights, read_config

    if os.environ.get("LAYERS"):
        c = json.load(open(os.path.join(out, "config.json")))
        c |= {"num_hidden_layers": int(os.environ["LAYERS"]), "num_nextn_predict_layers": 0}
        c.pop("quantization_config", None)
        json.dump(c, open(os.path.join(out, "config.json"), "w"))
    c = read_config(out)
    r, made, index = c.raw, RandomWeights(c), {}

    def save(file, names):
        tensors = {n: made.get(n) for n in names}
        tensors = {n: t.to(torch.float32 if n.endswith("bias") else torch.bfloat16).clone() for n, t in tensors.items() if t is not None}
        save_file(tensors, os.path.join(out, file), {"format": "pt"})
        index.update(dict.fromkeys(tensors, file))

    save("rest.safetensors", ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"])
    for i in range(c.num_layers):
        p, projections = f"model.layers.{i}.", [f"{x}_proj.weight" for x in ("gate", "up", "down")]
        names = [p + "input_layernorm.weight", p + "post_attention_layernorm.weight"]
        attention = ["o_proj"] + (["kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj"] if c.mla else ["q_proj", "k_proj", "v_proj"])
        attention += ["q_a_proj", "q_a_layernorm", "q_b_proj"] if c.mla and r.get("q_lora_rank") else ["q_proj"] if c.mla else []
        names += [f"{p}self_attn.{x}.weight" for x in attention]
        if c.model_type == "qwen2":
            names += [f"{p}self_attn.{x}_proj.bias" for x in "qkv"]
        if c.is_moe(i):
            names += [p + "mlp.gate.weight"] + [p + "mlp.gate.e_score_correction_bias"] * (c.model_type == "deepseek_v3")
            names += [f"{p}mlp.{e}.{x}" for e in ["shared_experts"] + [f"experts.{j}" for j in range(r["n_routed_experts"])]
                      for x in projections]
        else:
            names += [f"{p}mlp.{x}" for x in projections]
        save(f"layer-{i}.safetensors", names)
    json.dump({"metadata": {}, "weight_map": index}, open(os.path.join(out, "model.safetensors.index.json"), "w"))
open(ready, "w").close()
