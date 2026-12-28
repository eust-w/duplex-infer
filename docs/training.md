# 配合训练：换权重、让出显存

强化学习一边训练一边生成：每训练一步就要把新权重交给推理服务；同一批显卡还要在训练和生成之间轮流使用。这里的接口让服务不重启就能做到。
路径和字段沿用 SGLang，另支持 vLLM 的 `/sleep`、`/wake_up` 和 `/is_sleeping`。

```bash
duplex-infer MODEL --admin-key KEY --enable-sleep
```

这些接口能替换模型，所以必须设置 `--admin-key`（或环境变量 `DUPLEX_ADMIN_KEY`）才存在，请求须带 `Authorization: Bearer KEY`；它与 `--api-key` 是两把不同的钥匙。
经过多副本路由器时，请求会发给每个副本，全部成功才算成功，各自的结果在 `workers` 里；有副本失联时返回 503。路由器自动为各副本错开 `rank_offset`，`world_size` 仍要算上所有副本的卡。

## 换权重

**从磁盘**：

```bash
curl -H "Authorization: Bearer KEY" localhost:8100/update_weights_from_disk -d '{"model_path": "/ckpt/step-100", "weight_version": "step-100"}'
```

**由训练程序直接发送**，不经过磁盘。推理的显卡加入训练程序的通信组，由 0 号广播：

1. `/init_weights_update_group`：`master_address`、`master_port`、`rank_offset`（本服务第一张卡的编号）、`world_size`、`group_name`、`backend`（默认 `nccl`）。训练程序须同时用同样的参数建组；
   建组的函数须是 OpenRLHF、verl、slime 等都带有的那个 `init_process_group`，因为 torch 自己的接口只能建子组。
2. `/update_weights_from_distributed`：`names`、`dtypes`、`shapes`、`group_name`、`weight_version`；请求发出后，训练程序按同样的次序逐个广播完整的张量（不必按卡切分，服务自己切）。可以分多次发。
3. 不再需要时 `/destroy_weights_update_group`。服务单方面退出，不等训练程序；反过来，训练程序用新版 torch 正常退出时可能会等服务，所以请先让服务退出。

两种方式的共同之处：

- 先检查名字、形状和类型，不合适就拒绝，模型不变。检查通过后若中途失败，服务会停下来等一套完整的新权重，不会用新旧混杂的权重回答。
- 正在进行的回答默认不中断，换完后用新权重接着写；`"abort_all_requests": true` 则让它们以 `abort` 结束。双工会话始终保留。
- 旧权重算出的 KV 全部作废，包括主机内存里的，会话随后自动重算。
- 一层的几个张量会合成一个（如各个专家），没收齐时回答先等着，返回的 `message` 里写明还差多少。
- 只换主模型。LoRA、EAGLE-3 草稿模型不变。

推送只支持一台机器上的服务，且预填充的卡（如果有）须与回答的卡同数；其他情况请从磁盘更新。

## 加载和卸载 LoRA

启动时用 `--max-loaded-loras N` 预留位置（包括 `--lora` 给出的），`--max-lora-rank` 是最大的秩，默认 16。

```bash
curl -H "Authorization: Bearer KEY" localhost:8100/load_lora_adapter -d '{"lora_name": "step-100", "lora_path": "/ckpt/lora-100"}'
curl -H "Authorization: Bearer KEY" localhost:8100/unload_lora_adapter -d '{"lora_name": "step-100"}'
```

加载后，请求用 `"model": "step-100"`（`/generate` 用 `lora_path`）选择它。进行中的回答不受影响。要更新一个适配器，换个名字加载，再卸载旧的；还有会话在用时不能卸载。
vLLM 的 `/v1/load_lora_adapter` 和 `/v1/unload_lora_adapter` 也可以用。

## 让出显存

需要 `--enable-sleep`。

| 接口 | 作用 |
|---|---|
| `/release_memory_occupation` | 让出显存。`tags` 可选 `weights`、`kv_cache`，默认两者；权重先存进主机内存，`"discard_weights": true` 则直接丢弃 |
| `/resume_memory_occupation` | 取回，`tags` 同上。丢弃过的权重要重新发一遍才会继续回答 |
| `/sleep?level=1`、`/sleep?level=2`、`/wake_up` | 同上：1 保留权重，2 丢弃 |

期间收到的请求会等着，双工会话仍在，醒来后接着答。CUDA 图记着显存地址，所以让出的只是显存，地址一直占着，醒来不必重新录图。
剩下不让出的是 CUDA 运行时和各种缓冲区。

## 控制生成

| 接口 | 作用 |
|---|---|
| `/pause_generation` | `mode`：`abort`（默认）结束所有回答，`in_place` 原地暂停，`retract` 暂停并放弃 KV |
| `/continue_generation` | 继续 |
| `/abort_request` | `rid` 结束名字以它开头的请求，`abort_all` 结束全部 |
| `/flush_cache` | 清空显存和主机内存里的前缀缓存，磁盘上的保留 |
| `/model_info`、`/is_sleeping` | 当前的 `weight_version`，是否暂停、休眠、在等权重 |

## 采样 `/generate`

SGLang 原生的生成接口，用 `--api-key` 的钥匙。`text` 或 `input_ids`（都可以是一批）、`sampling_params`、`stream`、`rid`、`return_logprob`、`logprob_start_len`、`top_logprobs_num`。
`meta_info` 里有 `output_token_logprobs`、`finish_reason`、`cached_tokens` 和回答结束时的 `weight_version`（中途换过权重的回答由新旧两套写成）。
