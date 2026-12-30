# 从 Python 移植到 Rust

目标是完全替换：最后由一个 Rust 程序提供服务，显卡 kernel 用 CUDA C++ 写，`duplex_infer/` 删除，不需要 Python，也不做 Python 绑定。
端侧引擎 `edge/` 已经是 Rust，不在这里。

## 对照约定

- **单位**：引擎收到的一串操作（打开、编辑、关闭、走一步）、一段对话里的每条消息，以及每个 HTTP 和 WebSocket 请求。
- **必须相同**：每个事件的内容和顺序、贪心解码的 token、错误的种类、每步之后各会话有多少 token 已有 KV、空闲块和缓存块的数量、各项计数。
- **可以不同**：耗时、错误的措辞、帮助文字。
- **怎么量**：`tests/test_rust.py` 把同一串随机操作、对话和文本交给两版，每步都比；`tests/test_rust_server.py` 把同样的请求发给两个服务器，比较响应。移植期间不改行为，发现的问题记在下面，完成后再改。

## 阶段

| | 内容 | 状态 |
|---|---|---|
| 1 | KV 块和前缀缓存、会话编辑、调度、CPU 参考模型（Qwen2、Qwen3、Llama） | 完成 |
| 2 | 单卡显卡后端：CUDA C++ 的注意力和矩阵运算，与 Python 版比速度 | 完成（稠密模型） |
| 3 | 采样、分词、对话格式、`/v1/duplex` 和兼容 OpenAI 的接口 | 完成（结构化输出移到第 5 阶段） |
| 4 | 多卡和多机、MoE、MLA、FP8，直到能跑完整的 671B | 未开始 |
| 5 | 其余：Realtime、工具调用、结构化输出（json、regex、ebnf）、`echo` 带 `logprobs`、从 Hugging Face 下载模型、Moshi、V-JEPA、图像和声音、LoRA、猜测解码、内存和磁盘上的 KV、权重更新、路由 | 未开始 |
| 6 | 用 Rust 重写测试，删除 Python 版 | 未开始 |

显卡后端排在接口前面，因为它风险最大：速度达不到现在的水平，后面的工作就没有意义。

## 对应关系

| Python | Rust |
|---|---|
| `kv.py` 的 `BlockPool`、`chain_hash` | `src/kv.rs` |
| `engine.py` 的 `Engine`、`Edit`、`Session`、`TokenEvent` | `src/engine.rs` |
| `engine.py` 的 `_inputs`、`Flight`，`parallel.py` 的 `Runner` | `src/backend.rs` 的 `Row`、`Backend` |
| `model.py` 的 `ModelConfig`、`rope_frequencies` | `src/config.rs` |
| `model.py` 的 `Checkpoint` | `src/weights.rs` |
| `model.py` 的 `Model`，`ops.py` 的 `TorchOps` | `src/reference.rs` |
| `ops.py` 的 `FlashOps`，`model.py` 的 `StepGraphs` | `src/gpu.rs`、`src/kernels.cu`、`src/cuda.rs` |
| `bench/engine_perf.py` | `src/bench.rs`，即 `duplex-infer bench` |
| `sampling.py` | `src/sampling.rs`，显卡上是 `src/kernels.cu` 的 `adjust`、`tally`、`draw` |
| `conversation.py` 的 `ChatFormat`、`Detokenizer`，`tools.py` 的 `Reasoning` | `src/chat.rs`、`src/template.rs` |
| `conversation.py` 的 `Conversation` | `src/conversation.rs` |
| `engine.py` 的 `EngineLoop`，`server.py` 的 `EngineClient` | `src/service.rs` |
| `completions.py`、`metrics.py`、`server.py` | `src/completions.rs`、`src/metrics.rs`、`src/http.rs`、`src/main.rs` |

`engine.py` 里还没有移植的：结构化输出、适配器、图像、循环层的状态、内存和磁盘上的 KV、预填充专用卡、猜测解码、睡眠和权重更新。

## 显卡后端

- `cuda.rs` 在运行时加载 NVIDIA 驱动、NVRTC 和 cuBLAS，所以编译不需要 CUDA，同一个程序在没有显卡的机器上也能运行。用到显卡时，机器上要有
  驱动和这两个库（CUDA 12 或 13，只试过 13.2）。kernel 的源码在程序里，启动时按模型的尺寸和显卡型号编译。
- 矩阵乘用 cuBLAS，其余 kernel 自己写。为 64 行以内的批次写过矩阵乘，最多只比 cuBLAS 快几个百分点，大一些反而慢，没有保留。
- 注意力为解码和预填充各编译一份：查询少时，四个 warp 分头读同一组查询的键；查询多时，四个 warp 各算 16 个查询，共用读进来的键。
  共享内存里每行比需要的多 16 字节，否则一条指令读的 8 行落在同几个存储体上，长输入的注意力慢一倍多。
- 不超过 256 个 token 的一步补齐到固定的几档，同一档出现第三次时录成 CUDA graph，以后整步一次发射。
- 头的尺寸须是 32 的倍数，隐藏层和 MLP 的宽度须是偶数，否则读取时报错。
- 显卡出错时程序退出（panic）：正在进行的计算无法挽回。

## 采样

- 分数是 bf16，一行 15 万个里只有几百个不同的值。先数每个值出现几次，按值抽取，再从同值的 token 里取一个，不用排序；`top_p`、`top_k`、`min_p` 一起处理。
  CPU 参考和显卡用同一算法。
- 随机数与 Python 的 `random.Random(seed)` 相同，所以同一个种子得到的文字与 Python 版相同，用了 `top_k` 时除外。
- 采样的 kernel 排在录好的计算图之后，只为需要的行启动，贪心的一步不多花时间。`tally` 数出每个值有几个并记下哪些值出现过，`draw` 只看出现过的值，
  `near` 和 `find` 分块找出选中的 token；`leading`、`weigh`、`recall` 算 `logprobs`，在惩罚项改动分数之前先留一份。
- 每个人要 393 KB 显存来采样，启动时按 `--max-batch` 备好。第一次用到才申请会让所有人停下来等，64 人同时提问时首字因此慢约两成。

## 服务

- 引擎在自己的线程里，不再是另一个进程；引擎出错时整个程序退出，由启动它的一方重启。
- 每个连接一个 tokio 任务。客户端断开时，还没说完的回答随之停止，不论是不是流式。

## 有意的差异

- 回答进行中把会话清空而不加新内容：Python 版下标越界，引擎进程退出；这里该回答以 `overloaded` 结束，其他会话不受影响。对照时避开这种输入。
- 不支持的模型、量化格式和位置编码在读取时报错。
- 请求里的可选参数为 `null` 时按没有写处理，Python 版对其中一些报错。
- 还不支持的请求（工具、结构化输出、图片等）返回 400 并说明，不会当作没看见。
- `--device` 默认 `cuda`；没有显卡时报错，不会悄悄改用只供核对的 CPU 参考。
- 回答写满上下文后再说话，Python 版会无限发送同一条错误；这一处两版都改成只报一次。

## 以后再改

- `repetition_penalty` 每步都要把对话里出现过的 token 重新列一遍并传给显卡，64 路、约 550 token 时每步多 0.9 毫秒，对话越长越慢。可以改成只传新增的。
- `seed` 为 0 且 `n` 大于 1 时，几个回答相同；与 Python 版一样。
- 打断后马上恢复，而引擎还没处理完打断时，打断前算出的 token 可能被当作恢复后的；与 Python 版一样，没有遇到过。
- 2048 token 的输入，读入比 Python 版慢约 10%，差在预填充的注意力。
- Llama 的检查点如果带 `o_proj.bias`，两版都会忽略它，应当报错或使用。

## 验证

```bash
cargo test && cargo clippy --all-targets     # 在 server/ 里
python -m pytest tests/test_rust.py tests/test_rust_server.py -s       # 打印比较了多少
DUPLEX_TOKENIZERS="DIR1 DIR2" python -m pytest tests/test_rust.py -k texts    # 另外比较真实模型的分词和模板
```

2026-12-29：三个模型系列各 90 串操作，共 22764 步、42047 个 token，差异 0。故意改坏四处（预留的块数、抢占顺序、共享块的判断、每波读入量），都被发现。

2026-12-30，差异都是 0：

- 三个模型系列各 90 串操作，现在带随机抽取、惩罚项和 `logprobs`：22788 步、43408 个 token。
- 240 组随机对话（打断、修改、插话、排队、恢复、取消、上下文写满）：20598 条消息。
- 9 个真实模型的分词器和对话模板（Llama 3.2、Qwen2.5、Qwen3、R1 蒸馏的两种、SmolLM2、SmolLM3、TinyLlama、Yi），各 901 条文本。
- 两个接口各 250 个随机请求，整体和流式各一遍。

### 显卡

```bash
duplex-infer check MODEL_DIR 1200 400        # 与双精度的 CPU 参考模型比每个 token 的分数
duplex-infer bench CONFIG_DIR                # 随机权重测速，只需要 config.json
DUPLEX_INFER=/path/to/duplex-infer python -m pytest tests/test_rust.py -k gpu    # 需要显卡，不需要 Rust
```

2026-12-29，一张 A800，bf16：

- **四种随机小模型**（头 32、64、128 维，各种共享键的方式，权重为 bf16、fp16、fp32）：分数的均方根误差是分数自身起伏的 1.3%–2.0%。
  各 12 串随机操作，事件、KV 长度、空闲块都与 CPU 参考相同。随机权重的分数常常几乎相等，一处选得不同，后面就都不同，所以 token 只有 59%–90% 相同。
- **Qwen2.5-0.5B 真实权重**：误差 0.087，分数起伏 2.13。transformers 用 bf16 在同类输入上的误差是 0.243（起伏 1.92）。
- **同一模型的 201 个回答**，每个 token 都用双精度重算：各 16080 个 token 里，Rust 版有 306 个不是精确的最优，Python 版有 347 个；
  差距超过 0.3 的分别是 1 个和 2 个。Rust 版两次运行完全相同。另一组提示词里遇到过一次差 2.2，在 `<|im_start|>` 之后；
  Python 版换一种读入分段，在同一处也选了同一个 token，所以是 bf16 的舍入，不是某一版的错误。
- **速度**：1.5B 的配置、随机权重，与 Python 版（`bench/engine_perf.py`）在同一作业里交替各测两次，取平均：

| | Rust | Python |
|---|---|---|
| 1 路，512 token 上下文，每步毫秒 | 3.53 | **3.42** |
| 16 路 | 3.81 | **3.76** |
| 64 路 | **4.47** | 4.52 |
| 64 路，2048 token 上下文 | **6.24** | 6.26 |
| 32 路解码，每步另读 54 个 token | **4.71** | 4.74 |
| 另读 216 个 | 7.04（6.67、7.40） | **6.95** |
| 读入 64 × 512，tok/s | 97749 | **100616** |
| 读入 64 × 2048，tok/s | 68503 | **76136** |
| 启动，秒 | **2.3** | 8.2 |

2026-12-30，一张 A800，加上采样以后：

```bash
duplex-infer check-choices MODEL_DIR 40      # 各种参数下，显卡选的 token 与 CPU 用同样分数选的是否相同
```

- **抽取**：四种随机小模型各 2985 次，Qwen2.5-0.5B 真实权重 734 次，全部相同；`logprobs` 最多差 0.000001。
- **每步毫秒**（1.5B 的配置、随机权重、512 token 上下文）：

| | 贪心 | 温度 0.6、top_p 0.95 | 再加 top_k 50 | 再加重复惩罚 | 再加 5 个 logprobs |
|---|---|---|---|---|---|
| 1 路 | 3.54 | 3.65 | 3.66 | 3.68 | 3.77 |
| 64 路 | 4.47 | 4.87 | 4.87 | 5.74 | 5.39 |

  后三列各自只在第二列上加一项。
- **服务器**：Qwen2.5-0.5B 真实权重，64 人同时使用，输入 512、输出 128 token（`bench/bench.py`），两版在同一作业里交替运行，取平均：

| | Rust | Python |
|---|---|---|
| 贪心，tok/s | **17316** | 16696 |
| 贪心，首字中位数 / p99，毫秒 | 111 / 190 | **102 / 174** |
| 温度 0.6，tok/s | **15637** | 15300 |
| 温度 0.6，首字中位数 / p99，毫秒 | 107 / 190 | **102 / 183** |
| 单路首字，毫秒 | **5.5** | 8.8 |
| 双工 64 路，说完到首字，中位数 / p99，毫秒 | **8.7 / 12.0** | 8.8 / 18.8 |
| 双工 64 路，打断到停下，中位数 / p99，毫秒 | **0.5 / 1.0** | 3.1 / 4.6 |

  首字各轮之间相差很大（95–115 毫秒）。Rust 版平均慢 5%–9%，与读入长输入慢约 10% 相符。
