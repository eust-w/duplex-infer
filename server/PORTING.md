# 从 Python 移植到 Rust

目标是完全替换：最后由一个 Rust 程序提供服务，显卡 kernel 用 CUDA C++ 写，`duplex_infer/` 删除，不需要 Python，也不做 Python 绑定。
端侧引擎 `edge/` 已经是 Rust，不在这里。

## 对照约定

- **单位**：引擎收到的一串操作（打开、编辑、关闭、走一步）。服务接口移植后，再加上每个 HTTP 和 WebSocket 请求。
- **必须相同**：每个事件的内容和顺序、贪心解码的 token、错误的种类、每步之后各会话有多少 token 已有 KV、空闲块和缓存块的数量、各项计数。
- **可以不同**：耗时、错误的措辞、帮助文字。
- **怎么量**：`tests/test_rust.py` 把同一串随机操作交给两版，每步都比。移植期间不改行为，发现的问题记在下面，完成后再改。

## 阶段

| | 内容 | 状态 |
|---|---|---|
| 1 | KV 块和前缀缓存、会话编辑、调度、CPU 参考模型（Qwen2、Qwen3、Llama） | 完成 |
| 2 | 单卡显卡后端：CUDA C++ 的注意力和矩阵运算，与 Python 版比速度 | 未开始 |
| 3 | 采样、分词、对话格式、`/v1/duplex` 和兼容 OpenAI 的接口 | 未开始 |
| 4 | 多卡和多机、MoE、MLA、FP8，直到能跑完整的 671B | 未开始 |
| 5 | 其余：Realtime、工具调用、Moshi、V-JEPA、图像和声音、LoRA、猜测解码、内存和磁盘上的 KV、权重更新、路由 | 未开始 |
| 6 | 用 Rust 重写测试，删除 Python 版 | 未开始 |

显卡后端排在接口前面，因为它风险最大：速度达不到现在的水平，后面的工作就没有意义。

## 对应关系

| Python | Rust |
|---|---|
| `kv.py` 的 `BlockPool`、`chain_hash` | `src/kv.rs` |
| `engine.py` 的 `Engine`、`Edit`、`Session`、`TokenEvent` | `src/engine.rs` |
| `engine.py` 的 `_inputs`、`Flight`，`parallel.py` 的 `Runner` | `src/backend.rs` 的 `Row`、`Backend` |
| `model.py` 的 `ModelConfig`、`rope_frequencies` | `src/config.rs` |
| `model.py` 的 `Checkpoint`、`Model`，`ops.py` 的 `TorchOps` | `src/reference.rs` |

`engine.py` 里还没有移植的：采样参数（现在只有贪心）、适配器、图像、循环层的状态、内存和磁盘上的 KV、预填充专用卡、猜测解码、睡眠和权重更新、
`slack` 和 `EngineLoop`。

## 有意的差异

- 回答进行中把会话清空而不加新内容：Python 版下标越界，引擎进程退出；这里该回答以 `overloaded` 结束，其他会话不受影响。对照时避开这种输入。
- 不支持的模型、量化格式和位置编码在读取时报错。

## 以后再改

- Llama 的检查点如果带 `o_proj.bias`，两版都会忽略它，应当报错或使用。

## 验证

```bash
cargo test && cargo clippy --all-targets     # 在 server/ 里
python -m pytest tests/test_rust.py -s       # 打印比较了多少
```

2026-12-29：三个模型系列各 90 串操作，共 22764 步、42047 个 token，差异 0。故意改坏四处（预留的块数、抢占顺序、共享块的判断、每波读入量），都被发现。
