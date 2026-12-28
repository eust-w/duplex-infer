# 端侧引擎

`edge/` 是用 Rust 写的独立引擎，供手机和开发板使用：一台设备、一个人、一段对话，只用 CPU。
它与服务器版（`duplex_infer/`）没有共用代码，但轮次规则相同：说话时就读，说完即答，插话即停，只记住用户听到的部分。

## 用法

```bash
cd edge && cargo build --release
target/release/duplex-edge pack /models/DeepSeek-R1-Distill-Qwen-1.5B r1.dxe   # 在电脑上转换一次
target/release/duplex-edge chat r1.dxe                                         # 回答途中输入新内容就会打断它
target/release/duplex-edge bench r1.dxe
```

**当服务用**：协议与服务器版的 `/v1/duplex` 相同，现有客户端不用改，同一时间只接待一人，再来的收到 503。

```bash
target/release/duplex-edge serve r1.dxe                                  # ws://127.0.0.1:8100/v1/duplex
target/release/duplex-edge serve r1.dxe --host 0.0.0.0 --api-key 密钥     # 让其他机器连进来
```

不支持的会明确报错：`inject`、`response.resume`、工具、图片和声音。没有加密，密钥是明文传输的，不要直接放到公网上。

App 里用 C 接口，声明和例子在 [duplex_edge.h](../edge/include/duplex_edge.h)；Swift 可直接引入，安卓经 JNI 调用。

| 目标 | 命令 |
|---|---|
| ARM Linux 开发板 | `RUSTFLAGS="-C linker=rust-lld -C linker-flavor=ld.lld -C link-self-contained=yes" cargo build --release --bin duplex-edge --target aarch64-unknown-linux-musl` |
| 安卓 | `cargo rustc --release --lib --crate-type staticlib --target aarch64-linux-android` |
| iOS | `cargo rustc --release --lib --crate-type staticlib --target aarch64-apple-ios` |

**ARM 开发板**：64 位 Linux 即可。先在电脑上把模型转换好，再用一条命令编译、拷贝并在板子上测速：

```bash
edge/board.sh user@开发板地址 q05.dxe
```

内存 2 到 4 GB 的板子用 Qwen2.5-0.5B-Instruct（0.46 GB），8 GB 以上可以试 1.5B。

先用 `rustup target add` 装上对应目标。ARM Linux 的程序是静态链接的，约 3 MB，拷过去就能运行。

## 范围

- 模型：Qwen2 / Qwen2.5、Qwen3、Llama、Mistral，以及结构相同的 DeepSeek-R1 蒸馏版。对话格式认得 DeepSeek R1、Qwen、Llama 3；Mistral 自己的格式还不认得，只能用 `logits`。
- 插话时可以打断（默认），也可以等答完再接着答（`--queue`）。
- 对话满了就忘掉最早的轮次。
- **没有**：手机的 GPU 和 NPU、地瓜机器人的 BPU、语音（Moshi）、看图、MoE、工具调用。这些目前只有服务器版的一部分有。

## 怎么做的

- **提前读**：用户每说一段，就把"如果说到这里为止，回答会怎样开头"也读好；接着说则退回去。所以说完时已经没有东西要算，直接出第一个 token。
- **随时停**：每半层检查一次是否要停，不必等一个 token 算完。
- **权重**：四行一组交错存放，`smmla`（ARMv8.6）和 `sdot`（ARMv8.2）用同一种排列；更老的 ARM 用普通 NEON，其他处理器用普通代码，没有专门优化。
- **文件**：映射到内存，系统缺内存时可以丢掉再读。

## 实测

2026-12-28，MacBook 的 M4，DeepSeek-R1-Distill-Qwen-1.5B，`bench` 各跑一次。**还没有在手机或开发板的真机上跑过**，那里会慢，慢多少未知。也没有与 llama.cpp 对照。

| 线程 | 读，token/s | 写，token/s | 说完到首字 p50 / 最长 | 打断到停下 p50 / 最长 |
|---|---|---|---|---|
| 1 | 71 | 35.7 | 0.5 / 0.5 ms | 0.5 / 0.7 ms |
| 2 | 129 | 45.3 | 0.6 / 1.1 ms | 0.2 / 0.4 ms |
| 4 | 220 | 49.2 | 0.9 / 1.1 ms | 0.1 / 0.3 ms |

老一些的 ARM 核没有 `smmla`。在同一台 M4 上用 `DUPLEX_ISA` 关掉它，四线程读 / 写：全开 224 / 49.5，只用 `sdot`（A55、A76、A78 等）163 / 49.4，只用普通 NEON（A53、A72）55 / 42.2。
这只说明指令的差别，不代表那些核的速度。

给开发板的程序在 M4 上的 ARM Linux 虚拟机（四核、2 GB 内存、Linux 7.3）里跑过，Qwen2.5-0.5B-Instruct 能正常对话，读 529、写 118 token/s，说完到首字最长 0.5 ms，打断到停下最长 2.9 ms。

首字这么快，是因为每段话之间有 250 毫秒来提前读。设备跟不上说话的速度时，说完后还要补读，首字会相应变晚。
内存：常驻 1.55 GB，其中 1.4 GB 是映射的权重。对话每 1000 个 token 再占约 57 MB。

经 WebSocket 用现有的 Python 客户端测 1.5B，各 12 次：说完到首字 p50 0.7 到 0.9 ms、最长 1.4 ms，取消到停下 p50 0.5 ms、最长 0.9 ms。
打开模型时会先把权重从磁盘读一遍，M4 上花 1.6 到 3.8 秒；不这样做，第一次回答要多等 150 到 530 毫秒。

量化的取舍，140 个 token 的一段文字，与 transformers 的 float32 比：

| `--bits` | 文件 | 写，token/s | 首选 token 相同 | KL 散度均值 |
|---|---|---|---|---|
| 4 | 1.43 GB | 56 | 78% | 0.097 |
| 6（默认） | 1.62 GB | 49 | 86% | 0.050 |
| 8 | 2.01 GB | 39 | 98.6% | 0.003 |

注意力和词表总用 8 位：它们全用 4 位时，模型连法国首都都会答错。只测了这一段文字，更准的 4 位量化需要校准数据，还没做。

## 为什么是 Rust

- **C/C++**：生态最成熟，llama.cpp 就是例子。性能与 Rust 相当，但打断、撤回和多线程共享内存正是容易写出内存错误的地方，交叉编译也更麻烦。
- **Rattle**（Anthropic 2026 年 12 月发布）：能证明程序正确，很吸引人，但官方版只编译到 x86-64 Linux，自称研究预览、不维护，上不了 ARM 设备。社区有 ARM 移植，都还是实验。
