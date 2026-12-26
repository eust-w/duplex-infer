# duplex-infer

DuplexInfer：面向全双工模型的推理框架，旨在让模型在同一会话中持续接收输入，同时实时生成并流式输出结果。

- 用户说话时就预填充，说完即答
- 可随时打断，上下文只保留用户真正听到的部分
- 模型说话时可插话，输出不停
- 原生双工语音模型 Moshi：同时听和说，多人合批，兼容官方客户端的协议
- V-JEPA 2：看视频流，持续输出潜变量、预测和动作推演
- 兼容 OpenAI 的 `/v1/chat/completions` 与 `/v1/completions`：停止串、logprobs、`n`、JSON Schema / 正则 / EBNF 约束、工具调用、推理内容单独返回
- DeepSeek（V2、V3、R1 及其蒸馏版）、Qwen2、Qwen3、Qwen3-MoE、Llama、MiMo；多卡、多机张量并行，专家并行；预填充与解码分离，可跨机；Prometheus 指标
- 显存放不下的 KV 转存到主机内存；多副本路由器按前缀缓存和负载分发
- 投机解码（历史文本、模型自带的 MTP 层或 EAGLE-3）、按请求选择的 LoRA、AWQ、GPTQ 与 DeepSeek-V3 的 FP8 权重

设计与限制见 [docs/design.md](docs/design.md)，实测见 [docs/benchmark.md](docs/benchmark.md)。

## 运行

```bash
pip install -e '.[cuda,fast,structured]'
duplex-infer /models/DeepSeek-R1-Distill-Qwen-1.5B            # 多卡加 --tensor-parallel N
```

可选功能：

```bash
duplex-infer MODEL --speculative 8              # 猜后续 token：用模型的 MTP 层，没有则从会话历史
duplex-infer MODEL --draft-model /models/eagle3 # 用 EAGLE-3 模型猜，忙时自动少猜
duplex-infer MODEL --lora support=/adapters/a   # 可重复；请求里用 "model": "support" 选择
duplex-infer MODEL --quantize                   # 加载时量化：稠密模型 4 位，MoE 专家 FP8；AWQ、GPTQ 与 FP8 权重会自动识别
duplex-infer MODEL --quantize --keep-unpacked   # 另存 bf16 副本，用显存换高并发时的速度
duplex-infer MODEL --host-kv-gb 64              # 每张卡另用 64 GB 主机内存存放显存放不下的 KV，闲置的会话回来时不必重算
duplex-infer MODEL --prefill-gpu                # 另一张卡读长输入，进行中的回答不停顿；可给出张数
duplex-infer MODEL --tensor-parallel 2 --prefill-gpu        # 两张卡回答，另外两张读长输入
duplex-infer MODEL --prefill-gpu --prefill-size 2           # 一张卡回答，另外两张合起来读
duplex-infer MODEL --prefill-gpu --nodes 2 --node-rank 0 --master 10.0.0.1:29500           # 那张卡在另一台机器上
duplex-infer MODEL --tensor-parallel 2 --expert-parallel   # 每张卡持有一部分完整的专家，而不是每个专家的一部分
duplex-infer MODEL --tensor-parallel 2 --expert-parallel --balance-experts 4   # 并按热度加副本、重新分布
duplex-infer MODEL --tensor-parallel 16 --nodes 2 --node-rank 0 --master 10.0.0.1:29500   # 每台机器各运行一次，只改 node-rank
```

默认只监听 127.0.0.1。要对外提供服务，请设置 `--api-key`（或环境变量 `DUPLEX_API_KEY`）。`/metrics` 输出首字延迟、token 间隔和 KV 占用。

```python
from duplex_infer.client import DuplexClient

async with DuplexClient(policy="interrupt") as c:
    await c.append("帮我介绍一下")      # 立即预填充
    await c.append("全双工通信")
    await c.commit()                    # 开始回答
    async for m in c:                   # 收的同时随时可以再 append
        print(m)
```

### 优先级

请求里的 `"priority": 5`（整数，默认 0，越大越先）决定谁先处理；显存不够时，高优先级的请求可以让低优先级的先让出，后者稍后接着答，内容不变。
`/v1/duplex` 在 `session.create` 里设置。SGLang 默认也是越大越先，vLLM 则相反。服务不限制谁能用高优先级，对外开放时请在网关上控制。

### 工具调用与推理内容

`/v1/chat/completions` 支持 `tools`、`tool_choice`（`auto`、`none`、`required` 或指定函数）、`parallel_tool_calls`，以及历史里的 `tool_calls` 和 `tool` 消息：

- 提示用模型自带的 Jinja 模板生成；模板不支持工具的模型（如最初的 DeepSeek-R1）会返回 400。
- 能识别 Qwen / Hermes、Qwen3-Coder、DeepSeek（V3-0324、R1-0528、V3.1）和 Llama 3 的写法。流式时，每个调用写完整后一次发出。
- `required` 和指定函数由语法约束保证参数符合 schema，需要 `xgrammar`；此时不思考，且只调用一次。
- 模型的思考过程放在 `reasoning_content`，不再混在 `content` 里；`"separate_reasoning": false` 恢复原样。
  是否思考用 `thinking` 或 `chat_template_kwargs.enable_thinking` 控制。

`/v1/duplex` 和 `/v1/realtime` 还不支持工具。

### 多个副本

```bash
duplex-infer-router http://10.0.0.2:8100 http://10.0.0.3:8100 --port 8000
```

请求优先发给处理过相同开头的副本，它忙得多时改发给最闲的；WebSocket 会话始终留在同一个副本上。副本失联时自动绕开，恢复后自动加回。
运行中增减副本（需用 `--admin-key` 或环境变量 `DUPLEX_ADMIN_KEY` 设置密钥，否则不开放）：`POST` 或 `DELETE /workers`，带 `Authorization: Bearer 密钥`，内容为 `{"url": "http://10.0.0.4:8100"}`。被移除的副本不再收到新请求，正在处理的会做完。

`GET /workers` 和 `/metrics` 显示各副本的状态，这两个地址不验证密钥；其余请求的 API key 由各副本自己验证。视频流的 REST 会话跨多个请求，请直接访问对应的副本。

## 协议 `/v1/duplex`

每条 WebSocket 消息是一个 JSON 对象，由 `type` 区分。

| 客户端 → 服务端 | 作用 |
|---|---|
| `session.create` | 可选 `model`（LoRA 名字）、`instructions`、`policy`、`thinking`、`max_tokens`、`temperature`、`top_p`、`priority`（见"优先级"） |
| `input.append` `{text}` | 追加用户输入 |
| `input.update` `{text}` | 替换当前用户输入，用于 ASR 修正 |
| `input.commit` | 用户说完 |
| `response.cancel` | 停止回答 |
| `response.resume` | 刚才的打断不算（噪声，或只是"嗯"了一声）：丢掉新输入，从听到的位置接着说；新输入提交前有效 |
| `playback` `{response_id, tokens}` | 已播放到第几个 token；不上报则视为全部听到 |

| 服务端 → 客户端 | 说明 |
|---|---|
| `response.created` / `response.delta` | `delta` 含 `text` 和累计的 `tokens` |
| `response.done` | `reason`：`stop` `length` `interrupted` `spliced` `cancelled` `error` |
| `response.resumed` | `tokens` 为接续的位置，此后的 `delta` 从这里往下接 |
| `response.truncated` | 生成已结束但播放中被打断，`kept_tokens` 为保留量 |
| `error` | 坏消息不会断开会话 |

`policy` 决定模型说话时新输入的含义：`interrupt` 立即打断；`inject` 在提交时插入，输出不停；`queue` 等说完再答。

## OpenAI Realtime 协议 `/v1/realtime`

现成的客户端把地址改过来就能用，两类模型都支持：

```python
client = openai.AsyncOpenAI(base_url="http://127.0.0.1:8100/v1", api_key="...")
async with client.realtime.connect(model="deepseek") as c:
    await c.session.update(session={"type": "realtime", "instructions": "简短回答", "output_modalities": ["text"]})
    await c.conversation.item.create(item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "你好"}]})
    await c.response.create()
    async for event in c: ...
```

- **DeepSeek 等对话模型**：只有文字。回答途中可以继续创建用户消息，不会打断；`response.cancel` 停止回答。
  要边说边预填充、随时打断并只保留听到的部分，用上面的 `/v1/duplex`，标准协议表达不了。
- **Moshi、PersonaPlex**：双向都是 24 kHz 的 `audio/pcm`，用 `input_audio_buffer.append` 一直发。模型没有轮次，整个会话是一个 response，
  所以 `commit`、`response.create`、`response.cancel` 和轮次检测都不适用。音色用 `audio.output.voice`，采样参数放在 `session.sglang.sampling`，字段名与 sglang-omni 相同。
- 会改变结果而做不到的要求会返回 `error`（工具调用、对话开始后修改 `instructions`、创建助手消息等）；其他设置忽略，`session.updated` 里是实际生效的。
- 设了 `--api-key` 时，浏览器可用子协议 `openai-insecure-api-key.KEY` 传递。

## 语音 `/v1/voice`

模型目录里是 Moshi（如 `kyutai/moshiko-pytorch-bf16`）时，服务器自动改为语音服务：

```bash
pip install -e '.[cuda,fast,voice]'
duplex-infer /models/moshiko --max-sessions 32 --kv-memory-gb 50   # 每人满 4 分钟约占 1.5 GB；--look-back 60 只回看一分钟
```

第一条消息是 `{"type": "session.create"}`，可带 `temperature`、`top_k`、`text_temperature`、`text_top_k`、`seed`（同一种子在并发数不同时，偶尔会因浮点舍入而得到不同结果）。
此后双向都是二进制的 16 位单声道 24 kHz 声音，客户端发送的长度不限，静音也要发；服务端每 80 毫秒回一帧，
说出文字时另发 `{"type": "text", "text", "frame"}`。满员时握手前就返回 503；5 分钟没有收到声音则断开。
PersonaPlex 还可带 `voice`（权重自带的音色，或 `--voices 目录` 里录音的文件名）和 `instructions`（扮演谁）；Moshi 没有为此训练过。
官方客户端可直接连 `/api/chat`（Opus，需要 `sphn`）。

```python
from duplex_infer.client import VoiceClient

async with VoiceClient(seed=1) as c:
    await c.hear(microphone_bytes)      # 一直发
    speech_or_text = await c.recv()     # 同时一直收
```

## 视频流 `/v1/sessions`

模型目录里是 V-JEPA 2 时，服务器自动改为视频流服务：一边收帧，一边输出潜变量、对后续的预测、分类或机器人动作的推演。
协议、选项与内部结构见 [docs/streams.md](docs/streams.md)。

```bash
duplex-infer /models/vjepa2-vitl --max-sessions 64        # 默认与原模型结果一致；--streaming cached 更快，但只是近似
duplex-infer DeterministicTestBackend --device cpu        # 没有模型，只用来熟悉协议
```

## 测试

```bash
pip install -e '.[dev,voice]' && pip install --no-deps moshi   # moshi 限定的依赖版本偏旧，与 transformers 5 冲突，但实际可以一起用
pytest                                     # test_cuda.py 需要 GPU，其余在 CPU 上运行
ACCEL=NVIDIA-A800-SXM4-80GB:1 IMAGE=vllm/vllm-openai:v0.35.0 bench/run.sh my-job "bash bench/salty_job.sh"   # 在 Salty 上与 vLLM 同卡对比
```

每个 PR 和推到 `main` 的提交都会在 GitHub Actions 上用支持的最旧和最新的 torch 跑 CPU 测试；GPU 测试需手动在 Salty 上运行。
