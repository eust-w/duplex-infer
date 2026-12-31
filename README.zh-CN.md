# duplex-infer

DuplexInfer：面向全双工模型的推理框架，旨在让模型在同一会话中持续接收输入，同时实时生成并流式输出结果。

[English](README.md) | 主页与实测对比：<https://eust-w.github.io/duplex-infer/>

- 用户说话时就预填充，说完即答
- 可随时打断，上下文只保留用户真正听到的部分
- 模型说话时可插话，输出不停
- 原生双工语音模型 Moshi：同时听和说，多人合批，兼容官方客户端的协议
- V-JEPA 2：看视频流，持续输出潜变量、预测和动作推演
- 兼容 OpenAI 的 `/v1/chat/completions` 与 `/v1/completions`：停止串、logprobs、`n`、JSON Schema / 正则 / EBNF 约束、工具调用、推理内容单独返回；另有 `/v1/responses`、Anthropic 的 `/v1/messages`，以及向量、打分、重排、分类和奖励模型
- 配合强化学习：不停机换权重、休眠让出显存、SGLang 原生的 `/generate`
- 看图：Qwen2.5-VL、Qwen3-VL、Qwen3.5、InternVL3、Gemma 3、Pixtral、Mistral Small 3.1、LLaVA；看视频：各代 Qwen；听声音：Qwen2-Audio、Qwen2.5-Omni、Qwen3-Omni。各个接口都能带，双工会话里也可以边说边发
- DeepSeek（V2、V3、R1 及其蒸馏版）、Qwen2、Qwen3、Qwen3-MoE、Qwen3-Next、Qwen3.5、gpt-oss、Kimi K2 / Moonlight、MiniMax-M2、Llama、Mistral、Gemma 3、GLM-4、GLM-4.5、Phi-3 / Phi-4、MiMo；多卡、多机张量并行，专家并行；预填充与解码分离，可跨机；Prometheus 指标
- 显存放不下的 KV 转存到主机内存和磁盘，重启后仍可用；也可以放进多台机器共用的内存里；多副本路由器按前缀缓存和负载分发
- 投机解码（历史文本、模型自带的 MTP 层或 EAGLE-3）、按请求选择的 LoRA（可在运行中加载和卸载）、AWQ、GPTQ 与 DeepSeek-V3 的 FP8 权重

设计与限制见 [docs/design.md](docs/design.md)，配合训练见 [docs/training.md](docs/training.md)，实测见 [docs/benchmark.md](docs/benchmark.md)。

端侧版：[edge/](edge) 是用 Rust 写的独立引擎，编译成一个文件就能在手机和开发板上全双工对话，不需要 Python 和显卡，见 [docs/edge.md](docs/edge.md)。

不依赖 Python 的服务器版：[server/](server) 正用 Rust 重写整个服务器，完成后取代现在的版本。目前能在一张 NVIDIA 显卡上运行 Qwen2、Qwen2.5、Qwen3 和 Llama，
有 `/v1/duplex` 和兼容 OpenAI 的补全接口，进度见 [移植说明](server/PORTING.md)。

## 运行

需要 Python 3.10 以上，在 Mac 上，或装有 NVIDIA 显卡和 C++ 编译器（`apt install g++`）的 Linux 上：

```bash
pip install "duplex-infer[all] @ git+https://github.com/eust-w/duplex-infer"
duplex-infer Qwen/Qwen2.5-0.5B-Instruct                       # 下载约 1 GB，笔记本就能跑
```

在 NVIDIA 显卡上，第一次启动要编译 kernel，最多约三分钟。用浏览器打开 <http://127.0.0.1:8100/>，让它讲个长故事，它回答时你接着打字试试。
要对着麦克风说话，换成语音模型，需要 24 GB 以上的 NVIDIA 显卡，下载约 15 GB：

```bash
duplex-infer kyutai/moshiko-pytorch-bf16 --max-sessions 1 --kv-memory-gb 2
```

浏览器只允许 https 或 localhost 使用麦克风，显卡在别的机器上时先转发端口：`ssh -L 8100:127.0.0.1:8100 服务器`。

模型可以是本地目录，也可以是 Hugging Face 上的名字；连不上时把环境变量 `HF_ENDPOINT` 设为镜像地址。多卡加 `--tensor-parallel N`。

用 Docker（需要 NVIDIA Container Toolkit）：

```bash
docker build -t duplex-infer https://github.com/eust-w/duplex-infer.git
docker run --gpus all -p 127.0.0.1:8100:8100 -v ~/.cache/huggingface:/root/.cache/huggingface duplex-infer Qwen/Qwen2.5-0.5B-Instruct
```

可选功能：

```bash
duplex-infer MODEL --speculative 8              # 猜后续 token：用模型的 MTP 层，没有则从会话历史
duplex-infer MODEL --draft-model /models/eagle3 # 用 EAGLE-3 模型猜，忙时自动少猜
duplex-infer MODEL --lora support=/adapters/a   # 可重复；请求里用 "model": "support" 选择
duplex-infer MODEL --quantize                   # 加载时量化：稠密模型 4 位，MoE 专家 FP8；AWQ、GPTQ 与 FP8 权重会自动识别
duplex-infer MODEL --quantize --keep-unpacked   # 另存 bf16 副本，用显存换高并发时的速度
duplex-infer MODEL --host-kv-gb 64              # 每张卡另用 64 GB 主机内存存放显存放不下的 KV，闲置的会话回来时不必重算；显存紧张时建议打开
duplex-infer MODEL --host-kv-gb 64 --disk-kv /ssd/kv --disk-kv-gb 500   # 再存到磁盘，重启后还在；同一台机器上的几个副本可以共用一个目录
duplex-infer MODEL --host-kv-gb 64 --shared-kv 10.0.0.5:8200,10.0.0.6:8200      # 或存到几台机器共用的内存里，见下文
duplex-infer MODEL --waves 1                    # 很多请求同时到达时，一次读完而不是分三次：停顿更少，但更长
duplex-infer MODEL --max-loaded-loras 4 --admin-key KEY   # 给运行中加载的 LoRA 预留位置，用法见 docs/training.md
duplex-infer MODEL --prefill-gpu                # 另一张卡读长输入，进行中的回答不停顿；可给出张数
duplex-infer MODEL --tensor-parallel 2 --prefill-gpu        # 两张卡回答，另外两张读长输入
duplex-infer MODEL --prefill-gpu --prefill-size 2           # 一张卡回答，另外两张合起来读
duplex-infer MODEL --prefill-gpu --nodes 2 --node-rank 0 --master 10.0.0.1:29500           # 那张卡在另一台机器上
duplex-infer MODEL --tensor-parallel 2 --expert-parallel   # 每张卡持有一部分完整的专家，而不是每个专家的一部分
duplex-infer MODEL --tensor-parallel 2 --expert-parallel --balance-experts 4   # 并按热度加副本、重新分布
duplex-infer MODEL --tensor-parallel 16 --nodes 2 --node-rank 0 --master 10.0.0.1:29500   # 每台机器各运行一次，只改 node-rank
duplex-infer MODEL --admin-key KEY --enable-sleep          # 允许训练程序换权重、借用显存，见 docs/training.md
```

没有 NVIDIA 显卡时自动改用 Mac 的 GPU（mps）或 CPU，也可用 `--device` 指定。这时用的是可移植的 PyTorch 实现，功能相同（休眠和多卡除外），但没有 CUDA 图和专用 kernel，速度低得多。
AMD 显卡在 PyTorch 里也叫 cuda，走同一套可移植实现，但没有实测过。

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

- 提示用模型自带的 Jinja 模板生成。DeepSeek 自带的模板不写函数定义，由服务端补进系统提示：V3.1 按模型卡的格式，V3-0324 和 R1-0528 按 SGLang 的格式。
  不支持工具的模型（如最初的 DeepSeek-R1 和它的蒸馏版）会返回 400。
- 能识别 Qwen / Hermes、Qwen3-Coder、DeepSeek（V3-0324、R1-0528、V3.1）、Llama 3、GLM-4.5 和 Mistral 的写法。流式时，先发函数名，参数随写随发。
- `required` 和指定函数由语法约束保证参数符合 schema，需要 `xgrammar`；此时不思考，且只调用一次。
- 模型的思考过程放在 `reasoning_content`，不再混在 `content` 里；`"separate_reasoning": false` 恢复原样。
  是否思考用 `thinking` 或 `chat_template_kwargs.enable_thinking` 控制。

`/v1/duplex` 和 `/v1/realtime` 也能调用工具：前者在 `session.create` 里给出 `tools`，收到 `response.tool_call` 后用 `tool.result` 交回结果，模型接着回答，期间照样可以打断；
后者用标准的 `session.tools`、`function_call_output` 和 `response.create`。工具由客户端执行，服务端不执行任何东西。

### 图片、视频和声音

模型能看图时，消息里可以有图片（需要 `pip install -e '.[images]'`）。写法与各协议相同：

- `/v1/chat/completions` 的 `image_url`，`/v1/responses` 和 `/v1/realtime` 的 `input_image`，`/v1/messages` 的 `image`，`/generate` 的 `image_data`。
- `/v1/duplex` 的 `input.append` 和 `input.update` 可带 `"images": [地址, ...]`，图片排在这次的文字之前。打断、改写和恢复对图片同样有效。

图片用 `data:` 地址随请求发送。默认不从网上抓取，以免服务被用来访问内网；需要时用 `--image-domain 主机名`（可重复，`*` 为不限）放行，不跟随重定向。
一张图默认最多占 4096 个 token，超出的会缩小，用 `--max-image-tokens` 调整。`--image-cache` 是每张卡保留多少 token 的编码结果，同一张图再次出现时不必重新编码。

视频（Qwen2.5-VL、Qwen3-VL、Qwen3.5、Omni）和声音（Qwen2-Audio、Omni）需要 `pip install -e '.[videos]'`：

- `/v1/chat/completions` 用 `video_url`、`audio_url` 或 OpenAI 的 `input_audio`；`/v1/duplex` 的 `input.append` 和 `input.update` 可带 `"videos"`、`"audios"`；
  `/v1/realtime` 用 `input_audio`，或先 `input_audio_buffer.append` 再 `commit`。
- 视频每秒取两帧。视频自带的声音不会送给模型，需要时请另外作为 `audios` 发送。
- Omni 模型只输出文字，不输出语音；没有内置的语音停顿检测，何时说完由客户端提交。

### 其他接口

| 地址 | 说明 |
|---|---|
| `/v1/responses` | OpenAI Responses，含流式、工具和 `previous_response_id`。只在内存里保留最近 1000 条，重启即失，也不在副本之间共享；`"store": false` 不保留。没有内置工具和 `background` |
| `/v1/messages`、`/v1/messages/count_tokens` | Anthropic Messages，含流式、工具、思考和图片；API key 也可以放在 `x-api-key` |
| `/v1/embeddings` | 取最后一个 token 的向量并归一化，适合 Qwen3-Embedding 这类模型；支持 `dimensions` 和 `base64` |
| `/v1/score` | 每段文字后面接各个候选词的概率 |
| `/v1/rerank` | 按 Qwen3-Reranker 的提示格式给文档打分排序 |
| `/v1/classify` | 分类模型（`*ForSequenceClassification`）给出各类的概率 `probs` 和原始分数 `scores`；只有一类的是奖励模型，看 `scores`。`input` 是文字或 token，也可以用 `messages` 给一段对话 |
| `/classify` | 同上，按 SGLang 的格式返回，供训练程序取奖励 |
| `/generate` | SGLang 原生接口，见 [docs/training.md](docs/training.md#采样-generate) |
| `/tokenize`、`/detokenize` | 文字与 token 互转 |

### 多台机器共用 KV

```bash
export DUPLEX_STORE_SECRET=...                                    # 两边相同；存储端和服务都要设
python -m duplex_infer.store --host 0.0.0.0 --memory-gb 200       # 在一台或几台机器上各运行一个，不需要 GPU
duplex-infer MODEL --host-kv-gb 64 --shared-kv 10.0.0.5:8200,10.0.0.6:8200
```

一台服务读过的内容，其他服务不必再算。每块 KV 按名字固定放在其中一个存储端；存储端失联时照常回答，只是要重新计算。
密钥只用于相互验证，传输内容不加密，请放在可信的内网。

### 多个副本

```bash
duplex-infer-router http://10.0.0.2:8100 http://10.0.0.3:8100 --port 8000
```

请求优先发给处理过相同开头的副本，它忙得多时改发给最闲的；WebSocket 会话始终留在同一个副本上。副本失联时自动绕开，恢复后自动加回。
运行中增减副本（需用 `--admin-key` 或环境变量 `DUPLEX_ADMIN_KEY` 设置密钥，否则不开放）：`POST` 或 `DELETE /workers`，带 `Authorization: Bearer 密钥`，内容为 `{"url": "http://10.0.0.4:8100"}`。被移除的副本不再收到新请求，正在处理的会做完。
换权重、休眠、加载 LoRA 等[管理请求](docs/training.md)会发给所有副本；有副本失联时拒绝执行，以免各副本的权重不一致。

`GET /workers` 和 `/metrics` 显示各副本的状态，这两个地址不验证密钥；其余请求的 API key 由各副本自己验证。视频流的 REST 会话跨多个请求，请直接访问对应的副本。

## 协议 `/v1/duplex`

每条 WebSocket 消息是一个 JSON 对象，由 `type` 区分。

| 客户端 → 服务端 | 作用 |
|---|---|
| `session.create` | 可选 `model`（LoRA 名字）、`instructions`、`policy`、`thinking`、`max_tokens`、`temperature`、`top_p`、`priority`（见"优先级"）、`tools` |
| `input.append` `{text, images}` | 追加用户输入，`images` 可选 |
| `input.update` `{text, images}` | 替换当前用户输入，用于 ASR 修正 |
| `input.commit` | 用户说完 |
| `response.cancel` | 停止回答 |
| `response.resume` | 刚才的打断不算（噪声，或只是"嗯"了一声）：丢掉新输入，从听到的位置接着说；新输入提交前有效 |
| `tool.result` `{call_id, output}` | 工具的结果；这一轮的调用都有结果后，模型接着回答 |
| `playback` `{response_id, tokens}` | 已播放到第几个 token；不上报则视为全部听到 |

| 服务端 → 客户端 | 说明 |
|---|---|
| `response.created` / `response.delta` | `delta` 含 `text` 和累计的 `tokens` |
| `response.tool_call` | 模型要调用工具：`response_id`、`call_id`、`name`、`arguments`（JSON 字符串） |
| `response.done` | `reason`：`stop` `length` `tool_calls` `interrupted` `spliced` `cancelled` `error` |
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

- **DeepSeek 等对话模型**：只有文字，能看图的模型另可用 `input_image`。回答途中可以继续创建用户消息，不会打断；`response.cancel` 停止回答。
  要边说边预填充、随时打断并只保留听到的部分，用上面的 `/v1/duplex`，标准协议表达不了。
- **Moshi、PersonaPlex**：双向都是 24 kHz 的 `audio/pcm`，用 `input_audio_buffer.append` 一直发。模型没有轮次，整个会话是一个 response，
  所以 `commit`、`response.create`、`response.cancel` 和轮次检测都不适用。音色用 `audio.output.voice`，采样参数放在 `session.sglang.sampling`，字段名与 sglang-omni 相同。
- 会改变结果而做不到的要求会返回 `error`（Moshi 上的工具调用、对话开始后修改 `instructions`、创建助手消息等）；其他设置忽略，`session.updated` 里是实际生效的。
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

一张 80 GB 的 A800 可供 32 人同时对话。同一张卡上 SGLang-Omni 0.3.0 只跟得上 1 人，等一帧回答 51 毫秒，本项目 21 毫秒；见 [测试记录](docs/benchmark.md)。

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

## 许可证

[MIT](LICENSE)
