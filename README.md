# duplex-infer

[简体中文](https://github.com/eust-w/duplex-infer/blob/main/README.zh-CN.md) | [Benchmarks](https://eust-w.github.io/duplex-infer/) (in Chinese)

An inference engine for conversations where both sides can talk at once. The model reads while you are still speaking, answers as soon as you finish, and stops when you cut in. It then remembers only the part of its answer that you heard.

It serves speech models that listen and speak at the same time, such as Moshi, and ordinary chat models such as Qwen, DeepSeek and Llama. For the latter it also has the OpenAI and Anthropic APIs.

![Interrupting an answer in the built-in page](https://raw.githubusercontent.com/eust-w/duplex-infer/main/docs/images/chat.png)

## Try it

Python 3.10 or later, on Linux with an NVIDIA GPU and a C++ compiler (`apt install g++`), or on a Mac:

```bash
pip install "duplex-infer[all] @ git+https://github.com/eust-w/duplex-infer"
```

**Chat**, with a small model that runs on a laptop (1 GB to download):

```bash
duplex-infer Qwen/Qwen2.5-0.5B-Instruct
```

On an NVIDIA GPU, the first start takes up to three minutes, to compile kernels. Open <http://127.0.0.1:8100/>, ask for a long story, and start typing while it answers.

**Talk**, on an NVIDIA GPU with 24 GB or more (15 GB to download):

```bash
duplex-infer kyutai/moshiko-pytorch-bf16 --max-sessions 1 --kv-memory-gb 2
```

Open the same page, press Start talking, and speak over it whenever you like. Browsers only allow the microphone on https or localhost, so if the GPU is in another machine, forward the port first: `ssh -L 8100:127.0.0.1:8100 YOUR_SERVER`.

**With Docker**, which needs the NVIDIA Container Toolkit:

```bash
docker build -t duplex-infer https://github.com/eust-w/duplex-infer.git
```

```bash
docker run --gpus all -p 127.0.0.1:8100:8100 -v ~/.cache/huggingface:/root/.cache/huggingface duplex-infer Qwen/Qwen2.5-0.5B-Instruct
```

A model is a directory or a name on Hugging Face. If that site is out of reach, set `HF_ENDPOINT` to a mirror. The server only listens on 127.0.0.1 by default; set `--api-key` before you open it to others with `--host`.

## How fast it is

From the end of the user's turn to the first token, in milliseconds (p50). DeepSeek-R1-Distill-Qwen-1.5B on one A800. "Warmed" means that extra requests filled the prefix cache while the user was speaking, which is the best one can do with an engine that takes whole requests.

| Conversations at once | duplex-infer | vLLM 0.35.0 | vLLM, warmed | SGLang 1.0.1 | SGLang, warmed |
|---|---|---|---|---|---|
| 1 | **6.6** | 20 | 18 | 22 | 19 |
| 16 | **11** | 135 | 27 | 165 | 38 |
| 64 | **14** | 389 | 96 | 368 | 70 |

- **Speech:** 32 people can talk to Moshi at once on one 80 GB A800, with 0.2% of the 80 ms frames late after four minutes of conversation. On the same card SGLang-Omni 0.3.0 keeps up with one person (51 ms per frame, ours 21 ms) and falls behind from two.
- **Plain throughput** is close to theirs. With greedy decoding it is 95% to 120% of SGLang's and 92% to 114% of vLLM's on most models we measured, and 91% to 94% of SGLang's on Qwen3-30B-A3B.
- **Where it is behind:** speculative decoding with MTP or EAGLE-3 against vLLM, 4-bit weights at 16 requests, and the p99 gap between tokens under bursts.

All numbers, how they were measured and what has not been measured are in [docs/benchmark.md](https://github.com/eust-w/duplex-infer/blob/main/docs/benchmark.md) (in Chinese).

## Use it from code

```python
import asyncio
from duplex_infer.client import DuplexClient

async def main():
    async with DuplexClient() as c:
        await c.append("Tell me about ")        # read right away
        await c.append("full-duplex radio.")
        await c.commit()                        # answer now
        async for m in c:                       # append again at any time to interrupt
            if m["type"] == "response.delta":
                print(m["text"], end="", flush=True)
            elif m["type"] == "response.done":
                break

asyncio.run(main())
```

| Address | For |
|---|---|
| `/v1/duplex` | Text, images, video and sound in, text out, over one WebSocket. New input can interrupt, join in without stopping the answer, or wait its turn |
| `/v1/voice` | Speech both ways, for Moshi and PersonaPlex. `VoiceClient` is its Python client |
| `/v1/realtime` | The OpenAI Realtime protocol. Chat models answer in text, Moshi in speech |
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings` | OpenAI clients |
| `/v1/messages` | Anthropic clients |
| `/generate` | SGLang's own API, for training |

## What it runs

- **Speech to speech:** Moshi. PersonaPlex is implemented, but its real weights have not been tested.
- **Text:** DeepSeek V2, V3 and R1, Qwen2 to Qwen3.5, Llama, Mistral, Gemma 3, GLM-4 and 4.5, gpt-oss, Kimi K2, MiniMax-M2, Phi-3 and Phi-4, MiMo. DeepSeek-V3.1 with all 671B parameters runs on 16 A800s, but is slow to start answering when many people use it.
- **Images, video and sound in, text out:** Qwen2.5-VL, Qwen3-VL, Qwen3.5, InternVL3, Gemma 3, Pixtral, LLaVA, Qwen2-Audio, Qwen2.5-Omni and Qwen3-Omni, each for the kinds of input it was trained on. The Omni models do not speak here.
- **Video streams:** V-JEPA 2.
- **At scale:** several GPUs and machines, prefill on GPUs of its own, KV in host memory, on disk or shared between machines, a router for several servers, LoRA, speculative decoding, AWQ, GPTQ and FP8.
- **On phones and boards:** [edge/](https://github.com/eust-w/duplex-infer/tree/main/edge) is a separate engine in Rust, one file with no Python, that speaks the `/v1/duplex` protocol.
- **Without Python:** [server/](https://github.com/eust-w/duplex-infer/tree/main/server) is this server being rewritten in Rust, and will replace it. So far it runs Qwen2, Qwen2.5, Qwen3 and Llama on one NVIDIA GPU, with `/v1/duplex` and the OpenAI completions: `cargo build --release`, then `target/release/duplex-infer MODEL_DIR`.

NVIDIA GPUs get the fast kernels. Macs and CPUs run the same features, but far slower. AMD GPUs are untested.

## More

The [Chinese README](https://github.com/eust-w/duplex-infer/blob/main/README.zh-CN.md) covers every option and the protocols in full. The other documents are in Chinese too: [design and limits](https://github.com/eust-w/duplex-infer/blob/main/docs/design.md), [training](https://github.com/eust-w/duplex-infer/blob/main/docs/training.md), [video streams](https://github.com/eust-w/duplex-infer/blob/main/docs/streams.md), [phones and boards](https://github.com/eust-w/duplex-infer/blob/main/docs/edge.md).

To work on it: `pip install -e '.[dev,voice]' && pip install --no-deps moshi`, then `pytest`. Bug reports and pull requests are welcome in English or Chinese.

[MIT](https://github.com/eust-w/duplex-infer/blob/main/LICENSE)
