# 视频流：V-JEPA 2 与其他潜变量模型

有些模型不说话，只是一直看：维护一个潜状态，并预测接下来会看到什么。这部分用同样的方式服务它们：输入和输出互不等待，多个会话共用一张卡。
V-JEPA 2 是第一个后端。

## 试一试

没有模型，只熟悉协议（测试后端必须点名才会启用，不会被用来顶替真实模型）：

```bash
pip install -e .
duplex-infer DeterministicTestBackend --device cpu
```

真实模型：

```bash
python bench/fetch.py facebook/vjepa2-vitl-fpc64-256 /models/vjepa2-vitl voice   # 从 ModelScope 下载，1.3 GB
duplex-infer /models/vjepa2-vitl --max-sessions 64
```

```python
import asyncio, aiohttp, numpy as np
from duplex_infer.stream_server import array, pack, unpack

async def main():
    async with aiohttp.ClientSession("http://127.0.0.1:8100") as http:
        async with http.post("/v1/sessions", json={"window_frames": 16, "horizon_frames": 2}) as r:
            sid = (await r.json())["session_id"]
        async with http.ws_connect(f"/v1/sessions/{sid}/stream") as ws:
            for i in range(8):  # 每次两帧
                frames = np.random.randint(0, 256, (2, 256, 256, 3), np.uint8)
                await ws.send_bytes(pack({"type": "observation", "sequence_id": i, "timestamp": i * 500_000}, frames))
            for _ in range(16):
                m = await ws.receive()
                if m.type == aiohttp.WSMsgType.BINARY:
                    header, data = unpack(m.data)
                    print(header["type"], header["sequence_id"], array(header, data).shape)
                else:
                    print(m.data)

asyncio.run(main())
```

| 模型 | 能做什么 |
|---|---|
| `facebook/vjepa2-vit{l,h,g}-*` | 潜变量，以及对后续潜变量的预测 |
| `facebook/vjepa2-*-ssv2`、`*-diving48` | 同上，另有 `task: "classify"` |
| 含 Meta 发布的 `vjepa2-ac-vitg.pt`（11.8 GB）的目录 | 单帧潜变量，以及机器人动作会带来什么 |

没有权重、权重与配置不符时直接报错退出，不会用随机权重。模型按每秒约 4 帧训练，发 30 帧不会更好，只会更贵。

## 精确与缓存

V-JEPA 2 的编码器把一段视频作为整体来看，新的一帧会改变旧帧的潜变量。所以默认（`--streaming exact`）每来一块就重新编码整个窗口，
结果就是原模型对这段视频的输出。`--streaming cached` 只编码新的帧，让它们回看旧帧的键和值；窗口满时把较新的一半整体重编码一次，
免得误差累积、位置超出训练范围。它更快，但**结果不同**，差多少见 [benchmark.md](benchmark.md)。

V-JEPA 2-AC 逐帧编码，预测器也从不看后面的帧，所以全部缓存，结果仍然精确。

## HTTP

| | |
|---|---|
| `POST /v1/sessions` | 201，返回会话和模型能力；满员 503 |
| `GET /v1/sessions/{id}` | 游标、队列、窗口、计数 |
| `WS /v1/sessions/{id}/stream` | 见下。同时只能有一个连接；断开后会话仍在，5 分钟没有任何请求才关闭 |
| `POST /v1/sessions/{id}/predict` | 等结果返回（不再发到流里），数组在 `data`，base64 |
| `POST /v1/sessions/{id}/interrupt` | 停止输出、取消请求，但继续看 |
| `POST /v1/sessions/{id}/resume` | 恢复输出 |
| `POST /v1/sessions/{id}/reset` | 忘掉一切，进入下一代（generation） |
| `DELETE /v1/sessions/{id}` | 关闭 |
| `GET /healthz` `/readyz` `/metrics` | 后者为 Prometheus 格式 |

会话选项，都可省略：

| | 默认 | |
|---|---|---|
| `window_frames` | 16 | 模型看多少帧，上限为 `--max-window` 与模型训练长度中较小的 |
| `chunk_frames` | 2 | 每次编码多少帧 |
| `horizon_frames` | 0 | 每编码一块就预测后面这么多帧 |
| `task` | | 每编码一块就执行一次 |
| `output` | `pooled` | 每步对图块取平均 `[步, 维]`；`full` 为 `[步, 图块, 维]`；`none` 不返回 |
| `queue_frames` | 16 | 最多多少帧等待编码；忙不过来时，队列越长，看到的越是旧画面 |
| `policy` | `drop-oldest` | 队列满时怎么办；另有 `drop-newest`，以及 `block`：服务端停止读取，让发送方慢下来 |
| `deadline_ms` | | 越紧的越先执行 |
| `offline` | false | 给其他人让路 |

请求（`predict`）从 `horizon_frames`、`task`、`actions` 中选一个，可带 `context_frames`、`output`、`deadline_ms`（到时还没开始就取消）、`offline`。

`actions` 是 `[候选, 步, 7]`：夹爪的位移（x、y、z）、转动（欧拉角）和开合。起始位姿也是 7 个数，放在观测的 `metadata` 的 `state` 里。
给出 `goal_sequence_id`（仍在窗口里的某次观测）时，每个想象出的帧都附上与目标的平均绝对距离，规划器要的就是它；
再加 `"output": "none"`，就不必把这些帧传回来。

## 流

文本消息是 JSON。带数组的消息是二进制：4 字节小端的头长度、JSON 头、原始数据；`duplex_infer/stream_server.py` 里的 `pack` 和 `unpack` 负责转换。

客户端发送 `observation`：`sequence_id`（递增）、`timestamp`（微秒，不倒退）、`shape` `[帧, 高, 宽, 3]`，数据为 8 位 RGB，二进制，或以 base64 放在 `data`。
可选 `modality`（`video`、`image`）、`metadata`、`generation`（防止重置前发出的帧混进重置之后）。
另有 `predict`（用 `request_id` 区分结果）、`interrupt`、`resume`、`reset`。

服务端的事件都带 `session_id`、`generation`、`sequence_id`、`timestamp`、`model`、`backend`：

| | |
|---|---|
| `latent_update` | 最新一块的潜变量；`sequence_ids` 为首尾，`context_frames` 为当时看到多少帧 |
| `prediction` `rollout_result` `task_result` | 站在 `sequence_id` 那一刻的结果 |
| `observation_dropped` | `error.code`：`queue_full` `out_of_order` `duplicate_sequence` `stale_generation` `shape_changed` `too_large` `bad_payload` `unsupported` `worker_error` |
| `backpressure` | 队列满与恢复时的 `state`；或 `lost_events`：客户端没来得及读而丢掉的结果数 |
| `session_reset` | 含 `dropped_sequence_ids` |
| `cancelled` | `reason`：`interrupted` `reset` `deadline`，或 `superseded`（被更新一块的同类预测取代） |
| `worker_error` | `out_of_memory` `backend_error` `invalid_request`；`worker_died` 之后服务退出 |
| `interrupted` `resumed` `session_closed` `error` | |

`latency` 含 `queue_ms`、`run_ms`、`total_ms` 和批大小 `batch`。

## 结构

```
stream_server.py         HTTP、WebSocket、发件箱            不涉及模型和 GPU
stream.py                Scheduler、Session、BlockCache、WorkUnit、Backend   不涉及具体模型
vjepa.py                 Jepa（网络）、JepaBackend
stream_test_backend.py   DeterministicTestBackend
```

**两个线程。** 一个接收观测和命令，一个跑批；GPU 计算时谁也不持锁。因此计算途中的重置是真实的竞争：
每个工作单元都记着自己属于哪一代，旧一代的结果连同显存一起丢弃。

**先跑什么。** 编码、预测、推演、离线任务依次优先，同级里截止时间近的先跑。每四批中有一批给等得最久的，所以谁也不会一直等下去，
实时输入仍有四分之三的算力。后端给出的键（形状、长度、预测步数）相同的单元合成一批。候选很多的推演分片执行，片间让编码先走。

**显存。** 会话的窗口是一串块，每块是模型的一个时间步：2 帧，V-JEPA 2-AC 为 1 帧。内容（像素、潜变量，缓存模式下还有键值）归后端，
核心只管哪块归谁。使用中的块会被钉住。不够时，占得最多的会话忘掉最旧的一块，`context_frames` 会如实反映。会话之间从不共享。

**出错。** 显存不足时把批对半拆，单个仍放不下才只让它失败。连续三批失败则工作进程退出：每个会话都会收到事件，`/readyz` 变为 503，
随后服务退出，由外部拉起。

## 接入别的模型

继承 `stream.py` 的 `Backend`，实现 `plan`（编码什么、谁能合批）、`encode`、`request` 并声明 `Capabilities`，会话、调度和协议都不用动；
`DeterministicTestBackend` 是一个 80 行的完整例子。再让 `stream_server.py` 的 `make_backend` 和 `server.py` 的 `main` 认出它的目录。
