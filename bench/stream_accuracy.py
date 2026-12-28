"""How close V-JEPA 2 comes here to the implementation in transformers, on a real video, and how fast each is.
Usage: stream_accuracy.py <model dir> <video.npy: frames [T, H, W, 3], 8-bit, about 4 per second>"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from duplex_infer.stream import Observation, Scheduler, StreamConfig  # noqa: E402
from duplex_infer.vjepa import JepaBackend  # noqa: E402

path, video = sys.argv[1], np.load(sys.argv[2])
WINDOW = 16


def alike(a, b):
    """Mean cosine of the patches, and of the means over the patches of each step."""
    a, b = torch.as_tensor(a).float(), torch.as_tensor(b).float()
    c = lambda x, y: round(torch.cosine_similarity(x, y, dim=-1).mean().item(), 4)  # noqa: E731
    return c(a, b), c(a.mean(-2), b.mean(-2))


def stream(streaming, dtype, chunk):
    cfg = StreamConfig(max_sessions=1, num_blocks=2 * WINDOW, max_window=WINDOW, streaming=streaming, dtype=dtype)
    events = []
    s = Scheduler(JepaBackend(path, cfg), cfg, events.extend)
    s.open("a", {"window_frames": WINDOW, "chunk_frames": chunk, "output": "full"})
    for i in range(0, len(video) // chunk * chunk, chunk):
        s.observe(Observation("a", i, i, "video", video[i:i + chunk]))
        while s.step():
            pass
    m = s.backend.jepa
    del s
    return m, np.concatenate([e.array for e in events if e.type == "latent_update"])


@torch.inference_mode()
def reference(m, frames, dtype, noise=0):
    q = m.prepare(torch.from_numpy(frames).cuda()).float()
    if noise:
        q += torch.randint(-1, 2, q.shape, device=q.device, generator=torch.Generator("cuda").manual_seed(0)) * noise
    from transformers import AutoModel

    model = AutoModel.from_pretrained(path, dtype=dtype).eval().cuda()
    x = ((q / 255 - m.mean) / m.std)[None]
    out, seconds = {}, []
    for chunk in (2, 4, 8):
        rows = []
        for end in range(chunk, len(frames) // chunk * chunk + 1, chunk):
            torch.cuda.synchronize()
            start = time.time()
            r = model(x[:, max(0, end - WINDOW):end], skip_predictor=True).last_hidden_state
            torch.cuda.synchronize()
            seconds.append(time.time() - start)
            rows.append(r[0].view(-1, m.patches, r.shape[-1])[-chunk // 2:].float().cpu())
        out[chunk] = torch.cat(rows)
    return out, sorted(seconds)[len(seconds) // 2] * 1000


m, exact = stream("exact", torch.float32, 2)
truth, ms = reference(m, video, torch.float32)
print(f"transformers fp32: {ms:.1f} ms per window. Cosine to it, of patches and of their means:")
print("  ours, exact, fp32  ", *alike(exact, truth[2]))
for dtype in (torch.float16, torch.bfloat16):
    print(f"  ours, exact, {dtype}", *alike(stream("exact", dtype, 2)[1], truth[2]))
    r, ms = reference(m, video, dtype)
    print(f"  transformers, {dtype}", *alike(r[2], truth[2]), f"({ms:.1f} ms per window)")
print("  transformers fp32, pixels +-1/255", *alike(reference(m, video, torch.float32, 1)[0][2], truth[2]))
print("  one step earlier", *alike(truth[2][:-1], truth[2][1:]))
for chunk in (2, 4, 8):
    for dtype in (torch.float16, torch.bfloat16):
        print(f"  ours, cached, chunks of {chunk}, {dtype}", *alike(stream("cached", dtype, chunk)[1], truth[chunk]))
