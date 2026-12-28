"""V-JEPA 2-AC with real weights: the original source against ours, on the robot's trajectory that comes with it.
Usage: stream_actions.py <checkout of facebookresearch/vjepa2> <dir with vjepa2-ac-vitg.pt> <original|ours> <results.npz>

Run it with "original" first: "ours" compares with what that wrote down. Two processes, as both need much memory."""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
source, path, who, results = sys.argv[1:]
data = np.load(os.path.join(source, "notebooks", "franka_example_traj.npz"))
frames, states = data["observations"][0], data["states"][0].astype(np.float32)
SIZES = ((1, 1), (25, 2), (64, 1), (400, 2), (64, 8))


def actions(n, steps):
    a = np.zeros((n, steps, 7), np.float32)
    a[..., :3] = np.random.default_rng(n + steps).uniform(-0.075, 0.075, (n, steps, 3))
    return a


def timed(f, n=5):
    seconds = []
    for _ in range(n + 1):
        torch.cuda.synchronize()
        start = time.time()
        out = f()
        torch.cuda.synchronize()
        seconds.append(time.time() - start)
    return out, sorted(seconds[1:])[n // 2] * 1000


@torch.inference_mode()
def original(dtype):
    sys.path[:0] = [source, os.path.join(source, "notebooks")]
    from src.hub.backbones import _clean_backbone_key, _make_vjepa2_ac_model
    from utils.mpc_utils import compute_new_pose

    encoder, predictor = _make_vjepa2_ac_model(pretrained=False)
    raw = torch.load(os.path.join(path, "vjepa2-ac-vitg.pt"), map_location="cpu", weights_only=True, mmap=True)
    print(encoder.load_state_dict(_clean_backbone_key(raw["encoder"]), strict=False), predictor.load_state_dict(_clean_backbone_key(raw["predictor"])))
    encoder, predictor = encoder.cuda().eval(), predictor.cuda().eval()
    x = (torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float() / 255 - torch.tensor([0.485, 0.456, 0.406]).cuda().view(3, 1, 1)) / torch.tensor(
        [0.229, 0.224, 0.225]).cuda().view(3, 1, 1)
    encode = lambda: F.layer_norm(encoder(x[:, :, None].repeat(1, 1, 2, 1, 1)), (1408,))  # noqa: E731
    z, ms = timed(encode)
    print(f"original {dtype}: 2 frames encoded in {ms:.1f} ms", flush=True)
    out = {"z": z.float().cpu().numpy()}
    for n, steps in SIZES:
        a = torch.from_numpy(actions(n, steps)).cuda()

        def rollout():
            zs, s = z[:1].repeat(n, 1, 1), torch.from_numpy(states[:1]).cuda().repeat(n, 1, 1)
            for t in range(steps):
                new = F.layer_norm(torch.cat([predictor(zs[i:i + 100], a[i:i + 100, :t + 1], s[i:i + 100])[:, -256:] for i in range(0, n, 100)]), (1408,))
                zs, s = torch.cat((zs, new), 1), torch.cat((s, compute_new_pose(s[:, -1:], a[:, t:t + 1])), 1)
            return (zs[:, 256:].float() - z[1].float().repeat(steps, 1)).abs().view(n, steps, -1).mean(2), zs

        try:
            (far, zs), ms = timed(rollout, 3)
        except torch.OutOfMemoryError:
            print(f"original: {n} candidates, {steps} steps: out of memory", flush=True)
            torch.cuda.empty_cache()
            continue
        print(f"original: {n} candidates, {steps} steps: {ms:.1f} ms", flush=True)
        out[f"far_{n}_{steps}"] = far.cpu().numpy()
        out[f"last_{n}_{steps}"] = zs[0, -256:].float().cpu().numpy()
    np.savez(results, **out)


def ours(dtype):
    from duplex_infer.stream import Observation, Scheduler, StreamConfig
    from duplex_infer.vjepa import JepaBackend

    want = np.load(results)
    events, cfg = [], StreamConfig(max_sessions=2, num_blocks=80, dtype=dtype)
    s = Scheduler(JepaBackend(path, cfg), cfg, events.extend)
    s.backend.warm_up()

    def run():
        events.clear()
        while s.step():
            pass
        return [e for e in events if e.array is not None or "goal_distance" in e.data]

    def encode():
        s.reset("a")
        for i, (f, p) in enumerate(zip(frames, states)):
            s.observe(Observation("a", i, i, "video", f[None], {"state": p.tolist()}))
        return run()

    s.open("a", {"chunk_frames": 1, "output": "full", "window_frames": 8})
    got, ms = timed(encode)
    z = np.concatenate([e.array for e in got]).astype(np.float32)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731
    cos = lambda a, b: float(((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)).mean())  # noqa: E731
    print(f"ours {dtype}: 2 frames encoded in {ms:.1f} ms, one after the other; error {rel(z, want['z']):.2e}, cosine {cos(z, want['z']):.5f}", flush=True)
    # The rollout starts from the first frame, as above, with the second as its goal.
    s.reset("a")
    for i in (1, 0):
        s.observe(Observation("a", 1 - i, 1 - i, "video", frames[i][None], {"state": states[i].tolist()}))
    run()
    for n, steps in SIZES:
        def rollout(output="none"):
            s.predict("a", actions=actions(n, steps), goal_sequence_id=0, output=output)
            return run()[-1]

        got, ms = timed(rollout, 3)
        line = f"ours: {n} candidates, {steps} steps: {ms:.1f} ms"
        if f"far_{n}_{steps}" in want:
            far, true = np.array(got.data["goal_distance"]), want[f"far_{n}_{steps}"]
            line += f"; distances off by {np.abs(far - true).max():.4f} at most (they span {np.ptp(true):.4f}); same best: {far[:, -1].argmin() == true[:, -1].argmin()}"
            if n * steps <= 64:
                line += f"; cosine of the last frame {cos(rollout('full').array[0, -1].astype(np.float32), want[f'last_{n}_{steps}']):.5f}"
        print(line, flush=True)


for dtype in (torch.float32, torch.float16) if who == "ours" else (getattr(torch, os.environ.get("DTYPE", "float32")),):
    with torch.autocast("cuda", dtype, enabled=who == "original" and dtype != torch.float32):  # as it was trained
        {"original": original, "ours": ours}[who](dtype)
