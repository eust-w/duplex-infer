"""The operations worth specialising: paged attention, rotary embedding, norms, gated units.

A batch is packed: the tokens of all sequences are concatenated, [M, ...], with no padding. Row i
owns ``lens[i]`` consecutive tokens that end its sequence, whose ``kv_len[i]`` cached tokens
(these included) live in the next ``ceil(kv_len[i] / block_size)`` entries of ``blocks``.

``TorchOps`` runs anywhere. ``FlashOps`` uses FlashInfer's kernels, which read the block table
directly; they are what makes decoding fast and lets one CUDA graph serve any context length.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from .quant import Fp8, Int4Experts


def upload(x, device, dtype=None):
    """Copy host data to the device without waiting for work already queued there."""
    t = torch.as_tensor(x, dtype=dtype)
    return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)


def download(tensors):
    """Start copying to the host. Returns a function that waits for just these copies; reading
    the tensors directly would also wait for everything queued after them."""
    if not tensors[0].is_cuda:
        return lambda: tensors
    copies = [t.to("cpu", non_blocking=True) for t in tensors]
    done = torch.cuda.Event()
    done.record()

    def wait():
        done.synchronize()
        return copies

    return wait


def make_ops(heads, kv_heads, dims, mla, *args):
    if args[-1].type == "cuda":
        try:
            if any(d % 64 for d in dims):
                raise ImportError(f"flashinfer needs head sizes divisible by 64, not {dims}")
            return FlashOps(heads, kv_heads, dims, mla, *args)
        except ImportError as e:
            logging.getLogger("duplex_infer").warning(
                "falling back to slow attention without CUDA graphs: %s", e)
    return TorchOps(heads, kv_heads, dims, mla, *args)


class TorchOps:
    graphs = False

    def __init__(self, heads, kv_heads, dims, mla, scale, block_size, max_blocks, cos, sin, dtype, device):
        self.heads, self.kv_heads, self.dims, self.mla, self.scale = heads, kv_heads, dims, mla, scale
        self.block_size, self.max_blocks, self.dtype, self.device = block_size, max_blocks, dtype, device
        self._rope_table(cos, sin)

    def _rope_table(self, cos, sin):
        # sin carries the signs of the rotation, [-sin, sin]
        self.cos = cos.repeat(1, 2).to(self.device, self.dtype)
        self.sin = torch.cat((-sin, sin), -1).to(self.device, self.dtype)

    def norm(self, x, weight, eps):
        return F.rms_norm(x, weight.shape, weight, eps)

    def add_norm(self, x, residual, weight, eps):
        residual = residual + x
        return self.norm(residual, weight, eps), residual

    def glu(self, x):
        gate, up = x.chunk(2, -1)
        return F.silu(gate) * up

    # Largest batch whose expert dispatch has fixed shapes, as CUDA graphs need.
    moe_graph_limit = 16

    def choose(self, logits, k: int, norm: bool, factor: float):
        """The k most likely experts of each token: [N,k] of their probabilities, made to add up to 1 if norm
        and times factor, and of their numbers."""
        gain, idx = logits.softmax(-1).topk(k, -1, sorted=False)
        if norm:
            gain = gain / (gain.sum(-1, keepdim=True) + 1e-20)
        return gain * factor, idx

    def experts(self, x, gain, idx, gate_up, down, lora=None):
        """Mixture of experts: x [N,H]; gain, idx [N,K]; gate_up [E,H,2I]; down [E,I,H]. An idx of E
        stands for an expert on another GPU, which adds nothing here. lora: the two factors for
        gate_up and for down, per expert, and for each token a mask of their columns. All experts
        in one batched product, with tokens binned into [experts, capacity, hidden]."""
        if isinstance(down, (Fp8, Int4Experts)):
            gate_up, down = gate_up.dense().to(x.dtype), down.dense().to(x.dtype)
        n, k = idx.shape
        E = len(down)
        idx = idx.reshape(-1)
        nth = F.one_hot(idx, E + 1).cumsum(0)  # running count per expert gives each token its row
        row = (nth.gather(1, idx[:, None])[:, 0] - 1).masked_fill(idx == E, 0)
        # A token picks an expert at most once, so n always suffices.
        capacity = n if n <= self.moe_graph_limit else max(1, int(nth[-1, :E].max()))
        owner = torch.arange(n, device=x.device).repeat_interleave(k, output_size=n * k)

        def bin(values):
            bins = values.new_zeros(E + 1, capacity, values.shape[1])
            bins[idx, row] = values[owner]
            return bins[:E]

        def times(h, w, factors):
            out = torch.bmm(h, w)
            if lora:
                a, b = factors
                out = out + torch.bmm(torch.bmm(h, a) * mask.repeat(1, 1, a.shape[2] // mask.shape[2]), b)
            return out

        gate_up_lora, down_lora, mask = (*lora[:2], bin(lora[2])) if lora else (None, None, None)
        hidden = self.glu(times(bin(x), gate_up, gate_up_lora).flatten(0, 1)).unflatten(0, (E, capacity))
        out = F.pad(times(hidden, down, down_lora), (0, 0, 0, 0, 0, 1))[idx, row]
        return torch.zeros_like(x).index_add_(0, owner, out * gain.reshape(-1, 1).to(x.dtype))

    def rope(self, q, k, pos):
        """q, k: [M, heads, D]."""
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]

        def rotate(x):
            if self.mla:  # DeepSeek pairs neighbouring dimensions
                x = torch.cat((x[..., 0::2], x[..., 1::2]), -1)
            a, b = x.chunk(2, dim=-1)
            return torch.addcmul(x * cos, torch.cat((b, a), dim=-1), sin)

        return rotate(q), rotate(k)

    def plan(self, lens, kv_len, blocks, stage=0):
        """Returns attend(q, keys, values) -> [M, H, value dim]. With MLA, q is the pair
        (latent query, rotary query), keys the latent cache, values the rotary key cache."""
        B, T = len(lens), int(lens.max())
        used = -(-kv_len // self.block_size)
        N = int(used.max())
        table = torch.zeros(B, N, dtype=torch.long)
        table[torch.arange(N)[None] < used[:, None]] = blocks.long()
        rows = torch.repeat_interleave(torch.arange(B), lens)
        cols = torch.arange(len(rows)) - (lens.cumsum(0) - lens)[rows]
        last_seen = (kv_len - lens)[:, None, None] + torch.arange(T)[None, :, None]
        S, D = N * self.block_size, self.device
        visible = upload(torch.arange(S)[None, None] <= last_seen, D)
        mask = torch.zeros(B, T, S, device=D, dtype=self.dtype).masked_fill_(~visible, float("-inf"))
        # Grouped-query attention without repeating K/V: fold the query groups that share a KV
        # head into the query-length axis, so each KV head is read once.
        K, G = self.kv_heads, self.heads // self.kv_heads
        mask = mask.repeat(1, G, 1)[:, None]
        table, rows, cols = upload(table, D), upload(rows, D), upload(cols, D)

        def read(pool):
            return pool[table].view(B, S, K, -1).transpose(1, 2)

        def attend(q, keys, values):
            k, v = read(keys), read(values)
            if self.mla:
                q, k, v = torch.cat(q, -1), torch.cat((k, v), -1), k
            dense = q.new_zeros(B, T, *q.shape[1:])
            dense[rows, cols] = q
            dense = dense.view(B, T, K, G, -1).permute(0, 2, 3, 1, 4).reshape(B, K, G * T, -1)
            out = F.scaled_dot_product_attention(dense, k, v, attn_mask=mask, scale=self.scale)
            return out.view(B, K, G, T, -1).permute(0, 3, 1, 2, 4).reshape(B, T, K * G, -1)[rows, cols]

        return attend


class FlashOps(TorchOps):
    graphs = True

    def __init__(self, *args):
        import flashinfer
        import flashinfer.activation
        import flashinfer.norm
        import flashinfer.rope

        self.fi = flashinfer
        try:
            from .moe import choose, fused_experts
        except ImportError:
            pass  # without triton, larger batches of MoE models run without graphs
        else:
            self.choose, self.experts, self.moe_graph_limit = choose, fused_experts, 1 << 30
        super().__init__(*args)
        # Scratch space of the attention kernels. Batches run one after another, so they share it.
        # Enough for all but the largest graphs with many heads: see recorder().
        self.workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=self.device)
        self.eager = []

    def _rope_table(self, cos, sin):
        self.table = torch.cat((cos, sin), -1).float().to(self.device)

    def norm(self, x, weight, eps):
        flat = x.reshape(-1, x.shape[-1])
        return self.fi.norm.rmsnorm(flat, weight, eps).view(x.shape)

    def add_norm(self, x, residual, weight, eps):
        self.fi.norm.fused_add_rmsnorm(x, residual, weight, eps)  # updates both in place
        return x, residual

    def glu(self, x):
        return self.fi.activation.silu_and_mul(x)

    def rope(self, q, k, pos):
        D = q.shape[-1]
        a, b = self.fi.rope.apply_rope_with_cos_sin_cache(
            pos, q.flatten(1), k.flatten(1), D, self.table, is_neox=not self.mla)
        return a.view(q.shape), b.view(k.shape)

    def plan(self, lens, kv_len, blocks, stage=0):
        """Batches queued without waiting for each other need different stages: a plan is staged in a
        host buffer of its wrapper."""
        while len(self.eager) <= stage:
            self.eager.append(self.fi.BatchMLAPagedAttentionWrapper(self.workspace, backend="fa2") if self.mla
                              else self.fi.BatchPrefillWithPagedKVCacheWrapper(self.workspace))
        return self._plan(self.eager[stage], False, False, lens, kv_len, blocks)

    def recorder(self, R, M):
        """plan() for exactly R rows with M tokens in all, reusing buffers a CUDA graph can hold on to."""
        def ints(n):
            return torch.zeros(n, dtype=torch.int32, device=self.device)

        if not self.mla:
            # For a graph, the prefill kernel reserves partial results for M tokens rounded up, in every
            # row, to tiles of up to 128 pairs of a token and a query head that shares its KV head.
            tokens = M + R * -(-128 * self.kv_heads // self.heads)
            need = tokens * self.heads * (self.dims[0] + 1) * 4 + 1024
            if need > len(self.workspace):  # at most once, as graphs are recorded largest first
                self.workspace = torch.zeros(need, dtype=torch.uint8, device=self.device)
        fi, W, table = self.fi, self.workspace, R * self.max_blocks
        # The decode kernel only wins while query heads do not share KV heads.
        decode = not self.mla and M == R and self.heads // self.kv_heads < 4
        if self.mla:
            w = fi.BatchMLAPagedAttentionWrapper(W, True, ints(R + 1), ints(R + 1), ints(table), ints(R), backend="fa2")
        elif decode:
            w = fi.BatchDecodeWithPagedKVCacheWrapper(
                W, use_cuda_graph=True, paged_kv_indptr_buffer=ints(R + 1),
                paged_kv_indices_buffer=ints(table), paged_kv_last_page_len_buffer=ints(R))
        else:
            w = fi.BatchPrefillWithPagedKVCacheWrapper(
                W, use_cuda_graph=True, qo_indptr_buf=ints(R + 1), paged_kv_indptr_buf=ints(R + 1),
                paged_kv_indices_buf=ints(table), paged_kv_last_page_len_buf=ints(R), max_total_num_rows=M)
        return lambda *layout: self._plan(w, decode, M > R, *layout)

    def _plan(self, wrapper, decode, causal, lens, kv_len, blocks):
        def offsets(n):
            return F.pad(n.cumsum(0), (1, 0)).int()

        # A single token sees all there is. The kernels are much faster when not told to hide anything.
        many = causal or bool((lens > 1).any())
        used = -(-kv_len // self.block_size)
        rows, pages, kv_len = offsets(lens).pin_memory(), offsets(used).pin_memory(), kv_len.int().pin_memory()
        # Planning must not wait for the GPU, which is still running the previous step. The MLA
        # planner reads the block table on the host; the other one would copy it synchronously.
        if self.mla:
            blocks = blocks.int().pin_memory()
            wrapper.plan(rows, pages, blocks, kv_len, self.heads, *self.dims, self.block_size,
                         causal=many, sm_scale=self.scale, q_data_type=self.dtype, kv_data_type=self.dtype)
            return lambda q, keys, values: wrapper.run(
                query=q, kv_cache=(keys.squeeze(2), values.squeeze(2)))
        blocks = upload(blocks, self.device, torch.int32)
        tail = (kv_len - (used.int() - 1) * self.block_size).pin_memory()
        shape = (self.heads, self.kv_heads, self.dims[0], self.block_size)
        if decode:
            wrapper.plan(pages, blocks, tail, *shape, q_data_type=self.dtype, kv_data_type=self.dtype)
        else:
            wrapper.plan(rows, pages, blocks, tail, *shape, causal=many,
                         q_data_type=self.dtype, kv_data_type=self.dtype)
        return lambda q, keys, values: wrapper.run(q, (keys, values))
