// What a dense model needs besides matrix products. Compiled when the program starts, for one model and GPU, with these set:
// HIDDEN WIDE HEADS KV DIM BS (tokens in a block of keys) EPS SPAN BIASED (what makes q, k and v adds something) NORMED (q and k).
// What lists have that is negative is only there to make them longer.
// Numbers are bfloat16 in memory, and are written and read as pairs, the first in the lower half.
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
#define GROUP (HEADS / KV)                 // heads of queries that share one of keys
#define STRIDE ((HEADS + 2 * KV) * DIM)    // q, k and v of a token
#define ALL 0xffffffffu
#ifndef INFINITY
#define INFINITY __uint_as_float(0x7f800000u)
#endif
#define UNROLL _Pragma("unroll")
#define DEV static __device__ __forceinline__

DEV float wide(u32 half) { return __uint_as_float(half << 16); }
DEV float low(u32 pair) { return __uint_as_float(pair << 16); }
DEV float high(u32 pair) { return __uint_as_float(pair & 0xffff0000u); }
DEV u32 pack(float a, float b) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(b), "f"(a));
    return out;
}

// c[16 x 8] += a[16 x 16] b[16 x 8], for a warp. Thread t has of a the rows t / 4 and t / 4 + 8 and the columns 2 (t % 4) and the next, and
// those 8 further on; of b the column t / 4 and the same places in it; of c the rows it has of a, and the columns 2 (t % 4) and the next.
DEV void multiply(float *c, const u32 *a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// The sum over a block of 128 threads.
DEV float total(float s) {
    __shared__ float part[4];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(ALL, s, o);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    s = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return s;
}

#define PAIRS (HIDDEN / 2)
#define EACH ((PAIRS + 127) / 128)

DEV void rms(const u32 *v, const u32 *w, u32 *h) {
    float s = 0;
    for (int i = 0; i < EACH; i++) s += low(v[i]) * low(v[i]) + high(v[i]) * high(v[i]);
    s = rsqrtf(total(s) / HIDDEN + EPS);
    for (int i = 0, j = threadIdx.x; j < PAIRS; i++, j += 128) h[j] = pack(low(v[i]) * s * low(w[j]), high(v[i]) * s * high(w[j]));
}

// x: the embeddings of tokens, of which those below 0 are among what the step before chose. h: x after the first norm.
extern "C" __global__ void begin(const int *tokens, const u64 *before, const u32 *embed, const u32 *w, u32 *x, u32 *h) {
    int m = blockIdx.x, t = tokens[m];
    if (t < 0) t = ~(u32)before[-1 - t];
    u32 v[EACH];
    for (int i = 0, j = threadIdx.x; i < EACH; i++, j += 128) {
        v[i] = j < PAIRS ? embed[(i64)t * PAIRS + j] : 0;
        if (j < PAIRS) x[(i64)m * PAIRS + j] = v[i];
    }
    rms(v, w, h + (i64)m * PAIRS);
}

// x += y, and h: x after a norm.
extern "C" __global__ void add_norm(u32 *x, const u32 *y, const u32 *w, u32 *h) {
    i64 at = (i64)blockIdx.x * PAIRS;
    u32 v[EACH];
    for (int i = 0, j = threadIdx.x; i < EACH; i++, j += 128) {
        v[i] = 0;
        if (j < PAIRS) {
            u32 a = x[at + j], b = y[at + j];
            x[at + j] = v[i] = pack(low(a) + low(b), high(a) + high(b));
        }
    }
    rms(v, w, h + at);
}

// Rotates the queries in place, and puts keys, rotated, and values where the session has them. A thread has two numbers of each
// head it works on, which turn together; there are as many threads as make up whole heads.
extern "C" __global__ void place(u16 *qkv, const u16 *bias, const u16 *q_norm, const u16 *k_norm, const float2 *turns, const int *pos,
                                 const int *slots, u16 *keys, u16 *values) {
    const int half = DIM / 2, d = threadIdx.x % half, m = blockIdx.x, all = HEADS + 2 * KV;
    __shared__ float sums[128];
    if (slots[m] < 0) return;
    u16 *row = qkv + (i64)m * STRIDE;
    float2 turn = turns[(i64)pos[m] * half + d];
    i64 slot = (i64)slots[m] * KV * DIM;
    for (int base = 0; base < all; base += blockDim.x / half) {
        int head = base + threadIdx.x / half, i = head * DIM + d;
        bool there = head < all;
        float a = there ? wide(row[i]) : 0, b = there ? wide(row[i + half]) : 0;
        if (BIASED && there) { a += wide(bias[i]); b += wide(bias[i + half]); }
        if (NORMED) {
            sums[threadIdx.x] = a * a + b * b;
            __syncthreads();
            float s = 0;
            for (int j = 0; j < half; j++) s += sums[threadIdx.x / half * half + j];
            __syncthreads();
            if (head < HEADS + KV) {
                const u16 *w = head < HEADS ? q_norm : k_norm;
                s = rsqrtf(s / DIM + EPS);
                a *= s * wide(w[d]); b *= s * wide(w[d + half]);
            }
        }
        if (!there) continue;
        bool value = head >= HEADS + KV;
        u32 two = value ? pack(a, b) : pack(a * turn.x - b * turn.y, b * turn.x + a * turn.y);
        u16 *to = value ? values + slot + i - (HEADS + KV) * DIM : head < HEADS ? row + i : keys + slot + i - HEADS * DIM;
        to[0] = two; to[half] = two >> 16;
    }
}

struct Row { int token, pos, n, blocks; };         // its first token in the batch and in the session, how many, and where its blocks are listed
struct Item { int row, tile, from, to, out; };     // some of its queries, some of what they look at, and where a part of the answer goes, or -1
struct Merge { int row, tile, first, count; };

// A query is a head of a token. Queries that share a head of keys are numbered together: GROUP of the first token, then of the next.
// A warp takes 16 of them through some keys. Only the largest score so far, the sum of weights and of weighted values are kept.
//
// If there are many queries, the four warps of a block take 16 each through the same keys. If there are few, all take the same 16, each
// through every fourth chunk of the keys, and put together what they found. Memory is slow to answer, so what the next chunk needs is
// asked for before this one is computed.
template <bool MANY>
DEV void attend(const u16 *qkv, const u16 *keys, const u16 *values, const Row *rows, const int *blocks, const Item *items, u32 *out,
                float2 *part, float2 *scale) {
    const int CHUNK = MANY ? 32 : 16, LOADERS = MANY ? 128 : 32, SETS = MANY ? 1 : 4;
    const int TURNS = (CHUNK / 2 * (DIM / 8) + LOADERS - 1) / LOADERS;
    // The threads of a warp read from 8 rows of the first and 4 of the second at once. Rows are a bit longer than needed, or else these
    // places would be in the same few banks of the memory, which give one word at a time.
    __shared__ __align__(16) u16 Ks[SETS][CHUNK][DIM + 8];
    __shared__ __align__(16) u32 Vs[SETS][CHUNK / 2][DIM + 8];  // of two keys that follow each other, next to each other
    const Item it = items[blockIdx.x];
    if (it.row < 0) return;
    const Row r = rows[it.row];
    const int head = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = 2 * (lane % 4);
    const int set = MANY ? 0 : warp, first = MANY ? warp * 16 : 0, me = threadIdx.x % LOADERS;
    const int many = r.n * GROUP, base = it.tile * (MANY ? 64 : 16) + first;
    const int mine[2] = {base + g, base + g + 8};
    int last[2];  // the last key that each may see
    const u16 *query[2];
    UNROLL for (int i = 0; i < 2; i++) {
        int p = mine[i];
        last[i] = p < many ? r.pos + p / GROUP : 0x7fffffff;
        query[i] = p < many ? qkv + (i64)(r.token + p / GROUP) * STRIDE + (head * GROUP + p % GROUP) * DIM : 0;
    }

    uint4 k[TURNS][2], v[TURNS][2];
    auto ask = [&](int from) {  // a thread takes 8 numbers of two keys at a time
        if (from >= it.to) return;
        i64 at[TURNS][2];
        UNROLL for (int t = 0; t < TURNS; t++) UNROLL for (int i = 0; i < 2; i++) {
            int j = t * LOADERS + me, key = min(from + j / (DIM / 8) * 2 + i, it.to - 1);  // those too many are hidden below
            at[t][i] = ((i64)blocks[r.blocks + key / BS] * BS + key % BS) * (KV * DIM) + head * DIM + j % (DIM / 8) * 8;
        }
        UNROLL for (int t = 0; t < TURNS; t++) UNROLL for (int i = 0; i < 2; i++) {
            k[t][i] = *(const uint4 *)(keys + at[t][i]);
            v[t][i] = *(const uint4 *)(values + at[t][i]);
        }
    };
    auto together = [&]() { if (MANY) __syncthreads(); else __syncwarp(); };

    const int start = it.from + set * CHUNK, step = SETS * CHUNK;
    ask(start);
    u32 q[DIM / 16][4];
    UNROLL for (int k = 0; k < DIM / 16; k++)
        UNROLL for (int i = 0; i < 4; i++) q[k][i] = query[i % 2] ? *(const u32 *)(query[i % 2] + 16 * k + c + i / 2 * 8) : 0;
    float best[2] = {-1e30f, -1e30f}, sum[2] = {0, 0}, o[DIM / 8][4];
    UNROLL for (int d = 0; d < DIM / 8; d++) UNROLL for (int i = 0; i < 4; i++) o[d][i] = 0;
    const float root = rsqrtf((float)DIM);

    for (int from = start; from < it.to; from += step) {
        together();
        UNROLL for (int t = 0; t < TURNS; t++) {
            int j = t * LOADERS + me, key = j / (DIM / 8) * 2, d = j % (DIM / 8) * 8;
            if (key >= CHUNK) continue;
            *(uint4 *)(Ks[set][key] + d) = k[t][0];
            *(uint4 *)(Ks[set][key + 1] + d) = k[t][1];
            uint4 x = v[t][0], y = v[t][1];
            auto lower = [](u32 a, u32 b) { return a & 0xffff | b << 16; };
            auto upper = [](u32 a, u32 b) { return a >> 16 | b & 0xffff0000u; };
            *(uint4 *)(Vs[set][key / 2] + d) = make_uint4(lower(x.x, y.x), upper(x.x, y.x), lower(x.y, y.y), upper(x.y, y.y));
            *(uint4 *)(Vs[set][key / 2] + d + 4) = make_uint4(lower(x.z, y.z), upper(x.z, y.z), lower(x.w, y.w), upper(x.w, y.w));
        }
        ask(from + step);
        together();
        float s[CHUNK / 8][4], top[2] = {-INFINITY, -INFINITY};
        UNROLL for (int n = 0; n < CHUNK / 8; n++) UNROLL for (int i = 0; i < 4; i++) s[n][i] = 0;
        UNROLL for (int k = 0; k < DIM / 16; k++) UNROLL for (int n = 0; n < CHUNK / 8; n++) {
            const u32 *b = (const u32 *)(Ks[set][8 * n + g] + 16 * k + c);
            multiply(s[n], q[k], b[0], b[4]);
        }
        UNROLL for (int n = 0; n < CHUNK / 8; n++) UNROLL for (int i = 0; i < 4; i++) {
            int key = from + 8 * n + c + i % 2;
            s[n][i] = key <= last[i / 2] && key < it.to ? s[n][i] * root : -INFINITY;
            top[i / 2] = fmaxf(top[i / 2], s[n][i]);
        }
        UNROLL for (int i = 0; i < 2; i++) {
            top[i] = fmaxf(top[i], __shfl_xor_sync(ALL, top[i], 1));
            top[i] = fmaxf(fmaxf(top[i], __shfl_xor_sync(ALL, top[i], 2)), best[i]);
            float less = expf(best[i] - top[i]), more = 0;
            best[i] = top[i];
            UNROLL for (int n = 0; n < CHUNK / 8; n++)
                UNROLL for (int j = 0; j < 2; j++) more += s[n][2 * i + j] = expf(s[n][2 * i + j] - top[i]);
            more += __shfl_xor_sync(ALL, more, 1);
            more += __shfl_xor_sync(ALL, more, 2);
            sum[i] = sum[i] * less + more;
            UNROLL for (int d = 0; d < DIM / 8; d++) { o[d][2 * i] *= less; o[d][2 * i + 1] *= less; }
        }
        UNROLL for (int n = 0; n < CHUNK / 16; n++) {
            u32 p[4];
            UNROLL for (int i = 0; i < 4; i++) { const float *x = s[2 * n + i / 2] + i % 2 * 2; p[i] = pack(x[0], x[1]); }
            UNROLL for (int d = 0; d < DIM / 8; d++)
                multiply(o[d], p, Vs[set][8 * n + c / 2][8 * d + g], Vs[set][8 * n + c / 2 + 4][8 * d + g]);
        }
    }

    int from = 0, to = DIM / 8;  // what to write
    if (!MANY) {  // the same thread of each warp has the same part of the answer
        __shared__ float2 found[4][32][2];
        UNROLL for (int i = 0; i < 2; i++) found[warp][lane][i] = make_float2(best[i], sum[i]);
        __syncthreads();
        UNROLL for (int i = 0; i < 2; i++) {
            UNROLL for (int w = 0; w < 4; w++) best[i] = fmaxf(best[i], found[w][lane][i].x);
            float less = expf(found[warp][lane][i].x - best[i]);
            sum[i] = 0;
            UNROLL for (int w = 0; w < 4; w++) sum[i] += found[w][lane][i].y * expf(found[w][lane][i].x - best[i]);
            UNROLL for (int d = 0; d < DIM / 8; d++) { o[d][2 * i] *= less; o[d][2 * i + 1] *= less; }
        }
        __syncthreads();
        float4 *all = (float4 *)Ks, *other = (float4 *)Vs;  // each has room for half
        auto room = [&](int w, int d) { return (d % 2 ? other : all) + (w * 32 + lane) * (DIM / 16) + d / 2; };
        UNROLL for (int d = 0; d < DIM / 8; d++) *room(warp, d) = make_float4(o[d][0], o[d][1], o[d][2], o[d][3]);
        __syncthreads();
        from = warp * (DIM / 32); to = from + DIM / 32;
        UNROLL for (int d = from; d < to; d++) {
            float4 a = *room(0, d), b = *room(1, d), e = *room(2, d), f = *room(3, d);
            o[d - from][0] = a.x + b.x + e.x + f.x; o[d - from][1] = a.y + b.y + e.y + f.y;
            o[d - from][2] = a.z + b.z + e.z + f.z; o[d - from][3] = a.w + b.w + e.w + f.w;
        }
    }
    UNROLL for (int i = 0; i < 2; i++) {
        int p = mine[i];
        if (!MANY && it.out >= 0) {
            i64 at = ((i64)it.out * KV + head) * 16 + g + 8 * i;
            if (warp == 0 && c == 0) scale[at] = make_float2(best[i], sum[i]);
            UNROLL for (int d = from; d < to; d++) part[at * (DIM / 2) + 4 * d + c / 2] = make_float2(o[d - from][2 * i], o[d - from][2 * i + 1]);
        } else if (p < many) {
            u32 *row = out + ((i64)(r.token + p / GROUP) * HEADS + head * GROUP + p % GROUP) * (DIM / 2);
            UNROLL for (int d = from; d < to; d++) row[4 * d + c / 2] = pack(o[d - from][2 * i] / sum[i], o[d - from][2 * i + 1] / sum[i]);
        }
    }
}

#define ATTENTION const u16 *qkv, const u16 *keys, const u16 *values, const Row *rows, const int *blocks, const Item *items, u32 *out, float2 *part, float2 *scale
extern "C" __global__ void attend_few(ATTENTION) { attend<false>(qkv, keys, values, rows, blocks, items, out, part, scale); }
extern "C" __global__ void attend_many(ATTENTION) { attend<true>(qkv, keys, values, rows, blocks, items, out, part, scale); }

// Puts together what several blocks found out for the same queries, of which there are ``size``.
extern "C" __global__ void merge(const Row *rows, const Merge *merges, const float2 *part, const float2 *scale, u32 *out, int size) {
    const Merge it = merges[blockIdx.x];
    if (it.row < 0) return;
    const Row r = rows[it.row];
    const int head = blockIdx.y, many = r.n * GROUP;
    for (int j = threadIdx.x; j < size * DIM / 2; j += 128) {
        int q = j / (DIM / 2), d = j % (DIM / 2), p = it.tile * size + q;
        if (p >= many) return;
        float best = -1e30f, sum = 0, a = 0, b = 0;
        for (int i = 0; i < it.count; i++) best = fmaxf(best, scale[((i64)(it.first + i) * KV + head) * size + q].x);
        for (int i = 0; i < it.count; i++) {
            i64 at = ((i64)(it.first + i) * KV + head) * size + q;
            float2 s = scale[at], v = part[at * (DIM / 2) + d];
            float w = expf(s.x - best);
            sum += w * s.y; a += w * v.x; b += w * v.y;
        }
        out[((i64)(r.token + p / GROUP) * HEADS + head * GROUP + p % GROUP) * (DIM / 2) + d] = pack(a / sum, b / sum);
    }
}

#if WIDE % 8 == 0
typedef uint4 Some;
#else
typedef u32 Some;
#endif

// out[M x WIDE] = silu(the first half of x[M x 2 WIDE]) times the second. ``pairs`` is how many pairs of numbers come out.
extern "C" __global__ void gate(const u32 *x, u32 *out, i64 pairs) {
    const int N = sizeof(Some) / 4;
    #pragma unroll 4
    for (int i = 0; i < 2048 / N; i += 128) {
        i64 at = (i64)blockIdx.x * 2048 + (i + threadIdx.x) * N;
        if (at >= pairs) continue;
        i64 from = at + at / (WIDE / 2) * (WIDE / 2);
        Some gates = *(const Some *)(x + from), ups = *(const Some *)(x + from + WIDE / 2), y;
        UNROLL for (int n = 0; n < N; n++) {
            u32 g = ((u32 *)&gates)[n], u = ((u32 *)&ups)[n];
            float a = low(g), b = high(g);
            ((u32 *)&y)[n] = pack(a / (1 + expf(-a)) * low(u), b / (1 + expf(-b)) * high(u));
        }
        *(Some *)(out + at) = y;
    }
}

// The hidden states that somebody wants an answer from. ``best`` is made ready for choose.
extern "C" __global__ void pick(const u32 *h, const int *which, u32 *out, u64 *best) {
    if (threadIdx.x == 0) best[blockIdx.x] = 0;
    for (int j = threadIdx.x; j < PAIRS; j += 128) out[(i64)blockIdx.x * PAIRS + j] = h[(i64)which[blockIdx.x] * PAIRS + j];
}

// The place of a number among all bfloat16 numbers, in ascending order, and back.
DEV u32 place_of(u32 x) { return x == 0x8000 ? x : x & 0x8000 ? ~x & 0xffff : x | 0x8000; }
DEV float number_at(u32 place) { return wide(place & 0x8000 ? place & 0x7fff : ~place & 0xffff); }

// The first of the largest numbers of each row. Rows are ``pitch``, an even number, apart. Several blocks share a row, and leave in ``best``
// the number, as an integer that sorts the same, and below it the inverse of where it is.
extern "C" __global__ void choose(const u32 *logits, u64 *best, int size, int pitch) {
    const u32 *row = logits + (i64)blockIdx.y * (pitch / 2);
    u64 top = 0;
    auto see = [&](int at, u32 x) {
        if (at < size) top = max(top, (u64)place_of(x) << 32 | ~(u32)at);
    };
    int from = blockIdx.x * SPAN, to = min(from + SPAN, pitch);
    for (int j = from + threadIdx.x * 2; j < to; j += 256) {
        u32 two = row[j / 2];
        see(j, two & 0xffff);
        see(j + 1, two >> 16);
    }
    for (int o = 16; o; o >>= 1) top = max(top, __shfl_xor_sync(ALL, top, o));
    if (threadIdx.x % 32 == 0) atomicMax(best + blockIdx.y, top);
}

struct Change {
    int row;
    u32 token;
    float divide, less;
};

// Makes tokens that were there before less likely. No token comes twice in a row. ``best`` is made ready for choose again.
extern "C" __global__ void adjust(u16 *logits, const Change *changes, u64 *best, int n, int size, int pitch) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= n || changes[i].token >= (u32)size) return;
    Change c = changes[i];
    u16 *at = logits + (i64)c.row * pitch + c.token;
    float x = wide(*at);
    *at = pack((x > 0 ? x / c.divide : x * c.divide) - c.less, 0);
    best[c.row] = 0;
}

struct Chance {  // as in sampling.rs
    int row;
    u32 top_k;
    float temperature, top_p, min_p, unused;
    double lot;
};

// Room to choose for one row. The first two are 0 between uses.
struct Work {
    u32 counts[1 << 16];  // how often each number is there
    u32 marks[1 << 11];   // a bit for each that is
    u16 order[1 << 16];   // those that are, from the largest one on
    u32 chosen, rank;     // the number that was chosen, and which of the tokens that have it
    u32 found[126];       // how many of these each block saw
};

// Reads a row with the blocks (blockIdx.x of it): calls see(place in the row, number) for every number that this thread has to look at.
template <class F> DEV void look(const u32 *logits, int row, int size, int pitch, F see) {
    const u32 *x = logits + (i64)row * (pitch / 2);
    int from = blockIdx.x * SPAN, to = min(from + SPAN, pitch);
    for (int j = from + threadIdx.x * 2; j < to; j += 256) {
        u32 two = x[j / 2];
        if (j < size) see(j, two & 0xffff);
        if (j + 1 < size) see(j + 1, two >> 16);
    }
}

extern "C" __global__ void tally(const u32 *logits, const Chance *chances, Work *works, int size, int pitch) {
    Work &w = works[blockIdx.y];
    look(logits, chances[blockIdx.y].row, size, pitch, [&](int, u32 x) {
        u32 at = place_of(x);
        if (!atomicAdd(w.counts + at, 1u)) atomicOr(w.marks + at / 32, 1u << at % 32);
    });
}

#define EVERY for (int u = 0; u < 128; u++)

// Lists the numbers that are there, and returns how many they are. For a block of 128 threads.
DEV int gather(Work &w) {
    __shared__ int many[128];
    const int t = threadIdx.x, first = 2047 - 16 * t;
    u32 bits[16];
    int n = 0, at = 0, all = 0;
    UNROLL for (int i = 0; i < 16; i++) n += __popc(bits[i] = w.marks[first - i]);
    many[t] = n;
    __syncthreads();
    EVERY {
        all += many[u];
        if (u < t) at += many[u];
    }
    for (int i = 0; n && i < 16; i++) {
        if (bits[i]) w.marks[first - i] = 0;
        for (u32 b = bits[i]; b;) {
            const int high = 31 - __clz(b);
            b ^= 1u << high;
            w.order[at++] = (first - i) * 32 + high;
        }
    }
    __syncthreads();
    return all;
}

// Chooses by chance: a number, and which of the tokens that have it. The same as draw in sampling.rs. A block for each row, whose threads
// share the numbers that are there, from the largest one on.
extern "C" __global__ void draw(const Chance *chances, Work *works) {
    __shared__ double mass[128];
    __shared__ u32 many[128];
    const Chance c = chances[blockIdx.x];
    Work &w = works[blockIdx.x];
    const int t = threadIdx.x, all = gather(w), from = t * all / 128, to = (t + 1) * all / 128;
    const float highest = number_at(w.order[0]), least = c.min_p > 0 ? highest + c.temperature * logf(c.min_p) : -INFINITY;
    auto weight = [&](float x) { return (double)expf(min((x - highest) / c.temperature, 0.f)); };

    double sum = 0;
    u32 n = 0;
    for (int j = from; j < to; j++) {
        const u32 l = w.order[j], here = w.counts[l];
        if (number_at(l) > -INFINITY) sum += here * weight(number_at(l)), n += here;
    }
    mass[t] = sum;
    many[t] = n;
    __syncthreads();
    double whole = 0, above = 0;
    u32 taken = 0;
    EVERY {
        whole += mass[u];
        if (u < t) above += mass[u], taken += many[u];
    }
    __syncthreads();

    // Which of them stay: those from the largest one to ``last``, of which only ``some`` do.
    double kept = 0;
    int last = -1;
    u32 some = 0;
    for (int j = from; j < to; j++) {
        const u32 l = w.order[j], here = w.counts[l], left = !c.top_k ? ~0u : taken < c.top_k ? c.top_k - taken : 0;
        const float x = number_at(l);
        if (!left || !(x > -INFINITY) || x < least || (above >= c.top_p * whole && j)) break;
        last = j;
        some = min(here, left);
        kept += some * weight(x);
        above += here * weight(x);
        taken += some;
    }
    mass[t] = kept;
    __syncthreads();
    double rest = 0, below = 0;
    EVERY {
        rest += mass[u];
        if (u > t) below += mass[u];
    }

    // From the least likely one on.
    const double target = c.lot * rest;
    many[t] = last >= 0 && below + kept > target;
    __syncthreads();
    int who = -1;
    EVERY if (many[u]) who = u;
    if (who < 0 ? !from && to : t == who) {
        int j = who < 0 ? 0 : last;
        n = who < 0 ? 1 : some;
        double sum = below + n * weight(number_at(w.order[j]));
        while (who >= 0 && sum <= target && j > from) {
            n = w.counts[w.order[--j]];
            sum += n * weight(number_at(w.order[j]));
        }
        // The low bits of the same number, still random, choose among equally likely tokens.
        const double low = c.lot * (1 << 24);
        w.chosen = w.order[j];
        w.rank = min((u32)((low - floor(low)) * n), n - 1);
    }
    for (int j = from; j < to; j++) w.counts[w.order[j]] = 0;
}

// How many tokens have the chosen number, in each of the blocks that share a row.
extern "C" __global__ void near(const u32 *logits, const Chance *chances, Work *works, int size, int pitch) {
    Work &w = works[blockIdx.y];
    const u32 chosen = w.chosen;
    int n = 0;
    look(logits, chances[blockIdx.y].row, size, pitch, [&](int, u32 x) { n += place_of(x) == chosen; });
    n = (int)total((float)n);
    if (!threadIdx.x) w.found[blockIdx.x] = n;
}

// Finds the chosen one of them, and puts it into ``best`` instead of the likeliest token.
extern "C" __global__ void find(const u32 *logits, const Chance *chances, const Work *works, u64 *best, int size, int pitch) {
    __shared__ int many[4];
    const Work &w = works[blockIdx.y];
    int left = w.rank;
    for (int x = 0; x < (int)blockIdx.x; x++) left -= w.found[x];
    if (left < 0 || left >= (int)w.found[blockIdx.x]) return;
    // Each warp looks at a quarter.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, pairs = pitch / 2, start = blockIdx.x * (SPAN / 2) + warp * (SPAN / 8);
    const u32 *row = logits + (i64)chances[blockIdx.y].row * pairs, chosen = w.chosen;
    auto has = [&](int j, int half) { return 2 * j + half < size && place_of(half ? row[j] >> 16 : row[j] & 0xffff) == chosen; };
    int n = 0;
    for (int j = start + lane; j < min(start + SPAN / 8, pairs); j += 32) n += has(j, 0) + has(j, 1);
    for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(ALL, n, o);
    if (!lane) many[warp] = n;
    __syncthreads();
    for (int u = 0; u < warp; u++) left -= many[u];
    if (left < 0 || left >= n) return;  // for all of a warp, or none
    for (int j = start + lane;; j += 32) {
        const u32 a = __ballot_sync(ALL, has(j, 0)), b = __ballot_sync(ALL, has(j, 1));
        const int here = __popc(a) + __popc(b);
        if (left >= here) {
            left -= here;
            continue;
        }
        const u32 before = (1u << lane) - 1;
        const int mine = left - __popc(a & before) - __popc(b & before);  // how many of them from this lane on come first
        const bool x = a >> lane & 1, y = b >> lane & 1, second = y && mine == (int)x;
        if ((x && !mine) || second) best[chances[blockIdx.y].row] = (u64)chosen << 32 | ~(u32)(2 * j + second);
        return;
    }
}

// For those who want to know how likely tokens are. ``told`` has ``wide`` places for each row: the logarithm of the sum of all exponentials,
// the score of the chosen token, and from each block of ``leading`` its ``n`` largest numbers with their places, as in choose.
extern "C" __global__ void leading(const u32 *logits, const Chance *rows, u32 *kept, u64 *told, int wide, int n, int size, int pitch) {
    __shared__ u64 part[4];
    const int row = rows[blockIdx.y].row;
    for (int j = blockIdx.x * (SPAN / 2) + threadIdx.x; j < min((int)(blockIdx.x + 1) * (SPAN / 2), pitch / 2); j += 128)
        kept[(i64)blockIdx.y * (pitch / 2) + j] = logits[(i64)row * (pitch / 2) + j];  // before they change
    told += (i64)blockIdx.y * wide + 2 + blockIdx.x * n;
    u64 before = ~0ull;
    for (int i = 0; i < n; i++) {
        u64 most = 0;
        look(logits, row, size, pitch, [&](int at, u32 x) {
            const u64 key = (u64)place_of(x) << 32 | ~(u32)at;
            if (key < before) most = max(most, key);
        });
        for (int o = 16; o; o >>= 1) most = max(most, __shfl_xor_sync(ALL, most, o));
        if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = most;
        __syncthreads();
        before = max(max(part[0], part[1]), max(part[2], part[3]));
        __syncthreads();
        if (!threadIdx.x) told[i] = before;
    }
}

extern "C" __global__ void weigh(Work *works, double *told, int wide) {
    __shared__ double mass[128];
    Work &w = works[blockIdx.x];
    const int t = threadIdx.x, all = gather(w);
    const double highest = number_at(w.order[0]);
    double sum = 0;
    for (int j = t; j < all; j += 128) {
        const u32 l = w.order[j];
        sum += w.counts[l] * exp((double)number_at(l) - highest);
        w.counts[l] = 0;
    }
    mass[t] = sum;
    __syncthreads();
    if (t) return;
    sum = 0;
    EVERY sum += mass[u];
    told[(i64)blockIdx.x * wide] = highest + log(sum);
}

extern "C" __global__ void recall(const u16 *kept, const Chance *rows, const u64 *best, double *told, int wide, int pitch) {
    const i64 i = blockIdx.x;
    if (!threadIdx.x) told[i * wide + 1] = ::wide(kept[i * pitch + ~(u32)best[rows[i].row]]);
}

DEV float number(const void *x, i64 i, int kind) {  // as released: 0 bfloat16, 1 float16, 2 float32, 3 float64
    if (kind == 0) return wide(((const u16 *)x)[i]);
    if (kind == 1) {
        float out;
        asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(((const u16 *)x)[i]));
        return out;
    }
    return kind == 2 ? ((const float *)x)[i] : (float)((const double *)x)[i];
}

// Weights x[rows x cols] in the precision that is computed with. If ``across`` is not 0 they are turned, to be the columns from ``at`` on of a
// matrix that is so wide.
extern "C" __global__ void take(const void *x, u16 *out, int kind, i64 rows, i64 cols, i64 across, i64 at) {
    for (i64 i = (i64)blockIdx.x * 1024 + threadIdx.x; i < min((i64)(blockIdx.x + 1) * 1024, rows * cols); i += 128)
        out[across ? i % cols * across + at + i / cols : i] = pack(number(x, i, kind), 0);
}
