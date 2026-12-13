// CUDA kernels for ssd-llm, compiled at runtime with NVRTC.
//
// Weights are stored in VRAM as IEEE fp16 (raw bits in unsigned short) to fit
// twice as many layers in device memory; activations and accumulation are f32.
// No CUDA headers are included so NVRTC needs no include path.

__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("{ .reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// dot(row, x) for one fp16 row, computed by a whole warp; result valid in lane 0.
__device__ __forceinline__ float row_dot(const unsigned short* __restrict__ row,
                                         const float* __restrict__ x,
                                         int in_dim, int lane) {
    float sum = 0.0f;
    if ((in_dim & 7) == 0) {
        // 8 halves (16 bytes) per load. Row starts are 16-byte aligned because
        // in_dim % 8 == 0 and device allocations are 256-byte aligned.
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int n8 = in_dim >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 p = row8[i];
            float4 a = x4[2 * i];
            float4 b = x4[2 * i + 1];
            sum += h2f((unsigned short)(p.x & 0xffffu)) * a.x;
            sum += h2f((unsigned short)(p.x >> 16)) * a.y;
            sum += h2f((unsigned short)(p.y & 0xffffu)) * a.z;
            sum += h2f((unsigned short)(p.y >> 16)) * a.w;
            sum += h2f((unsigned short)(p.z & 0xffffu)) * b.x;
            sum += h2f((unsigned short)(p.z >> 16)) * b.y;
            sum += h2f((unsigned short)(p.w & 0xffffu)) * b.z;
            sum += h2f((unsigned short)(p.w >> 16)) * b.w;
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) sum += h2f(row[i]) * x[i];
    }
    return warp_sum(sum);
}

// y[out_dim] = W[out_dim x in_dim] * x[in_dim]; one warp per output row.
extern "C" __global__ void matvec_f16w(const unsigned short* __restrict__ W,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       int out_dim, int in_dim) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= out_dim) return;
    float s = row_dot(W + (size_t)row * in_dim, x, in_dim, lane);
    if (lane == 0) y[row] = s;
}

// SwiGLU first half: out[r] = silu(Wg[r] . x) * (Wu[r] . x); one warp per row.
extern "C" __global__ void swiglu_gate_up_f16w(const unsigned short* __restrict__ Wg,
                                               const unsigned short* __restrict__ Wu,
                                               const float* __restrict__ x,
                                               float* __restrict__ out,
                                               int n_ff, int n_embd) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= n_ff) return;
    size_t off = (size_t)row * n_embd;
    float g = row_dot(Wg + off, x, n_embd, lane);
    float u = row_dot(Wu + off, x, n_embd, lane);
    if (lane == 0) out[row] = g / (1.0f + __expf(-g)) * u;
}

// Tokens handled per warp by the batched kernels: each weight row is read once
// per tile of this many tokens instead of once per token.
#define TOK_TILE 16

// Batched projection for prefill: Y[t][row] = W[row] . X[t] for n_tok tokens.
// X is token-major (n_tok x in_dim), Y token-major (n_tok x out_dim).
// One warp per (weight row, tile of TOK_TILE tokens); grid.y = token tiles.
extern "C" __global__ void matmul_f16w(const unsigned short* __restrict__ W,
                                       const float* __restrict__ X,
                                       float* __restrict__ Y,
                                       int out_dim, int in_dim, int n_tok) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    int t0 = blockIdx.y * TOK_TILE;
    if (row >= out_dim) return;
    int nt = min(TOK_TILE, n_tok - t0);
    const unsigned short* wr = W + (size_t)row * in_dim;
    const float* xb = X + (size_t)t0 * in_dim;
    float acc[TOK_TILE];
    #pragma unroll
    for (int t = 0; t < TOK_TILE; t++) acc[t] = 0.0f;

    if ((in_dim & 7) == 0) {
        const uint4* row8 = reinterpret_cast<const uint4*>(wr);
        int n8 = in_dim >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 p = row8[i];
            float w0 = h2f((unsigned short)(p.x & 0xffffu)), w1 = h2f((unsigned short)(p.x >> 16));
            float w2 = h2f((unsigned short)(p.y & 0xffffu)), w3 = h2f((unsigned short)(p.y >> 16));
            float w4 = h2f((unsigned short)(p.z & 0xffffu)), w5 = h2f((unsigned short)(p.z >> 16));
            float w6 = h2f((unsigned short)(p.w & 0xffffu)), w7 = h2f((unsigned short)(p.w >> 16));
            #pragma unroll
            for (int t = 0; t < TOK_TILE; t++) {
                if (t < nt) {
                    const float4* x4 = reinterpret_cast<const float4*>(xb + (size_t)t * in_dim);
                    float4 a = x4[2 * i];
                    float4 b = x4[2 * i + 1];
                    acc[t] += w0 * a.x + w1 * a.y + w2 * a.z + w3 * a.w
                            + w4 * b.x + w5 * b.y + w6 * b.z + w7 * b.w;
                }
            }
        }
    } else {
        for (int i = lane; i < in_dim; i += 32) {
            float w = h2f(wr[i]);
            #pragma unroll
            for (int t = 0; t < TOK_TILE; t++)
                if (t < nt) acc[t] += w * xb[(size_t)t * in_dim + i];
        }
    }
    #pragma unroll
    for (int t = 0; t < TOK_TILE; t++) {
        float s = warp_sum(acc[t]);
        if (lane == 0 && t < nt) Y[(size_t)(t0 + t) * out_dim + row] = s;
    }
}

// In place: g[i] = silu(g[i]) * u[i].
extern "C" __global__ void silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = g[i];
        g[i] = v / (1.0f + __expf(-v)) * u[i];
    }
}

// ---------------------------------------------------------------------------
// Quantized weights, kept in VRAM in their GGUF block layout.
//
// Every format below is read in "superblocks" of 256 weights (one K-quant
// block, or eight 32-weight blocks), so in_dim must be a multiple of 256. A
// warp handles one output row and one superblock per step: lane L decodes
// weights 8L..8L+7 of it into registers and multiplies them with the inputs.
// The layouts match src/model/dequant.rs.
// ---------------------------------------------------------------------------

typedef unsigned char u8;

// Wide loads: one 8-byte read instead of eight 1-byte reads. Superblocks of
// Q4_K/Q5_K are 144/176 bytes (multiples of 16), so their fields are 8-byte
// aligned; the 18/34/210-byte blocks of Q4_0/Q8_0/Q6_K are 2-byte aligned.
typedef unsigned long long u64;

__device__ __forceinline__ u64 ld8_a8(const u8* p) {
    return *reinterpret_cast<const u64*>(p);
}
__device__ __forceinline__ u64 ld8_a2(const u8* p) {
    const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
    return (u64)h[0] | ((u64)h[1] << 16) | ((u64)h[2] << 32) | ((u64)h[3] << 48);
}
__device__ __forceinline__ int byte_at(u64 v, int i) { return (int)((v >> (8 * i)) & 0xff); }
__device__ __forceinline__ float h2f_a2(const u8* p) {
    return h2f(*reinterpret_cast<const unsigned short*>(p));
}

// Q4_0: 8 blocks of {d f16, qs[16]}; w = (q - 8) * d.
struct FmtQ4_0 {
    static const int SB = 8 * 18;
    __device__ static void dec(const u8* sb, int lane, float* w) {
        const u8* b = sb + (lane >> 2) * 18;
        float d = h2f_a2(b);
        int o = (lane & 3) * 8;            // element within the 32-block
        u64 q = ld8_a2(b + 2 + (o & 15));
        int sh = (o >> 4) * 4;             // elements 16..31 are high nibbles
        #pragma unroll
        for (int i = 0; i < 8; i++) w[i] = (float)(((byte_at(q, i) >> sh) & 15) - 8) * d;
    }
};

// Q8_0: 8 blocks of {d f16, qs[32] i8}; w = q * d.
struct FmtQ8_0 {
    static const int SB = 8 * 34;
    __device__ static void dec(const u8* sb, int lane, float* w) {
        const u8* b = sb + (lane >> 2) * 34;
        float d = h2f_a2(b);
        u64 q = ld8_a2(b + 2 + (lane & 3) * 8);
        #pragma unroll
        for (int i = 0; i < 8; i++) w[i] = (float)(signed char)byte_at(q, i) * d;
    }
};

// Scale and min of sub-block j of a Q4_K/Q5_K block, from the block's first
// 16 bytes (d, dmin, scales[12]) read as two 8-byte words.
__device__ __forceinline__ void k4_scale_min(const u8* b, int j, float* scale, float* min) {
    u64 lo = ld8_a8(b), hi = ld8_a8(b + 8);
    // scales[k] is byte 4 + k of the block.
    #define K4S(k) ((4 + (k)) < 8 ? byte_at(lo, 4 + (k)) : byte_at(hi, (k) - 4))
    int sc, mn;
    if (j < 4) {
        sc = K4S(j) & 63;
        mn = K4S(j + 4) & 63;
    } else {
        sc = (K4S(j + 4) & 15) | ((K4S(j - 4) >> 6) << 4);
        mn = (K4S(j + 4) >> 4) | ((K4S(j) >> 6) << 4);
    }
    #undef K4S
    float d = h2f((unsigned short)(lo & 0xffff));
    float dmin = h2f((unsigned short)((lo >> 16) & 0xffff));
    *scale = d * (float)sc;
    *min = dmin * (float)mn;
}

// Q4_K (144 B): d, dmin, scales[12], qs[128]; 8 sub-blocks of 32.
struct FmtQ4_K {
    static const int SB = 144;
    __device__ static void dec(const u8* b, int lane, float* w) {
        int j = lane >> 2;                 // sub-block
        float scale, min;
        k4_scale_min(b, j, &scale, &min);
        u64 q = ld8_a8(b + 16 + (j >> 1) * 32 + (lane & 3) * 8);
        int sh = (j & 1) * 4;
        #pragma unroll
        for (int i = 0; i < 8; i++) w[i] = scale * (float)((byte_at(q, i) >> sh) & 15) - min;
    }
};

// Q5_K (176 B): d, dmin, scales[12], qh[32], qs[128].
struct FmtQ5_K {
    static const int SB = 176;
    __device__ static void dec(const u8* b, int lane, float* w) {
        int j = lane >> 2;
        float scale, min;
        k4_scale_min(b, j, &scale, &min);
        int l0 = (lane & 3) * 8;
        u64 qh = ld8_a8(b + 16 + l0);
        u64 q = ld8_a8(b + 48 + (j >> 1) * 32 + l0);
        int sh = (j & 1) * 4;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = ((byte_at(q, i) >> sh) & 15) | (((byte_at(qh, i) >> j) & 1) << 4);
            w[i] = scale * (float)v - min;
        }
    }
};

// Q6_K (210 B): ql[128], qh[64], scales[16] i8, d.
struct FmtQ6_K {
    static const int SB = 210;
    __device__ static void dec(const u8* b, int lane, float* w) {
        int e0 = lane * 8;
        int half = e0 >> 7, r = e0 & 127;
        u64 lo = ld8_a2(b + half * 64 + (r & 63));
        int lsh = (r >> 6) * 4;
        u64 hi = ld8_a2(b + 128 + half * 32 + (r & 31));
        int hsh = (r >> 5) * 2;
        float scale = h2f_a2(b + 208) * (float)(signed char)b[192 + (e0 >> 4)];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v = ((byte_at(lo, i) >> lsh) & 15) | (((byte_at(hi, i) >> hsh) & 3) << 4);
            w[i] = scale * (float)(v - 32);
        }
    }
};

// Y[t][row] = W[row] . X[t] for the TT tokens of the tile starting at t0.
// X is token-major (n_tok x in_dim), Y token-major (n_tok x out_dim).
template <class F, int TT>
__device__ __forceinline__ void qmatmul(const u8* __restrict__ W, const float* __restrict__ X,
                                        float* __restrict__ Y, int out_dim, int in_dim,
                                        int n_tok, int t0) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= out_dim) return;
    int nt = min(TT, n_tok - t0);
    int nsb = in_dim >> 8;
    const u8* wr = W + (size_t)row * nsb * F::SB;
    const float* xb = X + (size_t)t0 * in_dim;
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; t++) acc[t] = 0.0f;
    for (int s = 0; s < nsb; s++) {
        float w[8];
        F::dec(wr + (size_t)s * F::SB, lane, w);
        int e = (s << 8) + (lane << 3);
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            if (t < nt) {
                // 32-byte aligned: in_dim % 256 == 0 and e % 8 == 0.
                const float4* x4 = reinterpret_cast<const float4*>(xb + (size_t)t * in_dim + e);
                float4 a = x4[0], c = x4[1];
                acc[t] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w
                        + w[4] * c.x + w[5] * c.y + w[6] * c.z + w[7] * c.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TT; t++) {
        float v = warp_sum(acc[t]);
        if (lane == 0 && t < nt) Y[(size_t)(t0 + t) * out_dim + row] = v;
    }
}

// Tokens per tile in the batched quantized kernels.
#define QTOK_TILE 8

// Up to this many matrices in one grouped matvec launch.
#define GROUP_MAX 16

// The weight pointers of a grouped matvec, passed by value.
struct GroupPtrs {
    const u8* p[GROUP_MAX];
};

#define QUANT_KERNELS(NAME, FMT)                                                         \
    extern "C" __global__ void matvec_##NAME(const u8* __restrict__ W,                   \
                                             const float* __restrict__ X,                \
                                             float* __restrict__ Y, int out_dim,          \
                                             int in_dim, int n_tok) {                     \
        qmatmul<FMT, 1>(W, X, Y, out_dim, in_dim, n_tok, blockIdx.y);                    \
    }                                                                                    \
    extern "C" __global__ void matmul_##NAME(const u8* __restrict__ W,                   \
                                             const float* __restrict__ X,                \
                                             float* __restrict__ Y, int out_dim,          \
                                             int in_dim, int n_tok) {                     \
        qmatmul<FMT, QTOK_TILE>(W, X, Y, out_dim, in_dim, n_tok,                         \
                                blockIdx.y * QTOK_TILE);                                  \
    }                                                                                    \
    /* One matvec per matrix in W, all the same shape: matrix e = blockIdx.y   */        \
    /* reads X + e * x_stride and writes Y + e * out_dim.                      */        \
    extern "C" __global__ void gmatvec_##NAME(GroupPtrs W, const float* __restrict__ X,  \
                                              float* __restrict__ Y, int out_dim,         \
                                              int in_dim, int x_stride) {                 \
        int e = blockIdx.y;                                                              \
        qmatmul<FMT, 1>(W.p[e], X + (size_t)e * x_stride, Y + (size_t)e * out_dim,       \
                        out_dim, in_dim, 1, 0);                                          \
    }

QUANT_KERNELS(q4_0, FmtQ4_0)
QUANT_KERNELS(q8_0, FmtQ8_0)
QUANT_KERNELS(q4_k, FmtQ4_K)
QUANT_KERNELS(q5_k, FmtQ5_K)
QUANT_KERNELS(q6_k, FmtQ6_K)

// In place: h[i] += o[i].
extern "C" __global__ void add_inplace(float* __restrict__ h, const float* __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += o[i];
}

// y[t] = x[t] * w / sqrt(mean(x[t]^2) + eps) for each of the n_tok rows of
// length n; one block of 256 threads per row.
extern "C" __global__ void rms_norm_rows(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ y, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float part[8];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    float inv = 1.0f / sqrtf(part[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
}

// ---- Single-token decode: RoPE, KV store and attention ---------------------

// Sum and max over a warp, valid in every lane.
__device__ __forceinline__ float warp_allsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_allmax(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Sum (or max) over the block, returned to every thread. `red` holds 32 floats.
__device__ float block_reduce(float v, float* red, bool is_max) {
    const float neg_inf = __int_as_float(0xff800000);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = is_max ? warp_allmax(v) : warp_allsum(v);
    __syncthreads();  // `red` may still be read from an earlier call
    if (lane == 0) red[warp] = v;
    __syncthreads();
    v = lane < (int)(blockDim.x >> 5) ? red[lane] : (is_max ? neg_inf : 0.0f);
    return is_max ? warp_allmax(v) : warp_allsum(v);
}

// RoPE on the adjacent pairs (x[2i], x[2i+1]) of `n_heads` heads, as
// rope_f32_multi_head does on the CPU. One thread per pair.
extern "C" __global__ void rope_pairs(float* __restrict__ x, int n_heads, int head_dim,
                                      int pos, float theta) {
    int half = head_dim >> 1;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_heads * half) return;
    int h = t / half, i = t - h * half;
    float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    float* p = x + (size_t)h * head_dim + 2 * i;
    float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

// The new token's K and V (`kv`: K then V, kv_dim each) into the layer's
// cache rows for its position, and into `out` for the copy to the host.
extern "C" __global__ void kv_store(const float* __restrict__ kv, float* __restrict__ k_row,
                                    float* __restrict__ v_row, float* __restrict__ out,
                                    int kv_dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * kv_dim) return;
    float v = kv[i];
    if (i < kv_dim) k_row[i] = v;
    else v_row[i - kv_dim] = v;
    out[i] = v;
}

// Attention of one query over `seq_len` cached positions (K, V: rows of
// n_head_kv * head_dim). One block per query head: warps compute the q.k
// scores, then each thread one output dimension. `scores` is scratch with
// `stride` floats per head.
extern "C" __global__ void attn_decode(const float* __restrict__ q, const float* __restrict__ K,
                                       const float* __restrict__ V, float* __restrict__ out,
                                       float* __restrict__ scores, int seq_len, int stride,
                                       int n_head, int n_head_kv, int head_dim, float scale) {
    __shared__ float red[32];
    const float neg_inf = __int_as_float(0xff800000);
    int h = blockIdx.x;
    int group = max(n_head / max(n_head_kv, 1), 1);
    int kvh = min(h / group, n_head_kv - 1);
    size_t kv_dim = (size_t)n_head_kv * head_dim;
    const float* qh = q + (size_t)h * head_dim;
    float* s = scores + (size_t)h * stride;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;

    float mx = neg_inf;
    for (int t = warp; t < seq_len; t += n_warps) {
        const float* kt = K + (size_t)t * kv_dim + (size_t)kvh * head_dim;
        float d = 0.0f;
        for (int i = lane; i < head_dim; i += 32) d += qh[i] * kt[i];
        d = warp_allsum(d) * scale;
        if (lane == 0) s[t] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_reduce(mx, red, true);  // also makes every score visible

    float sum = 0.0f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float e = expf(s[t] - mx);
        s[t] = e;
        sum += e;
    }
    sum = block_reduce(sum, red, false);
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float* vd = V + (size_t)kvh * head_dim + d;
        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) acc += s[t] * inv * vd[(size_t)t * kv_dim];
        out[(size_t)h * head_dim + d] = acc;
    }
}
