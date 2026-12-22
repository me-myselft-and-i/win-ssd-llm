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

// Sum of the four signed byte products of a and b, plus c. __dp4a exists from
// compute capability 6.1; older GPUs compute the same integer sum byte by byte
// (SSD_LLM_DP4A_FALLBACK forces that, for the tests).
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610 && !defined(SSD_LLM_DP4A_FALLBACK)
    return __dp4a(a, b, c);
#else
    #pragma unroll
    for (int i = 0; i < 32; i += 8)
        c += (int)(signed char)(a >> i) * (int)(signed char)(b >> i);
    return c;
#endif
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

__device__ __forceinline__ void q8_store(float v, signed char* __restrict__ Xq,
                                         float* __restrict__ Xd, size_t i);

// silu_mul that also writes g quantized (n % 32 == 0, so a warp is in or
// out of range as a whole).
extern "C" __global__ void silu_mul_q8(float* __restrict__ g, const float* __restrict__ u,
                                       signed char* __restrict__ gq, float* __restrict__ gd,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = g[i];
        v = v / (1.0f + __expf(-v)) * u[i];
        g[i] = v;
        q8_store(v, gq, gd, (size_t)i);
    }
}

// ---------------------------------------------------------------------------
// Quantized weights, kept in VRAM in their GGUF block layout.
//
// Every format below is read in "superblocks" of 256 weights (one K-quant
// block, or eight 32-weight blocks), so in_dim must be a multiple of 256,
// except for the 32-weight formats (Q4_0, Q5_0, Q8_0): their rows may end in a
// partial superblock, and in_dim need only be a multiple of 32. A warp
// handles one output row and one superblock per step: lane L decodes
// weights 8L..8L+7 of it into registers and multiplies them with the inputs.
// The layouts match src/model/dequant.rs.
// ---------------------------------------------------------------------------

typedef unsigned char u8;

// Wide loads: one 8-byte read instead of eight 1-byte reads. Superblocks of
// Q4_K/Q5_K are 144/176 bytes (multiples of 16), so their fields are 8-byte
// aligned; the 18/22/34/210-byte blocks of Q4_0/Q5_0/Q8_0/Q6_K are 2-byte
// aligned.
typedef unsigned long long u64;

__device__ __forceinline__ u64 ld8_a8(const u8* p) {
    return *reinterpret_cast<const u64*>(p);
}
__device__ __forceinline__ u64 ld8_a2(const u8* p) {
    const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
    return (u64)h[0] | ((u64)h[1] << 16) | ((u64)h[2] << 32) | ((u64)h[3] << 48);
}
__device__ __forceinline__ int byte_at(u64 v, int i) { return (int)((v >> (8 * i)) & 0xff); }

// (float)(v - off) for 0 <= v < 2^22, exactly, without an int-to-float
// conversion (a slow instruction): 2^23 + v has v in its mantissa bits.
template <int OFF>
__device__ __forceinline__ float qf(int v) {
    return __int_as_float(0x4B000000 | v) - (8388608.0f + (float)OFF);
}
// A signed byte (given as 0..255) as a float.
__device__ __forceinline__ float i8f(int b) { return qf<128>(b ^ 0x80); }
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
        for (int i = 0; i < 8; i++) w[i] = qf<8>((byte_at(q, i) >> sh) & 15) * d;
    }
};

// Q5_0: 8 blocks of {d f16, qh u32, qs[16]}; w = (q - 16) * d, where q is
// a nibble as in Q4_0 plus bit i of qh as its fifth bit for element i.
struct FmtQ5_0 {
    static const int SB = 8 * 22;
    __device__ static void dec(const u8* sb, int lane, float* w) {
        const u8* b = sb + (lane >> 2) * 22;
        float d = h2f_a2(b);
        const unsigned short* h = reinterpret_cast<const unsigned short*>(b + 2);
        unsigned qh = (unsigned)h[0] | ((unsigned)h[1] << 16);
        int o = (lane & 3) * 8;            // element within the 32-block
        u64 q = ld8_a2(b + 6 + (o & 15));
        int sh = (o >> 4) * 4;             // elements 16..31 are high nibbles
        unsigned hb = qh >> o;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            w[i] = qf<16>(((byte_at(q, i) >> sh) & 15) | (((hb >> i) & 1) << 4)) * d;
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
        for (int i = 0; i < 8; i++) w[i] = i8f(byte_at(q, i)) * d;
    }
};

// Scale and min of sub-block j of a Q4_K/Q5_K block, from the block's first
// 16 bytes (d, dmin, scales[12]) read as two 8-byte words (k4_scale_min_w
// takes the words already loaded).
__device__ __forceinline__ void k4_scale_min_w(u64 lo, u64 hi, int j, float* scale, float* min) {
    // scales[k] is byte 4 + k of the block: a = scales[0..3], b = [4..7],
    // c = [8..11]. Sub-blocks 0..3 take 6 bits of a (scale) and b (min);
    // 4..7 the nibbles of c and the top 2 bits of a and b. Selects, not
    // branches: lanes of a warp take different sub-blocks.
    unsigned a = (unsigned)(lo >> 32), b = (unsigned)hi, c = (unsigned)(hi >> 32);
    unsigned scw = j < 4 ? a & 0x3f3f3f3fu : (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u);
    unsigned mnw = j < 4 ? b & 0x3f3f3f3fu : ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u);
    int sh = (j & 3) * 8;
    float d = h2f((unsigned short)(lo & 0xffff));
    float dmin = h2f((unsigned short)((lo >> 16) & 0xffff));
    *scale = d * (float)((scw >> sh) & 0xff);
    *min = dmin * (float)((mnw >> sh) & 0xff);
}
__device__ __forceinline__ void k4_scale_min(const u8* b, int j, float* scale, float* min) {
    k4_scale_min_w(ld8_a8(b), ld8_a8(b + 8), j, scale, min);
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
        for (int i = 0; i < 8; i++) w[i] = scale * qf<0>((byte_at(q, i) >> sh) & 15) - min;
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
            w[i] = scale * qf<0>(v) - min;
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
            w[i] = scale * qf<32>(v);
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
    // A row is in_dim / 256 superblocks of SB bytes; for the 32-weight
    // formats a partial one at the end makes that in_dim * SB / 256 too.
    const u8* wr = W + (size_t)row * ((size_t)in_dim * F::SB >> 8);
    const float* xb = X + (size_t)t0 * in_dim;
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; t++) acc[t] = 0.0f;
    // The partial superblock, if any, is a last step in which only the
    // lanes inside the row's in_dim % 256 weights take part.
    int steps = nsb + ((in_dim & 255) != 0);
    for (int s = 0; s < steps; s++) {
        int e = (s << 8) + (lane << 3);
        if (e >= in_dim) break;
        float w[8];
        F::dec(wr + (size_t)s * F::SB, lane, w);
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            if (t < nt) {
                // 32-byte aligned: in_dim % 8 == 0 and e % 8 == 0.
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

// One token: Y[t0][row] = W[row] . X[t0]. The generic version is the tiled
// one with a tile of one; formats can do better.
template <class F>
__device__ __forceinline__ void qmatvec(const u8* __restrict__ W, const float* __restrict__ X,
                                        float* __restrict__ Y, int out_dim, int in_dim,
                                        int n_tok, int t0) {
    qmatmul<F, 1>(W, X, Y, out_dim, in_dim, n_tok, t0);
}

// Scales and mins of sub-blocks 2g and 2g + 1 of a Q4_K/Q5_K block from its
// header words, without branches: all four bytes of each kind at once.
__device__ __forceinline__ void k4_pair(u64 lo, u64 hi, int g, float& sc0, float& mn0,
                                        float& sc1, float& mn1) {
    unsigned a = (unsigned)(lo >> 32), b = (unsigned)hi, c = (unsigned)(hi >> 32);
    unsigned scw = g < 2 ? a & 0x3f3f3f3fu : (c & 0x0f0f0f0fu) | ((a >> 2) & 0x30303030u);
    unsigned mnw = g < 2 ? b & 0x3f3f3f3fu : ((c >> 4) & 0x0f0f0f0fu) | ((b >> 2) & 0x30303030u);
    int sh = (g & 1) * 16;
    float d = h2f((unsigned short)(lo & 0xffff));
    float dmin = h2f((unsigned short)((lo >> 16) & 0xffff));
    sc0 = d * (float)((scw >> sh) & 0xff);
    sc1 = d * (float)((scw >> (sh + 8)) & 0xff);
    mn0 = dmin * (float)((mnw >> sh) & 0xff);
    mn1 = dmin * (float)((mnw >> (sh + 8)) & 0xff);
}

// Rows per warp of the Q4_K matvec (QFmt::rows_per_warp on the host).
#define Q4K_ROWS 2

// Q4_K: each lane reads 8 bytes of quants and uses both nibbles (16 weights
// of two sub-blocks), so a warp covers two superblocks per step, and does so
// for Q4K_ROWS rows at once: the inputs, read through L1 at 8 bytes per byte
// of weights, are loaded once for all of them.
// Sum_i (sc*q_i - mn)*x_i = sc*Sum q_i*x_i - mn*Sum x_i.
template <>
__device__ __forceinline__ void qmatvec<FmtQ4_K>(const u8* __restrict__ W,
                                                 const float* __restrict__ X,
                                                 float* __restrict__ Y, int out_dim, int in_dim,
                                                 int n_tok, int t0) {
    int row0 = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * Q4K_ROWS;
    int lane = threadIdx.x & 31;
    if (row0 >= out_dim || t0 >= n_tok) return;
    int nr = min(Q4K_ROWS, out_dim - row0);
    int nsb = in_dim >> 8;
    size_t row_bytes = (size_t)nsb * FmtQ4_K::SB;
    const u8* wr = W + (size_t)row0 * row_bytes;
    const float* x = X + (size_t)t0 * in_dim;
    int l16 = lane & 15;
    int g = l16 >> 2, off = (l16 & 3) * 8;  // bytes 32g + off.. of the quants
    float acc[Q4K_ROWS];
    #pragma unroll
    for (int r = 0; r < Q4K_ROWS; r++) acc[r] = 0.0f;
    #pragma unroll 2
    for (int s = lane >> 4; s < nsb; s += 2) {
        u64 hl[Q4K_ROWS], hh[Q4K_ROWS], q[Q4K_ROWS];
        #pragma unroll
        for (int r = 0; r < Q4K_ROWS; r++) {
            if (r < nr) {
                const u8* b = wr + r * row_bytes + (size_t)s * FmtQ4_K::SB;
                hl[r] = ld8_a8(b);
                hh[r] = ld8_a8(b + 8);
                q[r] = ld8_a8(b + 16 + g * 32 + off);
            }
        }
        // Low nibbles: sub-block 2g, elements off..; high: 2g + 1.
        const float4* x0 = reinterpret_cast<const float4*>(x + (s << 8) + g * 64 + off);
        const float4* x1 = x0 + 8;
        float4 a = x0[0], c = x0[1], d = x1[0], f = x1[1];
        float xl[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float xh[8] = {d.x, d.y, d.z, d.w, f.x, f.y, f.z, f.w};
        float sl = 0.0f, sh = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            sl += xl[i];
            sh += xh[i];
        }
        #pragma unroll
        for (int r = 0; r < Q4K_ROWS; r++) {
            if (r < nr) {
                float sc0, mn0, sc1, mn1;
                k4_pair(hl[r], hh[r], g, sc0, mn0, sc1, mn1);
                float dl = 0.0f, dh = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int v = byte_at(q[r], i);
                    dl += qf<0>(v & 15) * xl[i];
                    dh += qf<0>(v >> 4) * xh[i];
                }
                acc[r] += sc0 * dl - mn0 * sl + sc1 * dh - mn1 * sh;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Q4K_ROWS; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && r < nr) Y[(size_t)t0 * out_dim + row0 + r] = v;
    }
}

// Q6_K: each lane reads 8 bytes of low quants and uses both nibbles
// (elements r.. and r + 64.. of a 128-element half), with the 8 bytes of
// high bits both share, so a warp covers two superblocks per step.
template <>
__device__ __forceinline__ void qmatvec<FmtQ6_K>(const u8* __restrict__ W,
                                                 const float* __restrict__ X,
                                                 float* __restrict__ Y, int out_dim, int in_dim,
                                                 int n_tok, int t0) {
    int row = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (row >= out_dim || t0 >= n_tok) return;
    int nsb = in_dim >> 8;
    const u8* wr = W + (size_t)row * nsb * FmtQ6_K::SB;
    const float* x = X + (size_t)t0 * in_dim;
    int l16 = lane & 15;
    int half = l16 >> 3, r = (l16 & 7) * 8;  // low-quant bytes r.. of the half
    int hsh = (r >> 5) * 2;                   // high bits of r..: shift, of r + 64..: + 4
    float acc = 0.0f;
    #pragma unroll 2
    for (int s = lane >> 4; s < nsb; s += 2) {
        const u8* b = wr + (size_t)s * FmtQ6_K::SB;
        u64 lo = ld8_a2(b + half * 64 + r);
        u64 hi = ld8_a2(b + 128 + half * 32 + (r & 31));
        float d = h2f_a2(b + 208);
        const signed char* scales = reinterpret_cast<const signed char*>(b + 192);
        float sc0 = d * (float)scales[half * 8 + (r >> 4)];
        float sc1 = d * (float)scales[half * 8 + ((r + 64) >> 4)];
        const float4* x0 = reinterpret_cast<const float4*>(x + (s << 8) + half * 128 + r);
        const float4* x1 = x0 + 16;
        float4 a = x0[0], c = x0[1], e = x1[0], f = x1[1];
        float xl[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float xh[8] = {e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w};
        float dl = 0.0f, dh = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int ql = byte_at(lo, i), qh = byte_at(hi, i);
            int v0 = (ql & 15) | (((qh >> hsh) & 3) << 4);
            int v1 = (ql >> 4) | (((qh >> (hsh + 4)) & 3) << 4);
            dl += qf<32>(v0) * xl[i];
            dh += qf<32>(v1) * xh[i];
        }
        acc += sc0 * dl + sc1 * dh;
    }
    acc = warp_sum(acc);
    if (lane == 0) Y[(size_t)t0 * out_dim + row] = acc;
}

// ---------------------------------------------------------------------------
// Integer dot products, as llama.cpp's mmvq: the inputs are quantized to int8
// in blocks of 32 with one scale each (quantize_q8, or fused into the kernel
// that computes them), and each lane turns its 8 weights into 8 signed bytes
// and multiplies them with the token's 8 input bytes in two dp4a
// instructions. Reading 8 bytes of input per token instead of 32 is what lets
// several tokens share one pass over the weights; float inputs made the
// batched kernel bound by its input reads. One token uses the same kernels,
// with the same arithmetic per token, so it gets exactly the numbers it would
// get in a batch: speculative decoding then checks drafts with the numbers
// plain decoding uses.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Element i = 32b + lane of a quantized input, given its value v by every
// lane of a warp: Xq[i] = round(v / d), Xd[b] = d = max |v| / 127 over the
// block. Every kernel that quantizes uses this, so they all agree exactly.
__device__ __forceinline__ void q8_store(float v, signed char* __restrict__ Xq,
                                         float* __restrict__ Xd, size_t i) {
    float amax = warp_max(fabsf(v));
    float d = amax / 127.0f;
    int q = amax == 0.0f ? 0 : __float2int_rn(v / d);
    Xq[i] = (signed char)q;
    if ((i & 31) == 0) Xd[i >> 5] = d;
}

// X (nblk blocks of 32 floats) quantized; one warp per block.
extern "C" __global__ void quantize_q8(const float* __restrict__ X, signed char* __restrict__ Xq,
                                       float* __restrict__ Xd, int nblk) {
    int blk = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= nblk) return;
    size_t i = (size_t)blk * 32 + lane;
    q8_store(X[i], Xq, Xd, i);
}

// Bits 0..3 of b, each moved to bit 4 of its own byte.
__device__ __forceinline__ int bits_to_b4(unsigned b) {
    return (int)(((b & 1) << 4) | ((b & 2) << 11) | ((b & 4) << 18) | ((b & 8) << 25));
}

// decq: lane's weights 8*lane .. 8*lane + 7 of a superblock (as in dec) as
// signed bytes v0 (first four) and v1, such that w_i = a * v_i - m; the dot
// with inputs x is then a * dot(v, x) - m * sum(x). MIN says m is used.
struct MmqQ4_0 {
    static const bool MIN = false;
    __device__ static void decq(const u8* sb, int lane, int& v0, int& v1, float& a, float& m) {
        const u8* b = sb + (lane >> 2) * 18;
        a = h2f_a2(b);
        m = 0.0f;
        int o = (lane & 3) * 8;
        u64 q = ld8_a2(b + 2 + (o & 15));
        int sh = (o >> 4) * 4;
        v0 = __vsub4(((unsigned)q >> sh) & 0x0F0F0F0F, 0x08080808);
        v1 = __vsub4(((unsigned)(q >> 32) >> sh) & 0x0F0F0F0F, 0x08080808);
    }
};

struct MmqQ5_0 {
    static const bool MIN = false;
    __device__ static void decq(const u8* sb, int lane, int& v0, int& v1, float& a, float& m) {
        const u8* b = sb + (lane >> 2) * 22;
        a = h2f_a2(b);
        m = 0.0f;
        const unsigned short* h = reinterpret_cast<const unsigned short*>(b + 2);
        unsigned qh = (unsigned)h[0] | ((unsigned)h[1] << 16);
        int o = (lane & 3) * 8;
        u64 q = ld8_a2(b + 6 + (o & 15));
        int sh = (o >> 4) * 4;
        unsigned hb = qh >> o;
        v0 = __vsub4((((unsigned)q >> sh) & 0x0F0F0F0F) | bits_to_b4(hb), 0x10101010);
        v1 = __vsub4((((unsigned)(q >> 32) >> sh) & 0x0F0F0F0F) | bits_to_b4(hb >> 4),
                     0x10101010);
    }
};

struct MmqQ8_0 {
    static const bool MIN = false;
    __device__ static void decq(const u8* sb, int lane, int& v0, int& v1, float& a, float& m) {
        const u8* b = sb + (lane >> 2) * 34;
        a = h2f_a2(b);
        m = 0.0f;
        u64 q = ld8_a2(b + 2 + (lane & 3) * 8);
        v0 = (int)(unsigned)q;
        v1 = (int)(unsigned)(q >> 32);
    }
};

struct MmqQ4_K {
    static const bool MIN = true;
    __device__ static void decq(const u8* b, int lane, int& v0, int& v1, float& a, float& m) {
        int j = lane >> 2;
        k4_scale_min(b, j, &a, &m);
        u64 q = ld8_a8(b + 16 + (j >> 1) * 32 + (lane & 3) * 8);
        int sh = (j & 1) * 4;
        v0 = ((unsigned)q >> sh) & 0x0F0F0F0F;
        v1 = ((unsigned)(q >> 32) >> sh) & 0x0F0F0F0F;
    }
};

struct MmqQ5_K {
    static const bool MIN = true;
    __device__ static void decq(const u8* b, int lane, int& v0, int& v1, float& a, float& m) {
        int j = lane >> 2;
        k4_scale_min(b, j, &a, &m);
        int l0 = (lane & 3) * 8;
        u64 qh = ld8_a8(b + 16 + l0);
        u64 q = ld8_a8(b + 48 + (j >> 1) * 32 + l0);
        int sh = (j & 1) * 4;
        v0 = (((unsigned)q >> sh) & 0x0F0F0F0F) | ((((unsigned)qh >> j) & 0x01010101) << 4);
        v1 = (((unsigned)(q >> 32) >> sh) & 0x0F0F0F0F)
           | ((((unsigned)(qh >> 32) >> j) & 0x01010101) << 4);
    }
};

struct MmqQ6_K {
    static const bool MIN = false;
    __device__ static void decq(const u8* b, int lane, int& v0, int& v1, float& a, float& m) {
        int e0 = lane * 8;
        int half = e0 >> 7, r = e0 & 127;
        u64 lo = ld8_a2(b + half * 64 + (r & 63));
        int lsh = (r >> 6) * 4;
        u64 hi = ld8_a2(b + 128 + half * 32 + (r & 31));
        int hsh = (r >> 5) * 2;
        a = h2f_a2(b + 208) * (float)(signed char)b[192 + (e0 >> 4)];
        m = 0.0f;
        v0 = __vsub4((((unsigned)lo >> lsh) & 0x0F0F0F0F)
                         | ((((unsigned)hi >> hsh) & 0x03030303) << 4),
                     0x20202020);
        v1 = __vsub4((((unsigned)(lo >> 32) >> lsh) & 0x0F0F0F0F)
                         | ((((unsigned)(hi >> 32) >> hsh) & 0x03030303) << 4),
                     0x20202020);
    }
};

// acc + d * (a * dot - m * xs): one sub-block's share of a dot product with a
// min term, rounded the same way wherever it is computed.
__device__ __forceinline__ float mmq_acc(float acc, float d, float a, float m, int dot, int xs) {
    return __fmaf_rn(d, __fmaf_rn(a, (float)dot, -__fmul_rn(m, (float)xs)), acc);
}

// Y[t][row] = W[row] . X[t] for the TT tokens of the tile starting at t0 and
// the R rows of this warp, with X given as quantize_q8's Xq (n_tok x in_dim
// bytes) and Xd (n_tok x in_dim / 32 scales). Superblocks as in qmatmul; each
// lane loads its inputs for all TT tokens once and uses them for all R rows.
template <class F, class Q, int TT, int R>
__device__ __forceinline__ void qmmq(const u8* __restrict__ W, const signed char* __restrict__ Xq,
                                     const float* __restrict__ Xd, float* __restrict__ Y,
                                     int out_dim, int in_dim, int n_tok, int t0) {
    int row0 = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    int lane = threadIdx.x & 31;
    if (row0 >= out_dim) return;
    // Rows and tokens past the end repeat the last one, so the loops have no
    // branches; their results are not stored.
    int nr = min(R, out_dim - row0);
    int nt = min(TT, n_tok - t0);
    int nsb = in_dim >> 8;
    int nblk = in_dim >> 5;
    size_t row_bytes = (size_t)in_dim * F::SB >> 8;
    const u8* wr = W + (size_t)row0 * row_bytes;
    const signed char* xq = Xq + (size_t)t0 * in_dim;
    const float* xd = Xd + (size_t)t0 * nblk;
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int t = 0; t < TT; t++) acc[r][t] = 0.0f;
    int steps = nsb + ((in_dim & 255) != 0);
    for (int s = 0; s < steps; s++) {
        int e = (s << 8) + (lane << 3);
        if (e >= in_dim) break;
        int2 x[TT];
        float d[TT];
        int xs[TT];
        int v0[R], v1[R];
        float a[R], m[R];
        #pragma unroll
        for (int r = 0; r < R; r++)
            Q::decq(wr + min(r, nr - 1) * row_bytes + (size_t)s * F::SB, lane, v0[r], v1[r], a[r],
                    m[r]);
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            int tt = min(t, nt - 1);
            // 8-byte aligned: in_dim % 32 == 0 and e % 8 == 0.
            x[t] = *reinterpret_cast<const int2*>(xq + (size_t)tt * in_dim + e);
            d[t] = xd[(size_t)tt * nblk + (e >> 5)];
            if (Q::MIN) xs[t] = dp4a(0x01010101, x[t].y, dp4a(0x01010101, x[t].x, 0));
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            #pragma unroll
            for (int t = 0; t < TT; t++) {
                int dot = dp4a(v1[r], x[t].y, dp4a(v0[r], x[t].x, 0));
                // Explicit roundings: the same in every tile size, so one
                // token's result does not depend on the tokens beside it.
                if (Q::MIN)
                    acc[r][t] = mmq_acc(acc[r][t], d[t], a[r], m[r], dot, xs[t]);
                else
                    acc[r][t] = __fmaf_rn(__fmul_rn(d[t], a[r]), (float)dot, acc[r][t]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            float v = warp_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt) Y[(size_t)(t0 + t) * out_dim + row0 + r] = v;
        }
}

// Q4_K, laid out as its float qmatvec: each lane reads 8 bytes of quants and
// uses both nibbles (sub-blocks 2g and 2g + 1), 16 lanes to a superblock and
// two superblocks per step; the half-warp shares each block's 16-byte header.
// Every tile size, one token included, uses this, so they agree exactly.
template <int TT, int R>
__device__ __forceinline__ void qmmq_q4k(const u8* __restrict__ W,
                                         const signed char* __restrict__ Xq,
                                         const float* __restrict__ Xd, float* __restrict__ Y,
                                         int out_dim, int in_dim, int n_tok, int t0) {
    int row0 = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    int lane = threadIdx.x & 31;
    if (row0 >= out_dim) return;
    int nr = min(R, out_dim - row0);
    int nt = min(TT, n_tok - t0);
    int nsb = in_dim >> 8;
    int nblk = in_dim >> 5;
    size_t row_bytes = (size_t)nsb * FmtQ4_K::SB;
    const u8* wr = W + (size_t)row0 * row_bytes;
    const signed char* xq = Xq + (size_t)t0 * in_dim;
    const float* xd = Xd + (size_t)t0 * nblk;
    int l16 = lane & 15;
    int g = l16 >> 2, off = (l16 & 3) * 8;  // bytes 32g + off.. of the quants
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int t = 0; t < TT; t++) acc[r][t] = 0.0f;
    #pragma unroll 2
    for (int s = lane >> 4; s < nsb; s += 2) {
        u64 hl[R], hh[R], q[R];
        #pragma unroll
        for (int r = 0; r < R; r++) {
            const u8* b = wr + min(r, nr - 1) * row_bytes + (size_t)s * FmtQ4_K::SB;
            hl[r] = ld8_a8(b);
            hh[r] = ld8_a8(b + 8);
            q[r] = ld8_a8(b + 16 + g * 32 + off);
        }
        // Low nibbles: elements 64g + off.. (sub-block 2g); high: 32 later.
        int e = (s << 8) + g * 64 + off;
        int2 x0[TT], x1[TT];
        float d0[TT], d1[TT];
        int s0[TT], s1[TT];
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            int tt = min(t, nt - 1);
            const signed char* p = xq + (size_t)tt * in_dim + e;
            x0[t] = *reinterpret_cast<const int2*>(p);
            x1[t] = *reinterpret_cast<const int2*>(p + 32);
            const float* dp = xd + (size_t)tt * nblk + (e >> 5);
            d0[t] = dp[0];
            d1[t] = dp[1];
            s0[t] = dp4a(0x01010101, x0[t].y, dp4a(0x01010101, x0[t].x, 0));
            s1[t] = dp4a(0x01010101, x1[t].y, dp4a(0x01010101, x1[t].x, 0));
        }
        #pragma unroll
        for (int r = 0; r < R; r++) {
            float sc0, mn0, sc1, mn1;
            k4_pair(hl[r], hh[r], g, sc0, mn0, sc1, mn1);
            unsigned lo = (unsigned)q[r], hi = (unsigned)(q[r] >> 32);
            int l0 = lo & 0x0F0F0F0F, l1 = hi & 0x0F0F0F0F;
            int h0 = (lo >> 4) & 0x0F0F0F0F, h1 = (hi >> 4) & 0x0F0F0F0F;
            #pragma unroll
            for (int t = 0; t < TT; t++) {
                int dl = dp4a(l1, x0[t].y, dp4a(l0, x0[t].x, 0));
                int dh = dp4a(h1, x1[t].y, dp4a(h0, x1[t].x, 0));
                acc[r][t] = mmq_acc(acc[r][t], d0[t], sc0, mn0, dl, s0[t]);
                acc[r][t] = mmq_acc(acc[r][t], d1[t], sc1, mn1, dh, s1[t]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int t = 0; t < TT; t++) {
            float v = warp_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt) Y[(size_t)(t0 + t) * out_dim + row0 + r] = v;
        }
}

// The integer kernel of a format: qmmq, or a format's own layout.
template <class F, class Q, int TT, int R>
struct Mmq {
    __device__ static void run(const u8* W, const signed char* Xq, const float* Xd, float* Y,
                               int out_dim, int in_dim, int n_tok, int t0) {
        qmmq<F, Q, TT, R>(W, Xq, Xd, Y, out_dim, in_dim, n_tok, t0);
    }
};
template <int TT, int R>
struct Mmq<FmtQ4_K, MmqQ4_K, TT, R> {
    __device__ static void run(const u8* W, const signed char* Xq, const float* Xd, float* Y,
                               int out_dim, int in_dim, int n_tok, int t0) {
        qmmq_q4k<TT, R>(W, Xq, Xd, Y, out_dim, in_dim, n_tok, t0);
    }
};

// Up to this many matrices in one grouped matvec launch.
#define GROUP_MAX 16

// The weight pointers of a grouped matvec, passed by value.
struct GroupPtrs {
    const u8* p[GROUP_MAX];
};

// mmq<TT>_NAME: the integer kernel for tiles of TT tokens (one included), with
// R<TT> rows per warp (QFmt::mmq_rows on the host; what measured fastest).
// matvec_NAME is the float kernel for one token, for the Gemma 4 decode.
#define MMQ_KERNEL(NAME, FMT, MMQ, ROWS, TT)                                             \
    extern "C" __global__ void mmq##TT##_##NAME(const u8* __restrict__ W,                \
                                                const signed char* __restrict__ Xq,       \
                                                const float* __restrict__ Xd,             \
                                                float* __restrict__ Y, int out_dim,        \
                                                int in_dim, int n_tok) {                   \
        Mmq<FMT, MMQ, TT, ROWS>::run(W, Xq, Xd, Y, out_dim, in_dim, n_tok, blockIdx.y * TT); \
    }

#define QUANT_KERNELS(NAME, FMT, MMQ, R1, R2, R4, R8)                                    \
    MMQ_KERNEL(NAME, FMT, MMQ, R1, 1)                                                    \
    MMQ_KERNEL(NAME, FMT, MMQ, R2, 2)                                                    \
    MMQ_KERNEL(NAME, FMT, MMQ, R4, 4)                                                    \
    MMQ_KERNEL(NAME, FMT, MMQ, R8, 8)                                                    \
    extern "C" __global__ void matvec_##NAME(const u8* __restrict__ W,                   \
                                             const float* __restrict__ X,                \
                                             float* __restrict__ Y, int out_dim,          \
                                             int in_dim, int n_tok) {                     \
        qmatvec<FMT>(W, X, Y, out_dim, in_dim, n_tok, blockIdx.y);                       \
    }                                                                                    \
    /* One matvec per matrix in W, all the same shape: matrix e = blockIdx.y   */        \
    /* reads X + e * x_stride and writes Y + e * out_dim.                      */        \
    extern "C" __global__ void gmatvec_##NAME(GroupPtrs W, const float* __restrict__ X,  \
                                              float* __restrict__ Y, int out_dim,         \
                                              int in_dim, int x_stride) {                 \
        int e = blockIdx.y;                                                              \
        qmatvec<FMT>(W.p[e], X + (size_t)e * x_stride, Y + (size_t)e * out_dim,          \
                        out_dim, in_dim, 1, 0);                                          \
    }

QUANT_KERNELS(q4_0, FmtQ4_0, MmqQ4_0, 2, 2, 2, 2)
QUANT_KERNELS(q8_0, FmtQ8_0, MmqQ8_0, 2, 2, 2, 2)
QUANT_KERNELS(q5_0, FmtQ5_0, MmqQ5_0, 2, 2, 2, 2)
QUANT_KERNELS(q4_k, FmtQ4_K, MmqQ4_K, 1, 2, 2, 4)
QUANT_KERNELS(q5_k, FmtQ5_K, MmqQ5_K, 2, 4, 4, 4)
QUANT_KERNELS(q6_k, FmtQ6_K, MmqQ6_K, 1, 1, 1, 1)

// ---------------------------------------------------------------------------
// Tensor-core integer matmul for prompts (sm_80 and later): a block computes
// TC_BM rows x TC_BN tokens. For each superblock its warps decode the tile's
// weights to signed bytes with the format's decq, a row per warp step as the
// mmq kernels do, into shared memory beside the tile's quantized inputs; then
// mma.sync multiplies a sub-block at a time (32 weights, or 16 for Q6_K,
// whose scales cover 16) to exact int32 dots, scaled as mmq_acc scales them.
// A weight is read once per TC_BN tokens, not once per 8. The dots are summed
// in another order than in the mmq kernels, so a token's result here differs
// from theirs in the last bits; the host uses these only from TC_MIN_TOKENS
// tokens, so drafts are still checked with the numbers decoding computes.
// ---------------------------------------------------------------------------
#define TC_BM 64
#define TC_BN 64
#define TC_THREADS 128
// Bytes per row of the shared tiles: 256 + 16, so the 32 four-byte fragment
// loads of a warp (8 rows x 4 offsets) fall in 32 different banks.
#define TC_LD 272

// One k-step of SUB weights: the mma and its fragments, loaded from tiles of
// TC_LD-byte rows (PTX ISA, "Matrix fragments for mma.m16n8k32/k16" with
// .s8: g = lane / 4 picks the row or token, q = lane % 4 the bytes).
template <int SUB>
struct TcStep;
template <>
struct TcStep<32> {
    static const int AR = 4, BR = 2;
    __device__ static void lda(int* a, const signed char* t, int k0, int g, int q) {
        const signed char* p = t + g * TC_LD + k0 + q * 4;
        a[0] = *reinterpret_cast<const int*>(p);
        a[1] = *reinterpret_cast<const int*>(p + 8 * TC_LD);
        a[2] = *reinterpret_cast<const int*>(p + 16);
        a[3] = *reinterpret_cast<const int*>(p + 8 * TC_LD + 16);
    }
    __device__ static void ldb(int* b, const signed char* t, int k0, int g, int q) {
        const signed char* p = t + g * TC_LD + k0 + q * 4;
        b[0] = *reinterpret_cast<const int*>(p);
        b[1] = *reinterpret_cast<const int*>(p + 16);
    }
    __device__ static void mma(int* c, const int* a, const int* b) {
#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
    }
};
template <>
struct TcStep<16> {
    static const int AR = 2, BR = 1;
    __device__ static void lda(int* a, const signed char* t, int k0, int g, int q) {
        const signed char* p = t + g * TC_LD + k0 + q * 4;
        a[0] = *reinterpret_cast<const int*>(p);
        a[1] = *reinterpret_cast<const int*>(p + 8 * TC_LD);
    }
    __device__ static void ldb(int* b, const signed char* t, int k0, int g, int q) {
        b[0] = *reinterpret_cast<const int*>(t + g * TC_LD + k0 + q * 4);
    }
    __device__ static void mma(int* c, const int* a, const int* b) {
#if __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(b[0]));
#endif
    }
};

// Y = W x for the tile of rows blockIdx.x * TC_BM.. and tokens blockIdx.y *
// TC_BN..; inputs as for qmmq. in_dim must be a multiple of 256. Four warps
// in a 2 x 2 grid, each computing 32 rows x 32 tokens (2 x 4 mma tiles).
template <class F, class Q, int SUB>
__device__ __forceinline__ void qmmq_tc(const u8* __restrict__ W,
                                        const signed char* __restrict__ Xq,
                                        const float* __restrict__ Xd, float* __restrict__ Y,
                                        int out_dim, int in_dim, int n_tok) {
    typedef TcStep<SUB> S;
    const int NS = 256 / SUB;      // sub-blocks per superblock
    const int LPS = SUB / 8;       // lanes per sub-block in decq
    __shared__ __align__(16) signed char wt[TC_BM * TC_LD];
    __shared__ __align__(16) signed char xt[TC_BN * TC_LD];
    __shared__ float wa[TC_BM][NS];
    __shared__ float wm[TC_BM][Q::MIN ? NS : 1];
    __shared__ float xd[TC_BN][8];
    __shared__ int xsum[TC_BN][Q::MIN ? 8 : 1];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, q = lane & 3;
    int row0 = blockIdx.x * TC_BM, t0 = blockIdx.y * TC_BN;
    int nsb = in_dim >> 8, nblk = in_dim >> 5;
    size_t row_bytes = (size_t)nsb * F::SB;
    int wr = (warp & 1) * 32, wn = (warp >> 1) * 32;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int k = 0; k < 4; k++) acc[i][j][k] = 0.0f;
    for (int s = 0; s < nsb; s++) {
        // Rows and tokens past the end repeat the last one; their results
        // are not stored.
        for (int r = warp; r < TC_BM; r += TC_THREADS / 32) {
            int row = min(row0 + r, out_dim - 1);
            int v0, v1;
            float a, m;
            Q::decq(W + (size_t)row * row_bytes + (size_t)s * F::SB, lane, v0, v1, a, m);
            *reinterpret_cast<int2*>(wt + r * TC_LD + lane * 8) = make_int2(v0, v1);
            if (lane % LPS == 0) {
                wa[r][lane / LPS] = a;
                if (Q::MIN) wm[r][lane / LPS] = m;
            }
        }
        for (int i = threadIdx.x; i < TC_BN * 16; i += TC_THREADS) {
            int t = i >> 4, c = i & 15;
            int tok = min(t0 + t, n_tok - 1);
            *reinterpret_cast<int4*>(xt + t * TC_LD + c * 16) =
                *reinterpret_cast<const int4*>(Xq + (size_t)tok * in_dim + s * 256 + c * 16);
        }
        for (int i = threadIdx.x; i < TC_BN * 8; i += TC_THREADS) {
            int t = i >> 3, b = i & 7;
            int tok = min(t0 + t, n_tok - 1);
            xd[t][b] = Xd[(size_t)tok * nblk + s * 8 + b];
        }
        __syncthreads();
        if (Q::MIN) {
            for (int i = threadIdx.x; i < TC_BN * 8; i += TC_THREADS) {
                int t = i >> 3, b = i & 7;
                const int* p = reinterpret_cast<const int*>(xt + t * TC_LD + b * 32);
                int sum = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++) sum = dp4a(0x01010101, p[k], sum);
                xsum[t][b] = sum;
            }
            __syncthreads();
        }
        #pragma unroll 2
        for (int j = 0; j < NS; j++) {
            int k0 = j * SUB, xb = k0 >> 5;
            int a[2][S::AR], b[4][S::BR], c[2][4][4];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) S::lda(a[mt], wt + (wr + mt * 16) * TC_LD, k0, g, q);
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) S::ldb(b[nt], xt + (wn + nt * 8) * TC_LD, k0, g, q);
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) c[mt][nt][k] = 0;
                    S::mma(c[mt][nt], a[mt], b[nt]);
                }
            // c[mt][nt][k]: row wr + 16mt + g + 8(k / 2), token wn + 8nt + 2q + k % 2.
            float ra[2][2], rm[2][2], td[4][2];
            int ts[4][2];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    int r = wr + mt * 16 + g + h * 8;
                    ra[mt][h] = wa[r][j];
                    rm[mt][h] = Q::MIN ? wm[r][j] : 0.0f;
                }
            #pragma unroll
            for (int nt = 0; nt < 4; nt++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    int t = wn + nt * 8 + q * 2 + e;
                    td[nt][e] = xd[t][xb];
                    ts[nt][e] = Q::MIN ? xsum[t][xb] : 0;
                }
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int nt = 0; nt < 4; nt++)
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int h = k >> 1, e = k & 1;
                        if (Q::MIN)
                            acc[mt][nt][k] = mmq_acc(acc[mt][nt][k], td[nt][e], ra[mt][h],
                                                     rm[mt][h], c[mt][nt][k], ts[nt][e]);
                        else
                            acc[mt][nt][k] = __fmaf_rn(__fmul_rn(td[nt][e], ra[mt][h]),
                                                       (float)c[mt][nt][k], acc[mt][nt][k]);
                    }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int row = row0 + wr + mt * 16 + g + (k >> 1) * 8;
                int tok = t0 + wn + nt * 8 + q * 2 + (k & 1);
                if (row < out_dim && tok < n_tok) Y[(size_t)tok * out_dim + row] = acc[mt][nt][k];
            }
}

// mmqtc_NAME: qmmq_tc for a format whose decq scales cover SUB weights.
#define TC_KERNEL(NAME, FMT, MMQ, SUB)                                                   \
    extern "C" __global__ void __launch_bounds__(TC_THREADS)                             \
        mmqtc_##NAME(const u8* __restrict__ W, const signed char* __restrict__ Xq,       \
                     const float* __restrict__ Xd, float* __restrict__ Y, int out_dim,   \
                     int in_dim, int n_tok) {                                            \
        qmmq_tc<FMT, MMQ, SUB>(W, Xq, Xd, Y, out_dim, in_dim, n_tok);                    \
    }

TC_KERNEL(q4_0, FmtQ4_0, MmqQ4_0, 32)
TC_KERNEL(q8_0, FmtQ8_0, MmqQ8_0, 32)
TC_KERNEL(q5_0, FmtQ5_0, MmqQ5_0, 32)
TC_KERNEL(q4_k, FmtQ4_K, MmqQ4_K, 32)
TC_KERNEL(q5_k, FmtQ5_K, MmqQ5_K, 32)
TC_KERNEL(q6_k, FmtQ6_K, MmqQ6_K, 16)


// In place: h[i] += o[i].
extern "C" __global__ void add_inplace(float* __restrict__ h, const float* __restrict__ o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += o[i];
}

// y[t] = x[t] * w / sqrt(mean(x[t]^2) + eps) for each of the n_tok rows of
// length n; one block (of up to 1024 threads) per row.
extern "C" __global__ void rms_norm_rows(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ y, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float part[32];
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

// rms_norm_rows that also writes y quantized (n % 32 == 0, so each warp's 32
// elements are one block).
extern "C" __global__ void rms_norm_rows_q8(const float* __restrict__ x,
                                            const float* __restrict__ w, float* __restrict__ y,
                                            signed char* __restrict__ yq,
                                            float* __restrict__ yd, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float part[32];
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * inv * w[i];
        yr[i] = v;
        q8_store(v, yq, yd, (size_t)blockIdx.x * n + i);
    }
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
// rope_f32_multi_head does on the CPU. One thread per pair. The position is
// `pos`, plus `*posd` if given (so a captured graph serves every position).
extern "C" __global__ void rope_pairs(float* __restrict__ x, int n_heads, int head_dim,
                                      int pos, float theta, const int* __restrict__ posd) {
    int half = head_dim >> 1;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_heads * half) return;
    if (posd) pos += *posd;
    int h = t / half, i = t - h * half;
    float freq = 1.0f / powf(theta, (float)(2 * i) / (float)head_dim);
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    float* p = x + (size_t)h * head_dim + 2 * i;
    float x0 = p[0], x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

// Attention of one query over `seq_len` cached positions (K, V: rows of
// n_head_kv * head_dim). One block per query head: warps compute the q.k
// scores, then each thread one output dimension. `scores` is scratch with
// `stride` floats per head. With outq (head_dim % 32 == 0), the output is
// also quantized for the mmq kernels into outq and outd, as quantize_q8
// would: each warp writes 32 consecutive dimensions. `*seqd`, if given, is
// added to seq_len (stride must then cover the sum).
extern "C" __global__ void attn_decode(const float* __restrict__ q, const float* __restrict__ K,
                                       const float* __restrict__ V, float* __restrict__ out,
                                       float* __restrict__ scores, int seq_len, int stride,
                                       int n_head, int n_head_kv, int head_dim, float scale,
                                       signed char* __restrict__ outq, float* __restrict__ outd,
                                       const int* __restrict__ seqd) {
    __shared__ float red[32];
    if (seqd) seq_len += *seqd;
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
        if (outq) q8_store(acc, outq, outd, (size_t)h * head_dim + d);
    }
}

// The new key and value rows (`rows` floats each) into the caches K and V
// from row `*seqd` on, and into `out` as [k | v]. One thread per float.
extern "C" __global__ void kv_append(const float* __restrict__ k, const float* __restrict__ v,
                                     float* __restrict__ K, float* __restrict__ V,
                                     float* __restrict__ out, int rows, int kv_dim,
                                     const int* __restrict__ seqd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    size_t at = (size_t)*seqd * kv_dim + i;
    float kv = k[i], vv = v[i];
    K[at] = kv;
    V[at] = vv;
    out[i] = kv;
    out[rows + i] = vv;
}

// ---- Gemma 4 decode --------------------------------------------------------

// In place: g = gelu(g) * u (tanh approximation, as ggml's gelu).
extern "C" __global__ void gelu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    float t = tanhf(0.7978845608f * x * (1.0f + 0.044715f * x * x));
    g[i] = 0.5f * x * (1.0f + t) * u[i];
}

// y[t] = x[t] / sqrt(mean(x[t]^2) + eps), rms_norm_rows without a weight.
extern "C" __global__ void rms_norm_plain(const float* __restrict__ x, float* __restrict__ y,
                                         int n, float eps) {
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * inv;
}

// The Gemma 4 decode reads the token's position from device memory (an int
// stored in a float slot of its input), so one captured graph serves every
// position.
__device__ __forceinline__ int dev_pos(const float* posf) { return __float_as_int(*posf); }

// NeoX-style RoPE on `n_heads` heads of `head_dim`: pairs (i, i + half) for
// the `half` frequencies given. The angle is computed and reduced to
// [0, 2pi) in double, as precise as the CPU's, and its sine and cosine in
// float (double sin/cos are slow on consumer GPUs).
extern "C" __global__ void rope_neox_freqs(float* __restrict__ x, int n_heads, int head_dim,
                                           const double* __restrict__ freqs, int half,
                                           const float* __restrict__ posf) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_heads * half) return;
    int pos = dev_pos(posf);
    int h = t / half, i = t - h * half;
    const double two_pi = 6.283185307179586;
    double a = (double)pos * freqs[i];
    a -= floor(a / two_pi) * two_pi;
    float s, c;
    sincosf((float)a, &s, &c);
    float* p = x + (size_t)h * head_dim;
    float x0 = p[i], x1 = p[i + half];
    p[i] = x0 * c - x1 * s;
    p[i + half] = x0 * s + x1 * c;
}

// x = (x + y * w / sqrt(mean(y^2) + eps)) * s, in one block.
extern "C" __global__ void add_norm_scale(float* __restrict__ x, const float* __restrict__ y,
                                          const float* __restrict__ w, int n, float eps,
                                          float s) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += y[i] * y[i];
    ss = block_reduce(ss, red, false);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = (x[i] + y[i] * inv * w[i]) * s;
}

// The token's key and value rows (kv = [k | v], kv_dim each) into row
// `pos` of the caches, or `pos % cap` of a ring, and into `out`.
extern "C" __global__ void kv_store_at(const float* __restrict__ kv, float* __restrict__ K,
                                       float* __restrict__ V, float* __restrict__ out,
                                       int kv_dim, int cap, int ring,
                                       const float* __restrict__ posf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * kv_dim) return;
    int pos = dev_pos(posf);
    size_t row = (size_t)(ring ? pos % cap : pos) * kv_dim;
    float v = kv[i];
    if (i < kv_dim) K[row + i] = v;
    else V[row + i - kv_dim] = v;
    out[i] = v;
}

// Rows of the cache one attention block reads.
#define ATTN_CHUNK 16
// Largest head the split attention handles.
#define ATTN_MAX_HEAD 512
// Warps per attention block (it is launched with 32 * ATTN_WARPS threads).
#define ATTN_WARPS 4

// Rows attended at the device position: all up to it, or a ring's filled rows.
__device__ __forceinline__ int attn_rows(const float* posf, int cap, int ring) {
    int pos = dev_pos(posf);
    return ring ? min(pos + 1, cap) : pos + 1;
}

// Split attention, step 1 (blocks of 32 * ATTN_WARPS threads): block (h, c)
// attends query head h over rows c*ATTN_CHUNK.. of the cache and writes {max score, sum of exp, unnormalized
// output[head_dim]} to part[(h * gridDim.y + c) * (head_dim + 2)]. Blocks
// past the filled rows do nothing.
extern "C" __global__ void attn_split(const float* __restrict__ q, const float* __restrict__ K,
                                      const float* __restrict__ V, float* __restrict__ part,
                                      int n_head, int n_head_kv, int head_dim, float scale,
                                      int cap, int ring, const float* __restrict__ posf) {
    __shared__ float qs[ATTN_MAX_HEAD];
    __shared__ float sc[ATTN_CHUNK];
    __shared__ float red[32];
    // Per-warp partial outputs, summed at the end.
    __shared__ float acc_w[ATTN_WARPS][ATTN_MAX_HEAD];
    const float neg_inf = __int_as_float(0xff800000);
    int h = blockIdx.x, c = blockIdx.y;
    int rows = attn_rows(posf, cap, ring);
    int t0 = c * ATTN_CHUNK;
    if (t0 >= rows) return;
    int nt = min(ATTN_CHUNK, rows - t0);
    int group = max(n_head / max(n_head_kv, 1), 1);
    int kvh = min(h / group, n_head_kv - 1);
    size_t kv_dim = (size_t)n_head_kv * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) qs[i] = q[(size_t)h * head_dim + i];
    __syncthreads();

    // Scores: warp w takes rows w, w + ATTN_WARPS, ..., four at a time so
    // their loads overlap.
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* kb = K + (size_t)t0 * kv_dim + (size_t)kvh * head_dim;
    float mx = neg_inf;
    for (int t = warp; t < nt; t += 4 * ATTN_WARPS) {
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = lane; i < head_dim; i += 32) {
            float qi = qs[i];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int tu = t + u * ATTN_WARPS;
                if (tu < nt) d[u] += qi * kb[(size_t)tu * kv_dim + i];
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int tu = t + u * ATTN_WARPS;
            float v = warp_allsum(d[u]) * scale;
            if (tu < nt) {
                if (lane == 0) sc[tu] = v;
                mx = fmaxf(mx, v);
            }
        }
    }
    mx = block_reduce(mx, red, true);  // also makes every score visible
    float sum = 0.0f;
    for (int t = threadIdx.x; t < nt; t += blockDim.x) {
        float e = expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    sum = block_reduce(sum, red, false);  // and every weight

    // Output: warp w sums its rows for every dimension (lane: d = lane +
    // 32j), then the warps' sums are added.
    const float* vb = V + (size_t)t0 * kv_dim + (size_t)kvh * head_dim;
    float acc[ATTN_MAX_HEAD / 32];
    #pragma unroll
    for (int j = 0; j < ATTN_MAX_HEAD / 32; j++) acc[j] = 0.0f;
    for (int t = warp; t < nt; t += ATTN_WARPS) {
        float e = sc[t];
        const float* vt = vb + (size_t)t * kv_dim;
        #pragma unroll
        for (int j = 0; j < ATTN_MAX_HEAD / 32; j++) {
            int d = lane + 32 * j;
            if (d < head_dim) acc[j] += e * vt[d];
        }
    }
    #pragma unroll
    for (int j = 0; j < ATTN_MAX_HEAD / 32; j++) {
        int d = lane + 32 * j;
        if (d < head_dim) acc_w[warp][d] = acc[j];
    }
    __syncthreads();
    float* p = part + ((size_t)h * gridDim.y + c) * (head_dim + 2);
    if (threadIdx.x == 0) {
        p[0] = mx;
        p[1] = sum;
    }
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < ATTN_WARPS; w++) v += acc_w[w][d];
        p[2 + d] = v;
    }
}

// Split attention, step 2: block h merges head h's partials of the filled
// chunks into out[h * head_dim..].
extern "C" __global__ void attn_combine(const float* __restrict__ part, float* __restrict__ out,
                                        int head_dim, int n_chunks, int cap, int ring,
                                        const float* __restrict__ posf) {
    const float neg_inf = __int_as_float(0xff800000);
    int h = blockIdx.x;
    int used = (attn_rows(posf, cap, ring) + ATTN_CHUNK - 1) / ATTN_CHUNK;
    used = min(used, n_chunks);
    const float* ph = part + (size_t)h * n_chunks * (head_dim + 2);
    float mx = neg_inf;
    for (int c = 0; c < used; c++) mx = fmaxf(mx, ph[(size_t)c * (head_dim + 2)]);
    float total = 0.0f;
    for (int c = 0; c < used; c++) {
        const float* pc = ph + (size_t)c * (head_dim + 2);
        total += pc[1] * expf(pc[0] - mx);
    }
    float inv = total > 0.0f ? 1.0f / total : 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < used; c++) {
            const float* pc = ph + (size_t)c * (head_dim + 2);
            acc += pc[2 + d] * expf(pc[0] - mx);
        }
        out[(size_t)h * head_dim + d] = acc * inv;
    }
}

// In place: y += a * x.
extern "C" __global__ void axpy(float* __restrict__ y, const float* __restrict__ x, float a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// In place: x = cap * tanh(x / cap).
extern "C" __global__ void softcap(float* __restrict__ x, float cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// ---------------------------------------------------------------------------
// Causal attention for a prompt's tokens. A block of 8 warps takes 8 * RW
// query rows: apb heads that share a KV head, for 8 * RW / apb consecutive
// tokens (row r is token r / apb, head r % apb), so each key is loaded once
// for all of them. Warp w owns rows RW*w .. RW*w + RW - 1. Keys come PA_TILE
// at a time into shared memory, where lane j computes key j's scores for the
// warp's rows; the softmax is kept online per row (a running maximum and
// sum, as in flash attention), and each lane accumulates HD / 32 dimensions
// of each row's output from V, which the block's warps read together.
// q: n x n_head * HD (scaled here by scale); K, V: rows of n_head_kv * HD.
// Token t sits at row q0 + t of K and V and sees rows max(0, q0 + t + 1 -
// window) ..= q0 + t (window 0: all of them). out: n x n_head * HD.
// ---------------------------------------------------------------------------
#define PA_TILE 32
#define PA_THREADS 256

template <int HD, int RW>
__device__ __forceinline__ void attn_prefill_t(const float* __restrict__ q,
                                               const float* __restrict__ K,
                                               const float* __restrict__ V,
                                               float* __restrict__ out, int n, int n_head,
                                               int n_head_kv, int q0, int window, float scale,
                                               int apb) {
    const int R = 8 * RW;
    // Rows padded by 4 floats: lane j reads row j 16 bytes at a time, and
    // the 8 lanes of each quarter-warp then fall in different banks.
    const int LD = HD + 4;
    const int NV = HD / 32;
    __shared__ __align__(16) float qs[R * LD];
    __shared__ __align__(16) float kt[PA_TILE * LD];
    const float neg_inf = __int_as_float(0xff800000);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tq = R / apb;
    int t0 = blockIdx.x * tq;
    int h0 = blockIdx.y * apb;
    int kvh = h0 / (n_head / n_head_kv);
    size_t q_dim = (size_t)n_head * HD, kv_dim = (size_t)n_head_kv * HD;
    const float* kb = K + (size_t)kvh * HD;
    const float* vb = V + (size_t)kvh * HD + lane;
    // Rows past the last token repeat it; their results are not stored.
    for (int i = threadIdx.x; i < R * (HD / 4); i += PA_THREADS) {
        int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
        int t = min(t0 + r / apb, n - 1);
        float4 v = *reinterpret_cast<const float4*>(q + (size_t)t * q_dim +
                                                    (size_t)(h0 + r % apb) * HD + d);
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        *reinterpret_cast<float4*>(qs + r * LD + d) = v;
    }
    int p[RW], lo[RW];
    float m[RW], l[RW], acc[RW][NV];
    #pragma unroll
    for (int r = 0; r < RW; r++) {
        p[r] = q0 + min(t0 + (warp * RW + r) / apb, n - 1);
        lo[r] = window > 0 ? max(0, p[r] + 1 - window) : 0;
        m[r] = neg_inf;
        l[r] = 0.0f;
        #pragma unroll
        for (int i = 0; i < NV; i++) acc[r][i] = 0.0f;
    }
    // The keys any row of the block sees.
    int plast = q0 + min(t0 + tq, n) - 1;
    int pfirst = q0 + t0;
    int lofirst = window > 0 ? max(0, pfirst + 1 - window) : 0;
    for (int j0 = lofirst & ~(PA_TILE - 1); j0 <= plast; j0 += PA_TILE) {
        __syncthreads();  // the previous tile is used up; qs is written
        for (int i = threadIdx.x; i < PA_TILE * (HD / 4); i += PA_THREADS) {
            int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
            int j = j0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (j <= plast) v = *reinterpret_cast<const float4*>(kb + (size_t)j * kv_dim + d);
            *reinterpret_cast<float4*>(kt + r * LD + d) = v;
        }
        __syncthreads();
        float s[RW];
        #pragma unroll
        for (int r = 0; r < RW; r++) s[r] = 0.0f;
        const float* kr = kt + lane * LD;
        const float* qw = qs + warp * RW * LD;
        #pragma unroll 8
        for (int d = 0; d < HD; d += 4) {
            float4 k4 = *reinterpret_cast<const float4*>(kr + d);
            #pragma unroll
            for (int r = 0; r < RW; r++) {
                float4 q4 = *reinterpret_cast<const float4*>(qw + r * LD + d);
                s[r] = fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, fmaf(q4.w, k4.w, s[r]))));
            }
        }
        int j = j0 + lane;
        float pr[RW];
        #pragma unroll
        for (int r = 0; r < RW; r++) {
            bool sees = j >= lo[r] && j <= p[r];
            float sv = sees ? s[r] : neg_inf;
            float mn = fmaxf(m[r], warp_max(sv));
            // A row may see none of a tile's keys yet (m and mn both -inf).
            float corr = m[r] == neg_inf ? 0.0f : expf(m[r] - mn);
            pr[r] = sees ? expf(sv - mn) : 0.0f;
            l[r] = l[r] * corr + warp_allsum(pr[r]);
            m[r] = mn;
            #pragma unroll
            for (int i = 0; i < NV; i++) acc[r][i] *= corr;
        }
        int kn = min(PA_TILE, plast + 1 - j0);
        for (int k = 0; k < kn; k++) {
            const float* vr = vb + (size_t)(j0 + k) * kv_dim;
            float vv[NV];
            #pragma unroll
            for (int i = 0; i < NV; i++) vv[i] = vr[32 * i];
            #pragma unroll
            for (int r = 0; r < RW; r++) {
                float pk = __shfl_sync(0xffffffffu, pr[r], k);
                #pragma unroll
                for (int i = 0; i < NV; i++) acc[r][i] = fmaf(pk, vv[i], acc[r][i]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; r++) {
        int row = warp * RW + r;
        int t = t0 + row / apb;
        if (t >= n) continue;
        float inv = 1.0f / l[r];
        float* o = out + (size_t)t * q_dim + (size_t)(h0 + row % apb) * HD + lane;
        #pragma unroll
        for (int i = 0; i < NV; i++) o[32 * i] = acc[r][i] * inv;
    }
}

// attn_prefill_HD: attn_prefill_t for heads of HD with RW rows per warp, as
// many as shared memory holds (PrefillKernel on the host).
#define ATTN_PREFILL(HD, RW)                                                              \
    extern "C" __global__ void __launch_bounds__(PA_THREADS)                              \
        attn_prefill_##HD(const float* __restrict__ q, const float* __restrict__ K,       \
                          const float* __restrict__ V, float* __restrict__ out, int n,    \
                          int n_head, int n_head_kv, int q0, int window, float scale,     \
                          int apb) {                                                      \
        attn_prefill_t<HD, RW>(q, K, V, out, n, n_head, n_head_kv, q0, window, scale, apb); \
    }

ATTN_PREFILL(64, 4)
ATTN_PREFILL(128, 4)
ATTN_PREFILL(256, 1)

// ---------------------------------------------------------------------------
// The same attention on tensor cores (compute capability 8.0 and up), as
// flash attention 2 computes it: q·kᵀ and p·v by mma.sync m16n8k16 with half
// inputs and float sums. A block of TA_WARPS warps takes 16 query rows a
// warp, laid out as in attn_prefill_t (row r: token r / apb, head r % apb).
// Each tile of TA_KT keys goes to shared memory as halves, the keys row by
// row and the values transposed (dimension by dimension), so that every
// fragment is one 32-bit load. A warp keeps its rows' query fragments, the
// scores of the tile and its output in registers: thread lane holds rows
// lane / 4 and lane / 4 + 8 of the warp, columns 2 * (lane % 4) + {0, 1}
// (+ 8 * i) (PTX ISA, "Matrix fragments for mma.m16n8k16"). The scores'
// fragments are the probabilities' fragments as the next mma's A operand.
// The softmax runs in base 2: q is scaled by scale * log2(e).
// ---------------------------------------------------------------------------
#define TA_KT 64
#define TA_WARPS 4

__device__ __forceinline__ unsigned short float_to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Two floats as a half2 (lo in the low 16 bits), rounded to nearest.
__device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
#if __CUDA_ARCH__ >= 800
    unsigned r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return (unsigned)float_to_half(lo) | ((unsigned)float_to_half(hi) << 16);
#endif
}

// c += a · b, m16n8k16, half inputs, float sums.
__device__ __forceinline__ void mma_f16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif

}

template <int HD>
__device__ __forceinline__ void attn_prefill_tc_t(const float* __restrict__ q,
                                                  const float* __restrict__ K,
                                                  const float* __restrict__ V,
                                                  float* __restrict__ out, int n, int n_head,
                                                  int n_head_kv, int q0, int window,
                                                  float scale, int apb) {
    const int R = 16 * TA_WARPS;
    const int NT = TA_KT / 8;  // score tiles of 8 keys
    const int ND = HD / 8;     // output tiles of 8 dimensions
    // Rows padded by 8 halves (16 bytes): the 8 row groups of a fragment
    // load then fall 4 banks apart, and the 4 columns in between.
    const int KLD = HD + 8;
    const int VLD = TA_KT + 8;
    __shared__ __align__(16) unsigned short ks[TA_KT * KLD];
    __shared__ __align__(16) unsigned short vt[HD * VLD];
    const float neg_inf = __int_as_float(0xff800000);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int g = lane >> 2, c2 = (lane & 3) * 2;
    int tq = R / apb;
    int t0 = blockIdx.x * tq;
    int h0 = blockIdx.y * apb;
    int kvh = h0 / (n_head / n_head_kv);
    size_t q_dim = (size_t)n_head * HD, kv_dim = (size_t)n_head_kv * HD;
    const float* kb = K + (size_t)kvh * HD;
    const float* vb = V + (size_t)kvh * HD;

    // This thread's two rows (rows past the last token repeat it; their
    // results are not stored).
    int row[2], tok[2], p[2], lo[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        row[i] = warp * 16 + g + 8 * i;
        tok[i] = t0 + row[i] / apb;
        p[i] = q0 + min(tok[i], n - 1);
        lo[i] = window > 0 ? max(0, p[i] + 1 - window) : 0;
    }
    const float qscale = scale * 1.4426950408889634f;
    unsigned qf[HD / 16][4];
    {
        const float* qr[2];
        #pragma unroll
        for (int i = 0; i < 2; i++)
            qr[i] = q + (size_t)min(tok[i], n - 1) * q_dim + (size_t)(h0 + row[i] % apb) * HD;
        #pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            #pragma unroll
            for (int f = 0; f < 4; f++) {
                // a0: row g, a1: row g + 8, a2/a3: the same 8 columns on.
                const float2 v =
                    *reinterpret_cast<const float2*>(qr[f & 1] + kk * 16 + c2 + 8 * (f >> 1));
                qf[kk][f] = pack_half2(v.x * qscale, v.y * qscale);
            }
        }
    }
    float m[2] = {neg_inf, neg_inf}, l[2] = {0.0f, 0.0f};
    float o[ND][4];
    #pragma unroll
    for (int d = 0; d < ND; d++)
        #pragma unroll
        for (int e = 0; e < 4; e++) o[d][e] = 0.0f;

    // The keys any row of the block sees, and those of this warp.
    int plast = q0 + min(t0 + tq, n) - 1;
    int pfirst = q0 + min(t0, n - 1);
    int lofirst = window > 0 ? max(0, pfirst + 1 - window) : 0;
    int wfirst = q0 + min(t0 + (warp * 16) / apb, n - 1);
    int wlast = q0 + min(t0 + (warp * 16 + 15) / apb, n - 1);
    int wlo = window > 0 ? max(0, wfirst + 1 - window) : 0;
    for (int j0 = lofirst & ~(TA_KT - 1); j0 <= plast; j0 += TA_KT) {
        __syncthreads();  // the previous tile is used up
        for (int i = threadIdx.x; i < TA_KT * (HD / 4); i += 32 * TA_WARPS) {
            int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
            int j = j0 + r;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vv = kv;
            if (j <= plast) {
                kv = *reinterpret_cast<const float4*>(kb + (size_t)j * kv_dim + d);
                vv = *reinterpret_cast<const float4*>(vb + (size_t)j * kv_dim + d);
            }
            *reinterpret_cast<uint2*>(ks + r * KLD + d) =
                make_uint2(pack_half2(kv.x, kv.y), pack_half2(kv.z, kv.w));
            vt[(d + 0) * VLD + r] = float_to_half(vv.x);
            vt[(d + 1) * VLD + r] = float_to_half(vv.y);
            vt[(d + 2) * VLD + r] = float_to_half(vv.z);
            vt[(d + 3) * VLD + r] = float_to_half(vv.w);
        }
        __syncthreads();
        // A tile none of this warp's rows sees.
        if (j0 > wlast || j0 + TA_KT <= wlo) continue;

        float s[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; t++)
            #pragma unroll
            for (int e = 0; e < 4; e++) s[t][e] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < HD / 16; kk++) {
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                const unsigned short* kr = ks + (t * 8 + g) * KLD + kk * 16 + c2;
                mma_f16(s[t], qf[kk], *reinterpret_cast<const unsigned*>(kr),
                        *reinterpret_cast<const unsigned*>(kr + 8));
            }
        }
        // Mask, then the online softmax of each of the two rows; the four
        // threads of a row (lanes 4g .. 4g + 3) share its maximum.
        float mx[2] = {neg_inf, neg_inf};
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int i = e >> 1;
                int j = j0 + t * 8 + c2 + (e & 1);
                if (j < lo[i] || j > p[i]) s[t][e] = neg_inf;
                mx[i] = fmaxf(mx[i], s[t][e]);
            }
        }
        float corr[2], mn[2];
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            mn[i] = fmaxf(m[i], mx[i]);
            // A row may see none of the keys so far (m and mn both -inf).
            corr[i] = m[i] == neg_inf ? 0.0f : exp2f(m[i] - mn[i]);
            m[i] = mn[i];
            l[i] *= corr[i];
        }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int i = e >> 1;
                float pe = s[t][e] == neg_inf ? 0.0f : exp2f(s[t][e] - mn[i]);
                s[t][e] = pe;
                l[i] += pe;
            }
        }
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            o[d][0] *= corr[0];
            o[d][1] *= corr[0];
            o[d][2] *= corr[1];
            o[d][3] *= corr[1];
        }
        // o += p · v, 16 keys at a time.
        #pragma unroll
        for (int kk = 0; kk < TA_KT / 16; kk++) {
            unsigned a[4] = {
                pack_half2(s[2 * kk][0], s[2 * kk][1]),
                pack_half2(s[2 * kk][2], s[2 * kk][3]),
                pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
            };
            #pragma unroll
            for (int d = 0; d < ND; d++) {
                const unsigned short* vr = vt + (d * 8 + g) * VLD + kk * 16 + c2;
                mma_f16(o[d], a, *reinterpret_cast<const unsigned*>(vr),
                        *reinterpret_cast<const unsigned*>(vr + 8));
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= n) continue;
        float inv = 1.0f / l[i];
        float* orow = out + (size_t)tok[i] * q_dim + (size_t)(h0 + row[i] % apb) * HD + c2;
        #pragma unroll
        for (int d = 0; d < ND; d++)
            *reinterpret_cast<float2*>(orow + d * 8) =
                make_float2(o[d][2 * i] * inv, o[d][2 * i + 1] * inv);
    }
}

#define ATTN_PREFILL_TC(HD)                                                               \
    extern "C" __global__ void __launch_bounds__(32 * TA_WARPS)                           \
        attn_prefill_tc_##HD(const float* __restrict__ q, const float* __restrict__ K,    \
                             const float* __restrict__ V, float* __restrict__ out, int n, \
                             int n_head, int n_head_kv, int q0, int window, float scale,  \
                             int apb) {                                                   \
        attn_prefill_tc_t<HD>(q, K, V, out, n, n_head, n_head_kv, q0, window, scale, apb); \
    }

ATTN_PREFILL_TC(64)
ATTN_PREFILL_TC(128)

// ---- A whole prompt layer on the GPU (Muse Glimmer) -------------------------

// For each of the n tokens (blockIdx.y) and `heads` heads of hd (8 per block,
// a warp each): y[t, h] = x[t, h], RMS-normed with w (if given) and rotated
// by RoPE on adjacent pairs (if `rope` is given: n rows of n_rot (cos, sin)
// pairs, for the first n_rot pairs of each head). Rows of x are x_stride
// floats apart, rows of y y_stride: so the queries, keys and values can be
// taken out of one fused projection and the keys and values written straight
// into the cache rows. As the CPU computes it: x * (inv * w), then the pair.
extern "C" __global__ void head_norm_rope(const float* __restrict__ x, int x_stride,
                                          float* __restrict__ y, int y_stride, int heads,
                                          int hd, const float* __restrict__ w, float eps,
                                          const float* __restrict__ rope, int n_rot, int n) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int h = blockIdx.x * 8 + warp, t = blockIdx.y;
    if (h >= heads || t >= n) return;
    const float* xr = x + (size_t)t * x_stride + (size_t)h * hd;
    float* yr = y + (size_t)t * y_stride + (size_t)h * hd;
    float inv = 1.0f;
    if (w) {
        float ss = 0.0f;
        for (int i = lane; i < hd; i += 32) ss += xr[i] * xr[i];
        ss = warp_allsum(ss);
        inv = 1.0f / sqrtf(ss / (float)hd + eps);
    }
    for (int p = lane; p < (hd >> 1); p += 32) {
        float a = xr[2 * p], b = xr[2 * p + 1];
        if (w) {
            a *= inv * w[2 * p];
            b *= inv * w[2 * p + 1];
        }
        if (rope && p < n_rot) {
            const float* cs = rope + ((size_t)t * n_rot + p) * 2;
            float c = cs[0], s = cs[1];
            float a2 = a * c - b * s, b2 = a * s + b * c;
            a = a2;
            b = b2;
        }
        yr[2 * p] = a;
        yr[2 * p + 1] = b;
    }
}

// In place: a *= sigmoid(g) over n elements.
extern "C" __global__ void sigmoid_mul(float* __restrict__ a, const float* __restrict__ g, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= 1.0f / (1.0f + expf(-g[i]));
}
