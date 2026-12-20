// rt_hip.cpp: the HIP and hipBLAS shim behind the rt_tensor Rattle crate.
//
// Every entry point has a plain C signature so that Rattle can declare it in an
// `unsafe extern "C"` block. Device buffers are passed as u64 integers (the
// device address), host slices as (pointer, length) pairs, which is how Rattle
// passes a `&[f32]`. All functions return 0 on success or a HIP error code.
// Every kernel and copy goes through one stream (g_stream), so calls are ordered as issued and
// the whole sequence can be captured into a HIP graph.
//
// Build: see hip/build.sh (hipcc -> librtcuda.a).

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <stdlib.h>

#define BLOCK 256

static hipblasHandle_t g_handle = nullptr;
static hipStream_t g_stream = nullptr;

// ---------------------------------------------------------------- optional profiler
// With RTC_PROFILE=1 in the environment, every launch records an event; rtc_profile_report() prints the
// GPU time between consecutive events per entry point, which is each launch's duration (plus any time
// the GPU sat idle waiting for the host before it).
#define PROF_EVENTS 131072
static int g_prof = 0;
static hipEvent_t g_prof_events[PROF_EVENTS];
static const char *g_prof_names[PROF_EVENTS];
static size_t g_prof_count = 0;

static void prof_mark(const char *name) {
    if (!g_prof || g_prof_count >= PROF_EVENTS) return;
    if (g_prof_events[g_prof_count] == nullptr) hipEventCreate(&g_prof_events[g_prof_count]);
    hipEventRecord(g_prof_events[g_prof_count], g_stream);
    g_prof_names[g_prof_count++] = name;
}
static int g_last_error = 0;
static char g_last_msg[512] = {0};

static int record(hipError_t e, const char *what) {
    if (e != hipSuccess) {
        g_last_error = (int)e;
        snprintf(g_last_msg, sizeof g_last_msg, "%s: %s", what, hipGetErrorString(e));
        return (int)e;
    }
    return 0;
}

static int record_blas(hipblasStatus_t s, const char *what) {
    if (s != HIPBLAS_STATUS_SUCCESS) {
        g_last_error = 1000 + (int)s;
        snprintf(g_last_msg, sizeof g_last_msg, "%s: hipblas status %d", what, (int)s);
        return g_last_error;
    }
    return 0;
}

#define CHECK(expr) do { int _r = record((expr), #expr); if (_r) return _r; } while (0)
#define CHECK_BLAS(expr) do { int _r = record_blas((expr), #expr); if (_r) return _r; } while (0)
#define LAUNCHED() (prof_mark(__func__), record(hipGetLastError(), "kernel launch"))

static inline float *dev(uint64_t p) { return (float *)(uintptr_t)p; }
static inline const int32_t *dev_i32(uint64_t p) { return (const int32_t *)(uintptr_t)p; }

static inline unsigned grid_for(size_t n) {
    size_t g = (n + BLOCK - 1) / BLOCK;
    if (g == 0) g = 1;
    if (g > 8192) g = 8192;
    return (unsigned)g;
}

#define GRID_STRIDE(i, n) for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)

// ---------------------------------------------------------------- memory pool
// hipMalloc and hipFree are slow and synchronizing, so freed blocks are kept
// in free lists by size class and reused. There are eight classes per power of
// two, so a block is at most 12.5% larger than what was asked for.

struct Pool {
    std::vector<std::vector<void *>> free_lists;  // index = size class
    size_t in_use_bytes = 0;
    size_t cached_bytes = 0;
    size_t peak_bytes = 0;
};
static Pool g_pool;

static int size_class(size_t bytes) {
    if (bytes <= 256) return 0;
    int k = 63 - __builtin_clzll((unsigned long long)(bytes - 1));  // 2^k < bytes <= 2^(k+1)
    size_t step = (size_t)1 << (k - 3);
    int f = (int)((bytes - ((size_t)1 << k) + step - 1) / step);    // 1..8
    return (k - 8) * 8 + f;
}

static size_t class_bytes(int c) {
    if (c == 0) return 256;
    int k = 8 + (c - 1) / 8;
    size_t f = (size_t)((c - 1) % 8 + 1);
    return ((size_t)1 << k) + f * ((size_t)1 << (k - 3));
}

extern "C" {

int rtc_device_count(void) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) return 0;
    return n;
}

int rtc_init(int device) {
    CHECK(hipSetDevice(device));
    CHECK(hipFree(0));  // establish the context now
    if (g_handle == nullptr) CHECK_BLAS(hipblasCreate(&g_handle));
    if (g_pool.free_lists.empty()) g_pool.free_lists.assign(512, std::vector<void *>());
    if (g_stream == nullptr) CHECK(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
    CHECK_BLAS(hipblasSetStream(g_handle, g_stream));
    const char *prof = getenv("RTC_PROFILE");
    g_prof = prof != nullptr && prof[0] != '\0' && prof[0] != '0';
    return 0;
}

// 1 lets hipBLAS use TF32 tensor cores for SGEMM (faster, ~1e-3 relative error); 0 keeps full FP32.
// No-op on ROCm/hipBLAS: there is no TF32 math mode. Returns 0 unconditionally.
int rtc_set_tf32(int enabled) {
    (void)enabled;
    return 0;
}

int rtc_sync(void) {
    CHECK(hipDeviceSynchronize());
    return 0;
}

// The last recorded error code, then clears it. 0 means none.
int rtc_last_error(void) {
    int e = g_last_error;
    g_last_error = 0;
    return e;
}

// Copies the last error message into buf (a Rattle `&mut [u8]`), returns the length written.
size_t rtc_last_message(uint8_t *buf, size_t len) {
    size_t n = strlen(g_last_msg);
    if (n > len) n = len;
    memcpy(buf, g_last_msg, n);
    return n;
}

const char *rtc_device_name(int device) {
    static hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return "unknown";
    return prop.name;
}

// Allocates `bytes` on the device. Returns the address, or 0 on failure.
uint64_t rtc_malloc(size_t bytes) {
    if (bytes == 0) bytes = 1;
    int c = size_class(bytes);
    size_t rounded = class_bytes(c);
    void *p = nullptr;
    if (g_pool.free_lists.size() > (size_t)c && !g_pool.free_lists[c].empty()) {
        p = g_pool.free_lists[c].back();
        g_pool.free_lists[c].pop_back();
        g_pool.cached_bytes -= rounded;
    } else {
        hipError_t e = hipMalloc(&p, rounded);
        if (e != hipSuccess) {
            // Try again after returning the cache to the driver.
            for (auto &list : g_pool.free_lists) {
                for (void *q : list) hipFree(q);
                list.clear();
            }
            g_pool.cached_bytes = 0;
            hipGetLastError();
            e = hipMalloc(&p, rounded);
            if (e != hipSuccess) {
                record(e, "hipMalloc");
                return 0;
            }
        }
    }
    g_pool.in_use_bytes += rounded;
    if (g_pool.in_use_bytes > g_pool.peak_bytes) g_pool.peak_bytes = g_pool.in_use_bytes;
    return (uint64_t)(uintptr_t)p;
}

int rtc_free(uint64_t p, size_t bytes) {
    if (p == 0) return 0;
    if (bytes == 0) bytes = 1;
    int c = size_class(bytes);
    size_t rounded = class_bytes(c);
    g_pool.in_use_bytes -= rounded;
    g_pool.cached_bytes += rounded;
    if (g_pool.free_lists.size() <= (size_t)c) g_pool.free_lists.resize(c + 1);
    g_pool.free_lists[c].push_back((void *)(uintptr_t)p);
    return 0;
}

size_t rtc_bytes_in_use(void) { return g_pool.in_use_bytes; }
size_t rtc_bytes_peak(void) { return g_pool.peak_bytes; }

int rtc_upload(uint64_t dst, const float *src, size_t n) {
    CHECK(hipMemcpyAsync(dev(dst), src, n * sizeof(float), hipMemcpyHostToDevice, g_stream));
    CHECK(hipStreamSynchronize(g_stream));
    return 0;
}

int rtc_upload_i32(uint64_t dst, const int32_t *src, size_t n) {
    CHECK(hipMemcpyAsync((void *)(uintptr_t)dst, src, n * sizeof(int32_t), hipMemcpyHostToDevice, g_stream));
    CHECK(hipStreamSynchronize(g_stream));
    return 0;
}

int rtc_download(float *dst, size_t n, uint64_t src) {
    CHECK(hipMemcpyAsync(dst, dev(src), n * sizeof(float), hipMemcpyDeviceToHost, g_stream));
    CHECK(hipStreamSynchronize(g_stream));
    return 0;
}

int rtc_copy(uint64_t dst, uint64_t src, size_t n) {
    CHECK(hipMemcpyAsync(dev(dst), dev(src), n * sizeof(float), hipMemcpyDeviceToDevice, g_stream));
    prof_mark("rtc_copy");
    return 0;
}

}  // extern "C"

// A device scratch buffer of at least `floats` values, grown as needed and never freed. Every
// launch is on one stream, so one buffer serves all of them.
static float *scratch(size_t floats) {
    static float *buf = nullptr;
    static size_t have = 0;
    if (floats > have) {
        if (buf != nullptr) hipFree(buf);
        size_t want = floats < 16384 ? 16384 : floats;
        if (record(hipMalloc(&buf, want * sizeof(float)), "hipMalloc scratch") != 0) {
            buf = nullptr;
            have = 0;
            return nullptr;
        }
        have = want;
    }
    return buf;
}

// ---------------------------------------------------------------- kernels

__global__ void k_fill(float *x, size_t n, float v) { GRID_STRIDE(i, n) x[i] = v; }

__device__ __forceinline__ float binop(int op, float a, float b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        default: return a / b;
    }
}

__global__ void k_binary(int op, float *out, const float *a, const float *b, size_t n) {
    GRID_STRIDE(i, n) out[i] = binop(op, a[i], b[i]);
}

// a is [rows, cols], b is [cols]
__global__ void k_binary_bcast_row(int op, float *out, const float *a, const float *b, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) out[i] = binop(op, a[i], b[i % cols]);
}

// a is [rows, cols], b is [rows]
__global__ void k_binary_bcast_col(int op, float *out, const float *a, const float *b, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) out[i] = binop(op, a[i], b[i / cols]);
}

// a is [outer, mid, inner], b is [outer, inner]
__global__ void k_binary_bcast_mid(int op, float *out, const float *a, const float *b, size_t outer, size_t mid, size_t inner) {
    size_t n = outer * mid * inner;
    GRID_STRIDE(i, n) {
        size_t o = i / (mid * inner);
        size_t in = i % inner;
        out[i] = binop(op, a[i], b[o * inner + in]);
    }
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float unary_fwd(int op, float x, float p0, float p1) {
    switch (op) {
        case 0: return -x;
        case 1: return expf(x);
        case 2: return logf(x);
        case 3: return sqrtf(x);
        case 4: return rsqrtf(x);
        case 5: return x * x;
        case 6: return x > 0.0f ? x : 0.0f;
        case 7: return x * sigmoidf_(x);
        case 8: return tanhf(x);
        case 9: return sinf(x);
        case 10: return cosf(x);
        case 11: return x * p0;
        case 12: return x + p0;
        case 13: return powf(x, p0);
        case 14: return fminf(fmaxf(x, p0), p1);
        case 15: return fabsf(x);
        case 16: return sigmoidf_(x);
        case 17: return 1.0f / x;
        default: return x;
    }
}

// The derivative f'(x) of each unary op.
__device__ __forceinline__ float unary_deriv(int op, float x, float p0, float p1) {
    switch (op) {
        case 0: return -1.0f;
        case 1: return expf(x);
        case 2: return 1.0f / x;
        case 3: return 0.5f * rsqrtf(x);
        case 4: { float r = rsqrtf(x); return -0.5f * r * r * r; }
        case 5: return 2.0f * x;
        case 6: return x > 0.0f ? 1.0f : 0.0f;
        case 7: { float s = sigmoidf_(x); return s * (1.0f + x * (1.0f - s)); }
        case 8: { float t = tanhf(x); return 1.0f - t * t; }
        case 9: return cosf(x);
        case 10: return -sinf(x);
        case 11: return p0;
        case 12: return 1.0f;
        case 13: return p0 * powf(x, p0 - 1.0f);
        case 14: return (x >= p0 && x <= p1) ? 1.0f : 0.0f;
        case 15: return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        case 16: { float s = sigmoidf_(x); return s * (1.0f - s); }
        case 17: return -1.0f / (x * x);
        default: return 1.0f;
    }
}

__global__ void k_unary(int op, float *out, const float *x, size_t n, float p0, float p1) {
    GRID_STRIDE(i, n) out[i] = unary_fwd(op, x[i], p0, p1);
}

// dx = dout * f'(x)
__global__ void k_unary_bwd(int op, float *dx, const float *dout, const float *x, size_t n, float p0, float p1) {
    GRID_STRIDE(i, n) dx[i] = dout[i] * unary_deriv(op, x[i], p0, p1);
}

// x is [rows, 2*cols]: out[r, c] = x[r, c] * sigmoid(x[r, cols + c])
__global__ void k_glu(float *out, const float *x, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) {
        size_t r = i / cols, c = i % cols;
        float a = x[r * 2 * cols + c];
        float g = x[r * 2 * cols + cols + c];
        out[i] = a * sigmoidf_(g);
    }
}

__global__ void k_glu_bwd(float *dx, const float *dout, const float *x, size_t rows, size_t cols) {
    size_t n = rows * cols;
    GRID_STRIDE(i, n) {
        size_t r = i / cols, c = i % cols;
        float a = x[r * 2 * cols + c];
        float g = x[r * 2 * cols + cols + c];
        float s = sigmoidf_(g);
        float d = dout[i];
        dx[r * 2 * cols + c] = d * s;
        dx[r * 2 * cols + cols + c] = d * a * s * (1.0f - s);
    }
}

__global__ void k_axpy(float a, const float *x, float *y, size_t n) { GRID_STRIDE(i, n) y[i] = fmaf(a, x[i], y[i]); }

// Block-wide reductions in shared memory. blockDim.x must be a power of two <= 1024.
__device__ __forceinline__ float block_sum(float v, float *shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) shared[threadIdx.x] += shared[threadIdx.x + s];
        __syncthreads();
    }
    float r = shared[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_max(float v, float *shared) {
    shared[threadIdx.x] = v;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + s]);
        __syncthreads();
    }
    float r = shared[0];
    __syncthreads();
    return r;
}

// One block per row. op: 0 sum, 1 max, 2 mean, 3 sum of squares.
__global__ void k_reduce_rows(int op, float *out, const float *x, size_t rows, size_t cols) {
    __shared__ float shared[BLOCK];
    const float *row = x + (size_t)blockIdx.x * cols;
    if (op == 1) {
        float m = -INFINITY;
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);
        m = block_max(m, shared);
        if (threadIdx.x == 0) out[blockIdx.x] = m;
    } else {
        float s = 0.0f;
        for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
            float v = row[c];
            s += (op == 3) ? v * v : v;
        }
        s = block_sum(s, shared);
        if (threadIdx.x == 0) out[blockIdx.x] = (op == 2) ? s / (float)cols : s;
    }
}

// out[c] = sum over rows of x[r, c]
// Column sums of `outer` matrices [rows, cols], the hot reduction behind every bias and LayerNorm
// gradient. A block of 32 x 8 threads covers 32 columns and a stripe of `rows_per_block` rows (blockIdx.y
// picks the stripe, blockIdx.z the matrix); the stripes' partial sums go to `partial`, which
// k_colsum_finish adds up, so the result is deterministic and every load is coalesced.
__global__ void k_colsum_partials(float *partial, const float *x, size_t rows, size_t cols, size_t rows_per_block, size_t chunks) {
    __shared__ float sh[8][33];
    size_t o = blockIdx.z;
    size_t c = (size_t)blockIdx.x * 32 + threadIdx.x;
    size_t r0 = (size_t)blockIdx.y * rows_per_block;
    size_t r1 = r0 + rows_per_block;
    if (r1 > rows) r1 = rows;
    const float *m = x + o * rows * cols;
    float s = 0.0f;
    if (c < cols) {
        for (size_t r = r0 + threadIdx.y; r < r1; r += 8) s += m[r * cols + c];
    }
    sh[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        float t = 0.0f;
        for (int y = 0; y < 8; y++) t += sh[y][threadIdx.x];
        partial[(o * chunks + blockIdx.y) * cols + c] = t;
    }
}

__global__ void k_colsum_finish(float *out, const float *partial, size_t outer, size_t chunks, size_t cols) {
    GRID_STRIDE(i, outer * cols) {
        size_t o = i / cols, c = i - o * cols;
        float s = 0.0f;
        for (size_t k = 0; k < chunks; k++) s += partial[(o * chunks + k) * cols + c];
        out[i] = s;
    }
}

// out[o, c] = sum over r of x[o, r, c], for x [outer, rows, cols].
static int colsum(float *out, const float *x, size_t outer, size_t rows, size_t cols) {
    if (outer == 0 || cols == 0) return 0;
    if (rows == 0) {
        k_fill<<<grid_for(outer * cols), BLOCK, 0, g_stream>>>(out, outer * cols, 0.0f);
        return LAUNCHED();
    }
    size_t col_blocks = (cols + 31) / 32;
    size_t rows_per_block = (rows * col_blocks * outer + 2047) / 2048;  // about 2048 blocks of work in all
    if (rows_per_block < 32) rows_per_block = 32;
    if (rows_per_block > rows) rows_per_block = rows;
    size_t chunks = (rows + rows_per_block - 1) / rows_per_block;
    dim3 block(32, 8);
    dim3 grid((unsigned)col_blocks, (unsigned)chunks, (unsigned)outer);
    if (chunks == 1) {
        k_colsum_partials<<<grid, block, 0, g_stream>>>(out, x, rows, cols, rows_per_block, 1);
        return LAUNCHED();
    }
    float *partial = scratch(outer * chunks * cols);
    if (partial == nullptr) return -2;
    k_colsum_partials<<<grid, block, 0, g_stream>>>(partial, x, rows, cols, rows_per_block, chunks);
    CHECK(hipGetLastError());
    k_colsum_finish<<<grid_for(outer * cols), BLOCK, 0, g_stream>>>(out, partial, outer, chunks, cols);
    return LAUNCHED();
}

__global__ void k_partial_sums(float *partial, const float *x, size_t n) {
    __shared__ float shared[BLOCK];
    float s = 0.0f;
    GRID_STRIDE(i, n) s += x[i];
    s = block_sum(s, shared);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// One block per row: out = softmax(x * scale) over the row. With `causal`, the rows are square
// [cols, cols] blocks and row i only sees columns 0..=i (the rest become 0). out may be x.
__global__ void k_softmax_rows(float *out, const float *x, size_t rows, size_t cols, float scale, int causal) {
    __shared__ float shared[BLOCK];
    const float *row = x + (size_t)blockIdx.x * cols;
    float *orow = out + (size_t)blockIdx.x * cols;
    size_t limit = causal ? (size_t)blockIdx.x % cols + 1 : cols;
    float m = -INFINITY;
    for (size_t c = threadIdx.x; c < limit; c += blockDim.x) m = fmaxf(m, row[c] * scale);
    m = block_max(m, shared);
    float s = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = c < limit ? expf(row[c] * scale - m) : 0.0f;
        orow[c] = e;
        s += e;
    }
    s = block_sum(s, shared);
    float inv = 1.0f / s;
    for (size_t c = threadIdx.x; c < limit; c += blockDim.x) orow[c] *= inv;
}

// dx = scale * y * (dout - sum(dout * y))
__global__ void k_softmax_rows_bwd(float *dx, const float *dout, const float *y, size_t rows, size_t cols, float scale) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    float dot = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) dot += dout[base + c] * y[base + c];
    dot = block_sum(dot, shared);
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) dx[base + c] = scale * y[base + c] * (dout[base + c] - dot);
}

// One block per row: out = (x - mean) * rstd, and the two statistics are saved.
__global__ void k_layernorm_rows(float *out, float *mean, float *rstd, const float *x, size_t rows, size_t cols, float eps) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    float s = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) s += x[base + c];
    float mu = block_sum(s, shared) / (float)cols;
    float v = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = x[base + c] - mu;
        v += d * d;
    }
    float var = block_sum(v, shared) / (float)cols;
    float r = rsqrtf(var + eps);
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) out[base + c] = (x[base + c] - mu) * r;
    if (threadIdx.x == 0) {
        mean[blockIdx.x] = mu;
        rstd[blockIdx.x] = r;
    }
}

// dx = rstd * (dout - mean(dout) - xhat * mean(dout * xhat))
__global__ void k_layernorm_rows_bwd(float *dx, const float *dout, const float *x, const float *mean, const float *rstd, size_t rows, size_t cols) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    float mu = mean[blockIdx.x], r = rstd[blockIdx.x];
    float s1 = 0.0f, s2 = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float xhat = (x[base + c] - mu) * r;
        float d = dout[base + c];
        s1 += d;
        s2 += d * xhat;
    }
    float m1 = block_sum(s1, shared) / (float)cols;
    float m2 = block_sum(s2, shared) / (float)cols;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float xhat = (x[base + c] - mu) * r;
        dx[base + c] = r * (dout[base + c] - m1 - xhat * m2);
    }
}

// x is [batch, r, c] -> out is [batch, c, r]
__global__ void k_transpose_batched(float *out, const float *x, size_t batch, size_t r, size_t c) {
    size_t n = batch * r * c;
    GRID_STRIDE(i, n) {
        size_t b = i / (r * c);
        size_t rem = i % (r * c);
        size_t ii = rem / c, jj = rem % c;
        out[b * r * c + jj * r + ii] = x[i];
    }
}

// Generic permutation of a 4-d tensor. dims are the INPUT dims; out dim j is input dim perm[j].
__global__ void k_permute4(float *out, const float *x, int d0, int d1, int d2, int d3, int p0, int p1, int p2, int p3) {
    int dims[4] = {d0, d1, d2, d3};
    int perm[4] = {p0, p1, p2, p3};
    int odims[4] = {dims[p0], dims[p1], dims[p2], dims[p3]};
    size_t in_stride[4] = {(size_t)d1 * d2 * d3, (size_t)d2 * d3, (size_t)d3, 1};
    size_t n = (size_t)d0 * d1 * d2 * d3;
    GRID_STRIDE(i, n) {
        size_t rem = i;
        int o3 = (int)(rem % odims[3]); rem /= odims[3];
        int o2 = (int)(rem % odims[2]); rem /= odims[2];
        int o1 = (int)(rem % odims[1]); rem /= odims[1];
        int o0 = (int)rem;
        int oidx[4] = {o0, o1, o2, o3};
        size_t src = 0;
        for (int j = 0; j < 4; j++) src += (size_t)oidx[j] * in_stride[perm[j]];
        out[i] = x[src];
    }
}

// out[i, :] = table[idx[i], :]
__global__ void k_gather_rows(float *out, const float *table, const int32_t *idx, size_t n, size_t cols) {
    size_t total = n * cols;
    GRID_STRIDE(i, total) {
        size_t r = i / cols, c = i % cols;
        out[i] = table[(size_t)idx[r] * cols + c];
    }
}

// dtable[idx[i], :] += dout[i, :]
__global__ void k_scatter_add_rows(float *dtable, const float *dout, const int32_t *idx, size_t n, size_t cols) {
    size_t total = n * cols;
    GRID_STRIDE(i, total) {
        size_t r = i / cols, c = i % cols;
        atomicAdd(&dtable[(size_t)idx[r] * cols + c], dout[i]);
    }
}

// Adam with decoupled weight decay. c1 = 1/(1-beta1^t), c2 = 1/(1-beta2^t).
__global__ void k_adam(float *p, const float *g, float *m, float *v, size_t n, float lr, float b1, float b2, float eps, float wd, float c1, float c2) {
    GRID_STRIDE(i, n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float update = (mi * c1) / (sqrtf(vi * c2) + eps);
        p[i] -= lr * (update + wd * p[i]);
    }
}

// img is [B, C, H, W] -> out is [B, (H/p)*(W/p), C*p*p]
__global__ void k_patchify(float *out, const float *img, size_t B, size_t C, size_t H, size_t W, size_t p) {
    size_t hp = H / p, wp = W / p;
    size_t n = B * C * H * W;
    GRID_STRIDE(i, n) {
        size_t w = i % W;
        size_t h = (i / W) % H;
        size_t c = (i / (W * H)) % C;
        size_t b = i / (W * H * C);
        size_t patch = (h / p) * wp + (w / p);
        size_t inner = c * p * p + (h % p) * p + (w % p);
        out[(b * (hp * wp) + patch) * (C * p * p) + inner] = img[i];
    }
}

__global__ void k_unpatchify(float *out, const float *patches, size_t B, size_t C, size_t H, size_t W, size_t p) {
    size_t hp = H / p, wp = W / p;
    size_t n = B * C * H * W;
    GRID_STRIDE(i, n) {
        size_t w = i % W;
        size_t h = (i / W) % H;
        size_t c = (i / (W * H)) % C;
        size_t b = i / (W * H * C);
        size_t patch = (h / p) * wp + (w / p);
        size_t inner = c * p * p + (h % p) * p + (w % p);
        out[i] = patches[(b * (hp * wp) + patch) * (C * p * p) + inner];
    }
}

// ---------------------------------------------------------------- entry points

extern "C" {

int rtc_fill(uint64_t x, size_t n, float v) {
    k_fill<<<grid_for(n), BLOCK, 0, g_stream>>>(dev(x), n, v);
    return LAUNCHED();
}

// op: 0 add, 1 sub, 2 mul, 3 div. out may alias a or b.
int rtc_binary(int op, uint64_t out, uint64_t a, uint64_t b, size_t n) {
    k_binary<<<grid_for(n), BLOCK, 0, g_stream>>>(op, dev(out), dev(a), dev(b), n);
    return LAUNCHED();
}

int rtc_binary_bcast_row(int op, uint64_t out, uint64_t a, uint64_t b, size_t rows, size_t cols) {
    k_binary_bcast_row<<<grid_for(rows * cols), BLOCK, 0, g_stream>>>(op, dev(out), dev(a), dev(b), rows, cols);
    return LAUNCHED();
}

int rtc_binary_bcast_col(int op, uint64_t out, uint64_t a, uint64_t b, size_t rows, size_t cols) {
    k_binary_bcast_col<<<grid_for(rows * cols), BLOCK, 0, g_stream>>>(op, dev(out), dev(a), dev(b), rows, cols);
    return LAUNCHED();
}

int rtc_binary_bcast_mid(int op, uint64_t out, uint64_t a, uint64_t b, size_t outer, size_t mid, size_t inner) {
    k_binary_bcast_mid<<<grid_for(outer * mid * inner), BLOCK, 0, g_stream>>>(op, dev(out), dev(a), dev(b), outer, mid, inner);
    return LAUNCHED();
}

// op codes: 0 neg, 1 exp, 2 log, 3 sqrt, 4 rsqrt, 5 square, 6 relu, 7 silu, 8 tanh, 9 sin, 10 cos,
// 11 scale by p0, 12 add p0, 13 pow p0, 14 clamp [p0, p1], 15 abs, 16 sigmoid, 17 reciprocal.
int rtc_unary(int op, uint64_t out, uint64_t x, size_t n, float p0, float p1) {
    k_unary<<<grid_for(n), BLOCK, 0, g_stream>>>(op, dev(out), dev(x), n, p0, p1);
    return LAUNCHED();
}

int rtc_unary_bwd(int op, uint64_t dx, uint64_t dout, uint64_t x, size_t n, float p0, float p1) {
    k_unary_bwd<<<grid_for(n), BLOCK, 0, g_stream>>>(op, dev(dx), dev(dout), dev(x), n, p0, p1);
    return LAUNCHED();
}

int rtc_glu(uint64_t out, uint64_t x, size_t rows, size_t cols) {
    k_glu<<<grid_for(rows * cols), BLOCK, 0, g_stream>>>(dev(out), dev(x), rows, cols);
    return LAUNCHED();
}

int rtc_glu_bwd(uint64_t dx, uint64_t dout, uint64_t x, size_t rows, size_t cols) {
    k_glu_bwd<<<grid_for(rows * cols), BLOCK, 0, g_stream>>>(dev(dx), dev(dout), dev(x), rows, cols);
    return LAUNCHED();
}

// y = a * x + y
int rtc_axpy(float a, uint64_t x, uint64_t y, size_t n) {
    k_axpy<<<grid_for(n), BLOCK, 0, g_stream>>>(a, dev(x), dev(y), n);
    return LAUNCHED();
}

// Row-major C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C. Buffers are packed:
// A is [m, k] (or [k, m] if trans_a), B is [k, n] (or [n, k] if trans_b).
int rtc_gemm(int trans_a, int trans_b, int m, int n, int k, float alpha, uint64_t A, uint64_t B, float beta, uint64_t C) {
    if (g_handle == nullptr) return -1;
    int lda = trans_a ? m : k;
    int ldb = trans_b ? k : n;
    CHECK_BLAS(hipblasSgemm(g_handle, trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N, trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                           n, m, k, &alpha, dev(B), ldb, dev(A), lda, &beta, dev(C), n));
    prof_mark("rtc_gemm");
    return 0;
}

// The same for `batch` matrices laid out one after another (strides in elements). A stride of 0 broadcasts.
int rtc_gemm_batched(int trans_a, int trans_b, int m, int n, int k, float alpha, uint64_t A, long long stride_a,
                     uint64_t B, long long stride_b, float beta, uint64_t C, long long stride_c, int batch) {
    if (g_handle == nullptr) return -1;
    int lda = trans_a ? m : k;
    int ldb = trans_b ? k : n;
    CHECK_BLAS(hipblasSgemmStridedBatched(g_handle, trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N, trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                                         n, m, k, &alpha, dev(B), ldb, stride_b, dev(A), lda, stride_a, &beta, dev(C), n, stride_c, batch));
    prof_mark("rtc_gemm_batched");
    return 0;
}

// op: 0 sum, 1 max, 2 mean, 3 sum of squares. out has `rows` elements.
int rtc_reduce_rows(int op, uint64_t out, uint64_t x, size_t rows, size_t cols) {
    if (rows == 0) return 0;
    k_reduce_rows<<<(unsigned)rows, BLOCK, 0, g_stream>>>(op, dev(out), dev(x), rows, cols);
    return LAUNCHED();
}

int rtc_reduce_cols_sum(uint64_t out, uint64_t x, size_t rows, size_t cols) {
    return colsum(dev(out), dev(x), 1, rows, cols);
}

int rtc_reduce_mid_sum(uint64_t out, uint64_t x, size_t outer, size_t mid, size_t inner) {
    return colsum(dev(out), dev(x), outer, mid, inner);
}

// Sum of all elements, returned to the host (synchronizes).
int rtc_sum_all(uint64_t x, size_t n, float *result) {
    unsigned grid = grid_for(n);
    float *partial = scratch(grid);
    if (partial == nullptr) return -2;
    k_partial_sums<<<grid, BLOCK, 0, g_stream>>>(partial, dev(x), n);
    CHECK(hipGetLastError());
    float host[8192];
    CHECK(hipMemcpyAsync(host, partial, grid * sizeof(float), hipMemcpyDeviceToHost, g_stream));
    CHECK(hipStreamSynchronize(g_stream));
    double s = 0.0;
    for (unsigned i = 0; i < grid; i++) s += host[i];
    *result = (float)s;
    return 0;
}

int rtc_softmax_rows(uint64_t out, uint64_t x, size_t rows, size_t cols, float scale) {
    if (rows == 0) return 0;
    k_softmax_rows<<<(unsigned)rows, BLOCK, 0, g_stream>>>(dev(out), dev(x), rows, cols, scale, 0);
    return LAUNCHED();
}

// softmax with the causal mask built in: x is [batch * cols, cols], no mask tensor is needed.
int rtc_softmax_causal(uint64_t out, uint64_t x, size_t rows, size_t cols, float scale) {
    if (rows == 0) return 0;
    k_softmax_rows<<<(unsigned)rows, BLOCK, 0, g_stream>>>(dev(out), dev(x), rows, cols, scale, 1);
    return LAUNCHED();
}

int rtc_softmax_rows_bwd(uint64_t dx, uint64_t dout, uint64_t y, size_t rows, size_t cols, float scale) {
    if (rows == 0) return 0;
    k_softmax_rows_bwd<<<(unsigned)rows, BLOCK, 0, g_stream>>>(dev(dx), dev(dout), dev(y), rows, cols, scale);
    return LAUNCHED();
}

int rtc_layernorm_rows(uint64_t out, uint64_t mean, uint64_t rstd, uint64_t x, size_t rows, size_t cols, float eps) {
    if (rows == 0) return 0;
    k_layernorm_rows<<<(unsigned)rows, BLOCK, 0, g_stream>>>(dev(out), dev(mean), dev(rstd), dev(x), rows, cols, eps);
    return LAUNCHED();
}

int rtc_layernorm_rows_bwd(uint64_t dx, uint64_t dout, uint64_t x, uint64_t mean, uint64_t rstd, size_t rows, size_t cols) {
    if (rows == 0) return 0;
    k_layernorm_rows_bwd<<<(unsigned)rows, BLOCK, 0, g_stream>>>(dev(dx), dev(dout), dev(x), dev(mean), dev(rstd), rows, cols);
    return LAUNCHED();
}

int rtc_transpose_batched(uint64_t out, uint64_t x, size_t batch, size_t r, size_t c) {
    k_transpose_batched<<<grid_for(batch * r * c), BLOCK, 0, g_stream>>>(dev(out), dev(x), batch, r, c);
    return LAUNCHED();
}

// Permutes a 4-d tensor with input dims (d0, d1, d2, d3): output dim j is input dim p_j.
int rtc_permute4(uint64_t out, uint64_t x, int d0, int d1, int d2, int d3, int p0, int p1, int p2, int p3) {
    size_t n = (size_t)d0 * d1 * d2 * d3;
    k_permute4<<<grid_for(n), BLOCK, 0, g_stream>>>(dev(out), dev(x), d0, d1, d2, d3, p0, p1, p2, p3);
    return LAUNCHED();
}

int rtc_gather_rows(uint64_t out, uint64_t table, uint64_t idx, size_t n, size_t cols) {
    k_gather_rows<<<grid_for(n * cols), BLOCK, 0, g_stream>>>(dev(out), dev(table), dev_i32(idx), n, cols);
    return LAUNCHED();
}

int rtc_scatter_add_rows(uint64_t dtable, uint64_t dout, uint64_t idx, size_t n, size_t cols) {
    k_scatter_add_rows<<<grid_for(n * cols), BLOCK, 0, g_stream>>>(dev(dtable), dev(dout), dev_i32(idx), n, cols);
    return LAUNCHED();
}

int rtc_adam(uint64_t p, uint64_t g, uint64_t m, uint64_t v, size_t n, float lr, float b1, float b2, float eps, float wd, float c1, float c2) {
    k_adam<<<grid_for(n), BLOCK, 0, g_stream>>>(dev(p), dev(g), dev(m), dev(v), n, lr, b1, b2, eps, wd, c1, c2);
    return LAUNCHED();
}

int rtc_patchify(uint64_t out, uint64_t img, size_t B, size_t C, size_t H, size_t W, size_t p) {
    k_patchify<<<grid_for(B * C * H * W), BLOCK, 0, g_stream>>>(dev(out), dev(img), B, C, H, W, p);
    return LAUNCHED();
}

int rtc_unpatchify(uint64_t out, uint64_t patches, size_t B, size_t C, size_t H, size_t W, size_t p) {
    k_unpatchify<<<grid_for(B * C * H * W), BLOCK, 0, g_stream>>>(dev(out), dev(patches), B, C, H, W, p);
    return LAUNCHED();
}

}  // extern "C"

// ---------------------------------------------------------------- device-side scalars, cross-entropy, attention

// out[0] = factor * sum(partial[0..n]), one block.
__global__ void k_sum_final(float *out, const float *partial, size_t n, float factor) {
    __shared__ float shared[BLOCK];
    float s = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) s += partial[i];
    s = block_sum(s, shared);
    if (threadIdx.x == 0) out[0] = s * factor;
}

// out[i] = factor * src[0]
__global__ void k_fill_from(float *out, size_t n, const float *src, float factor) {
    float v = src[0] * factor;
    GRID_STRIDE(i, n) out[i] = v;
}

// One block per row of logits: softmax probabilities (kept for the backward pass) and the row's
// loss log(sum(exp(x))) - x[label].
__global__ void k_cross_entropy_rows(float *probs, float *row_loss, const float *x, const int32_t *labels, size_t cols) {
    __shared__ float shared[BLOCK];
    size_t base = (size_t)blockIdx.x * cols;
    const float *row = x + base;
    float *prow = probs + base;
    float m = -INFINITY;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, row[c]);
    m = block_max(m, shared);
    float s = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float e = expf(row[c] - m);
        prow[c] = e;
        s += e;
    }
    s = block_sum(s, shared);
    float inv = 1.0f / s;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) prow[c] *= inv;
    if (threadIdx.x == 0) row_loss[blockIdx.x] = logf(s) + m - row[labels[blockIdx.x]];
}

// dx = dout[0] / rows * (probs - onehot(label))
__global__ void k_cross_entropy_bwd(float *dx, const float *probs, const int32_t *labels, const float *dout, size_t rows, size_t cols) {
    float f = dout[0] / (float)rows;
    GRID_STRIDE(i, rows * cols) {
        size_t r = i / cols;
        size_t c = i - r * cols;
        dx[i] = f * (probs[i] - (c == (size_t)labels[r] ? 1.0f : 0.0f));
    }
}

// Row-major C[m, n] = alpha * op(A)[m, k] * op(B)[k, n] + beta * C for `batch` matrices, with explicit
// row strides (lda, ldb, ldc) and strides between the matrices of the batch. A transposed operand is
// stored as [k, m] (or [n, k]) with the given row stride.
static int gemm_ex(int trans_a, int trans_b, int m, int n, int k, float alpha, const float *A, int lda, long long stride_a,
                   const float *B, int ldb, long long stride_b, float beta, float *C, int ldc, long long stride_c, int batch) {
    CHECK_BLAS(hipblasSgemmStridedBatched(g_handle, trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N, trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                                         n, m, k, &alpha, B, ldb, stride_b, A, lda, stride_a, &beta, C, ldc, stride_c, batch));
    prof_mark("rtc_attention gemm");
    return 0;
}

// out[b, t, d] = x[b, t, d] * (base + cond[b, scale_at + d]) + cond[b, shift_at + d], over all B * T * D elements.
__global__ void k_modulate(float *out, const float *x, const float *cond, size_t n, size_t T, size_t D, size_t C, long long scale_at, long long shift_at, float base) {
    GRID_STRIDE(i, n) {
        size_t d = i % D;
        size_t b = i / (T * D);
        const float *row = cond + b * C;
        float s = base + row[scale_at + (long long)d];
        float t = shift_at >= 0 ? row[shift_at + (long long)d] : 0.0f;
        out[i] = fmaf(x[i], s, t);
    }
}

// One thread per entry of dcond [B, C]: the token sums of dout * x in the scale window, of dout in the
// shift window, 0 elsewhere.
__global__ void k_modulate_bwd_cond(float *dcond, const float *dout, const float *x, size_t B, size_t T, size_t D, size_t C, long long scale_at, long long shift_at) {
    GRID_STRIDE(i, B * C) {
        size_t b = i / C;
        long long c = (long long)(i - b * C);
        float s = 0.0f;
        if (c >= scale_at && c < scale_at + (long long)D) {
            size_t d = (size_t)(c - scale_at);
            for (size_t t = 0; t < T; t++) {
                size_t j = (b * T + t) * D + d;
                s += dout[j] * x[j];
            }
        } else if (shift_at >= 0 && c >= shift_at && c < shift_at + (long long)D) {
            size_t d = (size_t)(c - shift_at);
            for (size_t t = 0; t < T; t++) s += dout[(b * T + t) * D + d];
        }
        dcond[i] = s;
    }
}

extern "C" {

int rtc_sum_all_dev(uint64_t out, uint64_t x, size_t n, float factor) {
    unsigned grid = grid_for(n);
    float *partial = scratch(grid);
    if (partial == nullptr) return -2;
    k_partial_sums<<<grid, BLOCK, 0, g_stream>>>(partial, dev(x), n);
    CHECK(hipGetLastError());
    k_sum_final<<<1, BLOCK, 0, g_stream>>>(dev(out), partial, grid, factor);
    return LAUNCHED();
}

int rtc_fill_from(uint64_t out, size_t n, uint64_t src, float factor) {
    k_fill_from<<<grid_for(n), BLOCK, 0, g_stream>>>(dev(out), n, dev(src), factor);
    return LAUNCHED();
}

// loss[0] = mean over rows of the cross-entropy of logits [rows, cols] against the labels; probs [rows, cols]
// receives the softmax probabilities for rtc_cross_entropy_bwd.
int rtc_cross_entropy(uint64_t loss, uint64_t probs, uint64_t logits, uint64_t labels, size_t rows, size_t cols) {
    if (rows == 0) return rtc_fill(loss, 1, 0.0f);
    float *row_loss = scratch(rows);
    if (row_loss == nullptr) return -2;
    k_cross_entropy_rows<<<(unsigned)rows, BLOCK, 0, g_stream>>>(dev(probs), row_loss, dev(logits), dev_i32(labels), cols);
    CHECK(hipGetLastError());
    k_sum_final<<<1, BLOCK, 0, g_stream>>>(dev(loss), row_loss, rows, 1.0f / (float)rows);
    return LAUNCHED();
}

int rtc_cross_entropy_bwd(uint64_t dx, uint64_t probs, uint64_t labels, uint64_t dout, size_t rows, size_t cols) {
    k_cross_entropy_bwd<<<grid_for(rows * cols), BLOCK, 0, g_stream>>>(dev(dx), dev(probs), dev_i32(labels), dev(dout), rows, cols);
    return LAUNCHED();
}

// Multi-head attention straight on a fused projection. qkv is [B, T, 3D] (the query, key and value of
// each token side by side), out is [B, T, D], weights [B * H, T, T] keeps the softmax for the backward
// pass. Every head is one strided batched GEMM over the [B, T, 3D] layout, so nothing is copied.
int rtc_attention_fwd(uint64_t out, uint64_t weights, uint64_t qkv, size_t B, size_t T, size_t D, size_t H, float scale, int causal) {
    if (g_handle == nullptr) return -1;
    if (B == 0 || T == 0) return 0;
    size_t dh = D / H;
    const float *x = dev(qkv);
    float *w = dev(weights);
    float *o = dev(out);
    long long sx = (long long)(T * 3 * D), sw = (long long)(H * T * T);
    for (size_t h = 0; h < H; h++) {
        // scores = Q K^T; Q at column h*dh, K at D + h*dh, both with row stride 3D.
        int r = gemm_ex(0, 1, (int)T, (int)T, (int)dh, 1.0f, x + h * dh, (int)(3 * D), sx, x + D + h * dh, (int)(3 * D), sx,
                        0.0f, w + h * T * T, (int)T, sw, (int)B);
        if (r) return r;
    }
    k_softmax_rows<<<(unsigned)(B * H * T), BLOCK, 0, g_stream>>>(w, w, B * H * T, T, scale, causal);
    CHECK(hipGetLastError());
    prof_mark("rtc_attention softmax");
    for (size_t h = 0; h < H; h++) {
        // out[:, :, h*dh..] = weights V; V at column 2D + h*dh.
        int r = gemm_ex(0, 0, (int)T, (int)dh, (int)T, 1.0f, w + h * T * T, (int)T, sw, x + 2 * D + h * dh, (int)(3 * D), sx,
                        0.0f, o + h * dh, (int)D, (long long)(T * D), (int)B);
        if (r) return r;
    }
    return 0;
}

// The gradient of rtc_attention_fwd for qkv, into dqkv [B, T, 3D]. dweights is scratch of the size of
// weights (it holds d weights, then d scores).
int rtc_attention_bwd(uint64_t dqkv, uint64_t dweights, uint64_t dout, uint64_t weights, uint64_t qkv, size_t B, size_t T, size_t D, size_t H, float scale) {
    if (g_handle == nullptr) return -1;
    if (B == 0 || T == 0) return 0;
    size_t dh = D / H;
    const float *x = dev(qkv);
    const float *w = dev(weights);
    const float *dy = dev(dout);
    float *dw = dev(dweights);
    float *dx = dev(dqkv);
    long long sx = (long long)(T * 3 * D), sw = (long long)(H * T * T), sy = (long long)(T * D);
    for (size_t h = 0; h < H; h++) {
        // d weights = dout V^T
        int r = gemm_ex(0, 1, (int)T, (int)T, (int)dh, 1.0f, dy + h * dh, (int)D, sy, x + 2 * D + h * dh, (int)(3 * D), sx,
                        0.0f, dw + h * T * T, (int)T, sw, (int)B);
        if (r) return r;
        // dV = weights^T dout
        r = gemm_ex(1, 0, (int)T, (int)dh, (int)T, 1.0f, w + h * T * T, (int)T, sw, dy + h * dh, (int)D, sy,
                    0.0f, dx + 2 * D + h * dh, (int)(3 * D), sx, (int)B);
        if (r) return r;
    }
    // d scores = softmax backward, in place over d weights.
    k_softmax_rows_bwd<<<(unsigned)(B * H * T), BLOCK, 0, g_stream>>>(dw, dw, w, B * H * T, T, scale);
    CHECK(hipGetLastError());
    prof_mark("rtc_attention softmax bwd");
    for (size_t h = 0; h < H; h++) {
        // dQ = d scores K
        int r = gemm_ex(0, 0, (int)T, (int)dh, (int)T, 1.0f, dw + h * T * T, (int)T, sw, x + D + h * dh, (int)(3 * D), sx,
                        0.0f, dx + h * dh, (int)(3 * D), sx, (int)B);
        if (r) return r;
        // dK = d scores^T Q
        r = gemm_ex(1, 0, (int)T, (int)dh, (int)T, 1.0f, dw + h * T * T, (int)T, sw, x + h * dh, (int)(3 * D), sx,
                    0.0f, dx + D + h * dh, (int)(3 * D), sx, (int)B);
        if (r) return r;
    }
    return 0;
}

// adaLN modulation in one kernel: out = x * (base + cond[b, scale_at + d]) + cond[b, shift_at + d] for
// x [B, T, D] and a condition matrix cond [B, C] that holds several modulation vectors side by side.
// shift_at < 0 means no shift (a plain gate when base is 0).
int rtc_modulate(uint64_t out, uint64_t x, uint64_t cond, size_t B, size_t T, size_t D, size_t C, long long scale_at, long long shift_at, float base) {
    k_modulate<<<grid_for(B * T * D), BLOCK, 0, g_stream>>>(dev(out), dev(x), dev(cond), B * T * D, T, D, C, scale_at, shift_at, base);
    return LAUNCHED();
}

// The gradient of rtc_modulate for cond, as a full [B, C] matrix (zero outside the two windows):
// d scale = sum over tokens of dout * x, d shift = sum over tokens of dout.
int rtc_modulate_bwd_cond(uint64_t dcond, uint64_t dout, uint64_t x, size_t B, size_t T, size_t D, size_t C, long long scale_at, long long shift_at) {
    k_modulate_bwd_cond<<<grid_for(B * C), BLOCK, 0, g_stream>>>(dev(dcond), dev(dout), dev(x), B, T, D, C, scale_at, shift_at);
    return LAUNCHED();
}

// Prints the profile collected so far (nothing unless RTC_PROFILE is set) and starts a new one.
int rtc_profile_report(void) {
    if (!g_prof) return 0;
    CHECK(hipDeviceSynchronize());
    struct Row { const char *name; double ms; size_t count; };
    std::vector<Row> rows;
    double total = 0.0;
    for (size_t i = 1; i < g_prof_count; i++) {
        float ms = 0.0f;
        hipEventElapsedTime(&ms, g_prof_events[i - 1], g_prof_events[i]);
        total += ms;
        size_t j = 0;
        while (j < rows.size() && strcmp(rows[j].name, g_prof_names[i]) != 0) j++;
        if (j == rows.size()) rows.push_back(Row{g_prof_names[i], 0.0, 0});
        rows[j].ms += ms;
        rows[j].count += 1;
    }
    std::sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.ms > b.ms; });
    printf("profile: %zu launches, %.1f ms of GPU time between the first and the last%s\n", g_prof_count, total,
           g_prof_count >= PROF_EVENTS ? " (buffer full, later launches not recorded)" : "");
    printf("%-30s %12s %10s %12s\n", "entry point", "total ms", "launches", "us each");
    for (const Row &r : rows) printf("%-30s %12.2f %10zu %12.1f\n", r.name, r.ms, r.count, 1000.0 * r.ms / (double)r.count);
    g_prof_count = 0;
    return 0;
}

}  // extern "C"
