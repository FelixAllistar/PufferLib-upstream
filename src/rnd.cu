// Random Network Distillation (Burda et al. 2018, arXiv 1810.12894):
// train.rnd = 1 runs a fixed random target g(s) and trained predictor p(s)
// beside the policy, plus a second linear value head V_int(s) on the trunk.
// Compact predictor batches eagerly. Both Adam clocks advance on device.

enum {
    RND_L_COUNT, RND_L_ERR, RND_L_REWARD, RND_L_STATES, RND_L_STATE_ERR,
    RND_L_VCOUNT, RND_L_VLOSS, RND_L_MAX_ERR, RND_L_MAX_RET, RND_L_GNORM,
    RND_L_GSTEPS, RND_L_GCLIPPED, RND_L_SLOTS
};

#define RND_GBLOCKS 256
#define RND_RED 256
#define RND_ADV_THREADS 64
#define RND_SLICES 16
#define RND_STATE_MAGIC 0x524E4431u

struct RndChunk {
    int offset, count;
};

struct Rnd {
    int episodic, normalize, log_calls, sample_step;
    int *step, *vh_step;
    float *correction, *vh_part;
    RndChunk* chunk;
    int chunks;
    bool have_stats;
    ncclComm_t comm;
    cudaStream_t stream;
    int D, H, F, T, R, rows, rows_cap, trunk;
    float scale, lr, gamma, lambda, keep, vf_coef, grad_clip, reward_clip;
    float *gpart, *gscale;
    long nparams;
    float *params, *grads, *adam_m, *adam_v;
    float* target;
    long oV1, oc1, oV2, oc2;
    long oU1, od1, oU2, od2, oU3, od3;
    float *X, *ones, *T1, *Tout, *P1, *P2, *Pout, *err, *dPout, *dP2, *dP1;
    int *h_kept, *kept_idx;
    float *err_all, *valid_all, *state_err_all, *ret_all;
    precision_t* rewards_int;
    float* filt;
    double *norm, *batch, *log_acc;
    double *obs_mean, *obs_var, *obs_count, *obs_sum, *obs_sq;
    float *wmean, *winv, *shift, *part_s, *part_q;
    float *vh_params, *vh_grads, *vh_m, *vh_v;
    long mb_elems;
    precision_t *v_pred, *v_ret, *v_adv, *zero_dones;
    float* v_g;
};

struct RndStateHeader {
    unsigned magic;
    int D, H, F, rows_cap, trunk, log_calls, h_step, h_vh_step;
    long nparams;
};

static unsigned rnd_u32(unsigned* state) {
    unsigned x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void rnd_fill_uniform(
        float* dst, long off, long count, long fan_in, float k, unsigned* rng) {
    float bound = k / sqrtf((float)fan_in);
    float scale = 2.0f * bound / 16777216.0f;
    for (long j = 0; j < count; j++) {
        dst[off + j] = (float)(rnd_u32(rng) >> 8) * scale - bound;
    }
}

static bool rnd_kept_host(float keep, int step, long idx) {
    if (keep >= 1.0f) {
        return true;
    }
    unsigned x = (unsigned)step * 0x9E3779B1u ^ ((unsigned)idx + 0x7F4A7C15u)
        ^ (unsigned)(idx >> 32) * 0x85EBCA6Bu;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x >> 8) * (1.0f / 16777216.0f) < keep;
}

__device__ __forceinline__ float rnd_elu(float z) {
    return z > 0.0f ? z : expm1f(z);
}

__device__ __forceinline__ float rnd_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

__device__ __forceinline__ void rnd_tree(double* sh, int K, int tid) {
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < K; k++) {
                sh[k * RND_RED + tid] += sh[k * RND_RED + tid + s];
            }
        }
        __syncthreads();
    }
}

__global__ void rnd_bias_act(float* y, const float* b, long n, int c, int act) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float z = y[i] + b[i % c];
    y[i] = act ? rnd_elu(z) : z;
}

__global__ void rnd_elu_back(float* dz, const float* y, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = y[i];
    if (v <= 0.0f) {
        dz[i] *= v + 1.0f;
    }
}

__global__ void rnd_set_shift(
        float* shift, const float* x, const double* mean, const double* count,
        int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < D) {
        shift[d] = *count > 0 ? (float)mean[d] : x[d];
    }
}

__global__ void rnd_obs_partial(
        const float* x, const float* shift, float* part_s, float* part_q,
        int n, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (d >= D) {
        return;
    }
    int lo = (int)((long)n * y / RND_SLICES);
    int hi = (int)((long)n * (y + 1) / RND_SLICES);
    float k = shift[d], s = 0.0f, q = 0.0f;
    for (int i = lo; i < hi; i++) {
        float v = x[(long)i * D + d] - k;
        s += v;
        q += v * v;
    }
    part_s[(long)y * D + d] = s;
    part_q[(long)y * D + d] = q;
}

__global__ void rnd_obs_reduce(
        const float* part_s, const float* part_q, double* sum, double* sq,
    int D, int n) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) {
        return;
    }
    double s = 0.0, q = 0.0;
    for (int y = 0; y < RND_SLICES; y++) {
        s += part_s[(long)y * D + d];
        q += part_q[(long)y * D + d];
    }
    sum[d] += s;
    sq[d] += q;
    if (d == 0) {
        sq[D] += n;
    }
}

__global__ void rnd_obs_merge(
        double* mean, double* var, const double* count, double* sum,
        double* sq, const float* shift, float* wmean, float* winv,
    int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) {
        return;
    }
    double n = sq[D];
    double ms = sum[d] / n;
    double vb = fmax(sq[d] / n - ms * ms, 0.0);
    double m = shift[d] + ms;
    double c = *count, tot = c + n, delta = m - mean[d];
    mean[d] += delta * n / tot;
    var[d] = (var[d] * c + vb * n + delta * delta * c * n / tot) / tot;
    sum[d] = 0.0;
    sq[d] = 0.0;
    wmean[d] = (float)mean[d];
    winv[d] = (float)(1.0 / sqrt(fmax(var[d], 1e-8)));
}

__global__ void rnd_count_add(double* count, double* n) {
    *count += *n;
    *n = 0;
}

__global__ void rnd_whiten(
        float* x, const float* wmean, const float* winv, long n, int D) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int d = (int)(i % D);
    x[i] = fminf(fmaxf((x[i] - wmean[d]) * winv[d], -5.0f), 5.0f);
}

__global__ void rnd_state_err(
        const float* pout, const float* tout, float* err, int n, int F) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (w >= n) {
        return;
    }
    float sq = 0.0f;
    for (int j = lane; j < F; j += 32) {
        float d = pout[(long)w * F + j] - tout[(long)w * F + j];
        sq += d * d;
    }
    sq = rnd_warp_sum(sq);
    if (lane == 0) {
        err[w] = sq / F;
    }
}

__global__ void rnd_credit(
        const precision_t* terminals, const float* err, float* err_all,
        float* valid_all, float* state_err_all, long gbase, int n, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = (i % T < T - 1 && to_float(terminals[i + 1]) == 0.0f)
        ? 1.0f : 0.0f;
    state_err_all[gbase + i] = err[i];
    valid_all[gbase + i] = v;
    err_all[gbase + i] = v > 0.0f ? err[i + 1] : 0.0f;
}

__global__ void rnd_grad(
        const float* pout, const float* tout, float* dpout, long n,
        float factor) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) {
        dpout[i] = factor * (pout[i] - tout[i]);
    }
}

__global__ void rnd_filter(
        const float* err_all, float* filt, float* ret_all, int rows, int T,
        float gamma, const int* perm) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    // Only the continuing filter crosses epochs. Returns stay in training order.
    int agent = perm[r];
    float f = filt[agent];
    for (int t = 0; t < T; t++) {
        f = f * gamma + err_all[(long)r * T + t];
        ret_all[(long)r * T + t] = f;
    }
    filt[agent] = f;
}

__global__ void rnd_norm_local(const float* ret_all, long n, double* batch) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0, q = 0;
    for (long i = tid; i < n; i += RND_RED) {
        double v = ret_all[i];
        s += v;
        q += v * v;
    }
    sh[tid] = s;
    sh[RND_RED + tid] = q;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        batch[0] = sh[0];
        batch[1] = sh[RND_RED];
        batch[2] = n;
    }
}

__global__ void rnd_norm_merge(const double* batch, double* norm) {
    double n = batch[2], m = batch[0] / n;
    double vb = fmax(batch[1] / n - m * m, 0.0);
    double c = norm[0], tot = c + n, delta = m - norm[1];
    norm[1] += delta * n / tot;
    norm[2] = (norm[2] * c + vb * n + delta * delta * c * n / tot) / tot;
    norm[0] = tot;
}

__global__ void rnd_reward(
        precision_t* rewards_int, const float* err_all, const float* valid_all,
        const double* norm, long n, float scale, int normalize, float clip) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n || valid_all[i] <= 0.0f) {
        return;
    }
    float r = scale * err_all[i];
    if (normalize) {
        r = (float)(r / sqrt(fmax(norm[2], 1e-8)));
    }
    if (clip > 0.0f) {
        r = fminf(r, clip);
    }
    rewards_int[i + 1] = from_float(r);
}

__global__ void rnd_max_log(
        const float* err_all, const float* ret_all, long n, int normalize,
        double* log_acc) {
    __shared__ float sh[2 * RND_RED];
    int tid = threadIdx.x;
    float a = 0.0f, b = 0.0f;
    for (long i = tid; i < n; i += RND_RED) {
        a = fmaxf(a, err_all[i]);
        if (normalize) {
            b = fmaxf(b, ret_all[i]);
        }
    }
    sh[tid] = a;
    sh[RND_RED + tid] = b;
    __syncthreads();
    for (int s = RND_RED / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh[tid] = fmaxf(sh[tid], sh[tid + s]);
            sh[RND_RED + tid] = fmaxf(sh[RND_RED + tid], sh[RND_RED + tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        log_acc[RND_L_MAX_ERR] = fmax(log_acc[RND_L_MAX_ERR], (double)sh[0]);
        log_acc[RND_L_MAX_RET] = fmax(
            log_acc[RND_L_MAX_RET], (double)sh[RND_RED]);
    }
}

__global__ void rnd_epoch_log(
        const float* err_all, const float* valid_all,
        const float* state_err_all, const precision_t* rewards_int, long n,
        double* log_acc) {
    __shared__ double sh[4 * RND_RED];
    int tid = threadIdx.x;
    double a[4] = {0.0, 0.0, 0.0, 0.0};
    for (long i = tid; i < n; i += RND_RED) {
        a[0] += valid_all[i];
        a[1] += err_all[i];
        a[2] += to_float(rewards_int[i]);
        a[3] += state_err_all[i];
    }
    for (int k = 0; k < 4; k++) {
        sh[k * RND_RED + tid] = a[k];
    }
    rnd_tree(sh, 4, tid);
    if (tid == 0) {
        log_acc[RND_L_COUNT] += sh[0];
        log_acc[RND_L_ERR] += sh[RND_RED];
        log_acc[RND_L_REWARD] += sh[2 * RND_RED];
        log_acc[RND_L_STATE_ERR] += sh[3 * RND_RED];
        log_acc[RND_L_STATES] += n;
    }
}

__global__ void rnd_vh_forward(
        const precision_t* h, const float* p, precision_t* v, int n, int H) {
    int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (w >= n) {
        return;
    }
    float s = 0.0f;
    for (int j = lane; j < H; j += 32) {
        s += to_float(h[(long)w * H + j]) * p[j];
    }
    s = rnd_warp_sum(s);
    if (lane == 0) {
        v[w] = from_float(s + p[H]);
    }
}

__global__ void rnd_vh_loss(
        const precision_t* vp, const precision_t* ret,
        const precision_t* adv_int, precision_t* adv, float* g, int n,
        int real, float vf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float wgt = i < real ? 1.0f / real : 0.0f;
    g[i] = wgt * vf * (to_float(vp[i]) - to_float(ret[i]));
    adv[i] = from_float(to_float(adv[i]) + to_float(adv_int[i]));
}

__global__ void rnd_vh_reduce(
        const float* g, const precision_t* vp, const precision_t* ret, int n,
        int real, float* bgrad, double* log_acc) {
    __shared__ double sh[2 * RND_RED];
    int tid = threadIdx.x;
    double s = 0.0, l = 0.0;
    for (int i = tid; i < n; i += RND_RED) {
        s += g[i];
        if (i < real) {
            double d = to_float(vp[i]) - to_float(ret[i]);
            l += 0.5 * d * d;
        }
    }
    sh[tid] = s;
    sh[RND_RED + tid] = l;
    rnd_tree(sh, 2, tid);
    if (tid == 0) {
        *bgrad = (float)sh[0];
        log_acc[RND_L_VLOSS] += sh[RND_RED] / fmax((double)real, 1.0);
        log_acc[RND_L_VCOUNT] += 1.0;
    }
}

#define RND_VH_SLICES 128

__global__ void rnd_vh_partial(const float* g, const precision_t* h,
    float* part, int n, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (j >= H) {
        return;
    }
    float s = 0.f;
    for (int i = y; i < n; i += RND_VH_SLICES) {
        s += g[i] * to_float(h[(long)i * H + j]);
    }
    part[y * H + j] = s;
}

__global__ void rnd_vh_wgrad(const float* part, float* wgrad, int H) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) {
        return;
    }
    float s = 0.f;
    for (int y = 0; y < RND_VH_SLICES; y++) {
        s += part[y * H + j];
    }
    wgrad[j] = s;
}

__global__ void rnd_step_inc(int* step, float* correction) {
    double t = ++*step;
    correction[0] = 1.0 / (1.0 - pow(0.9, t));
    correction[1] = 1.0 / sqrt(1.0 - pow(0.999, t));
}

__global__ void rnd_gnorm_partial(const float* g, long n, float* part) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    double q = 0.0;
    for (long i = (long)blockIdx.x * RND_RED + tid; i < n;
            i += (long)RND_GBLOCKS * RND_RED) {
        q += (double)g[i] * g[i];
    }
    sh[tid] = q;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        part[blockIdx.x] = (float)sh[0];
    }
}

__global__ void rnd_gnorm_scale(
        const float* part, float clip, float* scale, double* log_acc) {
    __shared__ double sh[RND_RED];
    int tid = threadIdx.x;
    sh[tid] = tid < RND_GBLOCKS ? part[tid] : 0.0;
    rnd_tree(sh, 1, tid);
    if (tid == 0) {
        double norm = sqrt(sh[0]);
        *scale = norm > clip ? (float)(clip / norm) : 1.0f;
        log_acc[RND_L_GNORM] += norm;
        log_acc[RND_L_GSTEPS] += 1.0;
        log_acc[RND_L_GCLIPPED] += norm > clip;
    }
}

__global__ void rnd_adam(
        float* p, const float* g, float* m, float* v, long n, float lr,
        const float* correction, const float* gscale) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float gi = gscale ? g[i] * *gscale : g[i];
    float mi = m[i] = 0.9f * m[i] + 0.1f * gi;
    float vi = v[i] = 0.999f * v[i] + 0.001f * gi * gi;
    p[i] -= lr * (mi * correction[0]) / (sqrtf(vi) * correction[1] + 1e-8f);
}

static unsigned rnd_grid(long n) {
    return (unsigned)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
}

static cublasComputeType_t rnd_compute = CUBLAS_COMPUTE_32F_FAST_TF32;

static void rnd_mm(
        cudaStream_t s, const float* A, const float* B, float* C,
        int M, int K, int N, float beta) {
    float alpha = 1.0f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
        B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
        rnd_compute, CUBLAS_GEMM_DEFAULT);
}

static void rnd_mm_tn(
        cudaStream_t s, const float* A, const float* B, float* C,
        int M, int K, int N, float beta) {
    float alpha = 1.0f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_N, CUBLAS_OP_T, N, K, M, &alpha,
        B, CUDA_R_32F, N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N,
        rnd_compute, CUBLAS_GEMM_DEFAULT);
}

static void rnd_mm_nt(
        cudaStream_t s, const float* A, const float* B, float* C,
        int M, int N, int K, float beta) {
    float alpha = 1.0f;
    cublasGemmEx(cublas_handle(s), CUBLAS_OP_T, CUBLAS_OP_N, K, M, N, &alpha,
        B, CUDA_R_32F, N, A, CUDA_R_32F, N, &beta, C, CUDA_R_32F, K,
        rnd_compute, CUBLAS_GEMM_DEFAULT);
}

static void rnd_bias_grad(
        Rnd* c, cudaStream_t s, const float* dy, float* db, int M, int N) {
    float alpha = 1.0f, beta = 0.0f;
    cublasSgemv(cublas_handle(s), CUBLAS_OP_N, N, M, &alpha, dy, N, c->ones, 1,
        &beta, db, 1);
}

static void* rnd_alloc_bytes(long bytes) {
    void* p = NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        fprintf(stderr, "train.rnd: out of GPU memory (%ld bytes)\n", bytes);
        exit(1);
    }
    cudaMemset(p, 0, bytes);
    return p;
}

static float* rnd_alloc(long n) {
    return (float*)rnd_alloc_bytes(n * (long)sizeof(float));
}

static void rnd_broadcast(Rnd* c) {
    if (!c->comm) {
        return;
    }
    long t = c->oc2 + c->F;
    ncclResult_t result = ncclBroadcast(c->target, c->target, t,
        ncclFloat, 0, c->comm, c->stream);
    assert(result == ncclSuccess);
    result = ncclBroadcast(c->params, c->params, c->nparams,
        ncclFloat, 0, c->comm, c->stream);
    assert(result == ncclSuccess);
}

static Rnd* rnd_create(Hypers* h, int obs_size, unsigned seed, long mb_elems,
    int rows, int rows_cap, int trunk, int learners, ncclComm_t comm,
    cudaStream_t stream) {
    assert((h->world_size > 1) == (comm != NULL));
    int inputs = h->rnd ? custom_rnd_input_size(obs_size) : 0;
    if (comm) {
        // Check every learner before branching on RND. Matching chunks and
        // hash inputs give equal retained counts, even for empty chunks.
        double config[] = {learners, h->rnd, inputs, h->rnd_hidden,
            h->rnd_features, rows, rows_cap, h->rnd_rows, h->horizon,
            h->rnd_keep, h->rnd_normalize, trunk, mb_elems, h->minibatch_size,
            h->replay_ratio, h->cudagraphs, h->async, h->total_timesteps,
            h->num_buffers, h->rnd_lr, h->rnd_grad_clip, h->rnd_gamma,
            h->gamma, h->rnd_scale, h->rnd_reward_clip, h->rnd_episodic,
            h->vf_coef, h->gae_lambda};
        int count = sizeof(config) / sizeof(double);
        size_t bytes = h->world_size * sizeof(config);
        double* all = (double*)malloc(bytes);
        double* device = NULL;
        cudaMalloc(&device, bytes);
        double* local = device + h->rank * count;
        cudaMemcpyAsync(local, config, sizeof(config), cudaMemcpyHostToDevice, stream);
        ncclResult_t result = ncclAllGather(local, device, count, ncclDouble, comm, stream);
        assert(result == ncclSuccess);
        cudaMemcpyAsync(all, device, bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (int i = 0; i < h->world_size; i++) {
            assert(memcmp(config, all + i * count, sizeof(config)) == 0);
        }
        free(all);
        cudaFree(device);
    }
    if (!h->rnd) {
        assert(h->rnd_episodic && "train.rnd_episodic = 0 needs train.rnd");
        return NULL;
    }
    assert(h->rnd == 1 && rows > 0 && trunk > 0);
    assert(isfinite(h->rnd_scale) && h->rnd_scale > 0);
    assert(isfinite(h->rnd_lr) && h->rnd_lr > 0);
    assert(h->rnd_gamma >= 0 && h->rnd_gamma <= 1);
    assert(isfinite(h->rnd_grad_clip) && h->rnd_grad_clip >= 0);
    assert(isfinite(h->rnd_reward_clip) && h->rnd_reward_clip >= 0);
    assert(h->rnd_keep > 0 && h->rnd_keep <= 1);
    assert(h->rnd_hidden > 0 && h->rnd_features > 0 && h->rnd_rows > 0 && h->horizon > 1);
    assert(rows <= rows_cap);

    Rnd* c = (Rnd*)calloc(1, sizeof(Rnd));
    c->episodic = h->rnd_episodic;
    c->normalize = h->rnd_normalize;
    c->D = inputs;
    c->comm = comm;
    c->stream = stream;
    c->H = h->rnd_hidden;
    c->F = h->rnd_features;
    c->T = h->horizon;
    c->R = h->rnd_rows < rows ? h->rnd_rows : rows;
    c->rows = rows;
    c->rows_cap = rows_cap;
    c->trunk = trunk;
    c->mb_elems = mb_elems;
    c->scale = h->rnd_scale;
    c->lr = h->rnd_lr;
    c->gamma = h->rnd_gamma > 0 ? h->rnd_gamma : h->gamma;
    c->grad_clip = h->rnd_grad_clip;
    c->reward_clip = h->rnd_reward_clip;
    c->lambda = h->gae_lambda;
    c->keep = h->rnd_keep;
    c->vf_coef = h->vf_coef;

    int D = c->D, H = c->H, F = c->F;
    long N = (long)c->R * c->T, NR = (long)rows_cap * c->T;
    unsigned rng = seed ? seed : 1u;

    long t = 0;
    c->oV1 = t; t += (long)D * H;
    c->oc1 = t; t += H;
    c->oV2 = t; t += (long)H * F;
    c->oc2 = t; t += F;
    float* th = (float*)calloc((size_t)t, sizeof(float));
    rnd_fill_uniform(th, c->oV1, (long)D * H, D, sqrtf(3.0f), &rng);
    rnd_fill_uniform(th, c->oV2, (long)H * F, H, sqrtf(3.0f), &rng);
    c->target = rnd_alloc(t);
    cudaMemcpy(c->target, th, (size_t)t * sizeof(float), cudaMemcpyHostToDevice);
    free(th);

    long o = 0;
    c->oU1 = o; o += (long)D * H;
    c->od1 = o; o += H;
    c->oU2 = o; o += (long)H * H;
    c->od2 = o; o += H;
    c->oU3 = o; o += (long)H * F;
    c->od3 = o; o += F;
    c->nparams = o;
    float* host = (float*)calloc((size_t)o, sizeof(float));
    rnd_fill_uniform(host, c->oU1, (long)D * H, D, 1.0f, &rng);
    rnd_fill_uniform(host, c->oU2, (long)H * H, H, 1.0f, &rng);
    rnd_fill_uniform(host, c->oU3, (long)H * F, H, 1.0f, &rng);
    c->params = rnd_alloc(o);
    c->grads = rnd_alloc(o);
    c->adam_m = rnd_alloc(o);
    c->adam_v = rnd_alloc(o);
    cudaMemcpy(c->params, host, (size_t)o * sizeof(float), cudaMemcpyHostToDevice);
    free(host);

    c->gpart = rnd_alloc(RND_GBLOCKS);
    c->gscale = rnd_alloc(1);
    c->X = rnd_alloc(N * D);
    c->ones = rnd_alloc(N);
    float* ones = (float*)malloc((size_t)N * sizeof(float));
    for (long i = 0; i < N; i++) {
        ones[i] = 1.0f;
    }
    cudaMemcpy(c->ones, ones, (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    free(ones);

    assert(NR <= INT_MAX);
    c->chunks = (rows - 1) / c->R + 1;
    size_t bytes = NR * sizeof(int) + c->chunks * sizeof(RndChunk);
    cudaError_t status = cudaHostAlloc(&c->h_kept, bytes, cudaHostAllocDefault);
    assert(status == cudaSuccess);
    c->chunk = (RndChunk*)(c->h_kept + NR);
    c->kept_idx = (int*)rnd_alloc_bytes(NR * sizeof(int));
    c->step = (int*)rnd_alloc_bytes(2 * sizeof(int));
    c->vh_step = c->step + 1;
    c->correction = rnd_alloc(2);
    c->vh_part = rnd_alloc((long)trunk * RND_VH_SLICES);
    c->T1 = rnd_alloc(N * H);
    c->Tout = rnd_alloc(N * F);
    c->P1 = rnd_alloc(N * H);
    c->P2 = rnd_alloc(N * H);
    c->Pout = rnd_alloc(N * F);
    c->err = rnd_alloc(N);
    c->dPout = rnd_alloc(N * F);
    c->dP2 = rnd_alloc(N * H);
    c->dP1 = rnd_alloc(N * H);
    c->obs_mean = (double*)rnd_alloc_bytes(D * (long)sizeof(double));
    c->obs_var = (double*)rnd_alloc_bytes(D * (long)sizeof(double));
    c->obs_sum = (double*)rnd_alloc_bytes((2 * D + 1) * sizeof(double));
    c->obs_sq = c->obs_sum + D;
    c->obs_count = (double*)rnd_alloc_bytes((long)sizeof(double));
    c->wmean = rnd_alloc(D);
    c->winv = rnd_alloc(D);
    c->shift = rnd_alloc(D);
    c->part_s = rnd_alloc((long)RND_SLICES * D);
    c->part_q = rnd_alloc((long)RND_SLICES * D);
    float* ones_d = (float*)malloc((size_t)D * sizeof(float));
    for (int i = 0; i < D; i++) {
        ones_d[i] = 1.0f;
    }
    cudaMemcpy(c->winv, ones_d, (size_t)D * sizeof(float), cudaMemcpyHostToDevice);
    free(ones_d);

    c->err_all = rnd_alloc(NR);
    c->valid_all = rnd_alloc(NR);
    c->state_err_all = rnd_alloc(NR);
    c->ret_all = rnd_alloc(NR);
    c->rewards_int = (precision_t*)rnd_alloc_bytes(NR * (long)sizeof(precision_t));
    c->filt = rnd_alloc(rows_cap);
    c->batch = (double*)rnd_alloc_bytes(3 * sizeof(double));
    c->norm = (double*)rnd_alloc_bytes(3 * (long)sizeof(double));
    c->log_acc = (double*)rnd_alloc_bytes(RND_L_SLOTS * (long)sizeof(double));

    c->vh_params = rnd_alloc(trunk + 1);
    c->vh_grads = rnd_alloc(trunk + 1);
    c->vh_m = rnd_alloc(trunk + 1);
    c->vh_v = rnd_alloc(trunk + 1);
    c->v_pred = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->v_ret = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->v_adv = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->zero_dones = (precision_t*)rnd_alloc_bytes(mb_elems * (long)sizeof(precision_t));
    c->v_g = rnd_alloc(mb_elems);
    cudaStreamSynchronize(0);
    rnd_broadcast(c);

    fprintf(stderr,
        "[rnd] %d inputs -> %d -> %d target, predictor %d -> %d -> %d -> %d, "
        "%ld params; %d rows x %d per Adam step (lr %g, keep %g, clip %g), "
        "scale %g, norm %d, rclip %g; vh trunk %d, gamma %g, episodic %d\n",
        D, H, F, D, H, H, F, o, c->R, c->T, c->lr, c->keep, c->grad_clip,
        c->scale, c->normalize, c->reward_clip, trunk, c->gamma, c->episodic);
    return c;
}

static void rnd_update(Rnd* c, int* step, float* p, const float* g,
    float* m, float* v, long n, const float* scale, cudaStream_t s) {
    rnd_step_inc<<<1, 1, 0, s>>>(step, c->correction);
    rnd_adam<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(
        p, g, m, v, n, c->lr, c->correction, scale);
}

static void rnd_inputs(
        Rnd* c, const unsigned char* obs, const int* kept_idx, int n,
        cudaStream_t s) {
    custom_rnd_features(c->X, obs, kept_idx, n, s);
    rnd_whiten<<<rnd_grid((long)n * c->D), BLOCK_SIZE, 0, s>>>(
        c->X, c->wmean, c->winv, (long)n * c->D, c->D);
}

static void rnd_forward(Rnd* c, int n, cudaStream_t s) {
    const float* P = c->params;
    const float* V = c->target;
    int D = c->D, H = c->H, F = c->F;
    rnd_mm(s, c->X, V + c->oV1, c->T1, n, D, H, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(
        c->T1, V + c->oc1, (long)n * H, H, 1);
    rnd_mm(s, c->T1, V + c->oV2, c->Tout, n, H, F, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Tout, V + c->oc2, (long)n * F, F, 0);
    rnd_mm(s, c->X, P + c->oU1, c->P1, n, D, H, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(
        c->P1, P + c->od1, (long)n * H, H, 1);
    rnd_mm(s, c->P1, P + c->oU2, c->P2, n, H, H, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * H), BLOCK_SIZE, 0, s>>>(
        c->P2, P + c->od2, (long)n * H, H, 1);
    rnd_mm(s, c->P2, P + c->oU3, c->Pout, n, H, F, 0.0f);
    rnd_bias_act<<<rnd_grid((long)n * F), BLOCK_SIZE, 0, s>>>(
        c->Pout, P + c->od3, (long)n * F, F, 0);
}

static void rnd_train_epoch(Rnd* c, RolloutBuf* r, int rows, const int* perm, cudaStream_t s) {
    assert(r->observations.shape[1] == c->T);
    assert(rows == c->rows && r->observations.shape[0] == c->rows_cap);
    const unsigned char* obs = r->observations.data;
    int obs_bytes = r->observations.shape[2];
    int D = c->D, H = c->H, F = c->F;
    int n = rows * c->T, size = c->R * c->T;
    // Only nonempty chunks advance the hash and Adam. train_impl synchronizes
    // the stream before this learner reuses its pinned index buffer.
    int kept = 0;
    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, count = min(size, n - base);
        int offset = kept;
        if (c->keep < 1.0f) {
            for (int i = base; i < base + count; i++) {
                if (rnd_kept_host(c->keep, c->sample_step, i)) {
                    c->h_kept[kept++] = i;
                }
            }
            count = kept - offset;
        }
        c->chunk[j] = {offset, count};
        if (count) {
            c->sample_step++;
        }
    }
    if (kept) {
        cudaMemcpyAsync(c->kept_idx, c->h_kept, kept * sizeof(int),
            cudaMemcpyHostToDevice, s);
    }
    cudaMemsetAsync(c->rewards_int, 0,
        (long)c->rows_cap * c->T * sizeof(precision_t), s);
    dim3 grid(rnd_grid(D), RND_SLICES);
    for (int j = 0; j < c->chunks; j++) {
        int base = j * size, count = min(size, n - base);
        custom_rnd_features(c->X, obs + (long)base * obs_bytes, NULL, count, s);
        if (j == 0) {
            rnd_set_shift<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(
                c->shift, c->X, c->obs_mean, c->obs_count, D);
            if (c->comm && !c->have_stats) {
                ncclResult_t result = ncclBroadcast(c->shift, c->shift, D,
                    ncclFloat, 0, c->comm, s);
                assert(result == ncclSuccess);
            }
            c->have_stats = true;
        }
        rnd_obs_partial<<<grid, BLOCK_SIZE, 0, s>>>(
            c->X, c->shift, c->part_s, c->part_q, count, D);
        rnd_obs_reduce<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(
            c->part_s, c->part_q, c->obs_sum, c->obs_sq, D, count);
    }
    if (c->comm) {
        ncclResult_t result = ncclAllReduce(c->obs_sum, c->obs_sum,
            2 * D + 1, ncclDouble, ncclSum, c->comm, s);
        assert(result == ncclSuccess);
    }
    rnd_obs_merge<<<rnd_grid(D), BLOCK_SIZE, 0, s>>>(c->obs_mean, c->obs_var,
        c->obs_count, c->obs_sum, c->obs_sq, c->shift, c->wmean, c->winv, D);
    rnd_count_add<<<1, 1, 0, s>>>(c->obs_count, c->obs_sq + D);

    for (int r0 = 0; r0 < rows; r0 += c->R) {
        int rc = rows - r0 < c->R ? rows - r0 : c->R;
        long base = (long)r0 * c->T;
        int cn = rc * c->T;
        rnd_inputs(c, r->observations.data + base * obs_bytes, NULL, cn, s);
        rnd_forward(c, cn, s);
        rnd_state_err<<<rnd_grid((long)cn * 32), BLOCK_SIZE, 0, s>>>(
            c->Pout, c->Tout, c->err, cn, c->F);
        rnd_credit<<<rnd_grid(cn), BLOCK_SIZE, 0, s>>>(
            r->terminals.data + base, c->err, c->err_all, c->valid_all,
            c->state_err_all, base, cn, c->T);
    }

    if (c->normalize) {
        rnd_filter<<<rnd_grid(rows), BLOCK_SIZE, 0, s>>>(
            c->err_all, c->filt, c->ret_all, rows, c->T, c->gamma, perm);
        rnd_norm_local<<<1, RND_RED, 0, s>>>(c->ret_all, n, c->batch);
        if (c->comm) {
            ncclResult_t result = ncclAllReduce(c->batch, c->batch, 3,
                ncclDouble, ncclSum, c->comm, s);
            assert(result == ncclSuccess);
        }
        rnd_norm_merge<<<1, 1, 0, s>>>(c->batch, c->norm);
    }
    rnd_reward<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(c->rewards_int, c->err_all,
        c->valid_all, c->norm, n, c->scale, c->normalize, c->reward_clip);

    for (int j = 0; j < c->chunks; j++) {
        RndChunk chunk = c->chunk[j];
        int k = chunk.count;
        if (!k) {
            continue;
        }
        const int* kptr = c->keep < 1.0f ? c->kept_idx + chunk.offset : NULL;
        const unsigned char* input = kptr ? obs : obs + (long)j * size * obs_bytes;
        float* P = c->params;
        float* G = c->grads;
        rnd_inputs(c, input, kptr, k, s);
        rnd_forward(c, k, s);
        rnd_grad<<<rnd_grid((long)k * F), BLOCK_SIZE, 0, s>>>(
            c->Pout, c->Tout, c->dPout, (long)k * F, 2.0f / ((float)k * F));
        rnd_bias_grad(c, s, c->dPout, G + c->od3, k, F);
        rnd_mm_tn(s, c->P2, c->dPout, G + c->oU3, k, H, F, 0.0f);
        rnd_mm_nt(s, c->dPout, P + c->oU3, c->dP2, k, F, H, 0.0f);
        rnd_elu_back<<<rnd_grid((long)k * H), BLOCK_SIZE, 0, s>>>(
            c->dP2, c->P2, (long)k * H);
        rnd_bias_grad(c, s, c->dP2, G + c->od2, k, H);
        rnd_mm_tn(s, c->P1, c->dP2, G + c->oU2, k, H, H, 0.0f);
        rnd_mm_nt(s, c->dP2, P + c->oU2, c->dP1, k, H, H, 0.0f);
        rnd_elu_back<<<rnd_grid((long)k * H), BLOCK_SIZE, 0, s>>>(
            c->dP1, c->P1, (long)k * H);
        rnd_bias_grad(c, s, c->dP1, G + c->od1, k, H);
        rnd_mm_tn(s, c->X, c->dP1, G + c->oU1, k, D, H, 0.0f);
        if (c->comm) {
            ncclResult_t result = ncclAllReduce(c->grads, c->grads, c->nparams,
                ncclFloat, ncclAvg, c->comm, s);
            assert(result == ncclSuccess);
        }
        const float* scale = NULL;
        if (c->grad_clip > 0) {
            rnd_gnorm_partial<<<RND_GBLOCKS, RND_RED, 0, s>>>(
                c->grads, c->nparams, c->gpart);
            rnd_gnorm_scale<<<1, RND_RED, 0, s>>>(
                c->gpart, c->grad_clip, c->gscale, c->log_acc);
            scale = c->gscale;
        }
        rnd_update(c, c->step, c->params, c->grads, c->adam_m, c->adam_v,
            c->nparams, scale, s);
    }
    rnd_epoch_log<<<1, RND_RED, 0, s>>>(
        c->err_all, c->valid_all, c->state_err_all, c->rewards_int, n,
        c->log_acc);
    rnd_max_log<<<1, RND_RED, 0, s>>>(
        c->err_all, c->ret_all, n, c->normalize, c->log_acc);
}

static void rnd_value_advantage(
        Rnd* c, const precision_t* h, const precision_t* terminals,
        const precision_t* imp, precision_t* advantages, int dest_off, int Nmb,
        int Tmb, int pad, float rho_clip, float c_clip, cudaStream_t s) {
    int n = Nmb * Tmb, real = (Nmb - pad) * Tmb;
    assert(n <= c->mb_elems && Tmb == c->T && dest_off + Nmb <= c->rows_cap
        && h != NULL && "train.rnd: unexpected minibatch");
    rnd_vh_forward<<<rnd_grid((long)n * 32), BLOCK_SIZE, 0, s>>>(
        h, c->vh_params, c->v_pred, n, c->trunk);
    const precision_t* dones = c->episodic ? terminals : c->zero_dones;
    int adv_grid = (Nmb + RND_ADV_THREADS - 1) / RND_ADV_THREADS;
    puff_advantage<<<adv_grid, RND_ADV_THREADS, 0, s>>>(
        c->v_pred, c->rewards_int + (long)dest_off * Tmb, dones, imp, c->v_adv,
        c->v_ret, c->gamma, c->lambda, rho_clip, c_clip, Nmb, Tmb);
    rnd_vh_loss<<<rnd_grid(n), BLOCK_SIZE, 0, s>>>(
        c->v_pred, c->v_ret, c->v_adv, advantages, c->v_g, n, real, c->vf_coef);
    rnd_vh_reduce<<<1, RND_RED, 0, s>>>(
        c->v_g, c->v_pred, c->v_ret, n, real, c->vh_grads + c->trunk, c->log_acc);
    dim3 grid(rnd_grid(c->trunk), RND_VH_SLICES);
    rnd_vh_partial<<<grid, BLOCK_SIZE, 0, s>>>(c->v_g, h, c->vh_part, real, c->trunk);
    rnd_vh_wgrad<<<rnd_grid(c->trunk), BLOCK_SIZE, 0, s>>>(
        c->vh_part, c->vh_grads, c->trunk);
}

static void rnd_log(Rnd* c, Dict* out, const char* prefix) {
    double h[RND_L_SLOTS], norm[3];
    cudaMemcpy(h, c->log_acc, sizeof(h), cudaMemcpyDeviceToHost);
    cudaMemcpy(norm, c->norm, sizeof(norm), cudaMemcpyDeviceToHost);
    bool show = c->log_calls < 20 || c->log_calls % 100 == 0;
    c->log_calls++;
    if (show) {
        fprintf(stderr, "[rnd]%s%s", prefix[0] ? " " : "", prefix);
    }
    double per = h[RND_L_COUNT] > 0 ? 1.0 / h[RND_L_COUNT] : 0.0;
    const char* keys[9] = {
        "rnd/predictor_loss", "rnd/novelty", "rnd/intrinsic_reward",
        "rnd/value_loss", "rnd/max_error", "rnd/grad_norm",
        "rnd/grad_clipped", "rnd/normalizer", "rnd/max_return"
    };
    double vals[9] = {
        h[RND_L_STATES] > 0 ? h[RND_L_STATE_ERR] / h[RND_L_STATES] : 0.0,
        h[RND_L_ERR] * per,
        h[RND_L_REWARD] * per,
        h[RND_L_VCOUNT] > 0 ? h[RND_L_VLOSS] / h[RND_L_VCOUNT] : 0.0,
        h[RND_L_MAX_ERR],
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0
            ? h[RND_L_GNORM] / h[RND_L_GSTEPS] : 0.0,
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0
            ? h[RND_L_GCLIPPED] / h[RND_L_GSTEPS] : 0.0,
        sqrt(norm[2]),
        h[RND_L_MAX_RET]
    };
    int used[9] = {
        1, 1, 1, 1, 1,
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0,
        c->grad_clip > 0 && h[RND_L_GSTEPS] > 0,
        c->normalize != 0,
        c->normalize != 0
    };
    for (int i = 0; i < 9; i++) {
        if (!used[i]) {
            continue;
        }
        char key[160];
        snprintf(key, sizeof(key), "%s%s%s", prefix, prefix[0] ? "/" : "",
            keys[i]);
        dict_set(out, key, vals[i]);
        if (show) {
            fprintf(stderr, " %s=%.6g", keys[i] + 4, vals[i]);
        }
    }
    if (show) {
        fprintf(stderr, "\n");
    }
    cudaMemset(c->log_acc, 0, RND_L_SLOTS * sizeof(double));
}

static void rnd_write_dev(FILE* fp, const void* dev, size_t nbytes) {
    if (!nbytes) {
        return;
    }
    void* host = malloc(nbytes);
    assert(host && "rnd_save: out of host memory");
    assert(cudaMemcpy(host, dev, nbytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(fwrite(host, 1, nbytes, fp) == nbytes);
    free(host);
}

static void rnd_read_dev(FILE* fp, void* dev, size_t nbytes) {
    if (!nbytes) {
        return;
    }
    void* host = malloc(nbytes);
    assert(host && "rnd_load: out of host memory");
    assert(fread(host, 1, nbytes, fp) == nbytes && "rnd_load: unexpected EOF");
    assert(cudaMemcpy(dev, host, nbytes, cudaMemcpyHostToDevice) == cudaSuccess);
    free(host);
}

static void rnd_save(Rnd* c, const char* path) {
    if (!c) {
        return;
    }
    cudaDeviceSynchronize();
    FILE* fp = fopen(path, "wb");
    assert(fp && "rnd_save: cannot open output file");
    int steps[2];
    cudaMemcpy(steps, c->step, sizeof(steps), cudaMemcpyDeviceToHost);
    RndStateHeader hdr = {
        RND_STATE_MAGIC, c->D, c->H, c->F, c->rows_cap, c->trunk,
        c->log_calls, steps[0], steps[1], c->nparams
    };
    assert(fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    long t = (long)c->D * c->H + c->H + (long)c->H * c->F + c->F;
    rnd_write_dev(fp, c->params, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->adam_m, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->adam_v, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->vh_params, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_write_dev(fp, c->vh_m, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_write_dev(fp, c->vh_v, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_write_dev(fp, c->norm, 3 * sizeof(double));
    // Preserve both legacy slot positions with the same continuing filter.
    rnd_write_dev(fp, c->filt, c->rows_cap * sizeof(float));
    rnd_write_dev(fp, c->filt, c->rows_cap * sizeof(float));
    rnd_write_dev(fp, c->target, (size_t)t * sizeof(float));
    rnd_write_dev(fp, c->obs_mean, (size_t)c->D * sizeof(double));
    rnd_write_dev(fp, c->obs_var, (size_t)c->D * sizeof(double));
    rnd_write_dev(fp, c->obs_count, sizeof(double));
    rnd_write_dev(fp, c->wmean, (size_t)c->D * sizeof(float));
    rnd_write_dev(fp, c->winv, (size_t)c->D * sizeof(float));
    fclose(fp);
}

static void rnd_load(Rnd* c, const char* path) {
    if (!c) {
        return;
    }
    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "base.resume: missing RND state file %s\n", path);
        exit(1);
    }
    RndStateHeader hdr = {};
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != RND_STATE_MAGIC) {
        fprintf(stderr, "base.resume: invalid RND state header in %s\n", path);
        exit(1);
    }
    if (hdr.D != c->D || hdr.H != c->H || hdr.F != c->F
            || hdr.rows_cap != c->rows_cap || hdr.trunk != c->trunk
            || hdr.nparams != c->nparams) {
        fprintf(stderr, "base.resume: RND state shape mismatch in %s\n", path);
        exit(1);
    }
    c->log_calls = hdr.log_calls;
    int steps[] = {hdr.h_step, hdr.h_vh_step};
    cudaMemcpy(c->step, steps, sizeof(steps), cudaMemcpyHostToDevice);
    long t = (long)c->D * c->H + c->H + (long)c->H * c->F + c->F;
    rnd_read_dev(fp, c->params, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->adam_m, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->adam_v, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->vh_params, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_read_dev(fp, c->vh_m, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_read_dev(fp, c->vh_v, (size_t)(c->trunk + 1) * sizeof(float));
    rnd_read_dev(fp, c->norm, 3 * sizeof(double));
    rnd_read_dev(fp, c->filt, c->rows_cap * sizeof(float));
    assert(fseek(fp, c->rows_cap * sizeof(float), SEEK_CUR) == 0);
    rnd_read_dev(fp, c->target, (size_t)t * sizeof(float));
    rnd_read_dev(fp, c->obs_mean, (size_t)c->D * sizeof(double));
    rnd_read_dev(fp, c->obs_var, (size_t)c->D * sizeof(double));
    rnd_read_dev(fp, c->obs_count, sizeof(double));
    rnd_read_dev(fp, c->wmean, (size_t)c->D * sizeof(float));
    rnd_read_dev(fp, c->winv, (size_t)c->D * sizeof(float));
    assert(fgetc(fp) == EOF && "rnd_load: trailing bytes in RND state file");
    fclose(fp);
    cudaDeviceSynchronize();
    rnd_broadcast(c);
    if (c->comm) {
        ncclResult_t result = ncclBroadcast(c->step, c->step, 2,
            ncclInt, 0, c->comm, c->stream);
        assert(result == ncclSuccess);
        cudaStreamSynchronize(c->stream);
    }
    cudaMemcpy(steps, c->step, sizeof(steps), cudaMemcpyDeviceToHost);
    c->sample_step = steps[0];
    double count;
    cudaMemcpy(&count, c->obs_count, sizeof(count), cudaMemcpyDeviceToHost);
    c->have_stats = count > 0;
}
