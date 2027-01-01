// Pure BYOL latent next-state representation learning (zero curiosity reward).
// Predicts EMA encoder(obs_{t+1}) from (trunk_t, action_emb(a_t)) with cosine
// MSE loss, injecting byol_coef * dL/d(trunk_t) into arch_backward().
// 100% CUDA Graph safe (no host syncs in train step) and encoder-agnostic.

#define BYOL_ACT_DIM 32

struct ByolRepr {
    int trunk, D, H, T, mb_elems, act_n;
    float coef, cur_coef, lr, tau;
    float* coef_dev;
    long ema_size, nparams;
    void* ema_w;
    void* ema_acts;
    precision_t* ema_params;
    float* ema_fp32;
    int* step;
    long oW1, ob1, oW2, ob2, oEmb;
    float *params, *grads, *adam_m, *adam_v;
    float *X, *P1, *P2, *Pout, *dPout, *dP2, *dP1, *dX, *ones;
    float* stats; // [0]=loss_sum [1]=valid_cnt [2]=pred_sq [3]=ppo_sq
};

__device__ float byol_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void byol_repr_ema_k(float* ema, precision_t* weights,
        const float* online, long n, float tau) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) {
        float v = tau * ema[i] + (1.0f - tau) * online[i];
        ema[i] = v;
        weights[i] = from_float(v);
    }
}

__global__ void byol_repr_input_k(float* x, const precision_t* trunk,
        const float* actions, const int* sizes, int heads, const float* emb,
        float* grad, int n, int D) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    int width = grad ? BYOL_ACT_DIM : D;
    if (i >= (long)n * width) {
        return;
    }
    long row = i / width;
    int col = i % width;
    int F = D - BYOL_ACT_DIM;
    if (!grad && col < F) {
        x[i] = to_float(trunk[row * F + col]);
        return;
    }
    int lane = grad ? col : col - F;
    float sum = 0.0f;
    long offset = 0;
#ifdef PUFFER_NETHACK
    int verb = (int)actions[row * heads];
#endif
    for (int j = 0; j < heads; j++) {
        int count = sizes[j];
#ifdef PUFFER_NETHACK
        if (!nethack_head_used(verb, j)) {
            offset += count;
            continue;
        }
#endif
        float a = actions[row * heads + j];
        int id = count == 1 ? 0 : (int)a;
        if (id >= 0 && id < count) {
            long k = (offset + id) * BYOL_ACT_DIM + lane;
            float scale = count == 1 ? a : 1.0f;
            if (grad) {
                atomicAdd(grad + k, scale * x[row * D + F + lane]);
            } else {
                sum += scale * emb[k];
            }
        }
        offset += count;
    }
    if (!grad) {
        x[i] = sum;
    }
}

__global__ void byol_repr_silu_k(float* pre, const float* bias, float* post,
        float* grad, long n, int H) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) {
        float x = pre[i] + bias[i % H];
        float s = 1.0f / (1.0f + expf(-x));
        if (grad) {
            grad[i] = post[i] * s * (1.0f + x * (1.0f - s));
        } else {
            post[i] = x * s;
        }
    }
}

__global__ void byol_repr_loss_k(float* z, const float* bias,
        const precision_t* target, const precision_t* done, float* dz,
        float* stats, int n, int T, int F) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (i >= n) {
        return;
    }
    bool ok = i % T != T - 1
        && to_float(done[i]) >= -0.5f
        && to_float(done[i + 1]) <= 0.5f;
    long base = (long)i * F;
    float xx = 0.0f, yy = 0.0f;
    for (int j = lane; j < F; j += 32) {
        float x = z[base + j] + bias[j];
        z[base + j] = x;
        if (ok) {
            float y = to_float(target[base + F + j]);
            xx += x * x;
            yy += y * y;
        } else {
            dz[base + j] = 0.0f;
        }
    }
    if (!ok) {
        return;
    }
    float len = sqrtf(byol_warp_sum(xx));
    if (len < 1e-6f) {
        for (int j = lane; j < F; j += 32) {
            dz[base + j] = 0.0f;
        }
        return;
    }
    float sx = 1.0f / len;
    float sy = 1.0f / fmaxf(sqrtf(byol_warp_sum(yy)), 1e-6f);
    float dot = 0.0f, loss = 0.0f;
    for (int j = lane; j < F; j += 32) {
        float u = z[base + j] * sx;
        float d = u - to_float(target[base + F + j]) * sy;
        dot += u * d;
        loss += d * d;
    }
    dot = byol_warp_sum(dot);
    loss = byol_warp_sum(loss);
    for (int j = lane; j < F; j += 32) {
        float u = z[base + j] * sx;
        float d = u - to_float(target[base + F + j]) * sy;
        dz[base + j] = (2.0f * sx / (float)n) * (d - u * dot);
    }
    if (!lane) {
        atomicAdd(stats, loss);
        atomicAdd(stats + 1, 1.0f);
    }
}

__global__ void byol_repr_step_inc_k(int* step) {
    (*step)++;
}

__global__ void byol_repr_adam_k(float* p, const float* g, float* m, float* v,
        const int* step_ptr, long n, long ob1, long oW2, long ob2, float lr) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int t = *step_ptr;
    float grad = fmaxf(-1.0f, fminf(1.0f, g[i]));
    float mi = 0.9f * m[i] + 0.1f * grad;
    float vi = 0.999f * v[i] + 0.001f * grad * grad;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / (1.0f - powf(0.9f, (float)t));
    float vhat = vi / (1.0f - powf(0.999f, (float)t));
    float decay = (i < ob1 || (i >= oW2 && i < ob2)) ? (1.0f - lr * 0.05f) : 1.0f;
    p[i] = p[i] * decay - lr * mhat / (sqrtf(vhat) + 1e-8f);
}

static void byol_mm(cudaStream_t s, cublasOperation_t op_a, cublasOperation_t op_b,
        const float* A, const float* B, float* C, int M, int K, int N) {
    float alpha = 1.0f, beta = 0.0f;
    int lda = op_a == CUBLAS_OP_N ? K : M;
    int ldb = op_b == CUBLAS_OP_N ? N : K;
    cublasStatus_t st = cublasGemmEx(cublas_handle(s), op_b, op_a, N, M, K, &alpha,
        B, CUDA_R_32F, ldb, A, CUDA_R_32F, lda, &beta, C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
    assert(st == CUBLAS_STATUS_SUCCESS);
}

static ByolRepr* byol_repr_create(Encoder* enc, Allocator* acts, int trunk, int H,
        int T, int mb_elems, int act_n, float coef, float lr, float tau, unsigned seed) {
    assert(coef > 0.0f && lr > 0.0f && tau >= 0.0f && tau <= 1.0f);
    assert(trunk > 0 && mb_elems > 0 && mb_elems % T == 0 && act_n > 0);
    ByolRepr* c = (ByolRepr*)calloc(1, sizeof(ByolRepr));
    assert(c);
    c->trunk = trunk;
    c->D = trunk + BYOL_ACT_DIM;
    c->H = H > 0 ? H : trunk;
    c->T = T;
    c->mb_elems = mb_elems;
    c->act_n = act_n;
    c->coef = coef;
    c->cur_coef = coef;
    c->lr = lr;
    c->tau = tau;

    Allocator ema = {};
    c->ema_w = enc->create_weights(enc);
    c->ema_acts = calloc(1, enc->activation_size);
    enc->reg_params(c->ema_w, &ema);
    enc->reg_rollout(c->ema_w, c->ema_acts, acts, mb_elems);
    alloc_create(&ema);
    assert(ema.total_bytes == ema.total_elems * (long)sizeof(precision_t));
    c->ema_params = (precision_t*)ema.mem;
    c->ema_size = ema.total_elems;
    free(ema.regs);
    cudaError_t err;
    err = cudaMalloc(&c->ema_fp32, (size_t)c->ema_size * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMemset(c->ema_fp32, 0, (size_t)c->ema_size * sizeof(float));
    assert(err == cudaSuccess);

    long off = 0;
    c->oW1 = off; off += (long)c->D * c->H;
    c->ob1 = off; off += c->H;
    c->oW2 = off; off += (long)c->H * trunk;
    c->ob2 = off; off += trunk;
    c->oEmb = off; off += (long)act_n * BYOL_ACT_DIM;
    c->nparams = off;

    err = cudaMalloc(&c->params, (size_t)off * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->grads, (size_t)off * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->adam_m, (size_t)off * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->adam_v, (size_t)off * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMemset(c->adam_m, 0, (size_t)off * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMemset(c->adam_v, 0, (size_t)off * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->step, sizeof(int));
    assert(err == cudaSuccess);
    err = cudaMemset(c->step, 0, sizeof(int));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->stats, 4 * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMemset(c->stats, 0, 4 * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->coef_dev, sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMemcpy(c->coef_dev, &c->cur_coef, sizeof(float), cudaMemcpyHostToDevice);
    assert(err == cudaSuccess);

    float* hp = (float*)calloc((size_t)off, sizeof(float));
    unsigned st = seed ? seed : 1337u;
    auto next_u = [&]() {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        return ((float)(st & 0xffffffu) / 8388608.0f) - 1.0f;
    };
    float s1 = sqrtf(6.0f / (float)(c->D + c->H));
    for (long i = 0; i < (long)c->D * c->H; i++) {
        hp[c->oW1 + i] = next_u() * s1;
    }
    float s2 = sqrtf(6.0f / (float)(c->H + trunk));
    for (long i = 0; i < (long)c->H * trunk; i++) {
        hp[c->oW2 + i] = next_u() * s2;
    }
    for (long i = 0; i < (long)act_n * BYOL_ACT_DIM; i++) {
        hp[c->oEmb + i] = next_u() * 0.1f;
    }
    err = cudaMemcpy(c->params, hp, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    assert(err == cudaSuccess);
    free(hp);

    err = cudaMalloc(&c->X, (size_t)mb_elems * c->D * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->dX, (size_t)mb_elems * c->D * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->P1, (size_t)mb_elems * c->H * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->P2, (size_t)mb_elems * c->H * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->dP1, (size_t)mb_elems * c->H * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->dP2, (size_t)mb_elems * c->H * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->Pout, (size_t)mb_elems * trunk * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->dPout, (size_t)mb_elems * trunk * sizeof(float));
    assert(err == cudaSuccess);
    err = cudaMalloc(&c->ones, (size_t)mb_elems * sizeof(float));
    assert(err == cudaSuccess);
    float* h1 = (float*)malloc((size_t)mb_elems * sizeof(float));
    for (int i = 0; i < mb_elems; i++) {
        h1[i] = 1.0f;
    }
    err = cudaMemcpy(c->ones, h1, (size_t)mb_elems * sizeof(float), cudaMemcpyHostToDevice);
    assert(err == cudaSuccess);
    free(h1);

    fprintf(stderr, "[byol_repr] enabled (zero curiosity) | trunk=%d H=%d act_n=%d coef=%g lr=%g tau=%g ema_params=%ld\n",
        trunk, c->H, act_n, coef, lr, tau, c->ema_size);
    return c;
}

static void byol_repr_ema(ByolRepr* c, const float* online, float tau, cudaStream_t s) {
    if (!c) { return; }
    byol_repr_ema_k<<<(unsigned)((c->ema_size + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->ema_fp32, c->ema_params, online, c->ema_size, tau);
}

static void byol_repr_step(ByolRepr* c, Encoder* enc, Prec mb_obs,
        const precision_t* trunk, const float* actions, const int* act_sizes,
        int heads, const precision_t* done, cudaStream_t s) {
    int n = c->mb_elems, D = c->D, H = c->H, F = c->trunk;
    long nh = (long)n * H;
    Prec target = enc->forward(c->ema_w, c->ema_acts, *puf_squeeze(&mb_obs, 0), s);

    byol_repr_input_k<<<(unsigned)(((long)n * D + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->X, trunk, actions, act_sizes, heads, c->params + c->oEmb, NULL, n, D);
    byol_mm(s, CUBLAS_OP_N, CUBLAS_OP_N, c->X, c->params + c->oW1, c->P1, n, D, H);
    byol_repr_silu_k<<<(unsigned)((nh + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->P1, c->params + c->ob1, c->P2, NULL, nh, H);
    byol_mm(s, CUBLAS_OP_N, CUBLAS_OP_N, c->P2, c->params + c->oW2, c->Pout, n, H, F);
    byol_repr_loss_k<<<(unsigned)(((long)n * 32 + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->Pout, c->params + c->ob2, target.data, done, c->dPout, c->stats, n, c->T, F);

    byol_mm(s, CUBLAS_OP_T, CUBLAS_OP_N, c->ones, c->dPout, c->grads + c->ob2, 1, n, F);
    byol_mm(s, CUBLAS_OP_T, CUBLAS_OP_N, c->P2, c->dPout, c->grads + c->oW2, H, n, F);
    byol_mm(s, CUBLAS_OP_N, CUBLAS_OP_T, c->dPout, c->params + c->oW2, c->dP2, n, F, H);
    byol_repr_silu_k<<<(unsigned)((nh + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->P1, c->params + c->ob1, c->dP2, c->dP1, nh, H);
    byol_mm(s, CUBLAS_OP_T, CUBLAS_OP_N, c->ones, c->dP1, c->grads + c->ob1, 1, n, H);
    byol_mm(s, CUBLAS_OP_T, CUBLAS_OP_N, c->X, c->dP1, c->grads + c->oW1, D, n, H);
    byol_mm(s, CUBLAS_OP_N, CUBLAS_OP_T, c->dP1, c->params + c->oW1, c->dX, n, H, D);
    cudaMemsetAsync(c->grads + c->oEmb, 0, (size_t)c->act_n * BYOL_ACT_DIM * sizeof(float), s);
    byol_repr_input_k<<<(unsigned)(((long)n * BYOL_ACT_DIM + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->dX, NULL, actions, act_sizes, heads, NULL, c->grads + c->oEmb, n, D);
}

static void byol_repr_update(ByolRepr* c, const float* online, cudaStream_t s) {
    if (!c) {
        return;
    }
    byol_repr_step_inc_k<<<1, 1, 0, s>>>(c->step);
    byol_repr_adam_k<<<(unsigned)((c->nparams + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, s>>>(
        c->params, c->grads, c->adam_m, c->adam_v, c->step,
        c->nparams, c->ob1, c->oW2, c->ob2, c->lr);
    byol_repr_ema(c, online, c->tau, s);
}

static void byol_repr_save(ByolRepr* c, const char* path) {
    if (!c) {
        return;
    }
    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, getpid());
    FILE* fp = fopen(tmp, "wb");
    assert(fp);
    long hdr[2] = {c->ema_size, c->nparams};
    assert(fwrite(hdr, sizeof(hdr), 1, fp) == 1);
    rnd_write_dev(fp, c->step, sizeof(int));
    rnd_write_dev(fp, c->ema_fp32, (size_t)c->ema_size * sizeof(float));
    rnd_write_dev(fp, c->params, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->adam_m, (size_t)c->nparams * sizeof(float));
    rnd_write_dev(fp, c->adam_v, (size_t)c->nparams * sizeof(float));
    assert(fclose(fp) == 0 && rename(tmp, path) == 0);
}

static void byol_repr_load(ByolRepr* c, const char* path, cudaStream_t s) {
    if (!c) {
        return;
    }
    FILE* fp = fopen(path, "rb");
    assert(fp && "base.resume missing .byol state file");
    long hdr[2] = {0, 0};
    assert(fread(hdr, sizeof(hdr), 1, fp) == 1);
    assert(hdr[0] == c->ema_size && hdr[1] == c->nparams);
    rnd_read_dev(fp, c->step, sizeof(int));
    rnd_read_dev(fp, c->ema_fp32, (size_t)c->ema_size * sizeof(float));
    rnd_read_dev(fp, c->params, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->adam_m, (size_t)c->nparams * sizeof(float));
    rnd_read_dev(fp, c->adam_v, (size_t)c->nparams * sizeof(float));
    assert(fgetc(fp) == EOF && !ferror(fp));
    fclose(fp);
    byol_repr_ema(c, c->ema_fp32, 1.0f, s);
    cudaStreamSynchronize(s);
}

static void byol_repr_log(ByolRepr* c, Dict* out) {
    static int calls = 0;
    float h[4];
    cudaMemcpy(h, c->stats, sizeof(h), cudaMemcpyDeviceToHost);
    cudaMemset(c->stats, 0, sizeof(h));
    float loss = h[1] > 0.0f ? h[0] / h[1] : 0.0f;
    float gr = h[3] > 1e-12f ? c->cur_coef * sqrtf(h[2] / h[3]) : 0.0f;
    if (h[1] > 0.0f) {
        dict_set(out, "byol/loss", loss);
    }
    if (h[3] > 1e-12f) {
        dict_set(out, "byol/grad_ratio", gr);
    }
    if (calls < 10 || calls % 100 == 0) {
        fprintf(stderr, "[byol_repr] call=%d coef=%.4f loss=%.4f grad_ratio=%.4f (valid=%.0f)\n",
            calls, c->cur_coef, loss, gr, h[1]);
    }
    calls++;
}
