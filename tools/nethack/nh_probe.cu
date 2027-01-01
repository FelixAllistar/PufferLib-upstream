#include <assert.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_NPRB 0x4252504Eu
#define VERSION_NPRB 1u
#define HEADER_BYTES 64u
#define NUM_REPS 4
#define NUM_SPECS 40
#define PI_D 3.14159265358979323846
#define PI_F 3.14159265358979323846f

#define V7_RAW_DIM 2496
#define V8_RAW_DIM 2720
#define V8_OFF_CROP 1587
#define OFF_BLSTATS 0
#define N_BLSTATS 27
#define BL_CONDITION 25
#define OFF_EXTRA 108
#define N_EXTRA 78
#define EXTRA_INTRINS 77
#define OFF_INV 420
#define N_INV 55
#define OFF_INVST 530
#define N_INVST_FIELDS 8
#define OFF_INVTRUE 970
#define OFF_MSG 1080
#define N_MSG 128
#define OFF_TOKM 1208
#define OFF_TOKI 1336
#define N_TOK 16
#define TOK_BYTES 8
#define OFF_CROP 1464
#define CROP_SIDE 9
#define CROP_GRID 81
#define GLYPH_CMAP_OFF 2359
#define CMAP_N 96
#define OFF_CROP_PEACE 1626
#define N_CROP_PEACE_BYTES 11
#define OFF_TERR_LM 1637
#define N_TERR_LM 12
#define OFF_TERR_SEC8 1661
#define N_TERR_SEC8 432
#define OFF_TERR_SEC16 2093
#define N_TERR_SEC16 144
#define OFF_RND_BINS 2381
#define N_RND_BINS 96
#define OFF_RND_IDIST 2477
#define N_RND_IDIST 5
#define OFF_EQIDX 2487
#define N_EQIDX 7
#define CROP_FEAT_DIM (CROP_GRID + 9 * CMAP_N + 9 * 6)
#define V7_FEAT_DIM 3479

enum { KIND_BIN = 0, KIND_MC = 1, KIND_REG = 2 };
enum { FILT_ALL = 0, FILT_GT0 = 1, FILT_GE0 = 2 };

struct LabelSpec {
    int idx;
    const char *name;
    const char *group;
    int kind;
    int filt;
    int is_control;
    int is_hidden_ctrl;
};

struct LabelSpec LABEL_SPECS[NUM_SPECS] = {
    {0,  "trap_seen_in_crop",             "trap",    KIND_BIN, FILT_ALL, 0, 0},
    {1,  "trap_unseen_in_crop",           "trap",    KIND_BIN, FILT_ALL, 0, 1},
    {2,  "trap_seen_occluded_in_crop",    "trap",    KIND_BIN, FILT_ALL, 0, 0},
    {3,  "trap_underfoot_seen",           "trap",    KIND_BIN, FILT_ALL, 0, 0},
    {4,  "trap_underfoot_ttyp",           "trap",    KIND_MC,  FILT_GT0, 0, 0},
    {5,  "nearest_seen_trap_ttyp_crop",   "trap",    KIND_MC,  FILT_GT0, 0, 0},
    {6,  "nearest_seen_trap_coarse_crop", "trap",    KIND_MC,  FILT_GT0, 0, 0},
    {7,  "nearest_seen_trap_dir_crop",    "trap",    KIND_MC,  FILT_GE0, 0, 0},
    {8,  "nearest_seen_trap_dir_far",     "trap",    KIND_MC,  FILT_GE0, 0, 0},
    {9,  "utrap_active",                  "trap",    KIND_BIN, FILT_ALL, 0, 0},
    {10, "utrap_type",                    "trap",    KIND_MC,  FILT_GT0, 0, 0},
    {11, "adj_mon_attitude",              "mon",     KIND_MC,  FILT_GT0, 0, 0},
    {12, "nearest_mon_stoning",           "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {13, "nearest_mon_breath",            "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {14, "nearest_mon_gaze",              "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {15, "nearest_mon_magic",             "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {16, "nearest_mon_brain_or_drain",    "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {17, "nearest_mon_paralyze_or_sleep", "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {18, "nearest_mon_sleeping_or_fleeing", "mon",   KIND_BIN, FILT_ALL, 0, 0},
    {19, "vis_mon_gt_16",                 "mon",     KIND_BIN, FILT_ALL, 0, 0},
    {20, "altar_align_crop",              "terr",    KIND_MC,  FILT_GE0, 0, 0},
    {21, "water_or_lava_far",             "terr",    KIND_BIN, FILT_ALL, 0, 0},
    {22, "drawbridge_or_ice_crop",        "terr",    KIND_BIN, FILT_ALL, 0, 0},
    {23, "elbereth_underfoot",            "engr",    KIND_BIN, FILT_ALL, 0, 0},
    {24, "elbereth_adj",                  "engr",    KIND_BIN, FILT_ALL, 0, 0},
    {25, "elbereth_perm",                 "engr",    KIND_BIN, FILT_GE0, 0, 0},
    {26, "any_cursed_worn",               "inv",     KIND_BIN, FILT_ALL, 0, 0},
    {27, "best_unworn_arm_better",        "inv",     KIND_BIN, FILT_ALL, 0, 0},
    {28, "max_known_wand_charges_gt7",    "inv",     KIND_BIN, FILT_GE0, 0, 0},
    {29, "corpse_underfoot_rotten",       "inv",     KIND_BIN, FILT_GE0, 0, 0},
    {30, "any_inv_called",                "inv",     KIND_BIN, FILT_ALL, 0, 0},
    {31, "worn_armor_count",              "inv",     KIND_REG, FILT_ALL, 0, 0},
    {32, "has_disint_res",                "intr",    KIND_BIN, FILT_ALL, 0, 0},
    {33, "has_reflect_or_mr",             "intr",    KIND_BIN, FILT_ALL, 0, 0},
    {34, "has_stone_or_free_act",         "intr",    KIND_BIN, FILT_ALL, 0, 0},
    {35, "has_poison_or_fire_res",        "control", KIND_BIN, FILT_ALL, 1, 0},
    {36, "engulfed",                      "state",   KIND_BIN, FILT_ALL, 0, 0},
    {37, "prayer_ready",                  "state",   KIND_BIN, FILT_ALL, 0, 0},
    {38, "has_unpaid_inv",                "inv",     KIND_BIN, FILT_ALL, 0, 0},
    {39, "in_shop",                       "control", KIND_BIN, FILT_ALL, 1, 0},
};

const char *REP_NAMES[NUM_REPS] = {"raw_obs", "enc_concat", "enc_out", "rnn_h"};

struct Config {
    const char *probe_path;
    const char *out_json;
    const char *raw_mode;
    const char *split_mode;
    const char *only;
    int crop_off;
    double train_frac;
    int hidden;
    int epochs_lin;
    int epochs_mlp;
    int batch_size;
    float lr_lin;
    float lr_mlp;
    float wd_lin;
    float wd_mlp;
    float dropout;
    int min_eval;
    int min_pos;
    int max_samples;
    int seed;
    int quiet;
};

struct RepRes {
    int has_lin;
    int has_mlp;
    double lin;
    double mlp;
    double best;
    int has_best;
    int has_lin_aux[2];
    double lin_aux[2];
    int has_mlp_aux[2];
    double mlp_aux[2];
};

struct LabelState {
    int active;
    int ok;
    char skip_reason[32];
    int n_tr;
    int n_te;
    int n_pos_tr;
    int n_pos_te;
    int k_tr;
    int k_te;
    int unseen_te;
    int num_cls;
    double chance;
    int *sub_tr;
    int *sub_te;
    int *y_tr_i;
    int *y_te_i;
    float *y_tr_f;
    float *y_te_f;
    float pos_w;
    float *cls_w;
    float y_mean;
    float y_std;
    struct RepRes res[NUM_REPS];
    const char *verdict;
};

struct Workspace {
    cublasHandle_t cublas;
    int use_tf32;
    int max_d;
    int max_bs;
    int max_h;
    int max_k;
    int n_tr;
    int n_te;
    float *d_x_tr;
    float *d_x_te;
    float *d_x_b;
    int *d_rows;
    int *d_perm;
    float *d_w1;
    float *d_b1;
    float *d_w2;
    float *d_b2;
    float *d_dw1;
    float *d_db1;
    float *d_dw2;
    float *d_db2;
    float *d_mw1;
    float *d_vw1;
    float *d_mb1;
    float *d_vb1;
    float *d_mw2;
    float *d_vw2;
    float *d_mb2;
    float *d_vb2;
    float *d_z1;
    float *d_dh;
    float *d_log;
    int *d_y_i;
    float *d_y_f;
    float *d_cw;
    float *d_pred;
};

void die(const char *msg) {
    fprintf(stderr, "nh_probe: %s\n", msg);
    exit(1);
}

void cuda_ok(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

void cublas_ok(cublasStatus_t st, const char *what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS error at %s: status %d\n", what, (int)st);
        exit(1);
    }
}

__constant__ signed char d_crop_reg[CROP_GRID];

__device__ float f16_to_f32(unsigned short h) {
    unsigned s = (unsigned)(h & 0x8000u) << 16;
    unsigned e = (h >> 10) & 0x1fu;
    unsigned m = h & 0x03ffu;
    unsigned bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03ffu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
}

__device__ int32_t load_le_i32(const unsigned char *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

__device__ uint16_t load_le_u16(const unsigned char *p) {
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
}

__device__ void write_crop_feats(const unsigned char *crop_p, float *dst) {
    for (int i = 0; i < 9 * CMAP_N + 9 * 6; i++) {
        dst[CROP_GRID + i] = 0.0f;
    }
    float *cmap = dst + CROP_GRID;
    float *band = cmap + 9 * CMAP_N;
    for (int p = 0; p < CROP_GRID; p++) {
        uint16_t g = load_le_u16(crop_p + p * 2);
        int r = d_crop_reg[p];
        dst[p] = (float)g;
        if (g >= GLYPH_CMAP_OFF && g < GLYPH_CMAP_OFF + CMAP_N) {
            cmap[r * CMAP_N + (g - GLYPH_CMAP_OFF)] += 1.0f;
        }
        int rb = r * 6;
        if (g < 381) {
            band[rb + 0] += 1.0f;
        } else if (g < 762) {
            band[rb + 1] += 1.0f;
        } else if (g == 762) {
            band[rb + 2] += 1.0f;
        } else if (g < 1144) {
            band[rb + 3] += 1.0f;
        } else if (g < 1525) {
            band[rb + 4] += 1.0f;
        } else if (g >= 1906 && g < 2359) {
            band[rb + 5] += 1.0f;
        }
    }
}

__global__ void decode_raw_bytes_kernel(
    const unsigned char *raw, int raw_dim, const int *rows, int n_out, float *out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_out * raw_dim;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / raw_dim);
    int c = (int)(idx % raw_dim);
    out[idx] = (float)raw[(size_t)rows[r] * raw_dim + c];
}

__global__ void decode_raw_crop_kernel(
    const unsigned char *raw, int raw_dim, int crop_off, const int *rows,
    int n_out, float *out
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) {
        return;
    }
    int feat_dim = raw_dim - CROP_GRID * 2 + CROP_FEAT_DIM;
    const unsigned char *src = raw + (size_t)rows[r] * raw_dim;
    float *dst = out + (size_t)r * feat_dim;
    for (int i = 0; i < crop_off; i++) {
        dst[i] = (float)src[i];
    }
    write_crop_feats(src + crop_off, dst + crop_off);
    int src_aft = crop_off + CROP_GRID * 2;
    int dst_aft = crop_off + CROP_FEAT_DIM;
    for (int i = src_aft; i < raw_dim; i++) {
        dst[dst_aft + (i - src_aft)] = (float)src[i];
    }
}

__global__ void decode_raw_v7_kernel(
    const unsigned char *raw, int crop_off, const int *rows, int n_out,
    float *out
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) {
        return;
    }
    const unsigned char *src = raw + (size_t)rows[r] * V7_RAW_DIM;
    float *dst = out + (size_t)r * V7_FEAT_DIM;
    int o = 0;
    for (int i = 0; i < N_BLSTATS; i++) {
        dst[o++] = (float)load_le_i32(src + OFF_BLSTATS + i * 4);
    }
    uint32_t cond = (uint32_t)load_le_i32(src + OFF_BLSTATS + BL_CONDITION * 4);
    for (int b = 0; b < 16; b++) {
        dst[o++] = (float)((cond >> b) & 1u);
    }
    for (int i = 0; i < N_EXTRA; i++) {
        dst[o++] = (float)load_le_i32(src + OFF_EXTRA + i * 4);
    }
    uint32_t intr = (uint32_t)load_le_i32(src + OFF_EXTRA + EXTRA_INTRINS * 4);
    for (int b = 0; b < 32; b++) {
        dst[o++] = (float)((intr >> b) & 1u);
    }
    for (int i = 0; i < N_INV; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_INV + i * 2);
    }
    for (int i = 0; i < N_INV * N_INVST_FIELDS; i++) {
        dst[o++] = (float)(signed char)src[OFF_INVST + i];
    }
    for (int i = 0; i < N_INV; i++) {
        unsigned fl = src[OFF_INVST + i * N_INVST_FIELDS + 5];
        for (int b = 0; b < 8; b++) {
            dst[o++] = (float)((fl >> b) & 1u);
        }
    }
    for (int i = 0; i < N_INV; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_INVTRUE + i * 2);
    }
    for (int i = 0; i < N_MSG; i++) {
        dst[o++] = (float)src[OFF_MSG + i];
    }
    for (int i = 0; i < N_TOK; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_TOKM + i * TOK_BYTES);
    }
    for (int i = 0; i < N_TOK; i++) {
        const unsigned char *tp = src + OFF_TOKM + i * TOK_BYTES;
        dst[o++] = (float)(signed char)tp[2];
        dst[o++] = (float)(signed char)tp[3];
    }
    for (int i = 0; i < N_TOK; i++) {
        unsigned fl = src[OFF_TOKM + i * TOK_BYTES + 4];
        for (int b = 0; b < 8; b++) {
            dst[o++] = (float)((fl >> b) & 1u);
        }
    }
    for (int i = 0; i < N_TOK; i++) {
        const unsigned char *tp = src + OFF_TOKM + i * TOK_BYTES;
        dst[o++] = (float)tp[4];
        dst[o++] = (float)tp[5];
        dst[o++] = (float)tp[6];
    }
    for (int i = 0; i < N_TOK; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_TOKI + i * TOK_BYTES);
    }
    for (int i = 0; i < N_TOK; i++) {
        const unsigned char *tp = src + OFF_TOKI + i * TOK_BYTES;
        dst[o++] = (float)(signed char)tp[2];
        dst[o++] = (float)(signed char)tp[3];
    }
    for (int i = 0; i < N_TOK; i++) {
        const unsigned char *tp = src + OFF_TOKI + i * TOK_BYTES;
        dst[o++] = (float)tp[4];
        dst[o++] = (float)tp[5];
    }
    for (int i = 0; i < N_TOK; i++) {
        unsigned fl = src[OFF_TOKI + i * TOK_BYTES + 5];
        for (int b = 0; b < 8; b++) {
            dst[o++] = (float)((fl >> b) & 1u);
        }
    }
    write_crop_feats(src + crop_off, dst + o);
    o += CROP_FEAT_DIM;
    for (int i = 0; i < CROP_GRID; i++) {
        unsigned byte = src[OFF_CROP_PEACE + (i >> 3)];
        dst[o++] = (float)((byte >> (i & 7)) & 1u);
    }
    for (int i = 0; i < N_TERR_LM; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_TERR_LM + i * 2);
    }
    for (int i = 0; i < N_TERR_SEC8; i++) {
        dst[o++] = (float)src[OFF_TERR_SEC8 + i];
    }
    for (int i = 0; i < N_TERR_SEC16; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_TERR_SEC16 + i * 2);
    }
    for (int i = 0; i < N_RND_BINS; i++) {
        dst[o++] = (float)src[OFF_RND_BINS + i];
    }
    for (int i = 0; i < N_RND_IDIST; i++) {
        dst[o++] = (float)load_le_u16(src + OFF_RND_IDIST + i * 2);
    }
    for (int i = 0; i < N_EQIDX; i++) {
        dst[o++] = (float)src[OFF_EQIDX + i];
    }
    if (r == 0) {
        assert(o == V7_FEAT_DIM);
    }
}

__global__ void decode_f16_kernel(
    const unsigned short *src, int dim, const int *rows, int n_out, float *out,
    int *nonfinite_flag
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_out * dim;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    float v = f16_to_f32(src[(size_t)rows[r] * dim + c]);
    if (!isfinite(v)) {
        *nonfinite_flag = 1;
        v = 0.0f;
    }
    out[idx] = v;
}

__global__ void standardize_stats_kernel(
    const float *x, int n, int d, float *means, float *inv_stds
) {
    int col = blockIdx.x;
    if (col >= d) {
        return;
    }
    __shared__ double sm_sum[256];
    __shared__ double sm_sq[256];
    double s = 0.0;
    double sq = 0.0;
    for (int r = threadIdx.x; r < n; r += blockDim.x) {
        double v = (double)x[(size_t)r * d + col];
        if (!isfinite(v)) {
            v = 0.0;
        }
        s += v;
        sq += v * v;
    }
    sm_sum[threadIdx.x] = s;
    sm_sq[threadIdx.x] = sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sm_sum[threadIdx.x] += sm_sum[threadIdx.x + stride];
            sm_sq[threadIdx.x] += sm_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sm_sum[0] = sm_sum[0] / (double)n;
    }
    __syncthreads();
    double m = sm_sum[0];
    double vsum = 0.0;
    for (int r = threadIdx.x; r < n; r += blockDim.x) {
        double v = (double)x[(size_t)r * d + col];
        if (!isfinite(v)) {
            v = 0.0;
        }
        double diff = v - m;
        vsum += diff * diff;
    }
    sm_sq[threadIdx.x] = vsum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sm_sq[threadIdx.x] += sm_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double sd = sqrt(sm_sq[0] / (double)n);
        means[col] = (float)m;
        inv_stds[col] = (float)(sd < 1e-6 ? 1.0 : 1.0 / sd);
    }
}

__global__ void standardize_apply_kernel(
    float *x, int n, int d, const float *means, const float *inv_stds
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n * d;
    if (idx >= total) {
        return;
    }
    int c = (int)(idx % d);
    float v = x[idx];
    if (!isfinite(v)) {
        v = 0.0f;
    }
    v = (v - means[c]) * inv_stds[c];
    if (v > 10.0f) {
        v = 10.0f;
    } else if (v < -10.0f) {
        v = -10.0f;
    }
    x[idx] = v;
}

__global__ void gather_rows_kernel(
    const float *x, int d, const int *rows, const int *perm, int off, int b,
    float *out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)b * d;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / d);
    int c = (int)(idx % d);
    int src_r = perm ? perm[off + r] : off + r;
    int real_r = rows ? rows[src_r] : src_r;
    out[idx] = x[(size_t)real_r * d + c];
}

__device__ float hash_u01(unsigned a, unsigned b) {
    unsigned x = a * 0x9e3779b1u ^ b * 0x85ebca77u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)(x & 0x00ffffffu) * (1.0f / 16777216.0f);
}

__global__ void init_weights_kernel(
    float *w, int n, float scale, unsigned seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float u1 = hash_u01(seed, (unsigned)(i * 2));
    float u2 = hash_u01(seed, (unsigned)(i * 2 + 1));
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    float g = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
    w[i] = g * scale;
}

__global__ void bias_relu_drop_fwd_kernel(
    float *z, const float *b, int n_rows, int h, float drop, float inv_keep,
    unsigned seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_rows * h;
    if (idx >= total) {
        return;
    }
    float v = z[idx] + b[idx % h];
    if (v <= 0.0f) {
        z[idx] = 0.0f;
    } else if (drop > 0.0f) {
        float u = hash_u01(seed, (unsigned)idx);
        z[idx] = u >= drop ? v * inv_keep : 0.0f;
    } else {
        z[idx] = v;
    }
}

__global__ void relu_drop_bwd_kernel(
    float *dh, const float *h_act, int total, float inv_keep
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    dh[i] = h_act[i] > 0.0f ? dh[i] * inv_keep : 0.0f;
}

__global__ void bias_only_kernel(
    float *logits, const float *bias, int b, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * k) {
        return;
    }
    logits[idx] += bias[idx % k];
}

__global__ void bias_loss_grad_bin_kernel(
    float *logits, const float *bias, const int *y_all, const int *perm,
    int off, int b, int k, const float *pos_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= b * k) {
        return;
    }
    int r = idx / k;
    int c = idx % k;
    int src_r = perm ? perm[off + r] : off + r;
    float z = logits[idx] + bias[c];
    float p = 1.0f / (1.0f + expf(-z));
    int yi = y_all[(size_t)src_r * k + c];
    float g = yi ? pos_w[c] * (p - 1.0f) : p;
    logits[idx] = g / (float)b;
}

__global__ void bias_loss_grad_reg_kernel(
    float *logits, const float *bias, const float *y_all, const int *perm,
    int off, int b
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= b) {
        return;
    }
    int src_r = perm ? perm[off + r] : off + r;
    float pred = logits[r] + bias[0];
    logits[r] = (2.0f / (float)b) * (pred - y_all[src_r]);
}

__global__ void bias_loss_grad_mc_kernel(
    float *logits, const float *bias, const int *y_all, const int *perm,
    int off, int b, int k, const float *cw
) {
    __shared__ float sm_wsum[256];
    float my_w = 0.0f;
    for (int r = threadIdx.x; r < b; r += blockDim.x) {
        int src_r = perm ? perm[off + r] : off + r;
        my_w += cw[y_all[src_r]];
    }
    sm_wsum[threadIdx.x] = my_w;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sm_wsum[threadIdx.x] += sm_wsum[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_wsum = sm_wsum[0] > 0.0f ? 1.0f / sm_wsum[0] : 0.0f;
    for (int r = threadIdx.x; r < b; r += blockDim.x) {
        int src_r = perm ? perm[off + r] : off + r;
        int yi = y_all[src_r];
        float *row_p = logits + (size_t)r * k;
        float mx = -1e30f;
        for (int c = 0; c < k; c++) {
            float v = row_p[c] + bias[c];
            row_p[c] = v;
            if (v > mx) {
                mx = v;
            }
        }
        float esum = 0.0f;
        for (int c = 0; c < k; c++) {
            float e = expf(row_p[c] - mx);
            row_p[c] = e;
            esum += e;
        }
        float inv_e = esum > 0.0f ? 1.0f / esum : 0.0f;
        float sw = cw[yi] * inv_wsum;
        for (int c = 0; c < k; c++) {
            float p = row_p[c] * inv_e;
            row_p[c] = sw * (p - (c == yi ? 1.0f : 0.0f));
        }
    }
}

__global__ void bias_loss_grad_bin_bb_kernel(
    float *logits, const float *bias, const int *y_all, int off, int b, int k,
    int n_tr, const float *pos_w, double *loss_out
) {
    int col = blockIdx.x;
    __shared__ double sm[256];
    double lsum = 0.0;
    float inv_n = 1.0f / (float)n_tr;
    float pw = pos_w[col];
    float bc = bias[col];
    for (int r = threadIdx.x; r < b; r += blockDim.x) {
        size_t idx = (size_t)r * k + col;
        float z = logits[idx] + bc;
        float az = fabsf(z);
        float p = 1.0f / (1.0f + expf(-z));
        int yi = y_all[(size_t)(off + r) * k + col];
        float sw = yi ? pw : 1.0f;
        float loss_r = sw * (fmaxf(z, 0.0f) - (float)yi * z + log1pf(expf(-az)));
        lsum += (double)loss_r;
        logits[idx] = (yi ? pw * (p - 1.0f) : p) * inv_n;
    }
    sm[threadIdx.x] = lsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sm[threadIdx.x] += sm[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        loss_out[col] += sm[0] / (double)n_tr;
    }
}

__global__ void bias_loss_grad_mc_bb_kernel(
    float *logits, const float *bias, const int *y_all, int off, int b, int k,
    float inv_wsum, const float *cw, double *loss_out
) {
    __shared__ double sm[256];
    double lsum = 0.0;
    for (int r = threadIdx.x; r < b; r += blockDim.x) {
        int yi = y_all[off + r];
        float *row_p = logits + (size_t)r * k;
        float mx = -1e30f;
        for (int c = 0; c < k; c++) {
            float v = row_p[c] + bias[c];
            row_p[c] = v;
            if (v > mx) {
                mx = v;
            }
        }
        float esum = 0.0f;
        for (int c = 0; c < k; c++) {
            float e = expf(row_p[c] - mx);
            row_p[c] = e;
            esum += e;
        }
        float inv_e = esum > 0.0f ? 1.0f / esum : 0.0f;
        float sw = cw[yi] * inv_wsum;
        float py = fmaxf(row_p[yi] * inv_e, 1e-12f);
        lsum += (double)sw * (double)(-logf(py));
        for (int c = 0; c < k; c++) {
            float p = row_p[c] * inv_e;
            row_p[c] = sw * (p - (c == yi ? 1.0f : 0.0f));
        }
    }
    sm[threadIdx.x] = lsum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sm[threadIdx.x] += sm[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        loss_out[0] += sm[0];
    }
}

__global__ void add_l2_grad_kernel(
    float *gw, const float *w, int n, float lam
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gw[i] += lam * w[i];
    }
}

__global__ void bb_step_kernel(
    const float *w, const float *gw, float *wt,
    const float *b, const float *gb, float *bt,
    int d, int k, const float *alpha, const int *done, int shared_grp
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t nw = (size_t)d * k;
    if (idx < nw) {
        int c = shared_grp ? 0 : (int)(idx % k);
        wt[idx] = done[c] ? w[idx] : w[idx] - alpha[c] * gw[idx];
    } else if (idx < nw + k) {
        int j = (int)(idx - nw);
        int c = shared_grp ? 0 : j;
        bt[j] = done[c] ? b[j] : b[j] - alpha[c] * gb[j];
    }
}

__global__ void bb_commit_kernel(
    float *w, const float *wt, float *gw, const float *gwt,
    float *b, const float *bt, float *gb, const float *gbt,
    int d, int k, const int *accept, int shared_grp
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t nw = (size_t)d * k;
    if (idx < nw) {
        int c = shared_grp ? 0 : (int)(idx % k);
        if (accept[c]) {
            w[idx] = wt[idx];
            gw[idx] = gwt[idx];
        }
    } else if (idx < nw + k) {
        int j = (int)(idx - nw);
        int c = shared_grp ? 0 : j;
        if (accept[c]) {
            b[j] = bt[j];
            gb[j] = gbt[j];
        }
    }
}

__global__ void bb_stats_bin_kernel(
    const float *w, const float *wt, const float *gw, const float *gwt,
    const float *b, const float *bt, const float *gb, const float *gbt,
    int d, int k, double *stats
) {
    int c = blockIdx.x;
    __shared__ double sm[5][256];
    double ss = 0.0, sy = 0.0, yy = 0.0, g2 = 0.0, w2 = 0.0;
    for (int r = threadIdx.x; r < d; r += blockDim.x) {
        size_t idx = (size_t)r * k + c;
        double s = (double)wt[idx] - (double)w[idx];
        double y = (double)gwt[idx] - (double)gw[idx];
        double g = (double)gwt[idx];
        double wt_v = (double)wt[idx];
        ss += s * s;
        sy += s * y;
        yy += y * y;
        g2 += g * g;
        w2 += wt_v * wt_v;
    }
    if (threadIdx.x == 0) {
        double sb = (double)bt[c] - (double)b[c];
        double yb = (double)gbt[c] - (double)gb[c];
        double gbv = (double)gbt[c];
        ss += sb * sb;
        sy += sb * yb;
        yy += yb * yb;
        g2 += gbv * gbv;
    }
    sm[0][threadIdx.x] = ss;
    sm[1][threadIdx.x] = sy;
    sm[2][threadIdx.x] = yy;
    sm[3][threadIdx.x] = g2;
    sm[4][threadIdx.x] = w2;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            for (int t = 0; t < 5; t++) {
                sm[t][threadIdx.x] += sm[t][threadIdx.x + st];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int t = 0; t < 5; t++) {
            stats[c * 5 + t] = sm[t][0];
        }
    }
}

__global__ void bb_stats_mc_kernel(
    const float *w, const float *wt, const float *gw, const float *gwt,
    const float *b, const float *bt, const float *gb, const float *gbt,
    int d, int k, double *stats
) {
    __shared__ double sm[5][256];
    double ss = 0.0, sy = 0.0, yy = 0.0, g2 = 0.0, w2 = 0.0;
    size_t nw = (size_t)d * k;
    for (size_t i = threadIdx.x; i < nw; i += blockDim.x) {
        double s = (double)wt[i] - (double)w[i];
        double y = (double)gwt[i] - (double)gw[i];
        double g = (double)gwt[i];
        double wt_v = (double)wt[i];
        ss += s * s;
        sy += s * y;
        yy += y * y;
        g2 += g * g;
        w2 += wt_v * wt_v;
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        double sb = (double)bt[j] - (double)b[j];
        double yb = (double)gbt[j] - (double)gb[j];
        double gbv = (double)gbt[j];
        ss += sb * sb;
        sy += sb * yb;
        yy += yb * yb;
        g2 += gbv * gbv;
    }
    sm[0][threadIdx.x] = ss;
    sm[1][threadIdx.x] = sy;
    sm[2][threadIdx.x] = yy;
    sm[3][threadIdx.x] = g2;
    sm[4][threadIdx.x] = w2;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            for (int t = 0; t < 5; t++) {
                sm[t][threadIdx.x] += sm[t][threadIdx.x + st];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int t = 0; t < 5; t++) {
            stats[t] = sm[t][0];
        }
    }
}

__global__ void col_sum_accum_kernel(
    const float *a, int b, int cols, float *out, int accum
) {
    if (cols == 1) {
        __shared__ float sm[256];
        float s = 0.0f;
        for (int r = threadIdx.x; r < b; r += blockDim.x) {
            s += a[r];
        }
        sm[threadIdx.x] = s;
        __syncthreads();
        for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
            if (threadIdx.x < st) {
                sm[threadIdx.x] += sm[threadIdx.x + st];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            out[0] = accum ? out[0] + sm[0] : sm[0];
        }
        return;
    }
    int c = blockIdx.x * 32 + (threadIdx.x & 31);
    int ry = threadIdx.x >> 5;
    __shared__ float tile[8][32];
    float s = 0.0f;
    if (c < cols) {
        for (int r = ry; r < b; r += 8) {
            s += a[(size_t)r * cols + c];
        }
    }
    tile[ry][threadIdx.x & 31] = s;
    __syncthreads();
    if (ry == 0 && c < cols) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) {
            tot += tile[i][threadIdx.x & 31];
        }
        out[c] = accum ? out[c] + tot : tot;
    }
}

__global__ void col_sum_kernel(const float *a, int b, int cols, float *out) {
    if (cols == 1) {
        __shared__ float sm[256];
        float s = 0.0f;
        for (int r = threadIdx.x; r < b; r += blockDim.x) {
            s += a[r];
        }
        sm[threadIdx.x] = s;
        __syncthreads();
        for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
            if (threadIdx.x < st) {
                sm[threadIdx.x] += sm[threadIdx.x + st];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            out[0] = sm[0];
        }
        return;
    }
    int c = blockIdx.x * 32 + (threadIdx.x & 31);
    int ry = threadIdx.x >> 5;
    __shared__ float tile[8][32];
    float s = 0.0f;
    if (c < cols) {
        for (int r = ry; r < b; r += 8) {
            s += a[(size_t)r * cols + c];
        }
    }
    tile[ry][threadIdx.x & 31] = s;
    __syncthreads();
    if (ry == 0 && c < cols) {
        float tot = 0.0f;
        for (int i = 0; i < 8; i++) {
            tot += tile[i][threadIdx.x & 31];
        }
        out[c] = tot;
    }
}

__device__ void adamw_elem(
    float *p, const float *g, float *m, float *v, int i, float lr, float wd,
    float step_sz, float sqrt_inv_bc2
) {
    float gi = g[i];
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float w = p[i] * (1.0f - lr * wd);
    p[i] = w - step_sz * mi / (sqrtf(vi) * sqrt_inv_bc2 + 1e-8f);
}

__global__ void adamw_2_kernel(
    float *w, const float *dw, float *mw, float *vw, int nw,
    float *b, const float *db, float *mb, float *vb, int nb,
    float lr, float wd, float step_sz, float sqrt_inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nw) {
        adamw_elem(w, dw, mw, vw, i, lr, wd, step_sz, sqrt_inv_bc2);
    } else if (i < nw + nb) {
        adamw_elem(b, db, mb, vb, i - nw, lr, 0.0f, step_sz, sqrt_inv_bc2);
    }
}

__global__ void adamw_4_kernel(
    float *w1, const float *dw1, float *mw1, float *vw1, int nw1,
    float *b1, const float *db1, float *mb1, float *vb1, int nb1,
    float *w2, const float *dw2, float *mw2, float *vw2, int nw2,
    float *b2, const float *db2, float *mb2, float *vb2, int nb2,
    float lr, float wd, float step_sz, float sqrt_inv_bc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nw1) {
        adamw_elem(w1, dw1, mw1, vw1, i, lr, wd, step_sz, sqrt_inv_bc2);
    } else if (i < nw1 + nb1) {
        adamw_elem(b1, db1, mb1, vb1, i - nw1, lr, 0.0f, step_sz, sqrt_inv_bc2);
    } else if (i < nw1 + nb1 + nw2) {
        int j = i - nw1 - nb1;
        adamw_elem(w2, dw2, mw2, vw2, j, lr, wd, step_sz, sqrt_inv_bc2);
    } else if (i < nw1 + nb1 + nw2 + nb2) {
        int j = i - nw1 - nb1 - nw2;
        adamw_elem(b2, db2, mb2, vb2, j, lr, 0.0f, step_sz, sqrt_inv_bc2);
    }
}

__global__ void ridge_mirror_diag_kernel(
    float *a, int m, float lam, float *inv_diag
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m * m;
    if (idx >= total) {
        return;
    }
    int r = (int)(idx / m);
    int c = (int)(idx % m);
    if (r == c) {
        float v = a[idx] + lam;
        a[idx] = v;
        inv_diag[r] = v > 1e-12f ? 1.0f / v : 1.0f;
    } else if (r < c) {
        a[(size_t)c * m + r] = a[idx];
    }
}

__global__ void pcg_mul_kernel(
    const float *a, const float *b, int m, float *out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        out[i] = a[i] * b[i];
    }
}

__global__ void pcg_update_p_kernel(
    float *p, const float *z, float beta, int m
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        p[i] = z[i] + beta * p[i];
    }
}

uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

void shuffle_ints(int *arr, int n, uint64_t *rng) {
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(xorshift64(rng) % (uint64_t)(i + 1));
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a;
    int32_t y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

struct ScoreItem {
    double s;
    int y;
    int idx;
};

int cmp_score_asc(const void *a, const void *b) {
    const struct ScoreItem *x = (const struct ScoreItem *)a;
    const struct ScoreItem *y = (const struct ScoreItem *)b;
    if (x->s < y->s) {
        return -1;
    }
    if (x->s > y->s) {
        return 1;
    }
    return (x->idx > y->idx) - (x->idx < y->idx);
}

int cmp_score_desc(const void *a, const void *b) {
    const struct ScoreItem *x = (const struct ScoreItem *)a;
    const struct ScoreItem *y = (const struct ScoreItem *)b;
    if (x->s > y->s) {
        return -1;
    }
    if (x->s < y->s) {
        return 1;
    }
    return (x->idx > y->idx) - (x->idx < y->idx);
}

double clean_score(float v) {
    if (isnan(v)) {
        return 0.0;
    }
    if (isinf(v)) {
        return v > 0 ? 1e6 : -1e6;
    }
    return (double)v;
}

void eval_binary(
    const int *y, const float *scores, int n, int *has_auc, double *auc,
    int *has_ap, double *ap, int *has_ba, double *ba
) {
    int n_pos = 0;
    int tp0 = 0, tn0 = 0;
    struct ScoreItem *items = (struct ScoreItem *)malloc(n * sizeof(*items));
    assert(items);
    for (int i = 0; i < n; i++) {
        items[i].s = clean_score(scores[i]);
        items[i].y = y[i];
        items[i].idx = i;
        n_pos += y[i];
        int pred = scores[i] >= 0.0f;
        if (y[i] == 1 && pred == 1) {
            tp0++;
        } else if (y[i] == 0 && pred == 0) {
            tn0++;
        }
    }
    int n_neg = n - n_pos;
    if (n_pos == 0 || n_neg == 0) {
        *has_auc = 0;
    } else {
        qsort(items, n, sizeof(*items), cmp_score_asc);
        double rsum = 0.0;
        int i = 0;
        while (i < n) {
            int j = i + 1;
            while (j < n && items[j].s == items[i].s) {
                j++;
            }
            double avg_r = 0.5 * (double)(i + j + 1);
            for (int t = i; t < j; t++) {
                if (items[t].y == 1) {
                    rsum += avg_r;
                }
            }
            i = j;
        }
        *has_auc = 1;
        *auc = (rsum - 0.5 * (double)n_pos * (double)(n_pos + 1))
            / ((double)n_pos * (double)n_neg);
    }
    if (n_pos == 0) {
        *has_ap = 0;
    } else {
        qsort(items, n, sizeof(*items), cmp_score_desc);
        int tp = 0;
        double psum = 0.0;
        for (int i = 0; i < n; i++) {
            tp += items[i].y;
            if (items[i].y == 1) {
                psum += (double)tp / (double)(i + 1);
            }
        }
        *has_ap = 1;
        *ap = psum / (double)n_pos;
    }
    double rsum = 0.0;
    int rc = 0;
    if (n_neg > 0) {
        rsum += (double)tn0 / (double)n_neg;
        rc++;
    }
    if (n_pos > 0) {
        rsum += (double)tp0 / (double)n_pos;
        rc++;
    }
    *has_ba = rc > 0;
    *ba = rc > 0 ? rsum / (double)rc : 0.0;
    free(items);
}

void eval_mc(
    const int *y, const float *logits, int n, int k, double *mf1, double *top1,
    double *ba
) {
    int *tp = (int *)calloc(k, sizeof(int));
    int *fp = (int *)calloc(k, sizeof(int));
    int *fn = (int *)calloc(k, sizeof(int));
    int *cnt = (int *)calloc(k, sizeof(int));
    assert(tp && fp && fn && cnt);
    int correct = 0;
    for (int i = 0; i < n; i++) {
        const float *lp = logits + (size_t)i * k;
        int best_c = 0;
        float best_v = lp[0];
        for (int c = 1; c < k; c++) {
            if (lp[c] > best_v) {
                best_v = lp[c];
                best_c = c;
            }
        }
        int yt = y[i];
        cnt[yt]++;
        if (best_c == yt) {
            tp[yt]++;
            correct++;
        } else {
            fp[best_c]++;
            fn[yt]++;
        }
    }
    double f1_sum = 0.0;
    double rec_sum = 0.0;
    int nc = 0;
    for (int c = 0; c < k; c++) {
        if (cnt[c] == 0) {
            continue;
        }
        double denom = 2.0 * tp[c] + fp[c] + fn[c];
        f1_sum += denom > 0.0 ? (2.0 * tp[c]) / denom : 0.0;
        rec_sum += (double)tp[c] / (double)cnt[c];
        nc++;
    }
    *mf1 = nc > 0 ? f1_sum / (double)nc : 0.0;
    *top1 = (double)correct / (double)n;
    *ba = nc > 0 ? rec_sum / (double)nc : 0.0;
    free(tp);
    free(fp);
    free(fn);
    free(cnt);
}

void eval_reg(
    const float *y, const float *pred, int n, int *has_r2, double *r2,
    double *mae
) {
    double ym = 0.0;
    for (int i = 0; i < n; i++) {
        ym += (double)y[i];
    }
    ym /= (double)n;
    double ss_res = 0.0, ss_tot = 0.0, asum = 0.0;
    for (int i = 0; i < n; i++) {
        double yt = (double)y[i];
        double yp = isnan(pred[i]) ? ym : (double)pred[i];
        double e = yt - yp;
        ss_res += e * e;
        ss_tot += (yt - ym) * (yt - ym);
        asum += fabs(e);
    }
    *has_r2 = ss_tot >= 1e-12;
    *r2 = *has_r2 ? (1.0 - ss_res / ss_tot) : 0.0;
    *mae = asum / (double)n;
}

void store_rep_res(
    struct RepRes *rr, int kind, int is_mlp, int has_m, double m,
    int has_a0, double a0, int has_a1, double a1
) {
    if (is_mlp) {
        rr->has_mlp = has_m;
        rr->mlp = m;
        rr->has_mlp_aux[0] = has_a0;
        rr->mlp_aux[0] = a0;
        rr->has_mlp_aux[1] = has_a1;
        rr->mlp_aux[1] = a1;
    } else {
        rr->has_lin = has_m;
        rr->lin = m;
        rr->has_lin_aux[0] = has_a0;
        rr->lin_aux[0] = a0;
        rr->has_lin_aux[1] = has_a1;
        rr->lin_aux[1] = a1;
    }
    if (kind == KIND_REG) {
        rr->has_mlp_aux[1] = 0;
        rr->has_lin_aux[1] = 0;
    }
    if (rr->has_lin && rr->has_mlp) {
        rr->has_best = 1;
        rr->best = rr->lin >= rr->mlp ? rr->lin : rr->mlp;
    } else if (rr->has_lin) {
        rr->has_best = 1;
        rr->best = rr->lin;
    } else if (rr->has_mlp) {
        rr->has_best = 1;
        rr->best = rr->mlp;
    }
}

double skill_score(double val, int kind, int k_eval) {
    if (kind == KIND_BIN) {
        return (val - 0.5) / 0.5;
    }
    if (kind == KIND_MC) {
        double ch = 1.0 / (double)(k_eval > 2 ? k_eval : 2);
        double den = 1.0 - ch;
        return (val - ch) / (den > 1e-6 ? den : 1e-6);
    }
    return val > 0.0 ? val : 0.0;
}

const char *compute_verdict(const struct LabelSpec *sp, const struct LabelState *ls) {
    if (!ls->ok) {
        return "LOW-N";
    }
    if (sp->is_control) {
        return "CONTROL";
    }
    for (int r = 0; r < NUM_REPS; r++) {
        if (!ls->res[r].has_best) {
            return "LOW-N";
        }
    }
    double s_raw = skill_score(ls->res[0].best, sp->kind, ls->k_te);
    double s_cat = skill_score(ls->res[1].best, sp->kind, ls->k_te);
    double s_enc = skill_score(ls->res[2].best, sp->kind, ls->k_te);
    double s_rnn = skill_score(ls->res[3].best, sp->kind, ls->k_te);
    double s_in = s_raw >= s_cat ? s_raw : s_cat;
    if (s_in < 0.30) {
        return s_rnn >= 0.35 ? "RNN-RECOVERED" : "ENV-BLIND";
    }
    int dropped = (s_enc < 0.30) || (s_enc < 0.70 && s_enc < s_in - 0.15);
    if (dropped) {
        if (s_rnn >= 0.35 && s_rnn >= s_enc + 0.15) {
            return "RNN-RECOVERED";
        }
        return "ENC-BOTTLENECK";
    }
    return "VISIBLE";
}

void gemm_rm_ex(
    struct Workspace *ws, int ta, int tb, int m, int n, int k,
    const float *a, int lda, const float *b, int ldb, float *c, int ldc,
    float beta, int allow_tf32
) {
    float one = 1.0f;
    cublasOperation_t op_a = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    if (ws->use_tf32 && allow_tf32) {
        cublas_ok(
            cublasGemmEx(
                ws->cublas, op_a, op_b, n, m, k, &one, b, CUDA_R_32F, ldb,
                a, CUDA_R_32F, lda, &beta, c, CUDA_R_32F, ldc,
                CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT
            ),
            "cublasGemmEx"
        );
    } else {
        cublas_ok(
            cublasSgemm(
                ws->cublas, op_a, op_b, n, m, k, &one, b, ldb, a, lda,
                &beta, c, ldc
            ),
            "cublasSgemm"
        );
    }
}

void gemm_rm(
    struct Workspace *ws, int ta, int tb, int m, int n, int k,
    const float *a, int lda, const float *b, int ldb, float *c, int ldc
) {
    gemm_rm_ex(ws, ta, tb, m, n, k, a, lda, b, ldb, c, ldc, 0.0f, 1);
}

void fit_predict_ridge(
    struct Workspace *ws, int d, const float *y_tr, float wd, float *pred_out
) {
    int n_tr = ws->n_tr;
    int n_te = ws->n_te;
    double ym = 0.0;
    for (int i = 0; i < n_tr; i++) {
        ym += (double)y_tr[i];
    }
    ym /= (double)n_tr;
    float *h_yc = (float *)malloc(n_tr * sizeof(float));
    assert(h_yc);
    for (int i = 0; i < n_tr; i++) {
        h_yc[i] = (float)((double)y_tr[i] - ym);
    }
    float lam = (float)fmax((double)wd * (double)n_tr, 1e-2);
    int primal = d <= n_tr;
    int m = primal ? d : n_tr;
    float *d_a, *d_b, *d_w, *d_r, *d_z, *d_p, *d_ap, *d_invd, *d_yc, *d_tmp;
    cuda_ok(cudaMalloc(&d_a, (size_t)m * m * sizeof(float)), "ridge A");
    cuda_ok(cudaMalloc(&d_b, (size_t)m * sizeof(float)), "ridge b");
    cuda_ok(cudaMalloc(&d_w, (size_t)m * sizeof(float)), "ridge w");
    cuda_ok(cudaMalloc(&d_r, (size_t)m * sizeof(float)), "ridge r");
    cuda_ok(cudaMalloc(&d_z, (size_t)m * sizeof(float)), "ridge z");
    cuda_ok(cudaMalloc(&d_p, (size_t)m * sizeof(float)), "ridge p");
    cuda_ok(cudaMalloc(&d_ap, (size_t)m * sizeof(float)), "ridge ap");
    cuda_ok(cudaMalloc(&d_invd, (size_t)m * sizeof(float)), "ridge invd");
    cuda_ok(cudaMalloc(&d_yc, (size_t)n_tr * sizeof(float)), "ridge yc");
    cuda_ok(cudaMalloc(&d_tmp, (size_t)d * sizeof(float)), "ridge tmp");
    cuda_ok(cudaMemcpy(d_yc, h_yc, n_tr * sizeof(float), cudaMemcpyHostToDevice), "yc H2D");
    free(h_yc);

    float one = 1.0f, zero = 0.0f;
    if (primal) {
        cublas_ok(
            cublasSsyrk(
                ws->cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, d, n_tr,
                &one, ws->d_x_tr, d, &zero, d_a, d
            ),
            "Ssyrk primal"
        );
        cublas_ok(
            cublasSgemv(
                ws->cublas, CUBLAS_OP_N, d, n_tr, &one, ws->d_x_tr, d,
                d_yc, 1, &zero, d_b, 1
            ),
            "X^T yc"
        );
    } else {
        cublas_ok(
            cublasSsyrk(
                ws->cublas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n_tr, d,
                &one, ws->d_x_tr, d, &zero, d_a, n_tr
            ),
            "Ssyrk dual"
        );
        cuda_ok(cudaMemcpy(d_b, d_yc, m * sizeof(float), cudaMemcpyDeviceToDevice), "b=yc");
    }
    size_t mm = (size_t)m * m;
    ridge_mirror_diag_kernel<<<(unsigned)((mm + 255) / 256), 256>>>(d_a, m, lam, d_invd);

    cuda_ok(cudaMemset(d_w, 0, m * sizeof(float)), "w=0");
    cuda_ok(cudaMemcpy(d_r, d_b, m * sizeof(float), cudaMemcpyDeviceToDevice), "r=b");
    int blk_m = (m + 255) / 256;
    pcg_mul_kernel<<<blk_m, 256>>>(d_invd, d_r, m, d_z);
    cuda_ok(cudaMemcpy(d_p, d_z, m * sizeof(float), cudaMemcpyDeviceToDevice), "p=z");

    float btb = 0.0f, rz = 0.0f;
    cublas_ok(cublasSdot(ws->cublas, m, d_b, 1, d_b, 1, &btb), "bTb");
    cublas_ok(cublasSdot(ws->cublas, m, d_r, 1, d_z, 1, &rz), "rz0");
    float tol = 1e-10f * btb;
    for (int it = 0; it < 400 && rz > 0.0f; it++) {
        cublas_ok(
            cublasSgemv(
                ws->cublas, CUBLAS_OP_N, m, m, &one, d_a, m, d_p, 1, &zero,
                d_ap, 1
            ),
            "Ap"
        );
        float pap = 0.0f;
        cublas_ok(cublasSdot(ws->cublas, m, d_p, 1, d_ap, 1, &pap), "pAp");
        if (pap <= 1e-20f) {
            break;
        }
        float alpha = rz / pap;
        float neg_alpha = -alpha;
        cublas_ok(cublasSaxpy(ws->cublas, m, &alpha, d_p, 1, d_w, 1), "w+=ap");
        cublas_ok(cublasSaxpy(ws->cublas, m, &neg_alpha, d_ap, 1, d_r, 1), "r-=aAp");
        float rtr = 0.0f;
        cublas_ok(cublasSdot(ws->cublas, m, d_r, 1, d_r, 1, &rtr), "rTr");
        if (rtr <= tol) {
            break;
        }
        pcg_mul_kernel<<<blk_m, 256>>>(d_invd, d_r, m, d_z);
        float rz_new = 0.0f;
        cublas_ok(cublasSdot(ws->cublas, m, d_r, 1, d_z, 1, &rz_new), "rz_new");
        pcg_update_p_kernel<<<blk_m, 256>>>(d_p, d_z, rz_new / rz, m);
        rz = rz_new;
    }

    float *d_w_final = d_w;
    if (!primal) {
        cublas_ok(
            cublasSgemv(
                ws->cublas, CUBLAS_OP_N, d, n_tr, &one, ws->d_x_tr, d,
                d_w, 1, &zero, d_tmp, 1
            ),
            "w=X^T alpha"
        );
        d_w_final = d_tmp;
    }
    cublas_ok(
        cublasSgemv(
            ws->cublas, CUBLAS_OP_T, d, n_te, &one, ws->d_x_te, d,
            d_w_final, 1, &zero, ws->d_pred, 1
        ),
        "pred"
    );
    cuda_ok(
        cudaMemcpy(pred_out, ws->d_pred, n_te * sizeof(float), cudaMemcpyDeviceToHost),
        "pred D2H"
    );
    for (int i = 0; i < n_te; i++) {
        pred_out[i] = (float)((double)pred_out[i] + ym);
    }
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_w);
    cudaFree(d_r);
    cudaFree(d_z);
    cudaFree(d_p);
    cudaFree(d_ap);
    cudaFree(d_invd);
    cudaFree(d_yc);
    cudaFree(d_tmp);
}

void eval_lin_bb_grad(
    struct Workspace *ws, int d, int n_tr, int k, int is_mc, int use_rows,
    float lam, float inv_wsum, const float *wt, const float *bt,
    float *gwt, float *gbt, double *d_loss
) {
    cuda_ok(cudaMemset(d_loss, 0, (is_mc ? 1 : k) * sizeof(double)), "loss=0");
    int blk_cs = k == 1 ? 1 : (k + 31) / 32;
    for (int off = 0; off < n_tr; off += ws->max_bs) {
        int b = n_tr - off < ws->max_bs ? n_tr - off : ws->max_bs;
        const float *xb = ws->d_x_tr + (size_t)off * d;
        if (use_rows) {
            size_t tot_x = (size_t)b * d;
            gather_rows_kernel<<<(unsigned)((tot_x + 255) / 256), 256>>>(
                ws->d_x_tr, d, ws->d_rows, 0, off, b, ws->d_x_b
            );
            xb = ws->d_x_b;
        }
        gemm_rm_ex(ws, 0, 0, b, k, d, xb, d, wt, k, ws->d_log, k, 0.0f, 0);
        if (is_mc) {
            bias_loss_grad_mc_bb_kernel<<<1, 256>>>(
                ws->d_log, bt, ws->d_y_i, off, b, k, inv_wsum, ws->d_cw, d_loss
            );
        } else {
            bias_loss_grad_bin_bb_kernel<<<k, 256>>>(
                ws->d_log, bt, ws->d_y_i, off, b, k, n_tr, ws->d_cw, d_loss
            );
        }
        float beta = off == 0 ? 0.0f : 1.0f;
        gemm_rm_ex(ws, 1, 0, d, k, b, xb, d, ws->d_log, k, gwt, k, beta, 0);
        col_sum_accum_kernel<<<blk_cs, 256>>>(ws->d_log, b, k, gbt, off != 0);
    }
    int nw = d * k;
    add_l2_grad_kernel<<<(nw + 255) / 256, 256>>>(gwt, wt, nw, lam);
}

void fit_predict_lin_bb(
    struct Workspace *ws, int d, int n_tr, int n_te, int k, int is_mc,
    const int *sub_tr, const int *sub_te, const int *y_h, const float *w_h,
    float inv_wsum, float wd, float *pred_out
) {
    int ng = is_mc ? 1 : k;
    int nw = d * k;
    float lam = wd > 1e-4f ? wd : 1e-4f;
    if (sub_tr) {
        cuda_ok(
            cudaMemcpy(ws->d_rows, sub_tr, n_tr * sizeof(int), cudaMemcpyHostToDevice),
            "bb rows tr"
        );
    }
    cuda_ok(
        cudaMemcpy(ws->d_y_i, y_h, (size_t)n_tr * ng * sizeof(int), cudaMemcpyHostToDevice),
        "bb y H2D"
    );
    cuda_ok(cudaMemcpy(ws->d_cw, w_h, k * sizeof(float), cudaMemcpyHostToDevice), "bb w H2D");

    double *d_loss, *d_stats;
    float *d_alpha;
    int *d_done, *d_accept;
    cuda_ok(cudaMalloc(&d_loss, ng * sizeof(double)), "bb loss");
    cuda_ok(cudaMalloc(&d_stats, ng * 5 * sizeof(double)), "bb stats");
    cuda_ok(cudaMalloc(&d_alpha, ng * sizeof(float)), "bb alpha");
    cuda_ok(cudaMalloc(&d_done, ng * sizeof(int)), "bb done");
    cuda_ok(cudaMalloc(&d_accept, ng * sizeof(int)), "bb accept");

    float *w = ws->d_w1, *gw = ws->d_dw1, *wt = ws->d_mw1, *gwt = ws->d_vw1;
    float *b = ws->d_b1, *gb = ws->d_db1, *bt = ws->d_mb1, *gbt = ws->d_vb1;
    cuda_ok(cudaMemset(w, 0, nw * sizeof(float)), "bb w=0");
    cuda_ok(cudaMemset(b, 0, k * sizeof(float)), "bb b=0");
    cuda_ok(cudaMemset(wt, 0, nw * sizeof(float)), "bb wt=0");
    cuda_ok(cudaMemset(bt, 0, k * sizeof(float)), "bb bt=0");

    double h_loss[NUM_SPECS], h_stats[NUM_SPECS * 5];
    double hist[NUM_SPECS][5], g0[NUM_SPECS], prev_g2[NUM_SPECS];
    float h_alpha[NUM_SPECS];
    int h_pos[NUM_SPECS], h_done[NUM_SPECS], h_acc[NUM_SPECS], h_ret[NUM_SPECS];
    assert(ng <= NUM_SPECS);

    int use_rows = sub_tr != 0;
    eval_lin_bb_grad(ws, d, n_tr, k, is_mc, use_rows, lam, inv_wsum, w, b, gw, gb, d_loss);
    if (is_mc) {
        bb_stats_mc_kernel<<<1, 256>>>(w, wt, gw, gw, b, bt, gb, gb, d, k, d_stats);
    } else {
        bb_stats_bin_kernel<<<k, 256>>>(w, wt, gw, gw, b, bt, gb, gb, d, k, d_stats);
    }
    cuda_ok(cudaMemcpy(h_loss, d_loss, ng * sizeof(double), cudaMemcpyDeviceToHost), "loss0");
    cuda_ok(cudaMemcpy(h_stats, d_stats, ng * 5 * sizeof(double), cudaMemcpyDeviceToHost), "st0");
    for (int c = 0; c < ng; c++) {
        double g2 = h_stats[c * 5 + 3];
        double l0 = h_loss[c];
        for (int j = 0; j < 5; j++) {
            hist[c][j] = l0;
        }
        h_pos[c] = 0;
        g0[c] = g2;
        prev_g2[c] = g2;
        h_done[c] = g2 <= 1e-12;
        h_ret[c] = 0;
        double gn = sqrt(g2 > 1.0 ? g2 : 1.0);
        h_alpha[c] = (float)(1.0 / gn < 1.0 ? 1.0 / gn : 1.0);
    }

    int blk_upd = (nw + k + 255) / 256;
    for (int it = 0; it < 120; it++) {
        int any_active = 0;
        for (int c = 0; c < ng; c++) {
            any_active |= !h_done[c];
        }
        if (!any_active) {
            break;
        }
        cuda_ok(cudaMemcpy(d_alpha, h_alpha, ng * sizeof(float), cudaMemcpyHostToDevice), "a");
        cuda_ok(cudaMemcpy(d_done, h_done, ng * sizeof(int), cudaMemcpyHostToDevice), "done");
        bb_step_kernel<<<blk_upd, 256>>>(w, gw, wt, b, gb, bt, d, k, d_alpha, d_done, is_mc);
        eval_lin_bb_grad(ws, d, n_tr, k, is_mc, use_rows, lam, inv_wsum, wt, bt, gwt, gbt, d_loss);
        if (is_mc) {
            bb_stats_mc_kernel<<<1, 256>>>(w, wt, gw, gwt, b, bt, gb, gbt, d, k, d_stats);
        } else {
            bb_stats_bin_kernel<<<k, 256>>>(w, wt, gw, gwt, b, bt, gb, gbt, d, k, d_stats);
        }
        cuda_ok(cudaMemcpy(h_loss, d_loss, ng * sizeof(double), cudaMemcpyDeviceToHost), "loss");
        cuda_ok(cudaMemcpy(h_stats, d_stats, ng * 5 * sizeof(double), cudaMemcpyDeviceToHost), "st");
        for (int c = 0; c < ng; c++) {
            h_acc[c] = 0;
            if (h_done[c]) {
                continue;
            }
            double ss = h_stats[c * 5 + 0];
            double sy = h_stats[c * 5 + 1];
            double yy = h_stats[c * 5 + 2];
            double g2 = h_stats[c * 5 + 3];
            double w2 = h_stats[c * 5 + 4];
            double tot = h_loss[c] + 0.5 * (double)lam * w2;
            double ref = hist[c][0];
            for (int j = 1; j < 5; j++) {
                if (hist[c][j] > ref) {
                    ref = hist[c][j];
                }
            }
            int ok = isfinite(tot) && (
                tot <= ref - 1e-5 * (double)h_alpha[c] * prev_g2[c] || tot <= ref + 1e-10
            );
            if (ok) {
                h_acc[c] = 1;
                hist[c][h_pos[c]] = tot;
                h_pos[c] = (h_pos[c] + 1) % 5;
                prev_g2[c] = g2;
                h_ret[c] = 0;
                if (g2 <= 1e-8 * (1.0 + g0[c])) {
                    h_done[c] = 1;
                } else if (sy > 1e-20 && yy > 1e-20) {
                    double an = (it & 1) ? (sy / yy) : (ss / sy);
                    if (an < 1e-5) {
                        an = 1e-5;
                    } else if (an > 50.0) {
                        an = 50.0;
                    }
                    h_alpha[c] = (float)an;
                }
            } else {
                h_alpha[c] *= 0.25f;
                h_ret[c]++;
                if (h_alpha[c] < 1e-6f || h_ret[c] >= 12) {
                    h_done[c] = 1;
                }
            }
        }
        cuda_ok(cudaMemcpy(d_accept, h_acc, ng * sizeof(int), cudaMemcpyHostToDevice), "acc");
        bb_commit_kernel<<<blk_upd, 256>>>(w, wt, gw, gwt, b, bt, gb, gbt, d, k, d_accept, is_mc);
    }
    cudaFree(d_loss);
    cudaFree(d_stats);
    cudaFree(d_alpha);
    cudaFree(d_done);
    cudaFree(d_accept);

    if (sub_te) {
        cuda_ok(
            cudaMemcpy(ws->d_rows, sub_te, n_te * sizeof(int), cudaMemcpyHostToDevice),
            "bb rows te"
        );
    }
    for (int off = 0; off < n_te; off += ws->max_bs) {
        int b_sz = n_te - off < ws->max_bs ? n_te - off : ws->max_bs;
        const float *xb = ws->d_x_te + (size_t)off * d;
        if (sub_te) {
            size_t tot_x = (size_t)b_sz * d;
            gather_rows_kernel<<<(unsigned)((tot_x + 255) / 256), 256>>>(
                ws->d_x_te, d, ws->d_rows, 0, off, b_sz, ws->d_x_b
            );
            xb = ws->d_x_b;
        }
        gemm_rm_ex(ws, 0, 0, b_sz, k, d, xb, d, w, k, ws->d_log, k, 0.0f, 0);
        bias_only_kernel<<<(unsigned)((b_sz * k + 255) / 256), 256>>>(ws->d_log, b, b_sz, k);
        cuda_ok(
            cudaMemcpy(
                pred_out + (size_t)off * k, ws->d_log,
                (size_t)b_sz * k * sizeof(float), cudaMemcpyDeviceToHost
            ),
            "bb eval D2H"
        );
    }
}

void fit_predict_lin_batch(
    struct Workspace *ws, int d, const struct LabelState *ls_all,
    const int *bin_idxs, int kb, const struct Config *cfg, int seed,
    float *pred_out
) {
    int n_tr = ws->n_tr;
    int *h_y = (int *)malloc((size_t)n_tr * kb * sizeof(int));
    float *h_pw = (float *)malloc(kb * sizeof(float));
    assert(h_y && h_pw);
    for (int c = 0; c < kb; c++) {
        const struct LabelState *ls = &ls_all[bin_idxs[c]];
        h_pw[c] = ls->pos_w;
        for (int r = 0; r < n_tr; r++) {
            h_y[(size_t)r * kb + c] = ls->y_tr_i[r];
        }
    }
    fit_predict_lin_bb(
        ws, d, n_tr, ws->n_te, kb, 0, 0, 0, h_y, h_pw, 1.0f, cfg->wd_lin, pred_out
    );
    free(h_y);
    free(h_pw);
}

void fit_predict_probe(
    struct Workspace *ws, int d, const struct LabelState *ls, int kind,
    int is_mlp, const struct Config *cfg, int seed, float *pred_out
) {
    int n_tr = ls->n_tr;
    int n_te = ls->n_te;
    int k = kind == KIND_MC ? ls->num_cls : 1;
    int h = is_mlp ? cfg->hidden : 0;

    if (ls->sub_tr) {
        cuda_ok(
            cudaMemcpy(ws->d_rows, ls->sub_tr, n_tr * sizeof(int), cudaMemcpyHostToDevice),
            "rows tr"
        );
    }
    if (kind == KIND_REG) {
        float *h_ys = (float *)malloc(n_tr * sizeof(float));
        assert(h_ys);
        for (int i = 0; i < n_tr; i++) {
            h_ys[i] = (ls->y_tr_f[i] - ls->y_mean) / ls->y_std;
        }
        cuda_ok(
            cudaMemcpy(ws->d_y_f, h_ys, n_tr * sizeof(float), cudaMemcpyHostToDevice),
            "y_reg H2D"
        );
        free(h_ys);
    } else {
        cuda_ok(
            cudaMemcpy(ws->d_y_i, ls->y_tr_i, n_tr * sizeof(int), cudaMemcpyHostToDevice),
            "y_i H2D"
        );
        if (kind == KIND_BIN) {
            cuda_ok(
                cudaMemcpy(ws->d_cw, &ls->pos_w, sizeof(float), cudaMemcpyHostToDevice),
                "pw1 H2D"
            );
        } else {
            cuda_ok(
                cudaMemcpy(ws->d_cw, ls->cls_w, k * sizeof(float), cudaMemcpyHostToDevice),
                "cw H2D"
            );
        }
    }

    int bs = n_tr <= 64 ? n_tr : cfg->batch_size;
    if (n_tr > 64 && bs > n_tr / 4) {
        bs = n_tr / 4 > 64 ? n_tr / 4 : 64;
    }
    if (bs > ws->max_bs) {
        bs = ws->max_bs;
    }
    int steps_per_ep = (n_tr + bs - 1) / bs;
    int eff_ep = is_mlp ? cfg->epochs_mlp : cfg->epochs_lin;
    int min_ep = 120 / (steps_per_ep > 0 ? steps_per_ep : 1);
    if (min_ep > 80) {
        min_ep = 80;
    }
    if (eff_ep < min_ep) {
        eff_ep = min_ep;
    }
    float lr0 = is_mlp ? cfg->lr_mlp : cfg->lr_lin;
    float wd = is_mlp ? cfg->wd_mlp : cfg->wd_lin;
    float drop = is_mlp ? cfg->dropout : 0.0f;
    if (is_mlp && n_tr < 256) {
        if (drop < 0.2f) {
            drop = 0.2f;
        }
        if (wd < 0.05f) {
            wd = 0.05f;
        }
    }
    float inv_keep = drop > 0.0f ? 1.0f / (1.0f - drop) : 1.0f;

    int nw1 = is_mlp ? d * h : d * k;
    int nb1 = is_mlp ? h : k;
    int nw2 = is_mlp ? h * k : 0;
    int nb2 = is_mlp ? k : 0;
    if (is_mlp) {
        init_weights_kernel<<<(nw1 + 255) / 256, 256>>>(
            ws->d_w1, nw1, sqrtf(2.0f / (float)d), (unsigned)(seed * 31 + 1)
        );
        init_weights_kernel<<<(nw2 + 255) / 256, 256>>>(
            ws->d_w2, nw2, sqrtf(2.0f / (float)h), (unsigned)(seed * 31 + 2)
        );
        cuda_ok(cudaMemset(ws->d_b2, 0, nb2 * sizeof(float)), "b2=0");
        cuda_ok(cudaMemset(ws->d_mw2, 0, nw2 * sizeof(float)), "mw2=0");
        cuda_ok(cudaMemset(ws->d_vw2, 0, nw2 * sizeof(float)), "vw2=0");
        cuda_ok(cudaMemset(ws->d_mb2, 0, nb2 * sizeof(float)), "mb2=0");
        cuda_ok(cudaMemset(ws->d_vb2, 0, nb2 * sizeof(float)), "vb2=0");
    } else {
        cuda_ok(cudaMemset(ws->d_w1, 0, nw1 * sizeof(float)), "w1=0");
    }
    cuda_ok(cudaMemset(ws->d_b1, 0, nb1 * sizeof(float)), "b1=0");
    cuda_ok(cudaMemset(ws->d_mw1, 0, nw1 * sizeof(float)), "mw1=0");
    cuda_ok(cudaMemset(ws->d_vw1, 0, nw1 * sizeof(float)), "vw1=0");
    cuda_ok(cudaMemset(ws->d_mb1, 0, nb1 * sizeof(float)), "mb1=0");
    cuda_ok(cudaMemset(ws->d_vb1, 0, nb1 * sizeof(float)), "vb1=0");

    int *h_perm = (int *)malloc(n_tr * sizeof(int));
    assert(h_perm);
    for (int i = 0; i < n_tr; i++) {
        h_perm[i] = i;
    }
    uint64_t rng = (uint64_t)(seed + 17) * 0x9e3779b97f4a7c15ULL + 1ULL;
    double b1p = 1.0, b2p = 1.0;
    const int *d_rptr = ls->sub_tr ? ws->d_rows : 0;
    int blk_upd = is_mlp
        ? (nw1 + nb1 + nw2 + nb2 + 255) / 256
        : (nw1 + nb1 + 255) / 256;
    unsigned step_id = 0;

    for (int ep = 0; ep < eff_ep; ep++) {
        float lr = lr0 * 0.5f * (1.0f + cosf(PI_F * (float)ep / (float)eff_ep));
        shuffle_ints(h_perm, n_tr, &rng);
        cuda_ok(cudaMemcpy(ws->d_perm, h_perm, n_tr * sizeof(int), cudaMemcpyHostToDevice), "perm");
        for (int off = 0; off < n_tr; off += bs) {
            int b = n_tr - off < bs ? n_tr - off : bs;
            step_id++;
            size_t tot_x = (size_t)b * d;
            gather_rows_kernel<<<(unsigned)((tot_x + 255) / 256), 256>>>(
                ws->d_x_tr, d, d_rptr, ws->d_perm, off, b, ws->d_x_b
            );
            if (is_mlp) {
                gemm_rm(ws, 0, 0, b, h, d, ws->d_x_b, d, ws->d_w1, h, ws->d_z1, h);
                size_t tot_h = (size_t)b * h;
                bias_relu_drop_fwd_kernel<<<(unsigned)((tot_h + 255) / 256), 256>>>(
                    ws->d_z1, ws->d_b1, b, h, drop, inv_keep,
                    (unsigned)seed * 10007u + step_id
                );
                gemm_rm(ws, 0, 0, b, k, h, ws->d_z1, h, ws->d_w2, k, ws->d_log, k);
            } else {
                gemm_rm(ws, 0, 0, b, k, d, ws->d_x_b, d, ws->d_w1, k, ws->d_log, k);
            }

            if (kind == KIND_BIN) {
                bias_loss_grad_bin_kernel<<<(b + 255) / 256, 256>>>(
                    ws->d_log, is_mlp ? ws->d_b2 : ws->d_b1, ws->d_y_i,
                    ws->d_perm, off, b, 1, ws->d_cw
                );
            } else if (kind == KIND_REG) {
                bias_loss_grad_reg_kernel<<<(b + 255) / 256, 256>>>(
                    ws->d_log, is_mlp ? ws->d_b2 : ws->d_b1, ws->d_y_f,
                    ws->d_perm, off, b
                );
            } else {
                bias_loss_grad_mc_kernel<<<1, 256>>>(
                    ws->d_log, is_mlp ? ws->d_b2 : ws->d_b1, ws->d_y_i,
                    ws->d_perm, off, b, k, ws->d_cw
                );
            }

            b1p *= 0.9;
            b2p *= 0.999;
            float step_sz = lr / (float)(1.0 - b1p);
            float sib2 = 1.0f / sqrtf((float)(1.0 - b2p));
            if (is_mlp) {
                gemm_rm(ws, 1, 0, h, k, b, ws->d_z1, h, ws->d_log, k, ws->d_dw2, k);
                col_sum_kernel<<<k == 1 ? 1 : (k + 31) / 32, 256>>>(
                    ws->d_log, b, k, ws->d_db2
                );
                gemm_rm(ws, 0, 1, b, h, k, ws->d_log, k, ws->d_w2, k, ws->d_dh, h);
                relu_drop_bwd_kernel<<<(b * h + 255) / 256, 256>>>(
                    ws->d_dh, ws->d_z1, b * h, inv_keep
                );
                gemm_rm(ws, 1, 0, d, h, b, ws->d_x_b, d, ws->d_dh, h, ws->d_dw1, h);
                col_sum_kernel<<<(h + 31) / 32, 256>>>(ws->d_dh, b, h, ws->d_db1);
                adamw_4_kernel<<<blk_upd, 256>>>(
                    ws->d_w1, ws->d_dw1, ws->d_mw1, ws->d_vw1, nw1,
                    ws->d_b1, ws->d_db1, ws->d_mb1, ws->d_vb1, nb1,
                    ws->d_w2, ws->d_dw2, ws->d_mw2, ws->d_vw2, nw2,
                    ws->d_b2, ws->d_db2, ws->d_mb2, ws->d_vb2, nb2,
                    lr, wd, step_sz, sib2
                );
            } else {
                gemm_rm(ws, 1, 0, d, k, b, ws->d_x_b, d, ws->d_log, k, ws->d_dw1, k);
                col_sum_kernel<<<k == 1 ? 1 : (k + 31) / 32, 256>>>(
                    ws->d_log, b, k, ws->d_db1
                );
                adamw_2_kernel<<<blk_upd, 256>>>(
                    ws->d_w1, ws->d_dw1, ws->d_mw1, ws->d_vw1, nw1,
                    ws->d_b1, ws->d_db1, ws->d_mb1, ws->d_vb1, nb1,
                    lr, wd, step_sz, sib2
                );
            }
        }
    }
    free(h_perm);

    if (ls->sub_te) {
        cuda_ok(
            cudaMemcpy(ws->d_rows, ls->sub_te, n_te * sizeof(int), cudaMemcpyHostToDevice),
            "rows te"
        );
    }
    const int *d_te_ptr = ls->sub_te ? ws->d_rows : 0;
    for (int off = 0; off < n_te; off += ws->max_bs) {
        int b = n_te - off < ws->max_bs ? n_te - off : ws->max_bs;
        const float *xb = ws->d_x_te + (size_t)off * d;
        if (d_te_ptr) {
            size_t tot_x = (size_t)b * d;
            gather_rows_kernel<<<(unsigned)((tot_x + 255) / 256), 256>>>(
                ws->d_x_te, d, d_te_ptr, 0, off, b, ws->d_x_b
            );
            xb = ws->d_x_b;
        }
        if (is_mlp) {
            gemm_rm(ws, 0, 0, b, h, d, xb, d, ws->d_w1, h, ws->d_z1, h);
            bias_relu_drop_fwd_kernel<<<(b * h + 255) / 256, 256>>>(
                ws->d_z1, ws->d_b1, b, h, 0.0f, 1.0f, 0u
            );
            gemm_rm(ws, 0, 0, b, k, h, ws->d_z1, h, ws->d_w2, k, ws->d_log, k);
            bias_only_kernel<<<(b * k + 255) / 256, 256>>>(ws->d_log, ws->d_b2, b, k);
        } else {
            gemm_rm(ws, 0, 0, b, k, d, xb, d, ws->d_w1, k, ws->d_log, k);
            bias_only_kernel<<<(b * k + 255) / 256, 256>>>(ws->d_log, ws->d_b1, b, k);
        }
        cuda_ok(
            cudaMemcpy(
                pred_out + (size_t)off * k, ws->d_log,
                (size_t)b * k * sizeof(float), cudaMemcpyDeviceToHost
            ),
            "eval D2H"
        );
    }
    if (kind == KIND_REG) {
        for (int i = 0; i < n_te; i++) {
            pred_out[i] = pred_out[i] * ls->y_std + ls->y_mean;
        }
    }
}

void init_crop_regs(void) {
    signed char regs[CROP_GRID];
    for (int p = 0; p < CROP_GRID; p++) {
        int dy = (p / CROP_SIDE) - (CROP_SIDE / 2);
        int dx = (p % CROP_SIDE) - (CROP_SIDE / 2);
        if (dx == 0 && dy == 0) {
            regs[p] = 0;
        } else {
            double ang = atan2((double)dx, (double)(-dy));
            int sec = (int)floor((ang + PI_D / 8.0) / (PI_D / 4.0)) % 8;
            if (sec < 0) {
                sec += 8;
            }
            regs[p] = (signed char)(1 + sec);
        }
    }
    cuda_ok(cudaMemcpyToSymbol(d_crop_reg, regs, sizeof(regs)), "crop_reg");
}

int load_rep_to_gpu(
    struct Workspace *ws, int rep, const unsigned char *base,
    uint64_t off_raw, uint64_t off_cat, uint64_t off_enc, uint64_t off_rnn,
    uint32_t n_all, int raw_dim, int cat_dim, int enc_dim, int rnn_dim,
    const int *d_tr_idx, const int *d_te_idx, const struct Config *cfg
) {
    int n_tr = ws->n_tr;
    int n_te = ws->n_te;
    int feat_dim;
    if (rep == 0) {
        int unpacked = strcmp(cfg->raw_mode, "bytes") != 0;
        int c_off = cfg->crop_off >= 0 ? cfg->crop_off
            : (raw_dim == V7_RAW_DIM ? OFF_CROP
               : (raw_dim == V8_RAW_DIM ? V8_OFF_CROP : -1));
        int has_crop = unpacked && c_off >= 0 && c_off + CROP_GRID * 2 <= raw_dim;
        if (unpacked && raw_dim == V7_RAW_DIM && has_crop) {
            feat_dim = V7_FEAT_DIM;
        } else if (has_crop) {
            feat_dim = raw_dim - CROP_GRID * 2 + CROP_FEAT_DIM;
        } else {
            feat_dim = raw_dim;
        }
        unsigned char *d_raw;
        size_t nb = (size_t)n_all * raw_dim;
        cuda_ok(cudaMalloc(&d_raw, nb), "d_raw");
        cuda_ok(cudaMemcpy(d_raw, base + off_raw, nb, cudaMemcpyHostToDevice), "raw H2D");
        if (unpacked && raw_dim == V7_RAW_DIM && has_crop) {
            decode_raw_v7_kernel<<<(n_tr + 127) / 128, 128>>>(d_raw, c_off, d_tr_idx, n_tr, ws->d_x_tr);
            decode_raw_v7_kernel<<<(n_te + 127) / 128, 128>>>(d_raw, c_off, d_te_idx, n_te, ws->d_x_te);
        } else if (has_crop) {
            decode_raw_crop_kernel<<<(n_tr + 127) / 128, 128>>>(d_raw, raw_dim, c_off, d_tr_idx, n_tr, ws->d_x_tr);
            decode_raw_crop_kernel<<<(n_te + 127) / 128, 128>>>(d_raw, raw_dim, c_off, d_te_idx, n_te, ws->d_x_te);
        } else {
            size_t tot_tr = (size_t)n_tr * feat_dim;
            size_t tot_te = (size_t)n_te * feat_dim;
            decode_raw_bytes_kernel<<<(unsigned)((tot_tr + 255) / 256), 256>>>(d_raw, raw_dim, d_tr_idx, n_tr, ws->d_x_tr);
            decode_raw_bytes_kernel<<<(unsigned)((tot_te + 255) / 256), 256>>>(d_raw, raw_dim, d_te_idx, n_te, ws->d_x_te);
        }
        cudaFree(d_raw);
    } else {
        uint64_t off = rep == 1 ? off_cat : (rep == 2 ? off_enc : off_rnn);
        feat_dim = rep == 1 ? cat_dim : (rep == 2 ? enc_dim : rnn_dim);
        unsigned short *d_f16;
        int *d_nf;
        size_t nb = (size_t)n_all * feat_dim * sizeof(unsigned short);
        cuda_ok(cudaMalloc(&d_f16, nb), "d_f16");
        cuda_ok(cudaMalloc(&d_nf, sizeof(int)), "d_nf");
        cuda_ok(cudaMemset(d_nf, 0, sizeof(int)), "nf=0");
        cuda_ok(cudaMemcpy(d_f16, base + off, nb, cudaMemcpyHostToDevice), "f16 H2D");
        size_t tot_tr = (size_t)n_tr * feat_dim;
        size_t tot_te = (size_t)n_te * feat_dim;
        decode_f16_kernel<<<(unsigned)((tot_tr + 255) / 256), 256>>>(d_f16, feat_dim, d_tr_idx, n_tr, ws->d_x_tr, d_nf);
        decode_f16_kernel<<<(unsigned)((tot_te + 255) / 256), 256>>>(d_f16, feat_dim, d_te_idx, n_te, ws->d_x_te, d_nf);
        int h_nf = 0;
        cuda_ok(cudaMemcpy(&h_nf, d_nf, sizeof(int), cudaMemcpyDeviceToHost), "nf D2H");
        if (h_nf) {
            fprintf(stderr, "warning: non-finite values detected in %s; replacing with 0\n", REP_NAMES[rep]);
        }
        cudaFree(d_nf);
        cudaFree(d_f16);
    }
    float *d_means, *d_inv;
    cuda_ok(cudaMalloc(&d_means, feat_dim * sizeof(float)), "means");
    cuda_ok(cudaMalloc(&d_inv, feat_dim * sizeof(float)), "inv_stds");
    standardize_stats_kernel<<<feat_dim, 256>>>(ws->d_x_tr, n_tr, feat_dim, d_means, d_inv);
    size_t tot_tr = (size_t)n_tr * feat_dim;
    size_t tot_te = (size_t)n_te * feat_dim;
    standardize_apply_kernel<<<(unsigned)((tot_tr + 255) / 256), 256>>>(ws->d_x_tr, n_tr, feat_dim, d_means, d_inv);
    standardize_apply_kernel<<<(unsigned)((tot_te + 255) / 256), 256>>>(ws->d_x_te, n_te, feat_dim, d_means, d_inv);
    cudaFree(d_means);
    cudaFree(d_inv);
    return feat_dim;
}

int spec_selected(const struct LabelSpec *sp, const char *only) {
    if (!only || !only[0]) {
        return 1;
    }
    const char *p = only;
    while (*p) {
        while (*p == ' ' || *p == ',') {
            p++;
        }
        if (!*p) {
            break;
        }
        char tok[128];
        int len = 0;
        while (*p && *p != ',' && len < 127) {
            tok[len++] = *p++;
        }
        while (len > 0 && tok[len - 1] == ' ') {
            len--;
        }
        tok[len] = 0;
        if (!len) {
            continue;
        }
        int all_dig = 1;
        for (int i = 0; i < len; i++) {
            if (tok[i] < '0' || tok[i] > '9') {
                all_dig = 0;
            }
        }
        if (all_dig && atoi(tok) == sp->idx) {
            return 1;
        }
        if (!all_dig && strstr(sp->name, tok)) {
            return 1;
        }
    }
    return 0;
}

void fmt_val(int has, double v, char *buf) {
    if (!has) {
        strcpy(buf, "  -  ");
    } else {
        snprintf(buf, 16, "%5.3f", v);
    }
}

void print_table(
    const struct Config *cfg, const uint32_t *hdr, int raw_feat_dim,
    int n_ep_tr, int n_ep_te, int n_tr, int n_te, const struct LabelState *ls,
    int use_tf32, double elapsed, int *counts, int has_ctrl, int ctrl_ok,
    int has_hid, int hid_blind
) {
    printf(
        "=== NetHack Blindness Probe (%s) ===\n"
        "N=%u (train=%d / %d eps, test=%d / %d eps, split=%s)\n"
        "dims: raw=%u->%d (%s), concat=%u, enc=%u, rnn=%u | "
        "backend=cuda (%s) | time=%.2fs\n\n",
        cfg->probe_path, hdr[2], n_tr, n_ep_tr, n_te, n_ep_te, cfg->split_mode,
        hdr[3], raw_feat_dim, cfg->raw_mode, hdr[4], hdr[5], hdr[6],
        use_tf32 ? "TF32" : "FP32", elapsed
    );
    printf(
        "%2s %-30s %3s %6s %5s | %11s | %11s | %11s | %11s | %6s %-14s\n",
        "#", "label", "M", "nTe", "pos%", "raw L/M", "cat L/M", "enc L/M",
        "rnn L/M", "d_enc", "verdict"
    );
    for (int i = 0; i < 127; i++) {
        putchar('-');
    }
    putchar('\n');
    for (int i = 0; i < NUM_SPECS; i++) {
        if (!ls[i].active) {
            continue;
        }
        const struct LabelSpec *sp = &LABEL_SPECS[i];
        const char *mt = sp->kind == KIND_BIN ? "AUC" : (sp->kind == KIND_MC ? "mF1" : " R2");
        char pos_s[16];
        if (sp->kind != KIND_BIN || ls[i].n_te == 0) {
            strcpy(pos_s, "  -  ");
        } else {
            snprintf(pos_s, sizeof(pos_s), "%4.1f%%", 100.0 * ls[i].n_pos_te / ls[i].n_te);
        }
        if (!ls[i].ok) {
            char msg[64];
            snprintf(msg, sizeof(msg), "N/A (%s)", ls[i].skip_reason);
            int pad = (53 - (int)strlen(msg)) / 2;
            if (pad < 0) {
                pad = 0;
            }
            printf(
                "%2d %-30s %3s %6d %5s | %*s%-*s | %6s %-14s\n",
                sp->idx, sp->name, mt, ls[i].n_te, pos_s,
                pad, "", 53 - pad, msg, "  -   ", ls[i].verdict
            );
            continue;
        }
        char p[4][40];
        for (int r = 0; r < NUM_REPS; r++) {
            char a[16], b[16];
            fmt_val(ls[i].res[r].has_lin, ls[i].res[r].lin, a);
            fmt_val(ls[i].res[r].has_mlp, ls[i].res[r].mlp, b);
            snprintf(p[r], sizeof(p[r]), "%s/%s", a, b);
        }
        char de[16];
        if (ls[i].res[2].has_best && ls[i].res[0].has_best) {
            snprintf(de, sizeof(de), "%+6.3f", ls[i].res[2].best - ls[i].res[0].best);
        } else {
            strcpy(de, "  -   ");
        }
        printf(
            "%2d %-30s %3s %6d %5s | %s | %s | %s | %s | %s %-14s\n",
            sp->idx, sp->name, mt, ls[i].n_te, pos_s,
            p[0], p[1], p[2], p[3], de, ls[i].verdict
        );
    }
    for (int i = 0; i < 127; i++) {
        putchar('-');
    }
    putchar('\n');
    printf(
        "Summary: VISIBLE=%d  ENC-BOTTLENECK=%d  RNN-RECOVERED=%d  "
        "ENV-BLIND=%d  CONTROL=%d  LOW-N=%d\n",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]
    );
    printf(
        "Sanity: controls_ok=%s | hidden_trap_ctrl_blind=%s\n",
        has_ctrl ? (ctrl_ok ? "True" : "False") : "None",
        has_hid ? (hid_blind ? "True" : "False") : "None"
    );
    printf(
        "Legend: L/M = Linear/MLP probe (AUROC for binary, macro-F1 for "
        "multiclass, R^2 for regression); d_enc = best(enc_out) - best(raw_obs). "
        "Verdicts use skill-normalized thresholds (binary AUROC: 0.65/0.85).\n"
    );
}

void write_json_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') {
            fputc('\\', f);
        }
        fputc(*s, f);
    }
    fputc('"', f);
}

void write_json_num(FILE *f, int has, double v) {
    if (!has || !isfinite(v)) {
        fputs("null", f);
    } else {
        fprintf(f, "%.6f", v);
    }
}

void write_json(
    const struct Config *cfg, const uint32_t *hdr, int raw_feat_dim,
    int c_off_eff, int use_tf32, int n_ep_tr, int n_ep_te,
    int tr_ep_min, int tr_ep_max, int te_ep_min, int te_ep_max,
    int n_tr, int n_te, const struct LabelState *ls, double elapsed,
    const int *counts, int has_ctrl, int ctrl_ok, int has_hid, int hid_blind
) {
    FILE *f = fopen(cfg->out_json, "w");
    if (!f) {
        die("failed to open --out-json path");
    }
    fprintf(f, "{\n  \"schema\": \"nhprobe_blindness_v1\",\n  \"input\": ");
    write_json_str(f, cfg->probe_path);
    fprintf(
        f,
        ",\n  \"header\": {\n"
        "    \"magic\": %u, \"version\": %u, \"num_samples\": %u,\n"
        "    \"raw_dim\": %u, \"concat_dim\": %u, \"enc_dim\": %u,\n"
        "    \"rnn_dim\": %u, \"num_labels\": %u\n  },\n",
        hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7]
    );
    fprintf(
        f,
        "  \"config\": {\n"
        "    \"split_mode\": \"%s\", \"train_frac\": %.6f, \"raw_mode\": \"%s\",\n"
        "    \"raw_feat_dim\": %d, \"crop_offset\": %d,\n"
        "    \"backend\": \"cuda\", \"device\": \"%s\", \"hidden\": %d,\n"
        "    \"epochs_lin\": %d, \"epochs_mlp\": %d, \"batch_size\": %d,\n"
        "    \"lr_lin\": %.6g, \"lr_mlp\": %.6g, \"wd_lin\": %.6g, \"wd_mlp\": %.6g,\n"
        "    \"dropout\": %.6g, \"min_eval\": %d, \"min_pos\": %d,\n"
        "    \"max_samples\": %d, \"seed\": %d\n  },\n",
        cfg->split_mode, cfg->train_frac, cfg->raw_mode, raw_feat_dim,
        c_off_eff, use_tf32 ? "cuda_tf32" : "cuda_fp32", cfg->hidden,
        cfg->epochs_lin, cfg->epochs_mlp, cfg->batch_size, cfg->lr_lin,
        cfg->lr_mlp, cfg->wd_lin, cfg->wd_mlp, cfg->dropout, cfg->min_eval,
        cfg->min_pos, cfg->max_samples, cfg->seed
    );
    fprintf(
        f,
        "  \"split\": {\n"
        "    \"num_episodes_total\": %d, \"num_episodes_train\": %d, \"num_episodes_test\": %d,\n"
        "    \"num_samples_train\": %d, \"num_samples_test\": %d,\n"
        "    \"train_ep_range\": [%d, %d], \"test_ep_range\": [%d, %d]\n  },\n"
        "  \"elapsed_sec\": %.3f,\n",
        n_ep_tr + n_ep_te, n_ep_tr, n_ep_te, n_tr, n_te,
        tr_ep_min, tr_ep_max, te_ep_min, te_ep_max, elapsed
    );
    fprintf(
        f,
        "  \"summary\": {\n"
        "    \"counts\": {\"VISIBLE\": %d, \"ENC-BOTTLENECK\": %d, \"RNN-RECOVERED\": %d, "
        "\"ENV-BLIND\": %d, \"CONTROL\": %d, \"LOW-N\": %d},\n"
        "    \"controls_ok\": %s, \"hidden_trap_ctrl_blind\": %s,\n",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5],
        has_ctrl ? (ctrl_ok ? "true" : "false") : "null",
        has_hid ? (hid_blind ? "true" : "false") : "null"
    );
    const char *vtags[3] = {"ENC-BOTTLENECK", "ENV-BLIND", "RNN-RECOVERED"};
    const char *vkeys[3] = {"bottlenecks", "env_blind", "rnn_recovered"};
    for (int t = 0; t < 3; t++) {
        fprintf(f, "    \"%s\": [", vkeys[t]);
        int first = 1;
        for (int i = 0; i < NUM_SPECS; i++) {
            if (ls[i].active && strcmp(ls[i].verdict, vtags[t]) == 0) {
                if (!first) {
                    fputs(", ", f);
                }
                write_json_str(f, LABEL_SPECS[i].name);
                first = 0;
            }
        }
        fprintf(f, "]%s\n", t < 2 ? "," : "");
    }
    fputs("  },\n  \"labels\": [\n", f);
    int first_l = 1;
    for (int i = 0; i < NUM_SPECS; i++) {
        if (!ls[i].active) {
            continue;
        }
        if (!first_l) {
            fputs(",\n", f);
        }
        first_l = 0;
        const struct LabelSpec *sp = &LABEL_SPECS[i];
        const char *ks = sp->kind == KIND_BIN ? "binary" : (sp->kind == KIND_MC ? "multiclass" : "regression");
        const char *ms = sp->kind == KIND_BIN ? "AUROC" : (sp->kind == KIND_MC ? "macro_f1" : "R2");
        const char *fs = sp->filt == FILT_GT0 ? ">0" : (sp->filt == FILT_GE0 ? ">=0" : "all");
        fprintf(
            f,
            "    {\n      \"idx\": %d, \"name\": \"%s\", \"group\": \"%s\",\n"
            "      \"kind\": \"%s\", \"metric\": \"%s\", \"filter\": \"%s\",\n"
            "      \"is_control\": %s, \"is_hidden_ctrl\": %s,\n"
            "      \"n_train\": %d, \"n_test\": %d,\n",
            sp->idx, sp->name, sp->group, ks, ms, fs,
            sp->is_control ? "true" : "false", sp->is_hidden_ctrl ? "true" : "false",
            ls[i].n_tr, ls[i].n_te
        );
        if (sp->kind == KIND_BIN) {
            fprintf(f, "      \"n_pos_train\": %d, \"n_pos_test\": %d,\n", ls[i].n_pos_tr, ls[i].n_pos_te);
        } else {
            fputs("      \"n_pos_train\": null, \"n_pos_test\": null,\n", f);
        }
        if (sp->kind != KIND_REG) {
            fprintf(f, "      \"k_classes_train\": %d, \"k_classes_test\": %d,\n", ls[i].k_tr, ls[i].k_te);
        } else {
            fputs("      \"k_classes_train\": null, \"k_classes_test\": null,\n", f);
        }
        fprintf(
            f,
            "      \"n_test_unseen_classes\": %d, \"chance\": %.6f,\n"
            "      \"status\": \"%s\", \"skip_reason\": ",
            sp->kind == KIND_MC ? ls[i].unseen_te : 0, ls[i].chance,
            ls[i].ok ? "ok" : "skip"
        );
        if (ls[i].ok) {
            fputs("null", f);
        } else {
            write_json_str(f, ls[i].skip_reason);
        }
        fputs(",\n      \"results\": {", f);
        if (ls[i].ok) {
            const char *a0k = sp->kind == KIND_BIN ? "ap" : (sp->kind == KIND_MC ? "top1_acc" : "mae");
            const char *a1k = "bal_acc";
            for (int r = 0; r < NUM_REPS; r++) {
                const struct RepRes *rr = &ls[i].res[r];
                fprintf(f, "%s\n        \"%s\": {\"lin\": ", r ? "," : "", REP_NAMES[r]);
                write_json_num(f, rr->has_lin, rr->lin);
                fputs(", \"mlp\": ", f);
                write_json_num(f, rr->has_mlp, rr->mlp);
                fputs(", \"best\": ", f);
                write_json_num(f, rr->has_best, rr->best);
                fprintf(f, ", \"lin_aux\": {\"%s\": ", a0k);
                write_json_num(f, rr->has_lin_aux[0], rr->lin_aux[0]);
                if (sp->kind != KIND_REG) {
                    fprintf(f, ", \"%s\": ", a1k);
                    write_json_num(f, rr->has_lin_aux[1], rr->lin_aux[1]);
                }
                fprintf(f, "}, \"mlp_aux\": {\"%s\": ", a0k);
                write_json_num(f, rr->has_mlp_aux[0], rr->mlp_aux[0]);
                if (sp->kind != KIND_REG) {
                    fprintf(f, ", \"%s\": ", a1k);
                    write_json_num(f, rr->has_mlp_aux[1], rr->mlp_aux[1]);
                }
                fputs("}}", f);
            }
            fputs("\n      ", f);
        }
        fputs("},\n      \"delta_enc_lin\": ", f);
        write_json_num(f, ls[i].ok && ls[i].res[2].has_lin && ls[i].res[0].has_lin, ls[i].res[2].lin - ls[i].res[0].lin);
        fputs(", \"delta_enc_mlp\": ", f);
        write_json_num(f, ls[i].ok && ls[i].res[2].has_mlp && ls[i].res[0].has_mlp, ls[i].res[2].mlp - ls[i].res[0].mlp);
        fputs(", \"delta_enc_best\": ", f);
        write_json_num(f, ls[i].ok && ls[i].res[2].has_best && ls[i].res[0].has_best, ls[i].res[2].best - ls[i].res[0].best);
        fputs(", \"delta_concat_best\": ", f);
        write_json_num(f, ls[i].ok && ls[i].res[1].has_best && ls[i].res[0].has_best, ls[i].res[1].best - ls[i].res[0].best);
        fputs(", \"delta_rnn_enc_best\": ", f);
        write_json_num(f, ls[i].ok && ls[i].res[3].has_best && ls[i].res[2].has_best, ls[i].res[3].best - ls[i].res[2].best);
        fprintf(f, ",\n      \"verdict\": \"%s\"\n    }", ls[i].verdict);
    }
    fputs("\n  ]\n}\n", f);
    fclose(f);
    printf("Wrote JSON report to %s\n", cfg->out_json);
}

int main(int argc, char **argv) {
    struct Config cfg = {
        0, "", "unpacked", "sorted", "", -1, 0.75, 256, 40, 40, 2048,
        1e-2f, 2e-3f, 1e-2f, 1e-2f, 0.1f, 20, 5, 0, 0, 0
    };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) {
            cfg.out_json = argv[++i];
        } else if (strcmp(argv[i], "--raw-mode") == 0 && i + 1 < argc) {
            cfg.raw_mode = argv[++i];
        } else if (strcmp(argv[i], "--split-mode") == 0 && i + 1 < argc) {
            cfg.split_mode = argv[++i];
        } else if ((strcmp(argv[i], "--crop-off") == 0 || strcmp(argv[i], "--crop-offset") == 0) && i + 1 < argc) {
            cfg.crop_off = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--train-frac") == 0 && i + 1 < argc) {
            cfg.train_frac = atof(argv[++i]);
        } else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) {
            cfg.hidden = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--epochs-lin") == 0 && i + 1 < argc) {
            cfg.epochs_lin = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--epochs-mlp") == 0 && i + 1 < argc) {
            cfg.epochs_mlp = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--batch-size") == 0 && i + 1 < argc) {
            cfg.batch_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--lr-lin") == 0 && i + 1 < argc) {
            cfg.lr_lin = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--lr-mlp") == 0 && i + 1 < argc) {
            cfg.lr_mlp = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--wd-lin") == 0 && i + 1 < argc) {
            cfg.wd_lin = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--wd-mlp") == 0 && i + 1 < argc) {
            cfg.wd_mlp = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--dropout") == 0 && i + 1 < argc) {
            cfg.dropout = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--min-eval") == 0 && i + 1 < argc) {
            cfg.min_eval = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--min-pos") == 0 && i + 1 < argc) {
            cfg.min_pos = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-samples") == 0 && i + 1 < argc) {
            cfg.max_samples = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            cfg.only = argv[++i];
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            cfg.seed = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--quiet") == 0) {
            cfg.quiet = 1;
        } else if (argv[i][0] != '-') {
            cfg.probe_path = argv[i];
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 1;
        }
    }
    if (!cfg.probe_path) {
        fprintf(stderr, "usage: nh_probe <file.nhprobe> [options]\n");
        return 1;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int fd = open(cfg.probe_path, O_RDONLY);
    if (fd < 0) {
        die("cannot open input .nhprobe file");
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < HEADER_BYTES) {
        die("input .nhprobe file too small");
    }
    size_t fsize = (size_t)st.st_size;
    const unsigned char *base = (const unsigned char *)mmap(0, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        die("mmap failed");
    }
    close(fd);

    uint32_t hdr[16];
    memcpy(hdr, base, HEADER_BYTES);
    uint32_t magic = hdr[0], ver = hdr[1], n_all = hdr[2];
    uint32_t raw_dim = hdr[3], cat_dim = hdr[4], enc_dim = hdr[5];
    uint32_t rnn_dim = hdr[6], n_lab = hdr[7];
    if (magic != MAGIC_NPRB || ver != VERSION_NPRB || n_all == 0 || n_lab < NUM_SPECS) {
        die("invalid .nhprobe header");
    }
    uint64_t row_bytes = 8ULL + raw_dim + 2ULL * (cat_dim + enc_dim + rnn_dim) + 4ULL * n_lab;
    if (HEADER_BYTES + (uint64_t)n_all * row_bytes != (uint64_t)fsize) {
        die(".nhprobe file size mismatch");
    }

    uint64_t off_ep = HEADER_BYTES;
    uint64_t off_raw = off_ep + 8ULL * n_all;
    uint64_t off_cat = off_raw + (uint64_t)n_all * raw_dim;
    uint64_t off_enc = off_cat + (uint64_t)n_all * cat_dim * 2ULL;
    uint64_t off_rnn = off_enc + (uint64_t)n_all * enc_dim * 2ULL;
    uint64_t off_lab = off_rnn + (uint64_t)n_all * rnn_dim * 2ULL;
    const int32_t *ep_ids = (const int32_t *)(base + off_ep);
    const int32_t *labels = (const int32_t *)(base + off_lab);

    int32_t *eps_sorted = (int32_t *)malloc(n_all * sizeof(int32_t));
    assert(eps_sorted);
    memcpy(eps_sorted, ep_ids, n_all * sizeof(int32_t));
    qsort(eps_sorted, n_all, sizeof(int32_t), cmp_i32);
    int n_uniq = 1;
    for (uint32_t i = 1; i < n_all; i++) {
        if (eps_sorted[i] != eps_sorted[n_uniq - 1]) {
            eps_sorted[n_uniq++] = eps_sorted[i];
        }
    }
    if (n_uniq < 2) {
        die("need at least 2 distinct episodes for split");
    }
    if (strcmp(cfg.split_mode, "shuffled_eps") == 0) {
        uint64_t rng = (uint64_t)cfg.seed * 0x9e3779b97f4a7c15ULL + 12345ULL;
        shuffle_ints(eps_sorted, n_uniq, &rng);
    }
    int n_ep_tr = (int)rint(cfg.train_frac * (double)n_uniq);
    if (n_ep_tr < 1) {
        n_ep_tr = 1;
    }
    if (n_ep_tr > n_uniq - 1) {
        n_ep_tr = n_uniq - 1;
    }
    int n_ep_te = n_uniq - n_ep_tr;
    int tr_ep_min = eps_sorted[0], tr_ep_max = eps_sorted[0];
    for (int i = 1; i < n_ep_tr; i++) {
        if (eps_sorted[i] < tr_ep_min) {
            tr_ep_min = eps_sorted[i];
        }
        if (eps_sorted[i] > tr_ep_max) {
            tr_ep_max = eps_sorted[i];
        }
    }
    int te_ep_min = eps_sorted[n_ep_tr], te_ep_max = eps_sorted[n_ep_tr];
    for (int i = n_ep_tr + 1; i < n_uniq; i++) {
        if (eps_sorted[i] < te_ep_min) {
            te_ep_min = eps_sorted[i];
        }
        if (eps_sorted[i] > te_ep_max) {
            te_ep_max = eps_sorted[i];
        }
    }

    int32_t *tr_ep_set = (int32_t *)malloc(n_ep_tr * sizeof(int32_t));
    assert(tr_ep_set);
    memcpy(tr_ep_set, eps_sorted, n_ep_tr * sizeof(int32_t));
    qsort(tr_ep_set, n_ep_tr, sizeof(int32_t), cmp_i32);
    free(eps_sorted);

    int *tr_idx = (int *)malloc(n_all * sizeof(int));
    int *te_idx = (int *)malloc(n_all * sizeof(int));
    assert(tr_idx && te_idx);
    int n_tr = 0, n_te = 0;
    for (uint32_t i = 0; i < n_all; i++) {
        int32_t ep = ep_ids[i];
        if (bsearch(&ep, tr_ep_set, n_ep_tr, sizeof(int32_t), cmp_i32)) {
            tr_idx[n_tr++] = (int)i;
        } else {
            te_idx[n_te++] = (int)i;
        }
    }
    free(tr_ep_set);

    if (cfg.max_samples > 0 && n_tr + n_te > cfg.max_samples) {
        uint64_t rng = (uint64_t)(cfg.seed + 1) * 0x9e3779b97f4a7c15ULL + 7ULL;
        int tr_cap = (int)rint((double)cfg.max_samples * (double)n_tr / (double)(n_tr + n_te));
        if (tr_cap < 1) {
            tr_cap = 1;
        }
        int te_cap = cfg.max_samples - tr_cap;
        if (te_cap < 1) {
            te_cap = 1;
            tr_cap = cfg.max_samples - 1;
        }
        if (n_tr > tr_cap) {
            shuffle_ints(tr_idx, n_tr, &rng);
            n_tr = tr_cap;
            qsort(tr_idx, n_tr, sizeof(int), cmp_i32);
        }
        if (n_te > te_cap) {
            shuffle_ints(te_idx, n_te, &rng);
            n_te = te_cap;
            qsort(te_idx, n_te, sizeof(int), cmp_i32);
        }
    }

    int unpacked = strcmp(cfg.raw_mode, "bytes") != 0;
    int c_off_eff = cfg.crop_off >= 0 ? cfg.crop_off
        : ((int)raw_dim == V7_RAW_DIM ? OFF_CROP
           : ((int)raw_dim == V8_RAW_DIM ? V8_OFF_CROP : -1));
    int has_crop = unpacked && c_off_eff >= 0 && c_off_eff + CROP_GRID * 2 <= (int)raw_dim;
    int raw_feat_dim = (unpacked && (int)raw_dim == V7_RAW_DIM && has_crop)
        ? V7_FEAT_DIM
        : (has_crop ? (int)raw_dim - CROP_GRID * 2 + CROP_FEAT_DIM : (int)raw_dim);

    int max_d = raw_feat_dim;
    if ((int)cat_dim > max_d) {
        max_d = (int)cat_dim;
    }
    if ((int)enc_dim > max_d) {
        max_d = (int)enc_dim;
    }
    if ((int)rnn_dim > max_d) {
        max_d = (int)rnn_dim;
    }

    struct LabelState ls[NUM_SPECS];
    memset(ls, 0, sizeof(ls));
    int bin_all_idxs[NUM_SPECS];
    int n_bin_all = 0;
    int max_k = NUM_SPECS;

    for (int i = 0; i < NUM_SPECS; i++) {
        const struct LabelSpec *sp = &LABEL_SPECS[i];
        if (!spec_selected(sp, cfg.only)) {
            continue;
        }
        ls[i].active = 1;
        int *st_tr = (int *)malloc(n_tr * sizeof(int));
        int *st_te = (int *)malloc(n_te * sizeof(int));
        int32_t *yt_raw = (int32_t *)malloc(n_tr * sizeof(int32_t));
        int32_t *ye_raw = (int32_t *)malloc(n_te * sizeof(int32_t));
        assert(st_tr && st_te && yt_raw && ye_raw);
        int m_tr = 0, m_te = 0;
        for (int r = 0; r < n_tr; r++) {
            int32_t v = labels[(size_t)tr_idx[r] * n_lab + sp->idx];
            int keep = sp->filt == FILT_ALL || (sp->filt == FILT_GT0 ? v > 0 : v >= 0);
            if (keep) {
                st_tr[m_tr] = r;
                yt_raw[m_tr++] = v;
            }
        }
        for (int r = 0; r < n_te; r++) {
            int32_t v = labels[(size_t)te_idx[r] * n_lab + sp->idx];
            int keep = sp->filt == FILT_ALL || (sp->filt == FILT_GT0 ? v > 0 : v >= 0);
            if (keep) {
                st_te[m_te] = r;
                ye_raw[m_te++] = v;
            }
        }
        int32_t *remap = 0;
        int k_tr = 0, k_te = 0, unseen = 0;
        if (sp->kind == KIND_MC && m_tr > 0) {
            remap = (int32_t *)malloc(m_tr * sizeof(int32_t));
            assert(remap);
            memcpy(remap, yt_raw, m_tr * sizeof(int32_t));
            qsort(remap, m_tr, sizeof(int32_t), cmp_i32);
            k_tr = 1;
            for (int r = 1; r < m_tr; r++) {
                if (remap[r] != remap[k_tr - 1]) {
                    remap[k_tr++] = remap[r];
                }
            }
            if (m_te > 0) {
                int w = 0;
                for (int r = 0; r < m_te; r++) {
                    if (bsearch(&ye_raw[r], remap, k_tr, sizeof(int32_t), cmp_i32)) {
                        st_te[w] = st_te[r];
                        ye_raw[w++] = ye_raw[r];
                    } else {
                        unseen++;
                    }
                }
                m_te = w;
                if (m_te > 0) {
                    int32_t *tu = (int32_t *)malloc(m_te * sizeof(int32_t));
                    assert(tu);
                    memcpy(tu, ye_raw, m_te * sizeof(int32_t));
                    qsort(tu, m_te, sizeof(int32_t), cmp_i32);
                    k_te = 1;
                    for (int r = 1; r < m_te; r++) {
                        if (tu[r] != tu[k_te - 1]) {
                            tu[k_te++] = tu[r];
                        }
                    }
                    free(tu);
                }
            }
        }
        int n_pos_tr = 0, n_pos_te = 0;
        if (sp->kind == KIND_BIN) {
            for (int r = 0; r < m_tr; r++) {
                n_pos_tr += (yt_raw[r] == 1);
            }
            for (int r = 0; r < m_te; r++) {
                n_pos_te += (ye_raw[r] == 1);
            }
            k_tr = (m_tr > 0) ? ((n_pos_tr > 0 && n_pos_tr < m_tr) ? 2 : 1) : 0;
            k_te = (m_te > 0) ? ((n_pos_te > 0 && n_pos_te < m_te) ? 2 : 1) : 0;
        }
        double sd_tr = 0.0, sd_te = 0.0, ym_tr = 0.0;
        if (sp->kind == KIND_REG && m_tr > 0 && m_te > 0) {
            double ym_te = 0.0;
            for (int r = 0; r < m_tr; r++) {
                ym_tr += yt_raw[r];
            }
            ym_tr /= m_tr;
            for (int r = 0; r < m_tr; r++) {
                sd_tr += (yt_raw[r] - ym_tr) * (yt_raw[r] - ym_tr);
            }
            sd_tr = sqrt(sd_tr / m_tr);
            for (int r = 0; r < m_te; r++) {
                ym_te += ye_raw[r];
            }
            ym_te /= m_te;
            for (int r = 0; r < m_te; r++) {
                sd_te += (ye_raw[r] - ym_te) * (ye_raw[r] - ym_te);
            }
            sd_te = sqrt(sd_te / m_te);
        }
        ls[i].n_tr = m_tr;
        ls[i].n_te = m_te;
        ls[i].n_pos_tr = n_pos_tr;
        ls[i].n_pos_te = n_pos_te;
        ls[i].k_tr = k_tr;
        ls[i].k_te = k_te;
        ls[i].unseen_te = unseen;
        ls[i].chance = sp->kind == KIND_BIN ? 0.5 : (sp->kind == KIND_MC ? 1.0 / (k_te > 2 ? k_te : 2) : 0.0);

        if (m_tr < cfg.min_eval || m_te < cfg.min_eval) {
            snprintf(ls[i].skip_reason, 32, "n<%d", cfg.min_eval);
        } else if (sp->kind == KIND_BIN) {
            int mn_tr = n_pos_tr < m_tr - n_pos_tr ? n_pos_tr : m_tr - n_pos_tr;
            int mn_te = n_pos_te < m_te - n_pos_te ? n_pos_te : m_te - n_pos_te;
            if (mn_tr == 0 || mn_te == 0) {
                strcpy(ls[i].skip_reason, "1-cls");
            } else if (mn_tr < cfg.min_pos || mn_te < cfg.min_pos) {
                snprintf(ls[i].skip_reason, 32, "pos<%d", cfg.min_pos);
            }
        } else if (sp->kind == KIND_MC && (k_tr < 2 || k_te < 2)) {
            strcpy(ls[i].skip_reason, "1-cls");
        } else if (sp->kind == KIND_REG && (sd_tr < 1e-6 || sd_te < 1e-6)) {
            strcpy(ls[i].skip_reason, "const");
        }

        if (ls[i].skip_reason[0] == 0) {
            ls[i].ok = 1;
            ls[i].sub_tr = m_tr < n_tr ? st_tr : 0;
            ls[i].sub_te = m_te < n_te ? st_te : 0;
            if (sp->kind == KIND_REG) {
                ls[i].num_cls = 1;
                ls[i].y_mean = (float)ym_tr;
                ls[i].y_std = sd_tr > 1e-6 ? (float)sd_tr : 1e-6f;
                ls[i].y_tr_f = (float *)malloc(m_tr * sizeof(float));
                ls[i].y_te_f = (float *)malloc(m_te * sizeof(float));
                assert(ls[i].y_tr_f && ls[i].y_te_f);
                for (int r = 0; r < m_tr; r++) {
                    ls[i].y_tr_f[r] = (float)yt_raw[r];
                }
                for (int r = 0; r < m_te; r++) {
                    ls[i].y_te_f[r] = (float)ye_raw[r];
                }
            } else if (sp->kind == KIND_BIN) {
                ls[i].num_cls = 2;
                float pw = (float)(m_tr - n_pos_tr) / (float)n_pos_tr;
                ls[i].pos_w = pw < 1.0f ? 1.0f : (pw > 20.0f ? 20.0f : pw);
                ls[i].y_tr_i = (int *)malloc(m_tr * sizeof(int));
                ls[i].y_te_i = (int *)malloc(m_te * sizeof(int));
                assert(ls[i].y_tr_i && ls[i].y_te_i);
                for (int r = 0; r < m_tr; r++) {
                    ls[i].y_tr_i[r] = yt_raw[r];
                }
                for (int r = 0; r < m_te; r++) {
                    ls[i].y_te_i[r] = ye_raw[r];
                }
                if (sp->filt == FILT_ALL) {
                    bin_all_idxs[n_bin_all++] = i;
                }
            } else {
                ls[i].num_cls = k_tr;
                if (k_tr > max_k) {
                    max_k = k_tr;
                }
                ls[i].y_tr_i = (int *)malloc(m_tr * sizeof(int));
                ls[i].y_te_i = (int *)malloc(m_te * sizeof(int));
                float *cnts = (float *)calloc(k_tr, sizeof(float));
                ls[i].cls_w = (float *)malloc(k_tr * sizeof(float));
                assert(ls[i].y_tr_i && ls[i].y_te_i && cnts && ls[i].cls_w);
                for (int r = 0; r < m_tr; r++) {
                    int32_t *f = (int32_t *)bsearch(&yt_raw[r], remap, k_tr, sizeof(int32_t), cmp_i32);
                    int c = (int)(f - remap);
                    ls[i].y_tr_i[r] = c;
                    cnts[c] += 1.0f;
                }
                for (int r = 0; r < m_te; r++) {
                    int32_t *f = (int32_t *)bsearch(&ye_raw[r], remap, k_tr, sizeof(int32_t), cmp_i32);
                    ls[i].y_te_i[r] = (int)(f - remap);
                }
                float wmean = 0.0f;
                for (int c = 0; c < k_tr; c++) {
                    float w = (float)m_tr / ((float)k_tr * (cnts[c] < 1.0f ? 1.0f : cnts[c]));
                    if (w < 0.25f) {
                        w = 0.25f;
                    } else if (w > 20.0f) {
                        w = 20.0f;
                    }
                    ls[i].cls_w[c] = w;
                    wmean += w;
                }
                wmean /= (float)k_tr;
                for (int c = 0; c < k_tr; c++) {
                    ls[i].cls_w[c] /= wmean;
                }
                free(cnts);
            }
        }
        if (!ls[i].sub_tr) {
            free(st_tr);
        }
        if (!ls[i].sub_te) {
            free(st_te);
        }
        free(yt_raw);
        free(ye_raw);
        free(remap);
    }

    int dev = 0;
    struct cudaDeviceProp prop;
    cuda_ok(cudaGetDevice(&dev), "cudaGetDevice");
    cuda_ok(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    init_crop_regs();

    struct Workspace ws;
    memset(&ws, 0, sizeof(ws));
    cublas_ok(cublasCreate(&ws.cublas), "cublasCreate");
    ws.use_tf32 = prop.major >= 8;
    ws.max_d = max_d;
    ws.max_bs = cfg.batch_size > 2048 ? cfg.batch_size : 2048;
    ws.max_h = cfg.hidden > max_k ? cfg.hidden : max_k;
    ws.max_k = max_k;
    ws.n_tr = n_tr;
    ws.n_te = n_te;
    size_t nw1_max = (size_t)max_d * ws.max_h;
    size_t nw2_max = (size_t)cfg.hidden * max_k;
    cuda_ok(cudaMalloc(&ws.d_x_tr, (size_t)n_tr * max_d * sizeof(float)), "d_x_tr");
    cuda_ok(cudaMalloc(&ws.d_x_te, (size_t)n_te * max_d * sizeof(float)), "d_x_te");
    cuda_ok(cudaMalloc(&ws.d_x_b, (size_t)ws.max_bs * max_d * sizeof(float)), "d_x_b");
    cuda_ok(cudaMalloc(&ws.d_rows, n_tr * sizeof(int)), "d_rows");
    cuda_ok(cudaMalloc(&ws.d_perm, n_tr * sizeof(int)), "d_perm");
    cuda_ok(cudaMalloc(&ws.d_w1, nw1_max * sizeof(float)), "d_w1");
    cuda_ok(cudaMalloc(&ws.d_b1, ws.max_h * sizeof(float)), "d_b1");
    cuda_ok(cudaMalloc(&ws.d_w2, nw2_max * sizeof(float)), "d_w2");
    cuda_ok(cudaMalloc(&ws.d_b2, max_k * sizeof(float)), "d_b2");
    cuda_ok(cudaMalloc(&ws.d_dw1, nw1_max * sizeof(float)), "d_dw1");
    cuda_ok(cudaMalloc(&ws.d_db1, ws.max_h * sizeof(float)), "d_db1");
    cuda_ok(cudaMalloc(&ws.d_dw2, nw2_max * sizeof(float)), "d_dw2");
    cuda_ok(cudaMalloc(&ws.d_db2, max_k * sizeof(float)), "d_db2");
    cuda_ok(cudaMalloc(&ws.d_mw1, nw1_max * sizeof(float)), "d_mw1");
    cuda_ok(cudaMalloc(&ws.d_vw1, nw1_max * sizeof(float)), "d_vw1");
    cuda_ok(cudaMalloc(&ws.d_mb1, ws.max_h * sizeof(float)), "d_mb1");
    cuda_ok(cudaMalloc(&ws.d_vb1, ws.max_h * sizeof(float)), "d_vb1");
    cuda_ok(cudaMalloc(&ws.d_mw2, nw2_max * sizeof(float)), "d_mw2");
    cuda_ok(cudaMalloc(&ws.d_vw2, nw2_max * sizeof(float)), "d_vw2");
    cuda_ok(cudaMalloc(&ws.d_mb2, max_k * sizeof(float)), "d_mb2");
    cuda_ok(cudaMalloc(&ws.d_vb2, max_k * sizeof(float)), "d_vb2");
    cuda_ok(cudaMalloc(&ws.d_z1, (size_t)ws.max_bs * cfg.hidden * sizeof(float)), "d_z1");
    cuda_ok(cudaMalloc(&ws.d_dh, (size_t)ws.max_bs * cfg.hidden * sizeof(float)), "d_dh");
    cuda_ok(cudaMalloc(&ws.d_log, (size_t)ws.max_bs * max_k * sizeof(float)), "d_log");
    cuda_ok(
        cudaMalloc(&ws.d_y_i, (size_t)n_tr * (n_bin_all > 1 ? n_bin_all : 1) * sizeof(int)),
        "d_y_i"
    );
    cuda_ok(cudaMalloc(&ws.d_y_f, (size_t)n_tr * sizeof(float)), "d_y_f");
    cuda_ok(cudaMalloc(&ws.d_cw, (max_k > NUM_SPECS ? max_k : NUM_SPECS) * sizeof(float)), "d_cw");
    cuda_ok(cudaMalloc(&ws.d_pred, (size_t)n_te * sizeof(float)), "d_pred");

    int *d_tr_idx, *d_te_idx;
    cuda_ok(cudaMalloc(&d_tr_idx, n_tr * sizeof(int)), "d_tr_idx");
    cuda_ok(cudaMalloc(&d_te_idx, n_te * sizeof(int)), "d_te_idx");
    cuda_ok(cudaMemcpy(d_tr_idx, tr_idx, n_tr * sizeof(int), cudaMemcpyHostToDevice), "tr_idx H2D");
    cuda_ok(cudaMemcpy(d_te_idx, te_idx, n_te * sizeof(int), cudaMemcpyHostToDevice), "te_idx H2D");

    float *pred_buf = (float *)malloc((size_t)n_te * max_k * sizeof(float));
    float *col_buf = (float *)malloc((size_t)n_te * sizeof(float));
    assert(pred_buf && col_buf);

    if (!cfg.quiet) {
        fprintf(
            stderr,
            "Loaded %s: N=%u, train=%d (%d eps), test=%d (%d eps), "
            "gpu=%s (%s), batched_bin_lin=%d\n",
            cfg.probe_path, n_all, n_tr, n_ep_tr, n_te, n_ep_te, prop.name,
            ws.use_tf32 ? "TF32" : "FP32", n_bin_all
        );
    }

    for (int rep = 0; rep < NUM_REPS; rep++) {
        int d = load_rep_to_gpu(
            &ws, rep, base, off_raw, off_cat, off_enc, off_rnn, n_all,
            raw_dim, cat_dim, enc_dim, rnn_dim, d_tr_idx, d_te_idx, &cfg
        );
        if (n_bin_all > 0) {
            fit_predict_lin_batch(
                &ws, d, ls, bin_all_idxs, n_bin_all, &cfg,
                cfg.seed * 1000 + rep, pred_buf
            );
            for (int c = 0; c < n_bin_all; c++) {
                int idx = bin_all_idxs[c];
                for (int r = 0; r < n_te; r++) {
                    col_buf[r] = pred_buf[(size_t)r * n_bin_all + c];
                }
                int ha, hp, hb;
                double auc = 0.0, ap = 0.0, ba = 0.0;
                eval_binary(ls[idx].y_te_i, col_buf, ls[idx].n_te, &ha, &auc, &hp, &ap, &hb, &ba);
                store_rep_res(&ls[idx].res[rep], KIND_BIN, 0, ha, auc, hp, ap, hb, ba);
            }
        }
        for (int i = 0; i < NUM_SPECS; i++) {
            if (!ls[i].ok) {
                continue;
            }
            const struct LabelSpec *sp = &LABEL_SPECS[i];
            int rep_seed = cfg.seed * 1000 + sp->idx * 17 + rep;
            if (sp->kind == KIND_REG) {
                fit_predict_ridge(&ws, d, ls[i].y_tr_f, cfg.wd_lin, pred_buf);
                int hr;
                double r2 = 0.0, mae = 0.0;
                eval_reg(ls[i].y_te_f, pred_buf, ls[i].n_te, &hr, &r2, &mae);
                store_rep_res(&ls[i].res[rep], KIND_REG, 0, hr, r2, 1, mae, 0, 0.0);
            } else if (!(sp->kind == KIND_BIN && sp->filt == FILT_ALL)) {
                if (sp->kind == KIND_BIN) {
                    fit_predict_lin_bb(
                        &ws, d, ls[i].n_tr, ls[i].n_te, 1, 0, ls[i].sub_tr,
                        ls[i].sub_te, ls[i].y_tr_i, &ls[i].pos_w, 1.0f,
                        cfg.wd_lin, pred_buf
                    );
                    int ha, hp, hb;
                    double auc = 0.0, ap = 0.0, ba = 0.0;
                    eval_binary(
                        ls[i].y_te_i, pred_buf, ls[i].n_te, &ha, &auc,
                        &hp, &ap, &hb, &ba
                    );
                    store_rep_res(&ls[i].res[rep], KIND_BIN, 0, ha, auc, hp, ap, hb, ba);
                } else {
                    double wsum = 0.0;
                    for (int r = 0; r < ls[i].n_tr; r++) {
                        wsum += ls[i].cls_w[ls[i].y_tr_i[r]];
                    }
                    float inv_ws = wsum > 0.0 ? (float)(1.0 / wsum) : 0.0f;
                    fit_predict_lin_bb(
                        &ws, d, ls[i].n_tr, ls[i].n_te, ls[i].num_cls, 1,
                        ls[i].sub_tr, ls[i].sub_te, ls[i].y_tr_i, ls[i].cls_w,
                        inv_ws, cfg.wd_lin, pred_buf
                    );
                    double mf1 = 0.0, top1 = 0.0, ba = 0.0;
                    eval_mc(
                        ls[i].y_te_i, pred_buf, ls[i].n_te, ls[i].num_cls,
                        &mf1, &top1, &ba
                    );
                    store_rep_res(&ls[i].res[rep], KIND_MC, 0, 1, mf1, 1, top1, 1, ba);
                }
            }
            fit_predict_probe(&ws, d, &ls[i], sp->kind, 1, &cfg, rep_seed + 101, pred_buf);
            if (sp->kind == KIND_BIN) {
                int ha, hp, hb;
                double auc = 0.0, ap = 0.0, ba = 0.0;
                eval_binary(ls[i].y_te_i, pred_buf, ls[i].n_te, &ha, &auc, &hp, &ap, &hb, &ba);
                store_rep_res(&ls[i].res[rep], KIND_BIN, 1, ha, auc, hp, ap, hb, ba);
            } else if (sp->kind == KIND_MC) {
                double mf1 = 0.0, top1 = 0.0, ba = 0.0;
                eval_mc(ls[i].y_te_i, pred_buf, ls[i].n_te, ls[i].num_cls, &mf1, &top1, &ba);
                store_rep_res(&ls[i].res[rep], KIND_MC, 1, 1, mf1, 1, top1, 1, ba);
            } else {
                int hr;
                double r2 = 0.0, mae = 0.0;
                eval_reg(ls[i].y_te_f, pred_buf, ls[i].n_te, &hr, &r2, &mae);
                store_rep_res(&ls[i].res[rep], KIND_REG, 1, hr, r2, 1, mae, 0, 0.0);
            }
        }
    }
    cuda_ok(cudaGetLastError(), "final kernel check");
    cuda_ok(cudaDeviceSynchronize(), "final sync");

    int counts[6] = {0, 0, 0, 0, 0, 0};
    int has_ctrl = 0, ctrl_ok = 1, has_hid = 0, hid_blind = 1;
    for (int i = 0; i < NUM_SPECS; i++) {
        if (!ls[i].active) {
            continue;
        }
        ls[i].verdict = compute_verdict(&LABEL_SPECS[i], &ls[i]);
        if (strcmp(ls[i].verdict, "VISIBLE") == 0) {
            counts[0]++;
        } else if (strcmp(ls[i].verdict, "ENC-BOTTLENECK") == 0) {
            counts[1]++;
        } else if (strcmp(ls[i].verdict, "RNN-RECOVERED") == 0) {
            counts[2]++;
        } else if (strcmp(ls[i].verdict, "ENV-BLIND") == 0) {
            counts[3]++;
        } else if (strcmp(ls[i].verdict, "CONTROL") == 0) {
            counts[4]++;
        } else {
            counts[5]++;
        }
        if (ls[i].ok && LABEL_SPECS[i].is_control) {
            has_ctrl = 1;
            if (!ls[i].res[0].has_best || !ls[i].res[2].has_best
                || ls[i].res[0].best < 0.75 || ls[i].res[2].best < 0.75) {
                ctrl_ok = 0;
            }
        }
        if (ls[i].ok && LABEL_SPECS[i].is_hidden_ctrl) {
            has_hid = 1;
            if (strcmp(ls[i].verdict, "ENV-BLIND") != 0) {
                hid_blind = 0;
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    print_table(
        &cfg, hdr, raw_feat_dim, n_ep_tr, n_ep_te, n_tr, n_te, ls,
        ws.use_tf32, elapsed, counts, has_ctrl, ctrl_ok, has_hid, hid_blind
    );
    if (cfg.out_json[0]) {
        write_json(
            &cfg, hdr, raw_feat_dim, c_off_eff, ws.use_tf32, n_ep_tr, n_ep_te,
            tr_ep_min, tr_ep_max, te_ep_min, te_ep_max, n_tr, n_te, ls,
            elapsed, counts, has_ctrl, ctrl_ok, has_hid, hid_blind
        );
    }

    cublasDestroy(ws.cublas);
    munmap((void *)base, fsize);
    return 0;
}
