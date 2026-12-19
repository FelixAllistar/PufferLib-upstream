// NetHack V6-min. The crop uses terrain classes, while inventory, spell,
// monster and item representations share a factorized glyph embedding.
// All scatter and bias reductions accumulate in fixed point.

__global__ void nh_bias_relu_kernel(
    precision_t* __restrict__ data, const precision_t* __restrict__ bias, int total, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    data[idx] = from_float(fmaxf(0.0f, to_float(data[idx]) + to_float(bias[idx % dim])));
}

__global__ void nh_bias_kernel(
    precision_t* __restrict__ data, const precision_t* __restrict__ bias, int total, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    data[idx] = from_float(to_float(data[idx]) + to_float(bias[idx % dim]));
}

static void nh_linear(Prec* x, Prec* w, Prec* out, Prec bias, cudaStream_t stream) {
    puf_mm(x, w, out, stream);
    int n = numel(out->shape);
    int dim = out->shape[ndim(out->shape) - 1];
    nh_bias_relu_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(out->data, bias.data, n, dim);
}

static const int NH_MAPW = 79, NH_MAPH = 21;
static const int NH_MGRID = NH_MAPW * NH_MAPH;
static const int NH_GLYPH_VOCAB = 5977; // MAX_GLYPH + 1 (NetHack 3.6.6)
static const int NH_PAD_GLYPH = NH_GLYPH_VOCAB - 1; // NO_GLYPH: off-map crop cells
static const int NH_EMBED_DIM = 32;
static const int NH_CROP = 9, NH_CHALF = 4; // NETHACK_CROP, egocentric
static const int NH_CGRID = NH_CROP * NH_CROP;
static const int NH_LOCC_DIM = 8;
static const int NH_LOCC_CLASSES = 9; // wall floor door hazard mon item stone other offmap
static const int NH_LOC_IN = NH_CGRID * NH_LOCC_DIM;
static const int NH_LOC_HID = 256;
static const int NH_LOC_H1 = 256; // hidden width; loc_w is (NH_LOC_H1, NH_LOC_IN)
// NH_TERR: landmark table (12x4) + sector radar (8x4x17) -> MLP (terrain lab)
static const int NH_TERRF = 12 * 4 + 8 * 4 * 17; // 592 features
static const int NH_TERR_H1 = 256;
static const int NH_GLB_HID = 128;
static const int NH_BL_RAW = 27; // NLE_BLSTATS_SIZE
static const int NH_BL_HUNGER = 21, NH_BL_CONDITION = 25;
static const int NH_BL_HP = 10, NH_BL_ENE = 14; // hp/hpmax at 10/11, ene/enemax at 14/15
static const int NH_ACTIONS = 26; // NETHACK_NUM_ACTIONS
static const int NH_OCLASSES = 18; // MAXOCLASSES
static const int NH_EXTRA_SHOP = 2 + NH_OCLASSES; // extra[] index of the shop pair
static const int NH_SPELL_SLOTS = 8; // NETHACK_SPELL_SLOTS
static const int NH_EX_ROLEOH = 2 + NH_OCLASSES + 2 + 1 + 4 * NH_SPELL_SLOTS + 2;
static const int NH_EX_RAW = NETHACK_EXTRA_INTS;
// blstats feature map (cumulative offsets; each block documented at its
// kernel branch). hp/ene fracs are the danger ratios the linear bl_w can't
// synthesize from separate cur/max scalars; dnum is one-hot because dungeon
// branch is nominal, not ordinal.
static const int NH_F_HUNGER = 25; // 7-way one-hot
static const int NH_F_COND = NH_F_HUNGER + 7; // 13 condition bits
static const int NH_F_PREV = NH_F_COND + 13; // prev-action one-hot
static const int NH_F_INV = NH_F_PREV + NH_ACTIONS; // inv class counts
static const int NH_F_FRAC = NH_F_INV + NH_OCLASSES; // hp_frac, ene_frac
static const int NH_F_DNUM = NH_F_FRAC + 2; // 8-way one-hot
static const int NH_F_ENGR = NH_F_DNUM + 8; // engraving bits
static const int NH_F_SHOP = NH_F_ENGR + 2; // in-shop, affordability
// spell scalar feature: known count only — per-slot content rides the
// spell-key path (v3 pointer), not the blstats block
static const int NH_F_SPELL = NH_F_SHOP + 2;
// encumbrance ratio (softsign around the wall) + carry capacity /1000
static const int NH_F_WEIGHT = NH_F_SPELL + 1;
static const int NH_F_ROLE = NH_F_WEIGHT + 2; // 13 role + 5 race + 2 gender
static const int NH_F_INTRINS = NH_F_ROLE + 20; // 8 intrinsic bits
static const int NH_BL_FEAT = NH_F_INTRINS + 8;
static const int NH_EX_INTRINS = NH_EX_ROLEOH + 20;
static const int NH_BL_DNUM = 23;
static const int NH_BL_HID = 64;
static const int NH_INV = 55; // NETHACK_INV_SLOTS
static const int NH_INV_HID = 16;
static const int NH_INV_FLAT = NH_INV * NH_INV_HID;
// Trigram message branch: char-trigram bag over the raw topline. Each trigram
// hashes into NH_MSG_VOCAB buckets, its NH_MSG_HID-dim embed row summed, then
// scaled by 1/sqrt(count+1) (normalized bag / EmbeddingBag sum). The summary
// is concatenated raw (signed, no relu) like the blstats raw features.
static const int NH_MSG_LEN = 128; // raw topline chars in obs tail
#ifdef NH_MSG_V4096
static const int NH_MSG_VOCAB = 4096; // pretrained-code arms (4096x128 tables)
static const int NH_MSG_LOG2V = 12;
#else
static const int NH_MSG_VOCAB = 1024;
static const int NH_MSG_LOG2V = 10; // log2(NH_MSG_VOCAB)
#endif
#if defined(NH_MSG128)
static const int NH_MSG_HID = 128; // pretrained-code arms
#else
static const int NH_MSG_HID = 256;
#endif
static const int NH_MSG_CONCAT_OFF = NH_LOC_HID + NH_GLB_HID + NH_BL_HID + NH_BL_FEAT;
static const int NH_SPKEY = NH_INV_HID; // 16, shared key width
static const int NH_SPIN = NH_EMBED_DIM + 4; // 36 key inputs/slot
static const int NH_MV = 64;
static const int NH_SPM = NH_MV;
static const int NH_SPELL_SLICE = 2 * NH_SPM + 4;
static const int NH_SPELL_CONCAT_OFF = NH_MSG_CONCAT_OFF + NH_MSG_HID;
// identity embeddings: explicit role/race/gend/align tables in a direct concat channel
static const int NH_IDE_ROLE = 16, NH_IDE_RACE = 8;
static const int NH_IDE_GEND = 8, NH_IDE_ALGN = 8;
static const int NH_IDE_DIM = NH_IDE_ROLE + NH_IDE_RACE + NH_IDE_GEND + NH_IDE_ALGN;
static const int NH_IDE_CONCAT_OFF = NH_SPELL_CONCAT_OFF + NH_SPELL_SLICE;
static const int NH_V3_MONF = NETHACK_V3_MONF;
static const int NH_BODY_OFF = 1144, NH_OBJ_LO = 1906;
static const int NH_ITBL = NH_GLYPH_VOCAB; // inv/discovery table rows
static const int NH_LABK = NETHACK_V3_K;
static const int NH_LAB_IN = 48;
static const int NH_BL_OFF = 2 * NH_MGRID; // blstats offset, obs elements
static const int NH_INV_OFF = NH_BL_OFF + (NH_BL_RAW + NH_EX_RAW) * 4;
// obs v4: per-slot identification-gated state, 8 int8 fields per slot
// [buc, spe(-128=unknown), quan, ero1, ero2, flags, typeknown, rsvd],
// expanded to NH_SFEAT features feeding the slot MLP beside the embed
static const int NH_INVST_OFF = NH_INV_OFF + NH_INV * 2;
static const int NH_ST_RAW = 8; // NLE_INV_STATE_FIELDS
static const int NH_SFEAT = 24; // buc4 + known+spe + quan + ero2 + flags7 + tk + armcat7
// discovered-type glyphs: true otyp glyph once dknown && oc_name_known, else pad
static const int NH_INVTRUE_OFF = NH_INVST_OFF + NH_INV * NH_ST_RAW;
static const int NH_PWORN_DIM = NH_INV_HID; // 16-d worn content mean
#ifndef NH_NO_APANEL
// accessory panel: 4 single-occupant slots [amulet | ring A | ring B | eyewear],
// each an exact [r16|sfeat24] copy of the worn slot (zeros when bare); rings in
// inventory order. otyps (onames.h, NetHack 3.6.6): rings 150-177, amulets
// 178-188, lenses/blindfold/towel 207-209. Worn bit = owornmask & W_ACCESSORY.
static const int NH_PACC_DIM = 4 * (NH_INV_HID + NH_SFEAT); // 160
#else
static const int NH_PACC_DIM = 0;
#endif
static const int NH_PASS_DIM = 40 + 40 + NH_PWORN_DIM + NH_PACC_DIM;
// V6-min: statistics + lookups everywhere. Inventory: r16 -> MLP 64->64 ->
// sum|max + pass-throughs (wielded/quivered [r|sfeat], worn-mean). Streams:
// tok48 -> rep16 -> MLP 64->64 -> sum|max + token-0 gate (+underfoot for items).
// No encoder attention anywhere; decoder pointers unchanged.
static const int NH_MINV_DIM = 2 * NH_MV + NH_PASS_DIM;
static const int NH_MINV_OFF = NH_IDE_CONCAT_OFF + NH_IDE_DIM;
static const int NH_MLM_DIM = 2 * NH_MV + NH_INV_HID;            // 144
static const int NH_MLM_OFF = NH_MINV_OFF + NH_MINV_DIM;
static const int NH_MLI_DIM = 2 * NH_MV + 2 * NH_INV_HID;        // 160
static const int NH_MLI_OFF = NH_MLM_OFF + NH_MLM_DIM;
static const int NH_CONCAT = NH_MLI_OFF + NH_MLI_DIM;

static const int NH_OBS_SIZE = NETHACK_OBS_SIZE;
static const int NH_MSG_OFF = NETHACK_OFF_MSG;
static const int NH_TOKM_OFF = NETHACK_OFF_TOKM;
static const int NH_TOKI_OFF = NETHACK_OFF_TOKI;

// Residual factorized glyph embedding: E_eff = E_res + E_kind[kind(g)] +
// E_sub[sub(g)]. The (kind, sub) mapping is generated from the engine's own
// display.h macros; sub shares one row per monster SPECIES across the seven
// monster-derived kinds (mon/pet/detect/corpse/ridden/swallow/statue), so
// rare forms inherit what common forms learn. Zero-init factors make the
// initial function identical to the unfactorized baseline.
#define NH_GM_QUAL static __device__ const
#include "glyph_map.h"
#undef NH_GM_QUAL

// armor slot per otyp (ARM_SUIT=0..ARM_SHIRT=6, -1 not armor), device copy of
// nh_obj_armcat in ocean/nethack/netlib.h (NetHack 3.6.6)
static __device__ const signed char nh_obj_armcat_dev[NH_NUM_OBJECTS] = {
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,2,2,2,2,2,2,2,2,2,
  2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,6,6,5,5,5,
  5,5,5,5,5,5,5,5,5,1,1,1,1,1,1,1,3,3,3,3,
  4,4,4,4,4,4,4,4,4,4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
};
static_assert(NH_GM_VOCAB == 5977, "glyph map vocab mismatch");
static const int NH_NKIND = NH_GM_NKIND;
static const int NH_NSUB = NH_GM_NSUB;

// 2^24 fixed-point gradient accumulators: integer atomics are associative, so
// scatter/bias sums are bit-identical run to run (float atomicAdd ordering is
// not). Quantization (6e-8) is below fp32 accumulation error at these counts.
static const float NH_FXP = 16777216.0f;
__device__ __forceinline__ void nh_fxp_atomic_add(long long* addr, float v) {
    atomicAdd((unsigned long long*)addr, (unsigned long long)(long long)__float2ll_rn(v * NH_FXP));
}

__device__ __forceinline__ float nh_fxp_to_float(long long v) {
    return (float)((double)v * (1.0 / 16777216.0));
}

static precision_t* nh_msg_w0_dev = NULL; // NH_MSG_FROZEN: pristine trigram table
__global__ void nh_fxp_to_precision_kernel(
    precision_t* __restrict__ dst, const long long* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = from_float(nh_fxp_to_float(src[idx]));
}

// Per-blstat normalization: log1p fields get log1p(max(v,0))*scale, the rest
// v*scale. Hunger (21) and condition (25) are expanded, not scaled.
__constant__ float NH_BL_SCALE[NH_BL_RAW] = {
    1.f/79, 1.f/21, // x, y
    1.f/25, 1.f/125, 1.f/25, 1.f/25, 1.f/25, 1.f/25, 1.f/25,  // str25 str125 dex con int wis cha
    0.1f, // score (log)
    1.f/200, 1.f/200, 1.f/50, // hp, hpmax, depth
    0.1f, // gold (log)
    1.f/100, 1.f/100, 1.f/10, 1.f/10, 1.f/30, // ene, enemax, ac, hd, xp level
    0.1f, 0.1f, // exp points, time (log)
    0.f, // hunger (expanded)
    1.f/4, 0.f, 1.f/50, // cap, dnum (one-hot), dlevel
    0.f, // condition (expanded)
    1.f, // align
};
__constant__ int NH_BL_ISLOG[NH_BL_RAW] = {
    0,0,0,0,0,0,0,0,0, 1, 0,0,0, 1, 0,0,0,0,0, 1,1, 0, 0,0,0, 0, 0,
};

// kernels

__device__ __forceinline__ int nh_bl_read_i32(const precision_t* p) {
    return (int)((unsigned int)(int)to_float(p[0])
               | ((unsigned int)(int)to_float(p[1]) << 8)
               | ((unsigned int)(int)to_float(p[2]) << 16)
               | ((unsigned int)(int)to_float(p[3]) << 24));
}

// v5 semantic-class LUTs (host-built once at create, before graph capture)
// (dx,dy) -> sector*4+band, dx in [-78,78], dy in [-20,20]; built on device
// with the exact atan2f expression of the original featurizer (ULP-identical).
static unsigned char* nh_secband_lut_dev = NULL;
__global__ void nh_secband_init_kernel(unsigned char* lut) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 157 * 41) return;
    int dy = idx / 157 - 20, dx = idx % 157 - 78;
    int ady = dy < 0 ? -dy : dy, adx = dx < 0 ? -dx : dx;
    int cheb = adx > ady ? adx : ady;
    float a = atan2f((float)dy, (float)dx) + 3.14159265358979f;
    int sct = ((int)(a / 0.78539816339745f)) & 7;
    int band = cheb < 3 ? 0 : cheb < 7 ? 1 : cheb < 15 ? 2 : 3;
    lut[idx] = (unsigned char)(sct * 4 + band);
}

static unsigned char* nh_locc_lut_dev = NULL;  // glyph -> 9-class local id
static unsigned char* nh_terrc_lut_dev = NULL; // glyph -> 17-class terrain id
static void nh_v5_luts_init(void) {
    if (nh_locc_lut_dev) return;
    unsigned char* loc = (unsigned char*)malloc(NH_GLYPH_VOCAB);
    unsigned char* ter = (unsigned char*)malloc(NH_GLYPH_VOCAB);
    for (int g = 0; g < NH_GLYPH_VOCAB; g++) {
        int ci = (g >= 2359 && g < 2359 + 96) ? g - 2359 : -1;
        unsigned char lc = 7; // other
        if ((ci >= 1 && ci <= 11) || ci == 17 || ci == 18) lc = 0;      // wall/bars/tree
        else if (ci >= 19 && ci <= 22) lc = 1;                          // floor/corridor
        else if (ci >= 12 && ci <= 16) lc = 2;                          // door
        else if (ci == 32 || ci == 34 || ci == 41
                 || (ci >= 42 && ci <= 64)) lc = 3;                     // hazard terrain
        else if (g >= 0 && g < 1144) lc = 4;                            // monster
        else if ((g >= 1906 && g < 2359) || (g >= 1144 && g < 1525)) lc = 5; // item
        else if (ci == 0) lc = 6;                                       // unexplored
        if (g == NH_PAD_GLYPH) lc = 8;                                  // off-map
        loc[g] = lc;
        unsigned char tc = 255; // not counted
        if (ci == 23 || ci == 25) tc = 0;                               // upstairs
        else if (ci == 24 || ci == 26) tc = 1;                          // downstairs
        else if (ci == 27) tc = 2;                                      // altar
        else if (ci == 31) tc = 3;                                      // fountain
        else if (ci == 30) tc = 4;                                      // sink
        else if (ci == 29) tc = 5;                                      // throne
        else if (ci >= 12 && ci <= 14) tc = 6;                          // open door
        else if (ci == 15 || ci == 16) tc = 7;                          // closed door
        else if (ci >= 42 && ci <= 64) tc = 8;                          // trap
        else if (ci == 28) tc = 9;                                      // grave
        else if (ci >= 1 && ci <= 11) tc = 10;                          // wall
        else if (ci == 17 || ci == 18) tc = 11;                         // bars/tree
        else if (ci == 0) tc = 12;                                      // stone
        else if (ci >= 19 && ci <= 22) tc = 13;                         // floor
        else if ((g >= 1906 && g < 2359) || (g >= 1144 && g < 1525)) tc = 14; // item
        else if (g >= 0 && g < 1144) tc = (g % 381 == 267) ? 16 : 15;   // shk / monster
        ter[g] = tc;
    }
    cudaMalloc(&nh_locc_lut_dev, NH_GLYPH_VOCAB);
    cudaMalloc(&nh_terrc_lut_dev, NH_GLYPH_VOCAB);
    cudaMalloc(&nh_secband_lut_dev, 157 * 41);
    nh_secband_init_kernel<<<grid_size(157 * 41), BLOCK_SIZE>>>(nh_secband_lut_dev);
    cudaMemcpy(nh_locc_lut_dev, loc, NH_GLYPH_VOCAB, cudaMemcpyHostToDevice);
    cudaMemcpy(nh_terrc_lut_dev, ter, NH_GLYPH_VOCAB, cudaMemcpyHostToDevice);
    free(loc); free(ter);
}

static unsigned char* nh_haz_lut_dev = NULL; // species -> hazard bits
static void nh_haz_lut_init(void) {
    if (nh_haz_lut_dev) return;
    cudaMalloc(&nh_haz_lut_dev, NH_MONS_STATIC_N);
    cudaMemcpy(nh_haz_lut_dev, NH_MON_HAZ, NH_MONS_STATIC_N, cudaMemcpyHostToDevice);
}

// semantic crop gather: crop glyph ids -> class -> tiny class embedding.
// Hero cell (crop center) is class 7 (mirrors croplab).
__global__ void nh_loc3_gather_kernel(precision_t* __restrict__ x,
    const precision_t* __restrict__ locc_w, const float* __restrict__ crop_glyph,
    const unsigned char* __restrict__ lut, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_LOC_IN) return;
    int b = t / NH_LOC_IN, j = t % NH_LOC_IN;
    int p = j / NH_LOCC_DIM, d = j % NH_LOCC_DIM;
    int g = (int)crop_glyph[(int64_t)b * NH_CGRID + p];
    int cls = p == (NH_CGRID / 2) ? 7 : (int)lut[g];
    x[t] = locc_w[cls * NH_LOCC_DIM + d];
}

// Reduce eight tiles per block. Quantize before summing, including negative deltas.
__global__ void nh_loc3_scatter_kernel(long long* acc, const precision_t* dx,
    const float* crop_glyph, const unsigned char* lut, int B) {
    __shared__ long long sums[NH_LOCC_CLASSES * NH_LOCC_DIM];
    int i = threadIdx.x;
    int size = NH_LOCC_CLASSES * NH_LOCC_DIM;
    if (i < size) {
        sums[i] = 0;
    }
    __syncthreads();
    int start = blockIdx.x * blockDim.x + i;
    for (int t = start; t < B * NH_LOC_IN; t += gridDim.x * blockDim.x) {
        float v = to_float(dx[t]);
        if (v != 0.0f) {
            int cell = t / NH_LOCC_DIM;
            int cls = cell % NH_CGRID == NH_CGRID / 2 ? 7 : lut[(int)crop_glyph[cell]];
            nh_fxp_atomic_add(&sums[cls * NH_LOCC_DIM + t % NH_LOCC_DIM], v);
        }
    }
    __syncthreads();
    if (i < size && sums[i]) {
        atomicAdd((unsigned long long*)&acc[i], (unsigned long long)sums[i]);
    }
}

__device__ int nh_glyph(const precision_t* row, int cell) {
    int g = (int)to_float(row[2 * cell]) | ((int)to_float(row[2 * cell + 1]) << 8);
    return max(0, min(g, NH_PAD_GLYPH));
}

// terrain featurize (forward-only; features carry no gradients): landmark
// table (12x[seen,dx/78,dy/20,min(d,30)/30]) + sector radar (8x4x17,
// log1p(c)/log1p(1660)). Mirrors terrlab2 exactly: bands digitize([3,7,15]),
// hero cell counts as floor, all 17 classes counted incl. landmarks.
__global__ void nh_terr_feat_kernel(precision_t* __restrict__ tf,
    const precision_t* __restrict__ obs,
    const unsigned char* __restrict__ lut, const unsigned char* __restrict__ sblut,
    int B) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ int sec[8 * 4 * 17];
    __shared__ unsigned int lmkey[12]; // (cheb << 11) | cell: min == serial first-hit
    for (int i = threadIdx.x; i < 8 * 4 * 17; i += blockDim.x) sec[i] = 0;
    if (threadIdx.x < 12) lmkey[threadIdx.x] = 0xFFFFFFFFu;
    __syncthreads();
    const precision_t* bl = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF;
    int hx = nh_bl_read_i32(bl), hy = nh_bl_read_i32(bl + 4);
    int hcell = hy * NH_MAPW + hx;
    for (int cell = threadIdx.x; cell < NH_MGRID; cell += blockDim.x) {
        int g = nh_glyph(bl - NH_BL_OFF, cell);
        int tc = cell == hcell ? 13 : (int)lut[g];
        if (tc == 255) continue;
        int dy = cell / NH_MAPW - hy, dx = cell % NH_MAPW - hx;
        if (tc < 12) {
            int ady = dy < 0 ? -dy : dy, adx = dx < 0 ? -dx : dx;
            int cheb = adx > ady ? adx : ady;
            atomicMin(&lmkey[tc], ((unsigned int)cheb << 11) | (unsigned int)cell);
        }
        atomicAdd(&sec[(int)sblut[(dy + 20) * 157 + (dx + 78)] * 17 + tc], 1);
    }
    __syncthreads();
    precision_t* o = tf + (int64_t)b * NH_TERRF;
    if (threadIdx.x < 12) {
        int t = threadIdx.x;
        unsigned int key = lmkey[t];
        if (key == 0xFFFFFFFFu) {
            o[t * 4 + 0] = from_float(0.0f); o[t * 4 + 1] = from_float(0.0f);
            o[t * 4 + 2] = from_float(0.0f); o[t * 4 + 3] = from_float(0.0f);
        } else {
            int cell = (int)(key & 2047u);
            int cheb = (int)(key >> 11);
            int dy = cell / NH_MAPW - hy, dx = cell % NH_MAPW - hx;
            o[t * 4 + 0] = from_float(1.0f);
            o[t * 4 + 1] = from_float((float)dx * (1.0f / 78.0f));
            o[t * 4 + 2] = from_float((float)dy * (1.0f / 20.0f));
            o[t * 4 + 3] = from_float((float)(cheb < 30 ? cheb : 30) * (1.0f / 30.0f));
        }
    }
    float inv_log = 1.0f / logf(1660.0f);
    for (int i = threadIdx.x; i < 8 * 4 * 17; i += blockDim.x)
        o[48 + i] = from_float(log1pf((float)sec[i]) * inv_log);
}

// token builder: 48-dim = [e_eff(glyph) 32 | dx dy cheb rank | type flags |
// diff speed | pad]. gid stores the mapped GLYPH id (shared embed table).
__global__ void nh_lab_tok_kernel(precision_t* __restrict__ tok, float* __restrict__ gid,
    const precision_t* __restrict__ obs, const precision_t* __restrict__ e_eff,
    const unsigned char* __restrict__ haz, int list_off, int is_mon, int B) {
    // thread per (b, token, out dim): pure independent writes -> bit-identical
    // to the serial per-token version by construction.
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_LABK * NH_LAB_IN) return;
    int d = t % NH_LAB_IN;
    int bk = t / NH_LAB_IN;
    int k = bk % NH_LABK;
    const precision_t* e = obs + (int64_t)(bk / NH_LABK) * NH_OBS_SIZE + list_off + k * NH_V3_MONF;
    int row = (int)to_float(e[0]) | ((int)to_float(e[1]) << 8);
    int g = row <= 0 ? -1
          : is_mon ? row - 1
          : (row < 454 ? NH_OBJ_LO + row - 1 : NH_BODY_OFF + row - 454);
    if (d == 0) gid[bk] = (float)g;
    precision_t* o = tok + (int64_t)bk * NH_LAB_IN;
    if (d < NH_EMBED_DIM) {
        o[d] = g >= 0 ? e_eff[(int64_t)g * NH_EMBED_DIM + d] : from_float(0.0f);
        return;
    }
    if (d >= 46) { o[d] = from_float(0.0f); return; }
    int dx = (int)to_float(e[2]); if (dx >= 128) dx -= 256;
    int dy = (int)to_float(e[3]); if (dy >= 128) dy -= 256;
    int f4 = (int)to_float(e[4]), f5 = (int)to_float(e[5]), f6 = (int)to_float(e[6]);
    int cheb = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
    float v = 0.0f;
    switch (d) {
    case 32: v = g >= 0 ? fmaxf(fminf((float)dx * (1.0f / 40.0f), 1.0f), -1.0f) : 0.0f; break;
    case 33: v = g >= 0 ? fmaxf(fminf((float)dy * (1.0f / 11.0f), 1.0f), -1.0f) : 0.0f; break;
    case 34: v = g >= 0 ? fminf((float)cheb, 15.0f) * (1.0f / 15.0f) : 0.0f; break;
    case 35: v = g >= 0 ? (float)k * (1.0f / 15.0f) : 0.0f; break;
    case 36: v = is_mon ? (g >= 0 && (f4 & 1) ? 1.0f : 0.0f)
                        : (g >= 0 && (f5 & 1) ? 1.0f : 0.0f); break;
    case 37: v = is_mon ? (g >= 0 && (f4 & 8) ? 1.0f : 0.0f)
                        : (g >= 0 && (f5 & 2) ? 1.0f : 0.0f); break;
    case 38: v = is_mon && g >= 0 && (f4 & 4) ? 1.0f : 0.0f; break;
    case 39: v = is_mon && g >= 0 && cheb <= 1 ? 1.0f : 0.0f; break;
    case 40: v = is_mon && g >= 0 ? fminf((float)f5 * 0.04f, 1.0f) : 0.0f; break;
    case 41: v = is_mon && g >= 0 ? fminf((float)f6 * (1.0f / 24.0f), 1.0f) : 0.0f; break;
    case 42: case 43: case 44: case 45: {
        int hb = is_mon && row > 0 && haz != NULL ? (int)haz[(row - 1) % 381] : 0;
        v = (hb & (1 << (d - 42))) ? 1.0f : 0.0f; break;
    }
    }
    o[d] = from_float(v);
}

// embed-table scatter for a stream's dtok buffer (first 32 dims only)
__global__ void nh_lab_dE_scatter_kernel(long long* __restrict__ dE_i,
    const precision_t* __restrict__ dtok, const float* __restrict__ gid, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_LABK * NH_EMBED_DIM) return;
    int bk = t / NH_EMBED_DIM, d = t % NH_EMBED_DIM;
    int g = (int)gid[bk];
    if (g < 0) return;
    float v = to_float(dtok[(int64_t)bk * NH_LAB_IN + d]);
    if (v != 0.0f) nh_fxp_atomic_add(&dE_i[(int64_t)g * NH_EMBED_DIM + d], v);
}

// Egocentric crop glyph ids: window centered on the hero (blstats x,y),
// off-map cells get the pad glyph.
__global__ void nh_crop_kernel(
    float* __restrict__ crop,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_CGRID) return;
    int b = t / NH_CGRID, p = t % NH_CGRID;
    const precision_t* bl = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF;
    int r = nh_bl_read_i32(bl + 4) - NH_CHALF + p / NH_CROP; // blstats[1] = y
    int c = nh_bl_read_i32(bl)     - NH_CHALF + p % NH_CROP; // blstats[0] = x
    crop[t] = (r < 0 || r >= NH_MAPH || c < 0 || c >= NH_MAPW)
        ? (float)NH_PAD_GLYPH : nh_glyph(bl - NH_BL_OFF, r * NH_MAPW + c);
}

// E_eff materialization: residual factorization over the observed glyph id.
// The observed id is post-shuffle (appearance space), so (kind, sub) cannot
// re-leak identities the shuffle hid.
__global__ void nh_eff_embed_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ E, const precision_t* __restrict__ K,
    const precision_t* __restrict__ S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_GLYPH_VOCAB * NH_EMBED_DIM) return;
    int g = i / NH_EMBED_DIM, d = i % NH_EMBED_DIM;
    out[i] = from_float(to_float(E[i])
        + to_float(K[nh_glyph_kind[g] * NH_EMBED_DIM + d])
        + to_float(S[nh_glyph_sub[g] * NH_EMBED_DIM + d]));
}

// Factor grads: dE_eff/dE_res is identity (embed_wgrad IS dE_res); the factor
// rows are deterministic per-row serial sums over the generated CSR lists,
// launched after every dE_eff contribution has landed.
__global__ void nh_ekind_grad_kernel(precision_t* __restrict__ dK,
    const precision_t* __restrict__ dE) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_NKIND * NH_EMBED_DIM) return;
    int r = i / NH_EMBED_DIM, d = i % NH_EMBED_DIM;
    float acc = 0.0f;
    for (int j = nh_kind_csr_off[r]; j < nh_kind_csr_off[r + 1]; j++)
        acc += to_float(dE[(int64_t)nh_kind_csr_glyph[j] * NH_EMBED_DIM + d]);
    dK[i] = from_float(acc);
}

__global__ void nh_esub_grad_kernel(precision_t* __restrict__ dS,
    const precision_t* __restrict__ dE) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_NSUB * NH_EMBED_DIM) return;
    int r = i / NH_EMBED_DIM, d = i % NH_EMBED_DIM;
    float acc = 0.0f;
    for (int j = nh_sub_csr_off[r]; j < nh_sub_csr_off[r + 1]; j++)
        acc += to_float(dE[(int64_t)nh_sub_csr_glyph[j] * NH_EMBED_DIM + d]);
    dS[i] = from_float(acc);
}

// sum+max over n entities, thread per (b, value dim). vid: pad value semantics
// padv >= 0 -> invalid when id == padv (inventory); padv < 0 -> invalid when id < 0 (gid).

__global__ void nh_min_summax_kernel(precision_t* __restrict__ concat,
    float* __restrict__ amax, const precision_t* __restrict__ v,
    const float* __restrict__ vid, float eps, int n, int padv, int off, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_MV) return;
    int b = t / NH_MV, d = t % NH_MV;
    float sm = 0.0f, mx = -1e30f;
    int bm = -1;
    for (int k = 0; k < n; k++) {
        float id = vid[(int64_t)b * n + k];
        int bad = padv >= 0 ? ((int)id == padv) : (id < 0.0f);
        if (bad) continue;
        float vv = to_float(v[((int64_t)b * n + k) * NH_MV + d]);
        sm += vv;
        if (vv > mx) { mx = vv; bm = k; }
    }
    amax[t] = (float)bm;
    precision_t* dst = concat + (int64_t)b * NH_CONCAT + off;
    dst[d] = from_float(sm * eps);
    dst[NH_MV + d] = from_float(bm >= 0 ? mx : 0.0f);
}

// dv = broadcast(sum grad) + scatter(max grad); thread per (b, entity, dim).
__global__ void nh_min_dv_kernel(precision_t* __restrict__ dv,
    const precision_t* __restrict__ grad_concat, const float* __restrict__ amax,
    const float* __restrict__ vid, float eps, int n, int padv, int off, int B) {
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (int64_t)B * n * NH_MV) return;
    int d = t % NH_MV;
    int k = (t / NH_MV) % n;
    int b = t / ((int64_t)n * NH_MV);
    float id = vid[(int64_t)b * n + k];
    int bad = padv >= 0 ? ((int)id == padv) : (id < 0.0f);
    const precision_t* gc = grad_concat + (int64_t)b * NH_CONCAT + off;
    float g = 0.0f;
    if (!bad) {
        g = eps * to_float(gc[d]);
        if ((int)amax[(int64_t)b * NH_MV + d] == k) g += to_float(gc[NH_MV + d]);
    }
    dv[t] = from_float(g);
}

// stream gates fwd: token-0 rep (both streams) + underfoot sum (items).
__global__ void nh_min_sgate_kernel(precision_t* __restrict__ concat,
    const precision_t* __restrict__ rp, const precision_t* __restrict__ tok,
    const float* __restrict__ gid, int underfoot, int off, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV_HID) return;
    int b = t / NH_INV_HID, d = t % NH_INV_HID;
    precision_t* dst = concat + (int64_t)b * NH_CONCAT + off;
    float g0 = gid[(int64_t)b * NH_LABK] >= 0.0f
        ? to_float(rp[((int64_t)b * NH_LABK) * NH_INV_HID + d]) : 0.0f;
    dst[d] = from_float(g0);
    if (underfoot) {
        float uf = 0.0f;
        for (int k = 0; k < NH_LABK; k++) {
            if (gid[(int64_t)b * NH_LABK + k] < 0.0f) continue;
            if (to_float(tok[((int64_t)b * NH_LABK + k) * NH_LAB_IN + 36]) > 0.5f)
                uf += to_float(rp[((int64_t)b * NH_LABK + k) * NH_INV_HID + d]);
        }
        dst[NH_INV_HID + d] = from_float(uf);
    }
}

// stream gates bwd: adds into drp (after its first write).
__global__ void nh_min_sgate_bwd_kernel(precision_t* __restrict__ drp,
    const precision_t* __restrict__ grad_concat, const precision_t* __restrict__ tok,
    const float* __restrict__ gid, int underfoot, int off, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV_HID) return;
    int b = t / NH_INV_HID, d = t % NH_INV_HID;
    const precision_t* gc = grad_concat + (int64_t)b * NH_CONCAT + off;
    if (gid[(int64_t)b * NH_LABK] >= 0.0f) {
        precision_t* dr = drp + ((int64_t)b * NH_LABK) * NH_INV_HID + d;
        *dr = from_float(to_float(*dr) + to_float(gc[d]));
    }
    if (underfoot) {
        for (int k = 0; k < NH_LABK; k++) {
            if (gid[(int64_t)b * NH_LABK + k] < 0.0f) continue;
            if (to_float(tok[((int64_t)b * NH_LABK + k) * NH_LAB_IN + 36]) > 0.5f) {
                precision_t* dr = drp + ((int64_t)b * NH_LABK + k) * NH_INV_HID + d;
                *dr = from_float(to_float(*dr) + to_float(gc[NH_INV_HID + d]));
            }
        }
    }
}

// Preserve slot order for BF16 accumulation of the worn profile.
#ifndef NH_NO_APANEL
// accessory slot of inventory slot k: 0 amulet, 1/2 worn rings by slot order,
// 3 eyewear; -1 otherwise. Shared by forward and backward (same decision).
__device__ __forceinline__ int nh_acc_slot(const float* __restrict__ vid,
    const precision_t* __restrict__ sfeat, int b, int k) {
    int g = (int)vid[(int64_t)b * NH_INV + k];
    if (g == NH_PAD_GLYPH) return -1;
    if (to_float(sfeat[((int64_t)b * NH_INV + k) * NH_SFEAT + 9]) <= 0.5f) return -1;
    int ot = g - NH_GLYPH_OBJ_OFF, lo, hi, base, cap;
    if (ot >= 178 && ot <= 188) { lo = 178; hi = 188; base = 0; cap = 1; }
    else if (ot >= 207 && ot <= 209) { lo = 207; hi = 209; base = 3; cap = 1; }
    else if (ot >= 150 && ot <= 177) { lo = 150; hi = 177; base = 1; cap = 2; }
    else return -1;
    int n = 0; // ordinal among earlier worn slots of the same kind (first owner wins)
    for (int j = 0; j < k; j++) {
        int gj = (int)vid[(int64_t)b * NH_INV + j];
        if (gj == NH_PAD_GLYPH) continue;
        int oj = gj - NH_GLYPH_OBJ_OFF;
        if (oj >= lo && oj <= hi
            && to_float(sfeat[((int64_t)b * NH_INV + j) * NH_SFEAT + 9]) > 0.5f) n++;
    }
    return n < cap ? base + n : -1;
}

#endif
__global__ void nh_pass_kernel(precision_t* __restrict__ concat,
    const precision_t* __restrict__ inv_out, const precision_t* __restrict__ sfeat,
    const float* __restrict__ vid, int nopass, int passoff, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_PASS_DIM) return;
    int b = t / NH_PASS_DIM, d = t % NH_PASS_DIM;
    precision_t* dst = concat + (int64_t)b * NH_CONCAT + passoff + d;
    *dst = from_float(0.0f);
    if (nopass == 7) return;
#ifndef NH_NO_APANEL
    if (d >= 80 + NH_PWORN_DIM) { // accessory panel: first slot owning index a
        if (nopass & 4) return;
        int j3 = d - 80 - NH_PWORN_DIM;
        int a = j3 / (NH_INV_HID + NH_SFEAT), e = j3 % (NH_INV_HID + NH_SFEAT);
        for (int k = 0; k < NH_INV; k++) {
            if (nh_acc_slot(vid, sfeat, b, k) != a) continue;
            const precision_t* f = sfeat + ((int64_t)b * NH_INV + k) * NH_SFEAT;
            const precision_t* r = inv_out + ((int64_t)b * NH_INV + k) * NH_INV_HID;
            *dst = e < NH_INV_HID ? r[e] : f[e - NH_INV_HID];
            return;
        }
        return;
    }
#endif
    int region = d < 40 ? 0 : d < 80 ? 1 : 2;   // wield | quiver | worn
    int j = region == 0 ? d : region == 1 ? d - 40 : d - 80;
    if (region == 0 && (nopass & 1)) return;
    if (region == 1 && (nopass & 2)) return;
    if (region == 2 && (nopass & 4)) return;
    int fbit = region == 0 ? 10 : region == 1 ? 12 : 9;
    float wsum = 0.0f; int nworn = 0;
    for (int k = 0; k < NH_INV; k++) {
        if ((int)vid[(int64_t)b * NH_INV + k] == NH_PAD_GLYPH) continue;
        const precision_t* f = sfeat + ((int64_t)b * NH_INV + k) * NH_SFEAT;
        if (to_float(f[fbit]) <= 0.5f) continue;
        const precision_t* r = inv_out + ((int64_t)b * NH_INV + k) * NH_INV_HID;
        if (region == 2) { nworn++; wsum += to_float(r[j]); }
        else {
            float v = j < NH_INV_HID ? to_float(r[j]) : to_float(f[j - NH_INV_HID]);
            *dst = from_float(to_float(*dst) + v);
        }
    }
    if (region == 2 && nworn > 0) *dst = from_float(wsum / (float)nworn);
}

// Add wield, quiver and worn gradients after the inventory projection.
__global__ void nh_passbwd_kernel(precision_t* __restrict__ inv_grad,
    const precision_t* __restrict__ grad_concat, const precision_t* __restrict__ sfeat,
    const float* __restrict__ vid, int nopass, int passoff, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV * NH_INV_HID) return;
    int d = t % NH_INV_HID;
    int k = (t / NH_INV_HID) % NH_INV;
    int b = t / (NH_INV * NH_INV_HID);
    if ((int)vid[(int64_t)b * NH_INV + k] == NH_PAD_GLYPH) return;
    const precision_t* gp = grad_concat + (int64_t)b * NH_CONCAT + passoff;
    const precision_t* f = sfeat + ((int64_t)b * NH_INV + k) * NH_SFEAT;
    precision_t* dr = inv_grad + ((int64_t)b * NH_INV + k) * NH_INV_HID + d;
    if (!(nopass & 1) && to_float(f[10]) > 0.5f)
        *dr = from_float(to_float(*dr) + to_float(gp[d]));
    if (!(nopass & 2) && to_float(f[12]) > 0.5f)
        *dr = from_float(to_float(*dr) + to_float(gp[40 + d]));
    if (!(nopass & 4) && to_float(f[9]) > 0.5f) {
        int nworn = 0;
        for (int j = 0; j < NH_INV; j++) {
            if ((int)vid[(int64_t)b * NH_INV + j] == NH_PAD_GLYPH) continue;
            if (to_float(sfeat[((int64_t)b * NH_INV + j) * NH_SFEAT + 9]) > 0.5f) nworn++;
        }
        if (nworn > 0)
            *dr = from_float(to_float(*dr) + to_float(gp[80 + d]) / (float)nworn);
    }
#ifndef NH_NO_APANEL
    if (!(nopass & 4)) {
        int a = nh_acc_slot(vid, sfeat, b, k);
        if (a >= 0)
            *dr = from_float(to_float(*dr)
                + to_float(gp[80 + NH_PWORN_DIM + a * (NH_INV_HID + NH_SFEAT) + d]));
    }
#endif
}

// Decode int32 LE blstats + extra stats and expand to NH_BL_FEAT normalized
// features (block map = the NH_F_* offsets). Warp per sample: one serial
// thread per sample is a 200-op latency chain.
__global__ void nh_blstats_kernel(
    precision_t* __restrict__ out, const precision_t* __restrict__ obs, int B) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int b = tid / 32, lane = tid % 32;
    if (b >= B) return;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF;
    const precision_t* ex = src + 4 * NH_BL_RAW;
    precision_t* dst = out + (int64_t)b * NH_BL_FEAT;
    for (int j = lane; j < NH_BL_FEAT; j += 32) {
        float f;
        if (j < NH_F_HUNGER) {
            // 25 scaled scalars: blstats minus hunger(21) and condition(25)
            int i = j + (j >= 21) + (j >= 24);
            int v = nh_bl_read_i32(src + 4*i);
            f = NH_BL_ISLOG[i] ? log1pf(fmaxf((float)v, 0.0f)) * NH_BL_SCALE[i]
                               : (float)v * NH_BL_SCALE[i];
        } else if (j < NH_F_COND) {
            int v = nh_bl_read_i32(src + 4*NH_BL_HUNGER);
            f = (j - NH_F_HUNGER == max(0, min(v, 6))) ? 1.0f : 0.0f;
        } else if (j < NH_F_PREV) {
            unsigned int cond = (unsigned int)nh_bl_read_i32(src + 4*NH_BL_CONDITION);
            f = (float)((cond >> (j - NH_F_COND)) & 1u);
        } else if (j < NH_F_INV) {
            f = (j - NH_F_PREV == nh_bl_read_i32(ex + 4)) ? 1.0f : 0.0f;
        } else if (j < NH_F_FRAC) {
            f = (float)nh_bl_read_i32(ex + 4*(2 + j - NH_F_INV)) * 0.125f;
        } else if (j < NH_F_DNUM) {
            // hp_frac / ene_frac in [0,1]: the "how close to death/empty" ratio
            int base = (j == NH_F_FRAC) ? NH_BL_HP : NH_BL_ENE;
            int cur = nh_bl_read_i32(src + 4*base);
            int mx = nh_bl_read_i32(src + 4*(base + 1));
            f = fminf(fmaxf((float)cur / (float)(mx > 1 ? mx : 1), 0.0f), 1.0f);
        } else if (j < NH_F_ENGR) {
            int v = nh_bl_read_i32(src + 4*NH_BL_DNUM);
            f = (j - NH_F_DNUM == max(0, min(v, 7))) ? 1.0f : 0.0f;
        } else if (j < NH_F_SHOP) {
            // underfoot engraving from ex[0]: any engraving, active Elbereth
            int v = nh_bl_read_i32(ex);
            f = (j == NH_F_ENGR) ? (v >= 1 ? 1.0f : 0.0f) : (v >= 2 ? 1.0f : 0.0f);
        } else if (j < NH_F_SPELL) {
            // standing on shop goods, and gold/price capped at 1
            int v = nh_bl_read_i32(ex + 4*(NH_EXTRA_SHOP + (j - NH_F_SHOP)));
            f = (j == NH_F_SHOP) ? (float)v : (float)v * 0.01f;
        } else if (j < NH_F_WEIGHT) {
            // known-spell count/8; per-slot content rides the spell-key path
            int v = nh_bl_read_i32(ex + 4*(NH_EXTRA_SHOP + 2));
            f = (float)v * 0.125f;
        } else if (j < NH_F_ROLE) {
            // encumbrance: softsign(ratio-1) is 0 at the wall, keeps gradient
            // through Overloaded (~3x); capacity /1000 (engine caps there)
            int v = nh_bl_read_i32(ex + 4*(NH_EXTRA_SHOP + 2 + 1 + 4 * NH_SPELL_SLOTS
                                           + (j - NH_F_WEIGHT)));
            if (j == NH_F_WEIGHT) {
                float d = (float)v * 0.01f - 1.0f;
                f = d / (1.0f + fabsf(d));
            } else
                f = (float)v * 0.001f;
        } else if (j < NH_F_INTRINS) {
            f = 0.0f; // Identity comes from the embedding tables.
        } else {
            f = (float)((nh_bl_read_i32(ex + 4*NH_EX_INTRINS) >> (j - NH_F_INTRINS)) & 1);
        }
        // strict [-1,1]: bounds deep-play excursions (AC -15 -> -1.5, hp 300 ->
        // 1.5, stacked inv counts) — validated neutral-now, deep-safe (n=4)
        dst[j] = from_float(fminf(fmaxf(f, -1.0f), 1.0f));
    }
}

__device__ __forceinline__ int nh_msg_lc(int c) {
    return (c >= 'A' && c <= 'Z') ? c + 32 : c; // lowercase; keep spaces/punct
}

__device__ __forceinline__ int nh_msg_hash(int c0, int c1, int c2) {
    unsigned key = ((unsigned)c0 << 16) | ((unsigned)c1 << 8) | (unsigned)c2;
    return (int)((key * 2654435761u) >> (32 - NH_MSG_LOG2V)); // top log2V bits
}

// per-position trigram bucket id (-1 for the padded tail / past the null). Ids
// stay contiguous because the topline is null-terminated, so consumers break
// at the first -1.
__global__ void nh_msg_ids_kernel(
    float* __restrict__ ids, const precision_t* __restrict__ obs, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * NH_MSG_LEN) return;
    int b = i / NH_MSG_LEN, t = i % NH_MSG_LEN;
    if (t > NH_MSG_LEN - 3) {
        ids[i] = -1.0f;
        return;
    }
    const precision_t* m = obs + (int64_t)b * NH_OBS_SIZE + NH_MSG_OFF;
    int c0 = (int)to_float(m[t]), c1 = (int)to_float(m[t + 1]), c2 = (int)to_float(m[t + 2]);
    if (c0 == 0 || c1 == 0 || c2 == 0) {
        ids[i] = -1.0f;
        return;
    }
    ids[i] = (float)nh_msg_hash(nh_msg_lc(c0), nh_msg_lc(c1), nh_msg_lc(c2));
}

// Sum signed trigram embeddings and normalize by sqrt(count + 1).
__global__ void nh_msg_pool_kernel(
    precision_t* __restrict__ out, const precision_t* __restrict__ msg_w,
    const float* __restrict__ ids, int B) {
    int b = blockIdx.x;
    if (b >= B) return;
    int d = threadIdx.x;
    const float* mi = ids + (int64_t)b * NH_MSG_LEN;
    int count = 0; float acc = 0.0f;
    for (int t = 0; t < NH_MSG_LEN; t++) {
        int id = (int)mi[t];
        if (id < 0) break;
        count++;
        acc += to_float(msg_w[(int64_t)id * NH_MSG_HID + d]);
    }
    out[(int64_t)b * NH_MSG_HID + d] = from_float(acc * rsqrtf((float)count + 1.0f));
}

// backward: scatter scale*dout into the trigram-table grad (fixed-point,
// deterministic). Lane d writes bucket dim d, so the warp hits distinct
// addresses (no intra-block contention); cross-block collisions on hot
// buckets are bounded. dout read straight from the concat-grad slice.
__global__ void nh_msg_bwd_kernel(
    long long* __restrict__ dmsg_acc, const precision_t* __restrict__ grad_concat,
    const float* __restrict__ ids, int B) {
    int b = blockIdx.x;
    if (b >= B) return;
    int d = threadIdx.x;
    const float* mi = ids + (int64_t)b * NH_MSG_LEN;
    int count = 0;
    for (int t = 0; t < NH_MSG_LEN; t++) {
        if ((int)mi[t] < 0) break;
        count++;
    }
    float g = to_float(grad_concat[(int64_t)b * NH_CONCAT + NH_MSG_CONCAT_OFF + d])
              * rsqrtf((float)count + 1.0f);
    if (g == 0.0f) return;
    for (int t = 0; t < count; t++)
        nh_fxp_atomic_add(&dmsg_acc[(int64_t)(int)mi[t] * NH_MSG_HID + d], g);
}

// spell-key forward: per slot, build the 36-dim input [e_eff(book glyph) |
// known, lev/7, fail/100, know/20000], key = spk_w . input. Saves inputs +
// glyph ids for the backward; empty slot -> zero input -> zero key.
__global__ void nh_spkey_kernel(precision_t* __restrict__ keys,
    precision_t* __restrict__ sp_in, float* __restrict__ sp_idx,
    const precision_t* __restrict__ spk_w, const precision_t* __restrict__ e_eff,
    const precision_t* __restrict__ obs, int B) {
    // thread per (b, slot, key row): rebuilds the float input (cached loads),
    // computes one matvec row in the original MAC order -> bit-identical.
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPELL_SLOTS * NH_SPKEY) return;
    int r = t % NH_SPKEY;
    int bs = t / NH_SPKEY;
    int b = bs / NH_SPELL_SLOTS, s = bs % NH_SPELL_SLOTS;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF
                           + 4 * (NH_BL_RAW + NH_EXTRA_SHOP + 2 + 1 + 4 * s);
    int id = (int)to_float(src[0]) | ((int)to_float(src[1]) << 8);
    int g = id > 0 ? min(id + 1906, NH_GLYPH_VOCAB - 1) : -1;
    float in[NH_SPIN];
    for (int d = 0; d < NH_EMBED_DIM; d++)
        in[d] = g >= 0 ? to_float(e_eff[(int64_t)g * NH_EMBED_DIM + d]) : 0.0f;
    int lev = (int)to_float(src[4]) | ((int)to_float(src[5]) << 8);
    int fail = (int)to_float(src[8]) | ((int)to_float(src[9]) << 8);
    int know = (int)to_float(src[12]) | ((int)to_float(src[13]) << 8)
             | ((int)to_float(src[14]) << 16);
    in[NH_EMBED_DIM + 0] = id > 0 ? 1.0f : 0.0f;
    in[NH_EMBED_DIM + 1] = fminf((float)lev * 0.142857f, 1.0f);
    in[NH_EMBED_DIM + 2] = fminf((float)fail * 0.01f, 1.0f);
    in[NH_EMBED_DIM + 3] = fminf((float)know * 0.00005f, 1.0f);
    if (r == 0) {
        sp_idx[(int64_t)bs] = (float)g;
        precision_t* inb = sp_in + (int64_t)bs * NH_SPIN;
        for (int c = 0; c < NH_SPIN; c++) inb[c] = from_float(in[c]);
    }
    float acc = 0.0f;
    for (int c = 0; c < NH_SPIN; c++)
        acc += to_float(spk_w[r * NH_SPIN + c]) * in[c];
    keys[(int64_t)bs * NH_SPKEY + r] = from_float(fmaxf(acc, 0.0f));
}

// Spell summary inputs include failure, level, count and retention.
__global__ void nh_sp_doorstep_kernel(precision_t* __restrict__ concat,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * 4) return;
    int b = t / 4, d = 2 * NH_SPM + t % 4;
    float v;
    {
        const precision_t* ex = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF + NH_BL_RAW * 4;
        int mf = 100, ml = 0, n = 0, mr = 20000;
        for (int s = 0; s < NH_SPELL_SLOTS; s++) {
            const precision_t* q = ex + 4 * (NH_EXTRA_SHOP + 2 + 1 + 4 * s);
            int sid = nh_bl_read_i32(q);
            if (sid <= 0) continue;
            n++;
            int lv = nh_bl_read_i32(q + 4), fl = nh_bl_read_i32(q + 8), kn = nh_bl_read_i32(q + 12);
            if (fl < mf) mf = fl;
            if (lv > ml) ml = lv;
            if (kn < mr) mr = kn;
        }
        int j = d - 2 * NH_SPM;
        v = j == 0 ? (float)mf * 0.01f
          : j == 1 ? (float)ml * (1.0f / 7.0f)
          : j == 2 ? (float)(n > 8 ? 8 : n) * 0.125f
                   : (float)mr * 0.00005f;
        v = fminf(fmaxf(v, 0.0f), 1.0f);
    }
    concat[(int64_t)b * NH_CONCAT + NH_SPELL_CONCAT_OFF + d] = from_float(v);
}

// dkeys = trunk-MLP grads (pre-staged in dkeys by the spm1 backward GEMM)
// + pointer grads, gated by the key relu
__global__ void nh_sp2_dk_kernel(precision_t* __restrict__ dkeys,
    const precision_t* __restrict__ ptr_dkeys, const precision_t* __restrict__ keys, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPELL_SLOTS * NH_SPKEY) return;
    float v = to_float(dkeys[t]) + (ptr_dkeys ? to_float(ptr_dkeys[t]) : 0.0f);
    if (to_float(keys[t]) <= 0.0f) v = 0.0f;
    dkeys[t] = from_float(v);
}

// stage 2: scatter d_embed = spk_w[:, :32]^T . dkey into the fxp dE staging
__global__ void nh_spkey_dE_kernel(long long* __restrict__ dE_i,
    const precision_t* __restrict__ dkeys, const precision_t* __restrict__ spk_w,
    const float* __restrict__ sp_idx, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPELL_SLOTS * NH_EMBED_DIM) return;
    int bs = t / NH_EMBED_DIM;
    int d = t % NH_EMBED_DIM;
    int g = (int)sp_idx[bs];
    if (g < 0) return;
    float acc = 0.0f;
    for (int r = 0; r < NH_SPKEY; r++)
        acc += to_float(spk_w[r * NH_SPIN + d]) * to_float(dkeys[(int64_t)bs * NH_SPKEY + r]);
    if (acc != 0.0f) nh_fxp_atomic_add(&dE_i[(int64_t)g * NH_EMBED_DIM + d], acc);
}

__global__ void nh_concat_kernel(
    precision_t* __restrict__ out, const precision_t* __restrict__ loc,
    const precision_t* __restrict__ glb,
    const precision_t* __restrict__ bl_out, const precision_t* __restrict__ bl_feats,
    const precision_t* __restrict__ msg, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH_CONCAT) return;
    int b = idx / NH_CONCAT, c = idx % NH_CONCAT;
    precision_t val;
    if (c < NH_LOC_HID) {
        val = loc[(long)b * NH_LOC_HID + c];
    } else if (c < NH_LOC_HID + NH_GLB_HID) {
        val = glb[(long)b * NH_GLB_HID + c - NH_LOC_HID];
    } else if (c < NH_MSG_CONCAT_OFF - NH_BL_FEAT) {
        val = bl_out[(long)b * NH_BL_HID + c - NH_LOC_HID - NH_GLB_HID];
    } else if (c < NH_MSG_CONCAT_OFF) {
        val = bl_feats[(long)(b + 1) * NH_BL_FEAT + c - NH_MSG_CONCAT_OFF];
    } else if (c < NH_SPELL_CONCAT_OFF) {
        val = msg[(long)b * NH_MSG_HID + c - NH_MSG_CONCAT_OFF];
    } else {
        return;
    }
    out[idx] = val;
}

// Copy a per-sample slice [offset, offset+n) of a (B, stride) tensor into (B, n).
__global__ void nh_slice_kernel(
    precision_t* __restrict__ dst, const precision_t* __restrict__ src,
    int B, int stride, int offset, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n) return;
    dst[idx] = src[(idx / n) * stride + offset + idx % n];
}

// inventory entity branch

__global__ void nh_inv_decode_kernel(
    float* __restrict__ idx, const precision_t* __restrict__ obs, int B, int off) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV) return;
    int b = t / NH_INV, s = t % NH_INV;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + off + 2 * s;
    int g = (int)to_float(src[0]) | ((int)to_float(src[1]) << 8);
    idx[t] = (float)max(0, min(g, NH_GLYPH_VOCAB - 1));
}

// T_inv[g,k] = dot(E[g,:], inv1_w[k,:]) — 5977x16, sequential inner loop
__global__ void nh_inv_table_kernel(precision_t* __restrict__ T,
    const precision_t* __restrict__ E, const precision_t* __restrict__ w1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NH_GLYPH_VOCAB * NH_INV_HID) return;
    int g = i / NH_INV_HID, k = i % NH_INV_HID;
    float acc = 0.0f;
    for (int d = 0; d < NH_EMBED_DIM; d++)
        acc += to_float(E[g * NH_EMBED_DIM + d]) * to_float(w1[k * NH_EMBED_DIM + d]);
    T[i] = from_float(acc);
}

// Expand the 8 gated int8 state fields into NH_SFEAT normalized features.
// Sentinels stay honest: unknown spe contributes (0 known-bit, 0 value).
__global__ void nh_inv_sfeat_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ obs, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV) return;
    int b = t / NH_INV, s = t % NH_INV;
    const precision_t* src = obs + (int64_t)b * NH_OBS_SIZE + NH_INVST_OFF + s * NH_ST_RAW;
    int st[NH_ST_RAW];
    for (int j = 0; j < NH_ST_RAW; j++) {
        int v = (int)to_float(src[j]);
        st[j] = v >= 128 ? v - 256 : v; // bytes -> int8
    }
    precision_t* f = out + (int64_t)t * NH_SFEAT;
    for (int c = 0; c < 4; c++) f[c] = from_float(st[0] == c ? 1.0f : 0.0f);
    int spe_known = st[1] != -128;
    f[4] = from_float((float)spe_known);
    // strict [-1,1]: spe clamp/7; quantity LINEAR capped (log-squash
    // regressed ammo-count .88->.76 across two seeds — counts want scale)
    f[5] = from_float(spe_known ? fmaxf(fminf((float)st[1], 7.0f), -7.0f) * (1.0f / 7.0f) : 0.0f);
    f[6] = from_float(fminf(fmaxf((float)st[2], 0.0f), 30.0f) * (1.0f / 30.0f));
    f[7] = from_float((float)st[3] * (1.0f / 3.0f));
    f[8] = from_float((float)st[4] * (1.0f / 3.0f));
    for (int c = 0; c < 7; c++)
        f[9 + c] = from_float((float)((st[5] >> c) & 1));
    f[16] = from_float((float)st[6]);
    // armor slot category one-hot (suit/shield/helm/gloves/boots/cloak/shirt)
    // from the slot glyph via the engine's baked otyp->ARM_* table
    const precision_t* gsrc = obs + (int64_t)b * NH_OBS_SIZE + NH_INV_OFF + 2 * s;
    int g = (int)to_float(gsrc[0]) + ((int)to_float(gsrc[1]) << 8);
    int ot = g - NH_GLYPH_OBJ_OFF;
    int cat = (ot >= 0 && ot < NH_NUM_OBJECTS) ? nh_obj_armcat_dev[ot] : -1;
    for (int c = 0; c < 7; c++)
        f[17 + c] = from_float(cat == c ? 1.0f : 0.0f);
}

__global__ void nh_inv_gather_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ T, const precision_t* __restrict__ b1,
    const precision_t* __restrict__ ws, const precision_t* __restrict__ sfeat,
    const float* __restrict__ idx, const precision_t* __restrict__ Tt,
    const float* __restrict__ idxt, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_INV_FLAT) return;
    int b = t / NH_INV_FLAT, r = t % NH_INV_FLAT;
    int s = r / NH_INV_HID, k = r % NH_INV_HID;
    int g = (int)idx[b * NH_INV + s];
    float v = to_float(T[g * NH_INV_HID + k]) + to_float(b1[k]);
    // discovered-type channel: pad = unknown identity, hard zero contribution
    int gt = (int)idxt[b * NH_INV + s];
    if (gt != NH_GLYPH_VOCAB - 1)
        v += to_float(Tt[gt * NH_INV_HID + k]);
    const precision_t* f = sfeat + ((int64_t)b * NH_INV + s) * NH_SFEAT;
    for (int j = 0; j < NH_SFEAT; j++)
        v += to_float(ws[k * NH_SFEAT + j]) * to_float(f[j]);
    out[t] = from_float(v > 0.0f ? v : 0.0f);
}

__global__ void nh_dTinv_scatter_kernel(long long* __restrict__ dT,
    const precision_t* __restrict__ dflat, const float* __restrict__ idx, int64_t n,
    int skip_pad) {
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float v = to_float(dflat[t]);
    if (v == 0.0f) return;
    int g = (int)idx[t / NH_INV_HID];
    // true-glyph channel: pad slots contributed hard zero in the forward
    if (skip_pad && g == NH_GLYPH_VOCAB - 1) return;
    nh_fxp_atomic_add(&dT[(int64_t)g * NH_INV_HID + t % NH_INV_HID], v);
}

__global__ void nh_add_inplace_kernel(precision_t* __restrict__ dst,
    const precision_t* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = from_float(to_float(dst[i]) + to_float(src[i]));
}

// Fused relu backward + bias grad: masks grad in place against out and
// accumulates the per-column sum into fixed-point bias_acc. Launch via
// nh_colsum_grid so (gridDim*blockDim) % dim == 0: each thread's column is
// then fixed across its grid-stride, so the sum lives in one register (fixed
// order -> deterministic) and costs one quantize + global atomic.
__global__ void nh_relu_bias_bwd_kernel(
    precision_t* __restrict__ grad, const precision_t* __restrict__ out,
    long long* __restrict__ bias_acc, int64_t total, int dim) {
    extern __shared__ long long sdata[];
    for (int j = threadIdx.x; j < dim; j += blockDim.x) sdata[j] = 0;
    __syncthreads();
    int64_t i0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int64_t i = i0; i < total; i += stride) {
        // branch-free: a divergent store-vs-load branch here runs ~3x slower
        float g = to_float(out[i]) > 0.0f ? to_float(grad[i]) : 0.0f;
        grad[i] = from_float(g);
        acc += g;
    }
    if (acc != 0.0f) nh_fxp_atomic_add(&sdata[(int)(i0 % dim)], acc);
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        if (sdata[j] != 0) atomicAdd((unsigned long long*)&bias_acc[j], (unsigned long long)sdata[j]);
}

// bias-grad column sums without a relu mask (NH_ENT_LINPOOL: linear last entity layer)
__global__ void nh_bias_bwd_kernel(
    precision_t* __restrict__ grad, const precision_t* __restrict__ out,
    long long* __restrict__ bias_acc, int64_t total, int dim) {
    extern __shared__ long long sdata[];
    for (int j = threadIdx.x; j < dim; j += blockDim.x) sdata[j] = 0;
    __syncthreads();
    int64_t i0 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (int64_t i = i0; i < total; i += stride) acc += to_float(grad[i]);
    if (acc != 0.0f) nh_fxp_atomic_add(&sdata[(int)(i0 % dim)], acc);
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        if (sdata[j] != 0) atomicAdd((unsigned long long*)&bias_acc[j], (unsigned long long)sdata[j]);
}

// NH_ENT_LINPOOL: the last per-entity layer (inventory / monster / item / spell MLPs)
// is linear before sum|max pooling; default keeps the relu.
#ifdef NH_ENT_LINPOOL
#define NH_ENT_LAST_BWD nh_bias_bwd_kernel
#else
#define NH_ENT_LAST_BWD nh_relu_bias_bwd_kernel
#endif

static inline int nh_colsum_grid(int64_t total, int dim) {
    int64_t g = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (g > 1024) g = 1024;
    while ((g * BLOCK_SIZE) % dim) g++;
    return (int)g;
}

// Cast the packed fixed-point bias accumulators to their grad tensors in one launch.
__global__ void nh_bias_flush_kernel(
    const long long* __restrict__ acc,
    precision_t* __restrict__ d0, int n0, precision_t* __restrict__ d1, int n1,
    precision_t* __restrict__ d2, int n2, precision_t* __restrict__ d3, int n3,
    precision_t* __restrict__ d4, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n0 + n1 + n2 + n3 + n4) {
        return;
    }
    precision_t v = from_float(nh_fxp_to_float(acc[i]));
    if (i < n0) {
        d0[i] = v;
    } else if ((i -= n0) < n1) {
        d1[i] = v;
    } else if ((i -= n1) < n2) {
        d2[i] = v;
    } else if ((i -= n2) < n3) {
        d3[i] = v;
    } else {
        d4[i - n3] = v;
    }
}

// identity embeddings: indices recovered from the one-hot obs block (align
// from blstats), table rows copied raw into the concat tail (bl-feats idiom)
__global__ void nh_idemb_kernel(precision_t* __restrict__ concat,
    float* __restrict__ idx_out, const precision_t* __restrict__ obs,
    const precision_t* __restrict__ role_w, const precision_t* __restrict__ race_w,
    const precision_t* __restrict__ gend_w, const precision_t* __restrict__ algn_w, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const precision_t* bl = obs + (int64_t)b * NH_OBS_SIZE + NH_BL_OFF;
    const precision_t* ex = bl + 4 * NH_BL_RAW;
    int r = 0, rc = 0, g = 0;
    for (int i = 0; i < 13; i++) if (nh_bl_read_i32(ex + 4 * (NH_EX_ROLEOH + i))) r = i;
    for (int i = 0; i < 5; i++) if (nh_bl_read_i32(ex + 4 * (NH_EX_ROLEOH + 13 + i))) rc = i;
    for (int i = 0; i < 2; i++) if (nh_bl_read_i32(ex + 4 * (NH_EX_ROLEOH + 18 + i))) g = i;
    int al = 1 - nh_bl_read_i32(bl + 4 * 26); // align: lawful 1, neutral 0, chaotic -1
    al = al < 0 ? 0 : al > 2 ? 2 : al;
    idx_out[b * 4 + 0] = (float)r;
    idx_out[b * 4 + 1] = (float)rc;
    idx_out[b * 4 + 2] = (float)g;
    idx_out[b * 4 + 3] = (float)al;
    precision_t* c = concat + (int64_t)b * NH_CONCAT + NH_IDE_CONCAT_OFF;
    for (int d = 0; d < NH_IDE_ROLE; d++) c[d] = role_w[r * NH_IDE_ROLE + d];
    c += NH_IDE_ROLE;
    for (int d = 0; d < NH_IDE_RACE; d++) c[d] = race_w[rc * NH_IDE_RACE + d];
    c += NH_IDE_RACE;
    for (int d = 0; d < NH_IDE_GEND; d++) c[d] = gend_w[g * NH_IDE_GEND + d];
    c += NH_IDE_GEND;
    for (int d = 0; d < NH_IDE_ALGN; d++) c[d] = algn_w[al * NH_IDE_ALGN + d];
}

// table grads: one thread per (row, dim), fixed batch loop -- deterministic
__global__ void nh_idemb_grad_kernel(precision_t* __restrict__ role_g,
    precision_t* __restrict__ race_g, precision_t* __restrict__ gend_g,
    precision_t* __restrict__ algn_g, const precision_t* __restrict__ grad_concat,
    const float* __restrict__ idx, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_role = 13 * NH_IDE_ROLE, n_race = 5 * NH_IDE_RACE;
    const int n_gend = 2 * NH_IDE_GEND, n_algn = 3 * NH_IDE_ALGN;
    if (t >= n_role + n_race + n_gend + n_algn) return;
    int comp, wdt, off;
    precision_t* out;
    int u = t;
    if (u < n_role) { comp = 0; wdt = NH_IDE_ROLE; off = 0; out = role_g; }
    else if ((u -= n_role) < n_race) { comp = 1; wdt = NH_IDE_RACE; off = NH_IDE_ROLE; out = race_g; }
    else if ((u -= n_race) < n_gend) { comp = 2; wdt = NH_IDE_GEND; off = NH_IDE_ROLE + NH_IDE_RACE; out = gend_g; }
    else { u -= n_gend; comp = 3; wdt = NH_IDE_ALGN; off = NH_IDE_ROLE + NH_IDE_RACE + NH_IDE_GEND; out = algn_g; }
    int row = u / wdt, d = u % wdt;
    float acc = 0.0f;
    for (int b = 0; b < B; b++) {
        if ((int)idx[b * 4 + comp] != row) continue;
        acc += to_float(grad_concat[(int64_t)b * NH_CONCAT + NH_IDE_CONCAT_OFF + off + d]);
    }
    out[row * wdt + d] = from_float(acc);
}

// encoder structs

struct NethackEncoderWeights {
    Prec embed_w, ekind_w, esub_w, loc_w, loc_b;
    Prec loc2_w, loc2_b; // (NH_LOC_HID, NH_LOC_H1), (NH_LOC_HID)
    Prec terr1_w, terr1_b, terr2_w, terr2_b; // terrain MLP 592->256->128
    Prec locc_w; // (NH_LOCC_CLASSES, NH_LOCC_DIM) local class table
    Prec inv1_w, inv1_b, inv1s_w, invt_w;
    Prec bl_w, bl_b, proj_w, proj_b;
    Prec msg_w; // trigram embedding table (NH_MSG_VOCAB, NH_MSG_HID)
    Prec spk_w; // spell slot-rep projection (NH_SPKEY, NH_SPIN)
    Prec spm1_w, spm1_b, spm2_w, spm2_b; // spell per-slot MLP 16->64->64
    Prec ide_role_w, ide_race_w, ide_gend_w, ide_algn_w; // identity tables
    Prec mv1_w, mv1_b, mv2_w, mv2_b;     // inventory MLP 16->64->64
    Prec mr_w, mr_b;                     // monster rep 48->16
    Prec mm1_w, mm1_b, mm2_w, mm2_b;     // monster MLP 16->64->64
    Prec ir_w, ir_b;                     // item rep 48->16
    Prec im1_w, im1_b, im2_w, im2_b;     // item MLP 16->64->64
    int hidden;
};

struct NethackEncoderActivations {
    Float crop_glyph;
    Prec e_eff; // materialized E_res + E_kind + E_sub
    Prec x_local; // crop embeds (grad aliases it)
    Prec terr_tf;
    Prec terr_h;
    Prec terr1_wgrad, terr1_bgrad, terr2_wgrad, terr2_bgrad;
    Long locc_acc; // fixed-point class-table accumulator
    Prec locc_wgrad;
    Float inv_idx; // inventory slot glyph ids
    Float spell_idx; // per-slot book glyphs (-1 = empty slot)
    Prec spk_in, spk_keys; // spell-key inputs (B, 8*36) + relu'd reps (B, 8*16)
    Prec sph1, spv;
    Float spvmax; // (B, NH_SPM) argmax winners
    Prec spm1_wgrad, spm1_bgrad, spm2_wgrad, spm2_bgrad;
    Float invt_idx; // discovered-type glyph ids (pad = unknown)
    Prec inv_sfeat; // per-slot state features (B, 55*NH_SFEAT)
    Prec inv_T, inv_out; // fused inv table + relu'd flat slots
    Prec invt_T; // fused discovered-type table
    Prec loc_out, glb_out;
    Prec bl_feats, bl_out;
    Float msg_ids; // per-position trigram bucket ids (-1 pad)
    Prec msg_out; // normalized trigram-bag summary (B, NH_MSG_HID)
    Prec concat, out;
    // Branches run serially. Reuse the two largest gradient matrices for
    // dValue -> dHidden -> dKey, with dKey overwriting the spent dValue.
    Prec dv, dh;
    Prec mh1, mvv, mrp, mh1m, mvm, irp, mh1i, mvi;
    Float mvmax, mvmaxm, mvmaxi;
    Prec mv1_wgrad, mv1_bgrad, mv2_wgrad, mv2_bgrad;
    Prec mr_wgrad, mr_bgrad, mm1_wgrad, mm1_bgrad, mm2_wgrad, mm2_bgrad;
    Prec ir_wgrad, ir_bgrad, im1_wgrad, im1_bgrad, im2_wgrad, im2_bgrad;
    Prec dTinv, dE_tmp; // inv-table grad + its dE staging
    Prec dTtrue; // discovered-type table grad
    Long dTinv_i, dTtrue_i; // fixed-point dT scatter staging
    Long dE_i; // fixed-point local embed-grad staging
    Long dmsg_acc; // fixed-point trigram-table wgrad staging
    Long bias_acc; // proj | loc2 | terr2 | bl | inv1
    Prec embed_wgrad, ekind_wgrad, esub_wgrad, loc_wgrad, loc_bgrad;
    Prec loc2_wgrad, loc2_bgrad;
    Prec loc_h1;
    Long bias_scratch; // local and entity bias reductions
    Prec inv1_wgrad, inv1_bgrad, inv1s_wgrad, invt_wgrad;
    Prec bl_wgrad, bl_bgrad, proj_wgrad, proj_bgrad;
    Prec msg_wgrad, spk_wgrad;
    Float ide_idx; // per-sample [role, race, gend, align] saved for backward
    Prec ide_role_wgrad, ide_race_wgrad, ide_gend_wgrad, ide_algn_wgrad;
    Prec lm_tok; Float lm_gid; // monster stream fwd
    Prec li_tok; Float li_gid; // item stream fwd
};

static NethackEncoderWeights* nethack_encoder_create(int obs_size, int hidden) {
    nh_v5_luts_init();
    nh_haz_lut_init();
    if (obs_size != NH_OBS_SIZE) {
        fprintf(stderr, "nethack encoder: obs size %d != expected %d "
            "(env obs layout out of sync with ocean/nethack/nethack.cu?)\n",
            obs_size, NH_OBS_SIZE);
        exit(1);
    }
    NethackEncoderWeights* ew = (NethackEncoderWeights*)calloc(1, sizeof(NethackEncoderWeights));
    ew->hidden = hidden;
    return ew;
}

// The decoder registers immediately after its encoder and reads its slot
// and spell keys. Both pointer gradients feed back into the encoder.
static NethackEncoderActivations* nh_enc_last = NULL;
static Prec* nh_ptr_keygrad = NULL; // train decoder's (B_TT, NH_INV_FLAT)
static Prec* nh_ptr_spkeygrad = NULL; // train decoder's spell-key grads (B_TT, 8*NH_SPKEY)

static void nh_entity_forward(Prec keys, Prec hidden, Prec values,
    Prec* w1, Prec b1, Prec* w2, Prec b2, cudaStream_t stream) {
    int rows = numel(keys.shape) / NH_INV_HID;
    keys.shape[0] = hidden.shape[0] = values.shape[0] = rows;
    keys.shape[1] = NH_INV_HID;
    hidden.shape[1] = values.shape[1] = NH_MV;
    nh_linear(&keys, w1, &hidden, b1, stream);
#ifdef NH_ENT_LINPOOL
    puf_mm(&hidden, w2, &values, stream);
    nh_bias_kernel<<<grid_size(rows * NH_MV), BLOCK_SIZE, 0, stream>>>(
        values.data, b2.data, rows * NH_MV, NH_MV);
#else
    nh_linear(&hidden, w2, &values, b2, stream);
#endif
}

static Prec nethack_encoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    int B = input.shape[0];

    nh_eff_embed_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->e_eff.data, ew->embed_w.data, ew->ekind_w.data, ew->esub_w.data);
    nh_crop_kernel<<<grid_size(B * NH_CGRID), BLOCK_SIZE, 0, stream>>>(
        a->crop_glyph.data, input.data, B);
    nh_loc3_gather_kernel<<<grid_size(B * NH_LOC_IN), BLOCK_SIZE, 0, stream>>>(
        a->x_local.data, ew->locc_w.data, a->crop_glyph.data, nh_locc_lut_dev, B);
    nh_linear(&a->x_local, &ew->loc_w, &a->loc_h1, ew->loc_b, stream);
    nh_linear(&a->loc_h1, &ew->loc2_w, &a->loc_out, ew->loc2_b, stream);

    nh_terr_feat_kernel<<<B, 256, 0, stream>>>(
        a->terr_tf.data, input.data, nh_terrc_lut_dev,
        nh_secband_lut_dev, B);
    nh_linear(&a->terr_tf, &ew->terr1_w, &a->terr_h, ew->terr1_b, stream);
    nh_linear(&a->terr_h, &ew->terr2_w, &a->glb_out, ew->terr2_b, stream);

    nh_inv_decode_kernel<<<grid_size(B * NH_INV), BLOCK_SIZE, 0, stream>>>(
        a->inv_idx.data, input.data, B, NH_INV_OFF);
    nh_inv_decode_kernel<<<grid_size(B * NH_INV), BLOCK_SIZE, 0, stream>>>(
        a->invt_idx.data, input.data, B, NH_INVTRUE_OFF);
    nh_inv_table_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->inv_T.data, a->e_eff.data, ew->inv1_w.data);
    nh_inv_table_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->invt_T.data, a->e_eff.data, ew->invt_w.data);
    nh_inv_sfeat_kernel<<<grid_size(B * NH_INV), BLOCK_SIZE, 0, stream>>>(
        a->inv_sfeat.data, input.data, B);
    nh_inv_gather_kernel<<<grid_size(B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->inv_out.data, a->inv_T.data, ew->inv1_b.data, ew->inv1s_w.data,
        a->inv_sfeat.data, a->inv_idx.data, a->invt_T.data, a->invt_idx.data, B);
    nh_entity_forward(a->inv_out, a->mh1, a->mvv,
        &ew->mv1_w, ew->mv1_b, &ew->mv2_w, ew->mv2_b, stream);
    nh_min_summax_kernel<<<grid_size(B * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->mvmax.data, a->mvv.data, a->inv_idx.data,
        0.2f, NH_INV, NH_PAD_GLYPH, NH_MINV_OFF, B);
#ifdef NH_NOPASS
    nh_pass_kernel<<<grid_size(B * NH_PASS_DIM), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->inv_out.data, a->inv_sfeat.data, a->inv_idx.data,
        7, NH_MINV_OFF + 2 * NH_MV, B);
#else
    nh_pass_kernel<<<grid_size(B * NH_PASS_DIM), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->inv_out.data, a->inv_sfeat.data, a->inv_idx.data,
        0, NH_MINV_OFF + 2 * NH_MV, B);
#endif

    nh_blstats_kernel<<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(
        a->bl_feats.data, input.data, B);
    nh_linear(&a->bl_feats, &ew->bl_w, &a->bl_out, ew->bl_b, stream);

#ifdef NH_MSG_FROZEN
    cudaMemcpyAsync(ew->msg_w.data, nh_msg_w0_dev, (size_t)NH_MSG_VOCAB * NH_MSG_HID * sizeof(precision_t), cudaMemcpyDeviceToDevice, stream);
#endif
    nh_msg_ids_kernel<<<grid_size(B * NH_MSG_LEN), BLOCK_SIZE, 0, stream>>>(
        a->msg_ids.data, input.data, B);
    nh_msg_pool_kernel<<<B, NH_MSG_HID, 0, stream>>>(
        a->msg_out.data, ew->msg_w.data, a->msg_ids.data, B);

    nh_concat_kernel<<<grid_size(B * NH_CONCAT), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->loc_out.data, a->glb_out.data,
        a->bl_out.data, a->bl_feats.data, a->msg_out.data, B);
    nh_lab_tok_kernel<<<grid_size(B * NH_LABK * NH_LAB_IN), BLOCK_SIZE, 0, stream>>>(
        a->lm_tok.data, a->lm_gid.data, input.data, a->e_eff.data,
        nh_haz_lut_dev,
        NH_TOKM_OFF, 1, B);
    Prec mr_input = {.data = a->lm_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec mr_keys = {.data = a->mrp.data, .shape = {B * NH_LABK, NH_INV_HID}};
    nh_linear(&mr_input, &ew->mr_w, &mr_keys, ew->mr_b, stream);
    nh_entity_forward(a->mrp, a->mh1m, a->mvm,
        &ew->mm1_w, ew->mm1_b, &ew->mm2_w, ew->mm2_b, stream);
    nh_min_summax_kernel<<<grid_size(B * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->mvmaxm.data, a->mvm.data, a->lm_gid.data,
        0.25f, NH_LABK, -1, NH_MLM_OFF, B);
    nh_min_sgate_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->mrp.data, a->lm_tok.data, a->lm_gid.data,
        0, NH_MLM_OFF + 2 * NH_MV, B);
    nh_lab_tok_kernel<<<grid_size(B * NH_LABK * NH_LAB_IN), BLOCK_SIZE, 0, stream>>>(
        a->li_tok.data, a->li_gid.data, input.data, a->e_eff.data, NULL, NH_TOKI_OFF, 0, B);
    Prec ir_input = {.data = a->li_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec ir_keys = {.data = a->irp.data, .shape = {B * NH_LABK, NH_INV_HID}};
    nh_linear(&ir_input, &ew->ir_w, &ir_keys, ew->ir_b, stream);
    nh_entity_forward(a->irp, a->mh1i, a->mvi,
        &ew->im1_w, ew->im1_b, &ew->im2_w, ew->im2_b, stream);
    nh_min_summax_kernel<<<grid_size(B * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->mvmaxi.data, a->mvi.data, a->li_gid.data,
        0.25f, NH_LABK, -1, NH_MLI_OFF, B);
    nh_min_sgate_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->irp.data, a->li_tok.data, a->li_gid.data,
        1, NH_MLI_OFF + 2 * NH_MV, B);
    nh_spkey_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_SPKEY), BLOCK_SIZE, 0, stream>>>(
        a->spk_keys.data, a->spk_in.data, a->spell_idx.data,
        ew->spk_w.data, a->e_eff.data, input.data, B);
    nh_entity_forward(a->spk_keys, a->sph1, a->spv,
        &ew->spm1_w, ew->spm1_b, &ew->spm2_w, ew->spm2_b, stream);
    nh_min_summax_kernel<<<grid_size(B * NH_SPM), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->spvmax.data, a->spv.data, a->spell_idx.data,
        0.25f, NH_SPELL_SLOTS, -1, NH_SPELL_CONCAT_OFF, B);
    nh_sp_doorstep_kernel<<<grid_size(B * 4), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, input.data, B);
    nh_idemb_kernel<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(
        a->concat.data, a->ide_idx.data, input.data,
        ew->ide_role_w.data, ew->ide_race_w.data,
        ew->ide_gend_w.data, ew->ide_algn_w.data, B);
    nh_linear(&a->concat, &ew->proj_w, &a->out, ew->proj_b, stream);
    return a->out;
}

// Each stream finishes before the next. Leave its key gradient in dv for
// the branch-specific gates and pointer gradients.
static void nh_entity_backward(NethackEncoderActivations* a, Prec keys, Prec hidden,
    Prec values, Prec* w1, Prec* w2, Prec* dw1, Prec db1, Prec* dw2, Prec db2,
    cudaStream_t stream) {
    int rows = numel(keys.shape) / NH_INV_HID;
    int n = rows * NH_MV;
    int grid = nh_colsum_grid(n, NH_MV);
    int bytes = NH_MV * sizeof(long long);
    long long* acc = (long long*)a->bias_scratch.data;
    Prec dv = {.data = a->dv.data, .shape = {rows, NH_MV}};
    Prec dh = {.data = a->dh.data, .shape = {rows, NH_MV}};
    Prec dk = {.data = a->dv.data, .shape = {rows, NH_INV_HID}};
    hidden.shape[0] = keys.shape[0] = rows;
    hidden.shape[1] = NH_MV;
    keys.shape[1] = NH_INV_HID;

    cudaMemsetAsync(acc, 0, 2 * bytes, stream);
    NH_ENT_LAST_BWD<<<grid, BLOCK_SIZE, bytes, stream>>>(
        dv.data, values.data, acc, n, NH_MV);
    nh_fxp_to_precision_kernel<<<1, BLOCK_SIZE, 0, stream>>>(db2.data, acc, NH_MV);
    puf_mm_tn(&dv, &hidden, dw2, stream);
    puf_mm_nn(&dv, w2, &dh, stream);
    nh_relu_bias_bwd_kernel<<<grid, BLOCK_SIZE, bytes, stream>>>(
        dh.data, hidden.data, acc + NH_MV, n, NH_MV);
    nh_fxp_to_precision_kernel<<<1, BLOCK_SIZE, 0, stream>>>(db1.data, acc + NH_MV, NH_MV);
    puf_mm_tn(&dh, &keys, dw1, stream);
    puf_mm_nn(&dh, w1, &dk, stream);
}

static void nethack_encoder_backward(void* w, void* activations, Prec grad, cudaStream_t stream) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    int B = grad.shape[0], H = ew->hidden;

    long long* bacc = (long long*)a->bias_acc.data;
    int nbias = a->bias_acc.shape[0];
    cudaMemsetAsync(bacc, 0, nbias * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * H, H), BLOCK_SIZE, H * sizeof(long long), stream>>>(
        grad.data, a->out.data, bacc, (int64_t)B * H, H);
    puf_mm_tn(&grad, &a->concat, &a->proj_wgrad, stream);

    Prec grad_concat = {.data = a->concat.data, .shape = {B, NH_CONCAT}};
    puf_mm_nn(&grad, &ew->proj_w, &grad_concat, stream);

    nh_idemb_grad_kernel<<<grid_size(13 * NH_IDE_ROLE + 5 * NH_IDE_RACE
        + 2 * NH_IDE_GEND + 3 * NH_IDE_ALGN), BLOCK_SIZE, 0, stream>>>(
        a->ide_role_wgrad.data, a->ide_race_wgrad.data, a->ide_gend_wgrad.data,
        a->ide_algn_wgrad.data, grad_concat.data, a->ide_idx.data, B);

    // Local view: wgrad against saved x_local, then the input grad overwrites
    // x_local in place before scattering into the embed table.
    nh_slice_kernel<<<grid_size(B * NH_LOC_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, B, NH_CONCAT, 0, NH_LOC_HID);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LOC_HID, NH_LOC_HID), BLOCK_SIZE, NH_LOC_HID * sizeof(long long), stream>>>(
        a->dv.data, a->loc_out.data, bacc + H, (int64_t)B * NH_LOC_HID, NH_LOC_HID);
    Prec locg = {.data = a->dv.data, .shape = {B, NH_LOC_HID}};
    puf_mm_tn(&locg, &a->loc_h1, &a->loc2_wgrad, stream);
    Prec dh1 = {.data = a->dh.data, .shape = {B, NH_LOC_H1}};
    puf_mm_nn(&locg, &ew->loc2_w, &dh1, stream);
    long long* acc = (long long*)a->bias_scratch.data;
    cudaMemsetAsync(acc, 0, NH_LOC_H1 * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LOC_H1, NH_LOC_H1), BLOCK_SIZE, NH_LOC_H1 * sizeof(long long), stream>>>(
        dh1.data, a->loc_h1.data, acc, (int64_t)B * NH_LOC_H1, NH_LOC_H1);
    nh_fxp_to_precision_kernel<<<grid_size(NH_LOC_H1), BLOCK_SIZE, 0, stream>>>(
        a->loc_bgrad.data, acc, NH_LOC_H1);
    puf_mm_tn(&dh1, &a->x_local, &a->loc_wgrad, stream);
    Prec dx_local = {.data = a->x_local.data, .shape = {B, NH_LOC_IN}};
    puf_mm_nn(&dh1, &ew->loc_w, &dx_local, stream);

    nh_slice_kernel<<<grid_size(B * NH_GLB_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, B, NH_CONCAT, NH_LOC_HID, NH_GLB_HID);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_GLB_HID, NH_GLB_HID), BLOCK_SIZE, NH_GLB_HID * sizeof(long long), stream>>>(
        a->dv.data, a->glb_out.data, bacc + H + NH_LOC_HID, (int64_t)B * NH_GLB_HID, NH_GLB_HID);
    // terrain MLP backward: features are inputs (no grad past terr_tf); the
    // bacc glb2 slot above carries terr2_b's grad.
    Prec glbg = {.data = a->dv.data, .shape = {B, NH_GLB_HID}};
    puf_mm_tn(&glbg, &a->terr_h, &a->terr2_wgrad, stream);
    Prec tdh = {.data = a->dh.data, .shape = {B, NH_TERR_H1}};
    puf_mm_nn(&glbg, &ew->terr2_w, &tdh, stream);
    cudaMemsetAsync(acc, 0, NH_TERR_H1 * sizeof(long long), stream);
    int nterr = B * NH_TERR_H1;
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid(nterr, NH_TERR_H1), BLOCK_SIZE,
        NH_TERR_H1 * sizeof(long long), stream>>>(tdh.data, a->terr_h.data, acc, nterr, NH_TERR_H1);
    nh_fxp_to_precision_kernel<<<grid_size(NH_TERR_H1), BLOCK_SIZE, 0, stream>>>(
        a->terr1_bgrad.data, acc, NH_TERR_H1);
    puf_mm_tn(&tdh, &a->terr_tf, &a->terr1_wgrad, stream);

    nh_min_dv_kernel<<<grid_size(B * NH_INV * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->mvmax.data, a->inv_idx.data,
        0.2f, NH_INV, NH_PAD_GLYPH, NH_MINV_OFF, B);
    nh_entity_backward(a, a->inv_out, a->mh1, a->mvv, &ew->mv1_w, &ew->mv2_w,
        &a->mv1_wgrad, a->mv1_bgrad, &a->mv2_wgrad, a->mv2_bgrad, stream);
#ifdef NH_NOPASS
    nh_passbwd_kernel<<<grid_size((int64_t)B * NH_INV * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->inv_sfeat.data, a->inv_idx.data,
        7, NH_MINV_OFF + 2 * NH_MV, B);
#else
    nh_passbwd_kernel<<<grid_size((int64_t)B * NH_INV * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->inv_sfeat.data, a->inv_idx.data,
        0, NH_MINV_OFF + 2 * NH_MV, B);
#endif
    // pointer-decoder key grads: second consumer of inv_out, summed before
    // the relu mask (both paths read the post-relu slot vectors)
    if (nh_ptr_keygrad != NULL) {
        nh_add_inplace_kernel<<<grid_size(B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
            a->dv.data, nh_ptr_keygrad->data, B * NH_INV_FLAT);
    }
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_INV_FLAT, NH_INV_HID), BLOCK_SIZE, NH_INV_HID * sizeof(long long), stream>>>(
        a->dv.data, a->inv_out.data, bacc + H + NH_LOC_HID + NH_GLB_HID + NH_BL_HID,
        (int64_t)B * NH_INV_FLAT, NH_INV_HID);
    // state-path weight grad: dW_s = dslot^T @ sfeat over the B*55 slot rows
    Prec dsflat = {.data = a->dv.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec sfflat = {.data = a->inv_sfeat.data, .shape = {B * NH_INV, NH_SFEAT}};
    puf_mm_tn(&dsflat, &sfflat, &a->inv1s_wgrad, stream);
    cudaMemsetAsync(a->dTinv_i.data, 0, (size_t)NH_ITBL * NH_INV_HID * sizeof(long long), stream);
    nh_dTinv_scatter_kernel<<<grid_size((int64_t)B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dTinv_i.data, a->dv.data, a->inv_idx.data, (int64_t)B * NH_INV_FLAT, 0);
    nh_fxp_to_precision_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dTinv.data, (long long*)a->dTinv_i.data, NH_ITBL * NH_INV_HID);
    puf_mm_tn(&a->dTinv, &a->e_eff, &a->inv1_wgrad, stream);
    // discovered-type channel: same fused-table backward keyed by true glyph
    cudaMemsetAsync(a->dTtrue_i.data, 0, (size_t)NH_ITBL * NH_INV_HID * sizeof(long long), stream);
    nh_dTinv_scatter_kernel<<<grid_size((int64_t)B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dTtrue_i.data, a->dv.data, a->invt_idx.data, (int64_t)B * NH_INV_FLAT, 1);
    nh_fxp_to_precision_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dTtrue.data, (long long*)a->dTtrue_i.data, NH_ITBL * NH_INV_HID);
    puf_mm_tn(&a->dTtrue, &a->e_eff, &a->invt_wgrad, stream);

    // Blstats branch (raw-feature slice of concat has no upstream params)
    nh_slice_kernel<<<grid_size(B * NH_BL_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, B, NH_CONCAT, NH_LOC_HID + NH_GLB_HID, NH_BL_HID);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_BL_HID, NH_BL_HID), BLOCK_SIZE, NH_BL_HID * sizeof(long long), stream>>>(
        a->dv.data, a->bl_out.data, bacc + H + NH_LOC_HID + NH_GLB_HID,
        (int64_t)B * NH_BL_HID, NH_BL_HID);
    Prec blg = {.data = a->dv.data, .shape = {B, NH_BL_HID}};
    puf_mm_tn(&blg, &a->bl_feats, &a->bl_wgrad, stream);

    // Message branch: scatter (1/sqrt(count+1))*dout into the trigram embedding
    // grad (fixed-point). Reads its grad straight off the concat-grad slice;
    // ids saved from the forward, so no obs re-read.
    cudaMemsetAsync(a->dmsg_acc.data, 0, (size_t)NH_MSG_VOCAB * NH_MSG_HID * sizeof(long long), stream);
    nh_msg_bwd_kernel<<<B, NH_MSG_HID, 0, stream>>>(
        (long long*)a->dmsg_acc.data, grad_concat.data, a->msg_ids.data, B);
    nh_fxp_to_precision_kernel<<<grid_size(NH_MSG_VOCAB * NH_MSG_HID), BLOCK_SIZE, 0, stream>>>(
        a->msg_wgrad.data, (long long*)a->dmsg_acc.data, NH_MSG_VOCAB * NH_MSG_HID);

    int dE_n = NH_GLYPH_VOCAB * NH_EMBED_DIM;
    // class-crop backward: dx_local scatters into the 9x8 class table only
    cudaMemsetAsync(a->locc_acc.data, 0, NH_LOCC_CLASSES * NH_LOCC_DIM * sizeof(long long), stream);
    int blocks = (grid_size(B * NH_LOC_IN) + 7) / 8;
    nh_loc3_scatter_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
        (long long*)a->locc_acc.data, dx_local.data, a->crop_glyph.data, nh_locc_lut_dev, B);
    nh_fxp_to_precision_kernel<<<grid_size(NH_LOCC_CLASSES * NH_LOCC_DIM), BLOCK_SIZE, 0, stream>>>(
        a->locc_wgrad.data, (long long*)a->locc_acc.data, NH_LOCC_CLASSES * NH_LOCC_DIM);

    puf_mm_nn(&a->dTinv, &ew->inv1_w, &a->embed_wgrad, stream);

    puf_mm_nn(&a->dTtrue, &ew->invt_w, &a->dE_tmp, stream);
    nh_add_inplace_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, a->dE_tmp.data, dE_n);

    // spell-embed channel: scatter its concat-grad slice into dE (reuse dE_i)
    cudaMemsetAsync(a->dE_i.data, 0, (size_t)NH_GLYPH_VOCAB * NH_EMBED_DIM * sizeof(long long), stream);
    nh_min_dv_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->spvmax.data, a->spell_idx.data,
        0.25f, NH_SPELL_SLOTS, -1, NH_SPELL_CONCAT_OFF, B);
    nh_entity_backward(a, a->spk_keys, a->sph1, a->spv, &ew->spm1_w, &ew->spm2_w,
        &a->spm1_wgrad, a->spm1_bgrad, &a->spm2_wgrad, a->spm2_bgrad, stream);
    nh_sp2_dk_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_SPKEY), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, nh_ptr_spkeygrad != NULL ? nh_ptr_spkeygrad->data : NULL,
        a->spk_keys.data, B);
    nh_spkey_dE_kernel<<<grid_size(B * NH_SPELL_SLOTS * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dE_i.data, a->dv.data, ew->spk_w.data, a->spell_idx.data, B);
    Prec dk = {.data = a->dv.data, .shape = {B * NH_SPELL_SLOTS, NH_SPKEY}};
    Prec spell = {.data = a->spk_in.data, .shape = {B * NH_SPELL_SLOTS, NH_SPIN}};
    puf_mm_tn(&dk, &spell, &a->spk_wgrad, stream);
    nh_fxp_to_precision_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->dE_tmp.data, (long long*)a->dE_i.data, NH_GLYPH_VOCAB * NH_EMBED_DIM);
    nh_add_inplace_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, a->dE_tmp.data, dE_n);
    // monster stream
    nh_min_dv_kernel<<<grid_size(B * NH_LABK * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->mvmaxm.data, a->lm_gid.data,
        0.25f, NH_LABK, -1, NH_MLM_OFF, B);
    nh_entity_backward(a, a->mrp, a->mh1m, a->mvm, &ew->mm1_w, &ew->mm2_w,
        &a->mm1_wgrad, a->mm1_bgrad, &a->mm2_wgrad, a->mm2_bgrad, stream);
    nh_min_sgate_bwd_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->lm_tok.data, a->lm_gid.data,
        0, NH_MLM_OFF + 2 * NH_MV, B);
    cudaMemsetAsync(acc, 0, NH_INV_HID * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID), BLOCK_SIZE, NH_INV_HID * sizeof(long long), stream>>>(
        a->dv.data, a->mrp.data, acc,
        (int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID);
    nh_fxp_to_precision_kernel<<<grid_size(NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->mr_bgrad.data, acc, NH_INV_HID);
    Prec mtok = {.data = a->lm_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec dmr = {.data = a->dv.data, .shape = {B * NH_LABK, NH_INV_HID}};
    puf_mm_tn(&dmr, &mtok, &a->mr_wgrad, stream);
    puf_mm_nn(&dmr, &ew->mr_w, &mtok, stream);
    // item stream
    nh_min_dv_kernel<<<grid_size(B * NH_LABK * NH_MV), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->mvmaxi.data, a->li_gid.data,
        0.25f, NH_LABK, -1, NH_MLI_OFF, B);
    nh_entity_backward(a, a->irp, a->mh1i, a->mvi, &ew->im1_w, &ew->im2_w,
        &a->im1_wgrad, a->im1_bgrad, &a->im2_wgrad, a->im2_bgrad, stream);
    nh_min_sgate_bwd_kernel<<<grid_size(B * NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->dv.data, grad_concat.data, a->li_tok.data, a->li_gid.data,
        1, NH_MLI_OFF + 2 * NH_MV, B);
    cudaMemsetAsync(acc, 0, NH_INV_HID * sizeof(long long), stream);
    nh_relu_bias_bwd_kernel<<<nh_colsum_grid((int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID), BLOCK_SIZE, NH_INV_HID * sizeof(long long), stream>>>(
        a->dv.data, a->irp.data, acc,
        (int64_t)B * NH_LABK * NH_INV_HID, NH_INV_HID);
    nh_fxp_to_precision_kernel<<<grid_size(NH_INV_HID), BLOCK_SIZE, 0, stream>>>(
        a->ir_bgrad.data, acc, NH_INV_HID);
    Prec itok = {.data = a->li_tok.data, .shape = {B * NH_LABK, NH_LAB_IN}};
    Prec dir = {.data = a->dv.data, .shape = {B * NH_LABK, NH_INV_HID}};
    puf_mm_tn(&dir, &itok, &a->ir_wgrad, stream);
    puf_mm_nn(&dir, &ew->ir_w, &itok, stream);
    // Both token buffers now hold their gradients.
    cudaMemsetAsync(a->dE_i.data, 0, (size_t)NH_GLYPH_VOCAB * NH_EMBED_DIM * sizeof(long long), stream);
    nh_lab_dE_scatter_kernel<<<grid_size(B * NH_LABK * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dE_i.data, a->lm_tok.data, a->lm_gid.data, B);
    nh_lab_dE_scatter_kernel<<<grid_size(B * NH_LABK * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        (long long*)a->dE_i.data, a->li_tok.data, a->li_gid.data, B);
    nh_fxp_to_precision_kernel<<<grid_size(NH_GLYPH_VOCAB * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->dE_tmp.data, (long long*)a->dE_i.data, NH_GLYPH_VOCAB * NH_EMBED_DIM);
    nh_add_inplace_kernel<<<grid_size(dE_n), BLOCK_SIZE, 0, stream>>>(
        a->embed_wgrad.data, a->dE_tmp.data, dE_n);

    // dE_eff complete: embed_wgrad doubles as dE_res (identity path); factor
    // tables get deterministic CSR row sums of the same buffer
    nh_ekind_grad_kernel<<<grid_size(NH_NKIND * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->ekind_wgrad.data, a->embed_wgrad.data);
    nh_esub_grad_kernel<<<grid_size(NH_NSUB * NH_EMBED_DIM), BLOCK_SIZE, 0, stream>>>(
        a->esub_wgrad.data, a->embed_wgrad.data);

    nh_bias_flush_kernel<<<grid_size(nbias), BLOCK_SIZE, 0, stream>>>(
        bacc, a->proj_bgrad.data, H, a->loc2_bgrad.data, NH_LOC_HID,
        a->terr2_bgrad.data, NH_GLB_HID, a->bl_bgrad.data, NH_BL_HID,
        a->inv1_bgrad.data, NH_INV_HID);
}

static void nethack_encoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    puf_normal_init(&ew->embed_w, 1.0f, (*seed)++, stream);
    // zero factors: E_eff == E_res at init, function-identical to the
    // unfactorized baseline; sharing grows in only where gradients ask
    cudaMemsetAsync(ew->ekind_w.data, 0, numel(ew->ekind_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->esub_w.data, 0, numel(ew->esub_w.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->loc_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->loc_b.data, 0, numel(ew->loc_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->loc2_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->loc2_b.data, 0, numel(ew->loc2_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->terr1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->terr1_b.data, 0, numel(ew->terr1_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->terr2_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->terr2_b.data, 0, numel(ew->terr2_b.shape) * sizeof(precision_t), stream);
    puf_normal_init(&ew->locc_w, 1.0f, (*seed)++, stream); // class table = embedding idiom
    puf_kaiming_init(&ew->inv1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->inv1_b.data, 0, numel(ew->inv1_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->inv1s_w, 1.0f, (*seed)++, stream);
    // zero: discovered-type channel starts as an exact no-op (ekind_w idiom)
    cudaMemsetAsync(ew->invt_w.data, 0, numel(ew->invt_w.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->bl_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->bl_b.data, 0, numel(ew->bl_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->proj_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->proj_b.data, 0, numel(ew->proj_b.shape) * sizeof(precision_t), stream);
    puf_normal_init(&ew->msg_w, 1.0f, (*seed)++, stream); // trigram embedding
    { // NH_MSG_INIT=<file>: pretrained trigram table (float32, NH_MSG_VOCAB x NH_MSG_HID row-major)
        const char* mp = getenv("NH_MSG_INIT");
        size_t mn = (size_t)NH_MSG_VOCAB * NH_MSG_HID;
        if (mp && *mp) {
            FILE* mf = fopen(mp, "rb");
            float* mh = (float*)malloc(mn * sizeof(float));
            if (!mf || fread(mh, sizeof(float), mn, mf) != mn) { fprintf(stderr, "NH_MSG_INIT: cannot read %s\n", mp); exit(1); }
            fclose(mf);
            float* md; cudaMalloc(&md, mn * sizeof(float));
            cudaMemcpyAsync(md, mh, mn * sizeof(float), cudaMemcpyHostToDevice, stream);
            cast<<<grid_size(mn), BLOCK_SIZE, 0, stream>>>(ew->msg_w.data, md, mn);
            cudaStreamSynchronize(stream); cudaFree(md); free(mh);
            fprintf(stderr, "NH_MSG_INIT: loaded %s (%zu values)\n", mp, mn);
        }
#ifdef NH_MSG_FROZEN
        if (!nh_msg_w0_dev) cudaMalloc(&nh_msg_w0_dev, mn * sizeof(precision_t));
        cudaMemcpyAsync(nh_msg_w0_dev, ew->msg_w.data, mn * sizeof(precision_t), cudaMemcpyDeviceToDevice, stream);
#endif
    }
    puf_kaiming_init(&ew->spk_w, 1.0f, (*seed)++, stream); // spell slot-rep projection
    puf_kaiming_init(&ew->spm1_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->spm1_b.data, 0, numel(ew->spm1_b.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->spm2_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->spm2_b.data, 0, numel(ew->spm2_b.shape) * sizeof(precision_t), stream);
    // zero: the identity channel starts as an exact no-op (ekind_w idiom)
    cudaMemsetAsync(ew->ide_role_w.data, 0, numel(ew->ide_role_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_race_w.data, 0, numel(ew->ide_race_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_gend_w.data, 0, numel(ew->ide_gend_w.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ide_algn_w.data, 0, numel(ew->ide_algn_w.shape) * sizeof(precision_t), stream);
    puf_kaiming_init(&ew->mv1_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->mv2_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->mr_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->mm1_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->mm2_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->ir_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->im1_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&ew->im2_w, 1.0f, (*seed)++, stream);
    cudaMemsetAsync(ew->mv1_b.data, 0, numel(ew->mv1_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->mv2_b.data, 0, numel(ew->mv2_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->mr_b.data, 0, numel(ew->mr_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->mm1_b.data, 0, numel(ew->mm1_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->mm2_b.data, 0, numel(ew->mm2_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->ir_b.data, 0, numel(ew->ir_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->im1_b.data, 0, numel(ew->im1_b.shape) * sizeof(precision_t), stream);
    cudaMemsetAsync(ew->im2_b.data, 0, numel(ew->im2_b.shape) * sizeof(precision_t), stream);
}

// Param and grad registration orders must match pairwise (muon walks both flat).
static void nethack_encoder_reg_params(void* w, Allocator* alloc) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    ew->embed_w = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    ew->ekind_w = {.shape = {NH_NKIND, NH_EMBED_DIM}};
    ew->esub_w = {.shape = {NH_NSUB, NH_EMBED_DIM}};
    ew->loc_w = {.shape = {NH_LOC_H1, NH_LOC_IN}};
    ew->loc_b = {.shape = {NH_LOC_H1}};
    ew->loc2_w = {.shape = {NH_LOC_HID, NH_LOC_H1}};
    ew->loc2_b = {.shape = {NH_LOC_HID}};
    ew->terr1_w = {.shape = {NH_TERR_H1, NH_TERRF}};
    ew->terr1_b = {.shape = {NH_TERR_H1}};
    ew->terr2_w = {.shape = {NH_GLB_HID, NH_TERR_H1}};
    ew->terr2_b = {.shape = {NH_GLB_HID}};
    ew->locc_w = {.shape = {NH_LOCC_CLASSES, NH_LOCC_DIM}};
    ew->inv1_w = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    ew->inv1_b = {.shape = {NH_INV_HID}};
    ew->inv1s_w = {.shape = {NH_INV_HID, NH_SFEAT}};
    ew->invt_w = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    ew->bl_w = {.shape = {NH_BL_HID, NH_BL_FEAT}};
    ew->bl_b = {.shape = {NH_BL_HID}};
    ew->proj_w = {.shape = {ew->hidden, NH_CONCAT}};
    ew->proj_b = {.shape = {ew->hidden}};
    ew->msg_w = {.shape = {NH_MSG_VOCAB, NH_MSG_HID}};
    ew->spk_w = {.shape = {NH_SPKEY, NH_SPIN}};
    ew->spm1_w = {.shape = {NH_SPM, NH_SPKEY}};
    ew->spm1_b = {.shape = {NH_SPM}};
    ew->spm2_w = {.shape = {NH_SPM, NH_SPM}};
    ew->spm2_b = {.shape = {NH_SPM}};
    ew->ide_role_w = {.shape = {13, NH_IDE_ROLE}}; // 208, mult of 8
    ew->ide_race_w = {.shape = {5, NH_IDE_RACE}}; // 40
    ew->ide_gend_w = {.shape = {2, NH_IDE_GEND}}; // 16
    ew->ide_algn_w = {.shape = {3, NH_IDE_ALGN}}; // 24
    ew->mv1_w = {.shape = {NH_MV, NH_INV_HID}}; ew->mv1_b = {.shape = {NH_MV}};
    ew->mv2_w = {.shape = {NH_MV, NH_MV}};      ew->mv2_b = {.shape = {NH_MV}};
    ew->mr_w = {.shape = {NH_INV_HID, NH_LAB_IN}}; ew->mr_b = {.shape = {NH_INV_HID}};
    ew->mm1_w = {.shape = {NH_MV, NH_INV_HID}}; ew->mm1_b = {.shape = {NH_MV}};
    ew->mm2_w = {.shape = {NH_MV, NH_MV}};      ew->mm2_b = {.shape = {NH_MV}};
    ew->ir_w = {.shape = {NH_INV_HID, NH_LAB_IN}}; ew->ir_b = {.shape = {NH_INV_HID}};
    ew->im1_w = {.shape = {NH_MV, NH_INV_HID}}; ew->im1_b = {.shape = {NH_MV}};
    ew->im2_w = {.shape = {NH_MV, NH_MV}};      ew->im2_b = {.shape = {NH_MV}};
    alloc_register(alloc, &ew->embed_w);
    alloc_register(alloc, &ew->ekind_w);
    alloc_register(alloc, &ew->esub_w);
    alloc_register(alloc, &ew->loc_w);
    alloc_register(alloc, &ew->loc2_w);
    alloc_register(alloc, &ew->terr1_w);
    alloc_register(alloc, &ew->terr2_w);
    alloc_register(alloc, &ew->locc_w);
    alloc_register(alloc, &ew->inv1_w);
    alloc_register(alloc, &ew->invt_w);
    alloc_register(alloc, &ew->inv1s_w);
    alloc_register(alloc, &ew->bl_w);
    alloc_register(alloc, &ew->proj_w);
    alloc_register(alloc, &ew->msg_w);
    alloc_register(alloc, &ew->spk_w);
    alloc_register(alloc, &ew->ide_role_w);
    alloc_register(alloc, &ew->ide_race_w);
    alloc_register(alloc, &ew->ide_gend_w);
    alloc_register(alloc, &ew->ide_algn_w);
    alloc_register(alloc, &ew->mr_w);
    alloc_register(alloc, &ew->ir_w);
    alloc_register(alloc, &ew->spm1_w);
    alloc_register(alloc, &ew->mv1_w);
    alloc_register(alloc, &ew->mm1_w);
    alloc_register(alloc, &ew->im1_w);
    alloc_register(alloc, &ew->spm2_w);
    alloc_register(alloc, &ew->mv2_w);
    alloc_register(alloc, &ew->mm2_w);
    alloc_register(alloc, &ew->im2_w);
    alloc_register(alloc, &ew->loc_b);
    alloc_register(alloc, &ew->loc2_b);
    alloc_register(alloc, &ew->terr1_b);
    alloc_register(alloc, &ew->terr2_b);
    alloc_register(alloc, &ew->inv1_b);
    alloc_register(alloc, &ew->bl_b);
    alloc_register(alloc, &ew->proj_b);
    alloc_register(alloc, &ew->mr_b);
    alloc_register(alloc, &ew->ir_b);
    alloc_register(alloc, &ew->spm1_b);
    alloc_register(alloc, &ew->mv1_b);
    alloc_register(alloc, &ew->mm1_b);
    alloc_register(alloc, &ew->im1_b);
    alloc_register(alloc, &ew->spm2_b);
    alloc_register(alloc, &ew->mv2_b);
    alloc_register(alloc, &ew->mm2_b);
    alloc_register(alloc, &ew->im2_b);
}

static void nethack_encoder_reg_train(void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;
    *a = {};

    a->crop_glyph = {.shape = {B_TT, NH_CGRID}};
    a->e_eff = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->x_local = {.shape = {B_TT, NH_LOC_IN}};
    a->terr_tf = {.shape = {B_TT, NH_TERRF}};
    a->terr_h = {.shape = {B_TT, NH_TERR_H1}};

    a->locc_acc = {.shape = {NH_LOCC_CLASSES * NH_LOCC_DIM}};
    a->inv_idx = {.shape = {B_TT, NH_INV}};
    a->spell_idx = {.shape = {B_TT, 8}};
    a->invt_idx = {.shape = {B_TT, NH_INV}};
    a->inv_sfeat = {.shape = {B_TT, NH_INV * NH_SFEAT}};
    a->inv_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->invt_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->inv_out = {.shape = {B_TT, NH_INV_FLAT}};
    a->loc_out = {.shape = {B_TT, NH_LOC_HID}};
    a->loc_h1 = {.shape = {B_TT, NH_LOC_H1}};
    int width = max(NH_LOC_H1, max(NH_TERR_H1, 2 * NH_MV));
    a->bias_scratch = {.shape = {width}};
    a->glb_out = {.shape = {B_TT, NH_GLB_HID}};
    a->bl_feats = {.shape = {B_TT, NH_BL_FEAT}};
    a->bl_out = {.shape = {B_TT, NH_BL_HID}};
    a->msg_ids = {.shape = {B_TT, NH_MSG_LEN}};
    a->msg_out = {.shape = {B_TT, NH_MSG_HID}};
    a->spk_in = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPIN}};
    a->spk_keys = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPKEY}};

    a->sph1 = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPM}};

    a->spv = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPM}};

    a->spvmax = {.shape = {B_TT, NH_SPM}};

    a->ide_idx = {.shape = {B_TT, 4}};
    a->lm_tok = {.shape = {B_TT, NH_LABK * NH_LAB_IN}};
    a->lm_gid = {.shape = {B_TT, NH_LABK}};
    a->li_tok = {.shape = {B_TT, NH_LABK * NH_LAB_IN}};
    a->li_gid = {.shape = {B_TT, NH_LABK}};
    a->concat = {.shape = {B_TT, NH_CONCAT}};
    a->out = {.shape = {B_TT, ew->hidden}};
    alloc_register(acts,&a->crop_glyph);
    alloc_register(acts,&a->e_eff);
    alloc_register(acts,&a->x_local);
    alloc_register(acts,&a->terr_tf);   alloc_register(acts,&a->terr_h);

    alloc_register(acts,&a->locc_acc);
    alloc_register(acts,&a->inv_idx);   alloc_register(acts,&a->invt_idx);
    alloc_register(acts,&a->spell_idx);
    alloc_register(acts,&a->spk_in);    alloc_register(acts,&a->spk_keys);

    alloc_register(acts,&a->sph1);
    alloc_register(acts,&a->spv);
    alloc_register(acts,&a->spvmax);

    alloc_register(acts,&a->ide_idx);
    alloc_register(acts,&a->inv_sfeat);
    alloc_register(acts,&a->inv_T);     alloc_register(acts,&a->invt_T);
    alloc_register(acts,&a->inv_out);
    alloc_register(acts,&a->loc_out);   alloc_register(acts,&a->glb_out);
    alloc_register(acts,&a->bl_feats);  alloc_register(acts,&a->bl_out);
    alloc_register(acts,&a->msg_ids);   alloc_register(acts,&a->msg_out);
    alloc_register(acts,&a->lm_tok);
    alloc_register(acts,&a->lm_gid);
    alloc_register(acts,&a->li_tok);
    alloc_register(acts,&a->li_gid);
    alloc_register(acts,&a->concat);    alloc_register(acts,&a->out);

    a->dTinv = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dTinv_i = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dTtrue = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dTtrue_i = {.shape = {NH_ITBL, NH_INV_HID}};
    a->dE_tmp = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->dE_i = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->loc2_wgrad = {.shape = {NH_LOC_HID, NH_LOC_H1}};
    a->loc2_bgrad = {.shape = {NH_LOC_HID}};
    a->dmsg_acc = {.shape = {NH_MSG_VOCAB * NH_MSG_HID}};
    a->bias_acc = {.shape = {
        ew->hidden + NH_LOC_HID + NH_GLB_HID + NH_BL_HID + NH_INV_HID}};

    a->mh1 = {.shape = {B_TT, NH_INV * NH_MV}};
    a->dh = {.shape = {B_TT, NH_INV * NH_MV}};
    a->mvv = {.shape = {B_TT, NH_INV * NH_MV}};
    a->dv = {.shape = {B_TT, NH_INV * NH_MV}};
    a->mvmax = {.shape = {B_TT, NH_MV}};
    a->mrp = {.shape = {B_TT, NH_LABK * NH_INV_HID}};
    a->mh1m = {.shape = {B_TT, NH_LABK * NH_MV}};
    a->mvm = {.shape = {B_TT, NH_LABK * NH_MV}};
    a->mvmaxm = {.shape = {B_TT, NH_MV}};
    a->irp = {.shape = {B_TT, NH_LABK * NH_INV_HID}};
    a->mh1i = {.shape = {B_TT, NH_LABK * NH_MV}};
    a->mvi = {.shape = {B_TT, NH_LABK * NH_MV}};
    a->mvmaxi = {.shape = {B_TT, NH_MV}};

    a->mv1_wgrad = {.shape = {NH_MV, NH_INV_HID}}; a->mv1_bgrad = {.shape = {NH_MV}};
    a->mv2_wgrad = {.shape = {NH_MV, NH_MV}};      a->mv2_bgrad = {.shape = {NH_MV}};
    a->mr_wgrad = {.shape = {NH_INV_HID, NH_LAB_IN}}; a->mr_bgrad = {.shape = {NH_INV_HID}};
    a->mm1_wgrad = {.shape = {NH_MV, NH_INV_HID}}; a->mm1_bgrad = {.shape = {NH_MV}};
    a->mm2_wgrad = {.shape = {NH_MV, NH_MV}};      a->mm2_bgrad = {.shape = {NH_MV}};
    a->ir_wgrad = {.shape = {NH_INV_HID, NH_LAB_IN}}; a->ir_bgrad = {.shape = {NH_INV_HID}};
    a->im1_wgrad = {.shape = {NH_MV, NH_INV_HID}}; a->im1_bgrad = {.shape = {NH_MV}};
    a->im2_wgrad = {.shape = {NH_MV, NH_MV}};      a->im2_bgrad = {.shape = {NH_MV}};
    alloc_register(acts,&a->mh1); alloc_register(acts,&a->dh);
    alloc_register(acts,&a->mvv); alloc_register(acts,&a->dv); alloc_register(acts,&a->mvmax);
    alloc_register(acts,&a->mrp);
    alloc_register(acts,&a->mh1m);
    alloc_register(acts,&a->mvm);  alloc_register(acts,&a->mvmaxm);
    alloc_register(acts,&a->irp);
    alloc_register(acts,&a->mh1i);
    alloc_register(acts,&a->mvi);  alloc_register(acts,&a->mvmaxi);


    alloc_register(acts,&a->dTinv);     alloc_register(acts,&a->dTinv_i);
    alloc_register(acts,&a->dTtrue);    alloc_register(acts,&a->dTtrue_i);
    alloc_register(acts,&a->dE_tmp);    alloc_register(acts,&a->dE_i);
    alloc_register(acts,&a->loc_h1);
    alloc_register(acts,&a->bias_scratch);
    alloc_register(acts,&a->dmsg_acc);
    alloc_register(acts,&a->bias_acc);
    a->embed_wgrad = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->ekind_wgrad = {.shape = {NH_NKIND, NH_EMBED_DIM}};
    a->esub_wgrad = {.shape = {NH_NSUB, NH_EMBED_DIM}};
    a->loc_wgrad = {.shape = {NH_LOC_H1, NH_LOC_IN}};
    a->loc_bgrad = {.shape = {NH_LOC_H1}};
    a->terr1_wgrad = {.shape = {NH_TERR_H1, NH_TERRF}};
    a->terr1_bgrad = {.shape = {NH_TERR_H1}};
    a->terr2_wgrad = {.shape = {NH_GLB_HID, NH_TERR_H1}};
    a->terr2_bgrad = {.shape = {NH_GLB_HID}};
    a->locc_wgrad = {.shape = {NH_LOCC_CLASSES, NH_LOCC_DIM}};
    a->inv1_wgrad = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    a->inv1_bgrad = {.shape = {NH_INV_HID}};
    a->inv1s_wgrad = {.shape = {NH_INV_HID, NH_SFEAT}};
    a->invt_wgrad = {.shape = {NH_INV_HID, NH_EMBED_DIM}};
    a->bl_wgrad = {.shape = {NH_BL_HID, NH_BL_FEAT}};
    a->bl_bgrad = {.shape = {NH_BL_HID}};
    a->proj_wgrad = {.shape = {ew->hidden, NH_CONCAT}};
    a->proj_bgrad = {.shape = {ew->hidden}};
    a->msg_wgrad = {.shape = {NH_MSG_VOCAB, NH_MSG_HID}};
    a->spk_wgrad = {.shape = {NH_SPKEY, NH_SPIN}};
    a->spm1_wgrad = {.shape = {NH_SPM, NH_SPKEY}};
    a->spm1_bgrad = {.shape = {NH_SPM}};
    a->spm2_wgrad = {.shape = {NH_SPM, NH_SPM}};
    a->spm2_bgrad = {.shape = {NH_SPM}};
    a->ide_role_wgrad = {.shape = {13, NH_IDE_ROLE}};
    a->ide_race_wgrad = {.shape = {5, NH_IDE_RACE}};
    a->ide_gend_wgrad = {.shape = {2, NH_IDE_GEND}};
    a->ide_algn_wgrad = {.shape = {3, NH_IDE_ALGN}};
    alloc_register(grads, &a->embed_wgrad);
    alloc_register(grads, &a->ekind_wgrad);
    alloc_register(grads, &a->esub_wgrad);
    alloc_register(grads, &a->loc_wgrad);
    alloc_register(grads, &a->loc2_wgrad);
    alloc_register(grads, &a->terr1_wgrad);
    alloc_register(grads, &a->terr2_wgrad);
    alloc_register(grads, &a->locc_wgrad);
    alloc_register(grads, &a->inv1_wgrad);
    alloc_register(grads, &a->invt_wgrad);
    alloc_register(grads, &a->inv1s_wgrad);
    alloc_register(grads, &a->bl_wgrad);
    alloc_register(grads, &a->proj_wgrad);
    alloc_register(grads, &a->msg_wgrad);
    alloc_register(grads, &a->spk_wgrad);
    alloc_register(grads, &a->ide_role_wgrad);
    alloc_register(grads, &a->ide_race_wgrad);
    alloc_register(grads, &a->ide_gend_wgrad);
    alloc_register(grads, &a->ide_algn_wgrad);
    alloc_register(grads, &a->mr_wgrad);
    alloc_register(grads, &a->ir_wgrad);
    alloc_register(grads, &a->spm1_wgrad);
    alloc_register(grads, &a->mv1_wgrad);
    alloc_register(grads, &a->mm1_wgrad);
    alloc_register(grads, &a->im1_wgrad);
    alloc_register(grads, &a->spm2_wgrad);
    alloc_register(grads, &a->mv2_wgrad);
    alloc_register(grads, &a->mm2_wgrad);
    alloc_register(grads, &a->im2_wgrad);
    alloc_register(grads, &a->loc_bgrad);
    alloc_register(grads, &a->loc2_bgrad);
    alloc_register(grads, &a->terr1_bgrad);
    alloc_register(grads, &a->terr2_bgrad);
    alloc_register(grads, &a->inv1_bgrad);
    alloc_register(grads, &a->bl_bgrad);
    alloc_register(grads, &a->proj_bgrad);
    alloc_register(grads, &a->mr_bgrad);
    alloc_register(grads, &a->ir_bgrad);
    alloc_register(grads, &a->spm1_bgrad);
    alloc_register(grads, &a->mv1_bgrad);
    alloc_register(grads, &a->mm1_bgrad);
    alloc_register(grads, &a->im1_bgrad);
    alloc_register(grads, &a->spm2_bgrad);
    alloc_register(grads, &a->mv2_bgrad);
    alloc_register(grads, &a->mm2_bgrad);
    alloc_register(grads, &a->im2_bgrad);
    nh_enc_last = a;
}

static void nethack_encoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    NethackEncoderWeights* ew = (NethackEncoderWeights*)w;
    NethackEncoderActivations* a = (NethackEncoderActivations*)activations;

    a->crop_glyph = {.shape = {B, NH_CGRID}};
    a->e_eff = {.shape = {NH_GLYPH_VOCAB, NH_EMBED_DIM}};
    a->x_local = {.shape = {B, NH_LOC_IN}};
    a->terr_tf = {.shape = {B, NH_TERRF}};
    a->terr_h = {.shape = {B, NH_TERR_H1}};
    a->inv_idx = {.shape = {B, NH_INV}};
    a->invt_idx = {.shape = {B, NH_INV}};
    a->spell_idx = {.shape = {B, 8}};
    a->inv_sfeat = {.shape = {B, NH_INV * NH_SFEAT}};
    a->inv_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->invt_T = {.shape = {NH_ITBL, NH_INV_HID}};
    a->inv_out = {.shape = {B, NH_INV_FLAT}};
    a->loc_out = {.shape = {B, NH_LOC_HID}};
    a->loc_h1 = {.shape = {B, NH_LOC_H1}};
    a->mh1 = {.shape = {B, NH_INV * NH_MV}};
    a->mvv = {.shape = {B, NH_INV * NH_MV}}; a->mvmax = {.shape = {B, NH_MV}};
    a->mrp = {.shape = {B, NH_LABK * NH_INV_HID}};
    a->mh1m = {.shape = {B, NH_LABK * NH_MV}};
    a->mvm = {.shape = {B, NH_LABK * NH_MV}}; a->mvmaxm = {.shape = {B, NH_MV}};
    a->irp = {.shape = {B, NH_LABK * NH_INV_HID}};
    a->mh1i = {.shape = {B, NH_LABK * NH_MV}};
    a->mvi = {.shape = {B, NH_LABK * NH_MV}}; a->mvmaxi = {.shape = {B, NH_MV}};
    a->glb_out = {.shape = {B, NH_GLB_HID}};
    a->bl_feats = {.shape = {B, NH_BL_FEAT}};
    a->bl_out = {.shape = {B, NH_BL_HID}};
    a->msg_ids = {.shape = {B, NH_MSG_LEN}};
    a->msg_out = {.shape = {B, NH_MSG_HID}};
    a->spk_in = {.shape = {B, NH_SPELL_SLOTS * NH_SPIN}};
    a->spk_keys = {.shape = {B, NH_SPELL_SLOTS * NH_SPKEY}};
    a->sph1 = {.shape = {B, NH_SPELL_SLOTS * NH_SPM}};
    a->spv = {.shape = {B, NH_SPELL_SLOTS * NH_SPM}};
    a->spvmax = {.shape = {B, NH_SPM}};
    a->ide_idx = {.shape = {B, 4}};
    a->lm_tok = {.shape = {B, NH_LABK * NH_LAB_IN}};
    a->lm_gid = {.shape = {B, NH_LABK}};
    a->li_tok = {.shape = {B, NH_LABK * NH_LAB_IN}};
    a->li_gid = {.shape = {B, NH_LABK}};
    a->concat = {.shape = {B, NH_CONCAT}};
    a->out = {.shape = {B, ew->hidden}};
    alloc_register(alloc,&a->crop_glyph);
    alloc_register(alloc,&a->e_eff);
    alloc_register(alloc,&a->x_local);
    alloc_register(alloc,&a->terr_tf);   alloc_register(alloc,&a->terr_h);
    alloc_register(alloc,&a->inv_idx);   alloc_register(alloc,&a->invt_idx);
    alloc_register(alloc,&a->spell_idx);
    alloc_register(alloc,&a->ide_idx);
    alloc_register(alloc,&a->inv_sfeat);
    alloc_register(alloc,&a->inv_T);     alloc_register(alloc,&a->invt_T);
    alloc_register(alloc,&a->inv_out);
    alloc_register(alloc,&a->loc_out);   alloc_register(alloc,&a->glb_out);
    alloc_register(alloc,&a->loc_h1);
    alloc_register(alloc,&a->mh1); alloc_register(alloc,&a->mvv); alloc_register(alloc,&a->mvmax);
    alloc_register(alloc,&a->mrp); alloc_register(alloc,&a->mh1m);
    alloc_register(alloc,&a->mvm); alloc_register(alloc,&a->mvmaxm);
    alloc_register(alloc,&a->irp); alloc_register(alloc,&a->mh1i);
    alloc_register(alloc,&a->mvi); alloc_register(alloc,&a->mvmaxi);
    alloc_register(alloc,&a->bl_feats);  alloc_register(alloc,&a->bl_out);
    alloc_register(alloc,&a->msg_ids);   alloc_register(alloc,&a->msg_out);
    alloc_register(alloc,&a->spk_in);    alloc_register(alloc,&a->spk_keys);
    alloc_register(alloc,&a->sph1);
    alloc_register(alloc,&a->spv);
    alloc_register(alloc,&a->spvmax);
    alloc_register(alloc,&a->lm_tok);
    alloc_register(alloc,&a->lm_gid);
    alloc_register(alloc,&a->li_tok);
    alloc_register(alloc,&a->li_gid);
    alloc_register(alloc,&a->concat);    alloc_register(alloc,&a->out);
    nh_enc_last = a;
}

static void* nethack_encoder_create_weights(void* self) {
    Encoder* e = (Encoder*)self;
    return nethack_encoder_create(e->in_dim, e->out_dim);
}

static void create_nethack_encoder(Encoder* enc) {
    *enc = Encoder{
        .forward = nethack_encoder_forward,
        .backward = nethack_encoder_backward,
        .init_weights = nethack_encoder_init_weights,
        .reg_params = nethack_encoder_reg_params,
        .reg_train = nethack_encoder_reg_train,
        .reg_rollout = nethack_encoder_reg_rollout,
        .create_weights = nethack_encoder_create_weights,
        .in_dim = enc->in_dim, .out_dim = enc->out_dim,
        .activation_size = sizeof(NethackEncoderActivations),
    };
}

// Inventory heads share slot keys. Each verb has a normalized query and
// a learned log temperature. Spell selection uses a separate dot product.
static const int NH_DIRS = 8;
static const int NH_DIRHEADS = 6; // move|run|kick|throw|zap|apply
static const int NH_HEADS = 12;
static const int NH_SLOT_OD = NH_HEADS * NH_INV; // 660 slot logits
static const int NH_DEC_OD = NH_ACTIONS + NH_SLOT_OD + NH_DIRHEADS * NH_DIRS
                                + NH_SPELL_SLOTS; // logits: verbs|slots|dirs|spell
static const int NH_DEC_LIN = NH_ACTIONS + NH_DIRHEADS * NH_DIRS + 1; // verbs|dirs|value
static const int NH_DEC_PAD = (NH_DEC_LIN + 7) / 8 * 8;
// queries: 12 inventory heads + 1 dot-product spell head (row NH_HEADS)
static const int NH_QHEADS = NH_HEADS + 1;
static const int NH_QDIM = NH_QHEADS * NH_INV_HID; // stacked queries
static const int NH_SPELL_BASE = NH_ACTIONS + NH_SLOT_OD + NH_DIRHEADS * NH_DIRS;
// Pad the 12 log temperatures to BF16 alignment.
static const int NH_TAU_PAD = 16;

struct NethackDecoderWeights {
    // Header mirrors DecoderWeights EXACTLY: the framework casts decoder
    // weights to DecoderWeights to read .continuous / .logstd when deciding
    // discrete-vs-continuous sampling (pufferlib.cu sample + train sites).
    // weight_unused is never registered; logstd stays null; continuous false.
    Prec weight_unused, logstd;
    int hidden_dim, output_dim;
    bool continuous;
    Prec lin_w; // (NH_DEC_PAD rows, hidden); first NH_DEC_LIN used
    Prec q_w; // (NH_QDIM, hidden) stacked per-head query projections
    Prec k_w; // (NH_INV_HID, NH_INV_HID) key projection over inv features
    Prec tau; // (NH_TAU_PAD,) learnable LOG temperatures, first NH_HEADS live
};

struct NethackDecoderActivations {
    NethackEncoderActivations* enc; // partner encoder acts (keys source)
    Prec out; // (B, NH_DEC_OD+1)
    Prec tmp, q; // (B, NH_DEC_PAD), (B, NH_QDIM)
    Prec saved_input, grad_input, grad_input2;
    Prec grad_out; // assembled logits+value grad
    Prec dtmp, dq;
    Prec keygrad; // (B, NH_INV_FLAT) -> encoder inv slice
    Prec kmat; // (B, NH_INV_FLAT) projected keys
    Prec qn; // query norms (B, NH_QHEADS)
    Prec slot_logits; // (B, NH_SLOT_OD)
    Prec dkmat; // backward scratch
    Prec spdk; // spell-key grads from the pointer (B, 8*NH_SPKEY)
    Long tau_acc; // fixed-point dtau staging (NH_TAU_PAD,)
    Prec lin_wgrad, q_wgrad, k_wgrad, tau_grad;
};

__global__ void nh_dec_assemble_kernel(precision_t* __restrict__ out,
    const precision_t* __restrict__ tmp, const precision_t* __restrict__ slot_logits,
    const precision_t* __restrict__ q, const precision_t* __restrict__ spkeys, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int od1 = NH_DEC_OD + 1;
    if (idx >= B * od1) return;
    int b = idx / od1, c = idx % od1;
    float v;
    if (c < NH_ACTIONS) v = to_float(tmp[(int64_t)b * NH_DEC_PAD + c]);
    else if (c < NH_ACTIONS + NH_SLOT_OD)
        v = to_float(slot_logits[(int64_t)b * NH_SLOT_OD + (c - NH_ACTIONS)]);
    else if (c < NH_SPELL_BASE) // per-verb dir rows from lin
        v = to_float(tmp[(int64_t)b * NH_DEC_PAD + NH_ACTIONS + (c - NH_ACTIONS - NH_SLOT_OD)]);
    else if (c < NH_SPELL_BASE + NH_SPELL_SLOTS) {
        // spell head: dot(q_spell, key_s) / sqrt(keydim)
        int s = c - NH_SPELL_BASE;
        const precision_t* qs = q + ((int64_t)b * NH_QHEADS + NH_HEADS) * NH_INV_HID;
        const precision_t* ks = spkeys + ((int64_t)b * NH_SPELL_SLOTS + s) * NH_SPKEY;
        float dot = 0.0f;
        for (int k = 0; k < NH_SPKEY; k++) dot += to_float(qs[k]) * to_float(ks[k]);
        v = dot * 0.25f;
    } else // value
        v = to_float(tmp[(int64_t)b * NH_DEC_PAD + NH_DEC_LIN - 1]);
    out[idx] = from_float(v);
}

__global__ void nh_ptr_rownorm_kernel(precision_t* __restrict__ n,
    const precision_t* __restrict__ rows, int total) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total) return;
    float acc = 0.0f;
    for (int k = 0; k < NH_INV_HID; k++) {
        float v = to_float(rows[(int64_t)r * NH_INV_HID + k]);
        acc += v * v;
    }
    n[r] = from_float(sqrtf(acc) + 1e-6f);
}

__global__ void nh_ptr3_cos_kernel(precision_t* __restrict__ slot_logits,
    const precision_t* __restrict__ q, const precision_t* __restrict__ qn,
    const precision_t* __restrict__ kmat,
    const precision_t* __restrict__ tau, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH_SLOT_OD) return;
    int b = idx / NH_SLOT_OD, hi = idx % NH_SLOT_OD;
    int h = hi / NH_INV, i = hi % NH_INV;
    const precision_t* qb = q + ((int64_t)b * NH_QHEADS + h) * NH_INV_HID;
    const precision_t* ki = kmat + ((int64_t)b * NH_INV + i) * NH_INV_HID;
    float dot = 0.0f;
    for (int k = 0; k < NH_INV_HID; k++)
        dot += to_float(qb[k]) * to_float(ki[k]);
    slot_logits[idx] = from_float(expf(to_float(tau[h])) * dot /
        to_float(qn[(int64_t)b * NH_QHEADS + h]));
}

__global__ void nh_dec_dtmp_kernel(precision_t* __restrict__ dtmp,
    const precision_t* __restrict__ g, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH_DEC_PAD) return;
    int b = idx / NH_DEC_PAD, c = idx % NH_DEC_PAD;
    if (c >= NH_DEC_LIN) { // pad rows
        dtmp[idx] = from_float(0.0f);
        return;
    }
    // lin rows: verbs, dirs, then value (spell logits are pointer-derived)
    int src = c < NH_ACTIONS ? c
            : c < NH_DEC_LIN - 1 ? NH_ACTIONS + NH_SLOT_OD + (c - NH_ACTIONS)
            : NH_DEC_OD;
    dtmp[idx] = g[(int64_t)b * (NH_DEC_OD + 1) + src];
}

// Backpropagate through query normalization and log temperature.
__global__ void nh_ptr3_dq_kernel(precision_t* __restrict__ dq,
    long long* __restrict__ tau_acc, const precision_t* __restrict__ g,
    const precision_t* __restrict__ out, const precision_t* __restrict__ q,
    const precision_t* __restrict__ qn, const precision_t* __restrict__ kmat,
    const precision_t* __restrict__ tau, int B) {
    int bh = blockIdx.x * blockDim.x + threadIdx.x;
    if (bh >= B * NH_HEADS) return;
    int b = bh / NH_HEADS, h = bh % NH_HEADS;
    int64_t qrow = (int64_t)b * NH_QHEADS + h;
    float tauv = expf(to_float(tau[h]));
    float qnv = to_float(qn[qrow]);
    float vhat[NH_INV_HID], dv[NH_INV_HID];
    for (int k = 0; k < NH_INV_HID; k++) {
        vhat[k] = to_float(q[qrow * NH_INV_HID + k]) / qnv;
        dv[k] = 0.0f;
    }
    float dtau = 0.0f;
    const int64_t gbase = (int64_t)b * (NH_DEC_OD + 1) + NH_ACTIONS + h * NH_INV;
    for (int i = 0; i < NH_INV; i++) {
        float gi = to_float(g[gbase + i]);
        if (gi == 0.0f) continue;
        float cosv = to_float(out[gbase + i]) / tauv;
        dtau += gi * cosv;
        const precision_t* ki = kmat + ((int64_t)b * NH_INV + i) * NH_INV_HID;
        for (int k = 0; k < NH_INV_HID; k++)
            dv[k] += tauv * gi * to_float(ki[k]);
    }
    float vdv = 0.0f;
    for (int k = 0; k < NH_INV_HID; k++) vdv += vhat[k] * dv[k];
    for (int k = 0; k < NH_INV_HID; k++)
        dq[qrow * NH_INV_HID + k] = from_float((dv[k] - vhat[k] * vdv) / qnv);
    if (dtau != 0.0f) nh_fxp_atomic_add(&tau_acc[h], dtau * tauv);
}

// spell head backward (dot-product pointer): dq_spell = 0.25 sum_s g_s k_s,
// spdk_s = 0.25 g_s q_spell (+ the pool grad, added encoder-side). Always
// writes its dq row and all spdk entries (zeros when CAST saw no gradient).
__global__ void nh_spq_bwd_kernel(precision_t* __restrict__ dq,
    precision_t* __restrict__ spdk, const precision_t* __restrict__ g,
    const precision_t* __restrict__ q, const precision_t* __restrict__ spkeys, int B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * NH_SPKEY) return;
    int b = t / NH_SPKEY, k = t % NH_SPKEY;
    int64_t qrow = ((int64_t)b * NH_QHEADS + NH_HEADS) * NH_INV_HID;
    float qk = to_float(q[qrow + k]);
    float dqk = 0.0f;
    for (int s = 0; s < NH_SPELL_SLOTS; s++) {
        float gs = to_float(g[(int64_t)b * (NH_DEC_OD + 1) + NH_SPELL_BASE + s]);
        dqk += 0.25f * gs * to_float(spkeys[((int64_t)b * NH_SPELL_SLOTS + s) * NH_SPKEY + k]);
        spdk[((int64_t)b * NH_SPELL_SLOTS + s) * NH_SPKEY + k] = from_float(0.25f * gs * qk);
    }
    dq[qrow + k] = from_float(dqk);
}

__global__ void nh_ptr3_dkmat_kernel(precision_t* __restrict__ dkmat,
    const precision_t* __restrict__ g, const precision_t* __restrict__ q,
    const precision_t* __restrict__ qn, const precision_t* __restrict__ tau, int B) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * NH_INV_FLAT) return;
    int64_t bi = idx / NH_INV_HID;
    int64_t b = bi / NH_INV;
    int i = (int)(bi % NH_INV);
    int k = (int)(idx % NH_INV_HID);
    float acc = 0.0f;
    for (int h = 0; h < NH_HEADS; h++) {
        int64_t gi_idx = b * (NH_DEC_OD + 1) + NH_ACTIONS + h * NH_INV + i;
        float gi = to_float(g[gi_idx]);
        if (gi == 0.0f) continue;
        float tauv = expf(to_float(tau[h]));
        float vk = to_float(q[((int64_t)b * NH_QHEADS + h) * NH_INV_HID + k])
                 / to_float(qn[(int64_t)b * NH_QHEADS + h]);
        acc += tauv * gi * vk;
    }
    dkmat[idx] = from_float(acc);
}

static Prec nethack_decoder_forward(void* w, void* activations, Prec input, cudaStream_t stream) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    int B = input.shape[0];
    NethackEncoderActivations* ea = a->enc;
    a->saved_input = input;
    puf_mm(&input, &dw->lin_w, &a->tmp, stream);
    puf_mm(&input, &dw->q_w, &a->q, stream);
    Prec sflat = {.data = ea->inv_out.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec kflat = {.data = a->kmat.data, .shape = {B * NH_INV, NH_INV_HID}};
    puf_mm(&sflat, &dw->k_w, &kflat, stream);
    nh_ptr_rownorm_kernel<<<grid_size(B * NH_QHEADS), BLOCK_SIZE, 0, stream>>>(
        a->qn.data, a->q.data, B * NH_QHEADS);
    nh_ptr3_cos_kernel<<<grid_size(B * NH_SLOT_OD), BLOCK_SIZE, 0, stream>>>(
        a->slot_logits.data, a->q.data, a->qn.data, a->kmat.data, dw->tau.data, B);
    nh_dec_assemble_kernel<<<grid_size(B * (NH_DEC_OD + 1)), BLOCK_SIZE, 0, stream>>>(
        a->out.data, a->tmp.data, a->slot_logits.data, a->q.data, ea->spk_keys.data, B);
    return a->out;
}

static Prec nethack_decoder_backward(void* w, void* activations,
    Float grad_logits, Float grad_logstd, Float grad_value, cudaStream_t stream) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    int B = a->saved_input.shape[0];
    NethackEncoderActivations* ea = a->enc;
    assemble_decoder_grad<<<grid_size(B * (NH_DEC_OD + 1)), BLOCK_SIZE, 0, stream>>>(
        a->grad_out.data, grad_logits.data, grad_value.data, B, NH_DEC_OD, NH_DEC_OD + 1);
    nh_dec_dtmp_kernel<<<grid_size(B * NH_DEC_PAD), BLOCK_SIZE, 0, stream>>>(
        a->dtmp.data, a->grad_out.data, B);
    cudaMemsetAsync(a->tau_acc.data, 0, NH_TAU_PAD * sizeof(long long), stream);
    nh_ptr3_dq_kernel<<<grid_size(B * NH_HEADS), BLOCK_SIZE, 0, stream>>>(
        a->dq.data, (long long*)a->tau_acc.data, a->grad_out.data, a->out.data,
        a->q.data, a->qn.data, a->kmat.data, dw->tau.data, B);
    nh_fxp_to_precision_kernel<<<1, 32, 0, stream>>>(
        a->tau_grad.data, (long long*)a->tau_acc.data, NH_TAU_PAD);
    nh_spq_bwd_kernel<<<grid_size(B * NH_SPKEY), BLOCK_SIZE, 0, stream>>>(
        a->dq.data, a->spdk.data, a->grad_out.data, a->q.data, ea->spk_keys.data, B);
    nh_ptr3_dkmat_kernel<<<grid_size((int64_t)B * NH_INV_FLAT), BLOCK_SIZE, 0, stream>>>(
        a->dkmat.data, a->grad_out.data, a->q.data, a->qn.data, dw->tau.data, B);
    // dK = dkmat^T @ s ; keygrad (ds, into the encoder inv slice) = dkmat @ K
    Prec dkflat = {.data = a->dkmat.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec sflat = {.data = ea->inv_out.data, .shape = {B * NH_INV, NH_INV_HID}};
    Prec kgflat = {.data = a->keygrad.data, .shape = {B * NH_INV, NH_INV_HID}};
    puf_mm_tn(&dkflat, &sflat, &a->k_wgrad, stream);
    puf_mm_nn(&dkflat, &dw->k_w, &kgflat, stream);
    puf_mm_tn(&a->dtmp, &a->saved_input, &a->lin_wgrad, stream);
    puf_mm_tn(&a->dq, &a->saved_input, &a->q_wgrad, stream);
    puf_mm_nn(&a->dtmp, &dw->lin_w, &a->grad_input, stream);
    puf_mm_nn(&a->dq, &dw->q_w, &a->grad_input2, stream);
    nh_add_inplace_kernel<<<grid_size(B * dw->hidden_dim), BLOCK_SIZE, 0, stream>>>(
        a->grad_input.data, a->grad_input2.data, B * dw->hidden_dim);
    return a->grad_input;
}

__global__ void nh_fill_kernel(precision_t* p, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = from_float(v);
}

static void nethack_decoder_init_weights(void* w, uint64_t* seed, cudaStream_t stream) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    puf_kaiming_init(&dw->lin_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->q_w, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&dw->k_w, 1.0f, (*seed)++, stream);
    nh_fill_kernel<<<1, 32, 0, stream>>>(dw->tau.data, logf(10.0f), NH_TAU_PAD);
}

static void nethack_decoder_reg_params(void* w, Allocator* alloc) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    dw->lin_w = {.shape = {NH_DEC_PAD, dw->hidden_dim}};
    dw->q_w = {.shape = {NH_QDIM, dw->hidden_dim}};
    dw->k_w = {.shape = {NH_INV_HID, NH_INV_HID}};
    dw->tau = {.shape = {NH_TAU_PAD}};
    alloc_register(alloc,&dw->lin_w);
    alloc_register(alloc,&dw->q_w);
    alloc_register(alloc,&dw->k_w);
    alloc_register(alloc,&dw->tau);
}

static void nethack_decoder_reg_train(void* w, void* activations, Allocator* acts, Allocator* grads, int B_TT) {
    NethackDecoderWeights* dw = (NethackDecoderWeights*)w;
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    *a = {};
    a->out = {.shape = {B_TT, NH_DEC_OD + 1}};
    a->tmp = {.shape = {B_TT, NH_DEC_PAD}};
    a->q = {.shape = {B_TT, NH_QDIM}};
    a->grad_input = {.shape = {B_TT, dw->hidden_dim}};
    a->grad_input2 = {.shape = {B_TT, dw->hidden_dim}};
    a->grad_out = {.shape = {B_TT, NH_DEC_OD + 1}};
    a->dtmp = {.shape = {B_TT, NH_DEC_PAD}};
    a->dq = {.shape = {B_TT, NH_QDIM}};
    a->keygrad = {.shape = {B_TT, NH_INV_FLAT}};
    a->kmat = {.shape = {B_TT, NH_INV_FLAT}};
    a->qn = {.shape = {B_TT, NH_QHEADS}};
    a->slot_logits = {.shape = {B_TT, NH_SLOT_OD}};
    a->dkmat = {.shape = {B_TT, NH_INV_FLAT}};
    a->spdk = {.shape = {B_TT, NH_SPELL_SLOTS * NH_SPKEY}};
    a->tau_acc = {.shape = {NH_TAU_PAD}};
    a->lin_wgrad = {.shape = {NH_DEC_PAD, dw->hidden_dim}};
    a->q_wgrad = {.shape = {NH_QDIM, dw->hidden_dim}};
    a->k_wgrad = {.shape = {NH_INV_HID, NH_INV_HID}};
    a->tau_grad = {.shape = {NH_TAU_PAD}};
    alloc_register(acts,&a->out);         alloc_register(acts,&a->tmp);
    alloc_register(acts, &a->q);
    alloc_register(acts,&a->grad_input);  alloc_register(acts,&a->grad_input2);
    alloc_register(acts,&a->grad_out);    alloc_register(acts,&a->dtmp);
    alloc_register(acts,&a->dq);          alloc_register(acts,&a->keygrad);
    alloc_register(acts,&a->kmat);
    alloc_register(acts,&a->qn);          alloc_register(acts,&a->slot_logits);
    alloc_register(acts,&a->dkmat);       alloc_register(acts,&a->tau_acc);
    alloc_register(acts,&a->spdk);
    alloc_register(grads,&a->lin_wgrad);  alloc_register(grads,&a->q_wgrad);
    alloc_register(grads,&a->k_wgrad);    alloc_register(grads,&a->tau_grad);
    a->enc = nh_enc_last;
    nh_ptr_keygrad = &a->keygrad;
    nh_ptr_spkeygrad = &a->spdk;
}

static void nethack_decoder_reg_rollout(void* w, void* activations, Allocator* alloc, int B) {
    NethackDecoderActivations* a = (NethackDecoderActivations*)activations;
    a->enc = nh_enc_last;
    a->out = {.shape = {B, NH_DEC_OD + 1}};
    a->tmp = {.shape = {B, NH_DEC_PAD}};
    a->q = {.shape = {B, NH_QDIM}};
    a->kmat = {.shape = {B, NH_INV_FLAT}};
    a->qn = {.shape = {B, NH_QHEADS}};
    a->slot_logits = {.shape = {B, NH_SLOT_OD}};
    alloc_register(alloc,&a->out);
    alloc_register(alloc,&a->tmp);
    alloc_register(alloc,&a->q);
    alloc_register(alloc,&a->kmat);
    alloc_register(alloc,&a->qn);
    alloc_register(alloc,&a->slot_logits);
}

// The framework casts decoder weights to DecoderWeights to read
// .continuous/.logstd (sampling + train sites). Any custom decoder's weights
// struct MUST lead with an identical header — enforce it at compile time.
static_assert(offsetof(NethackDecoderWeights, logstd) == offsetof(DecoderWeights, logstd),
              "NethackDecoderWeights header must mirror DecoderWeights (logstd)");
static_assert(offsetof(NethackDecoderWeights, continuous) == offsetof(DecoderWeights, continuous),
              "NethackDecoderWeights header must mirror DecoderWeights (continuous)");

static void* nethack_decoder_create_weights(void* self) {
    Decoder* d = (Decoder*)self;
    if (d->output_dim != NH_DEC_OD) {
        fprintf(stderr, "nethack decoder: output_dim %d != expected %d\n",
                d->output_dim, NH_DEC_OD);
        exit(1);
    }
    NethackDecoderWeights* dw = (NethackDecoderWeights*)calloc(1, sizeof(NethackDecoderWeights));
    dw->hidden_dim = d->hidden_dim;
    dw->output_dim = d->output_dim;
    dw->continuous = false;
    return dw;
}

static void create_nethack_decoder(Decoder* dec) {
    *dec = Decoder{
        .forward = nethack_decoder_forward,
        .backward = nethack_decoder_backward,
        .init_weights = nethack_decoder_init_weights,
        .reg_params = nethack_decoder_reg_params,
        .reg_train = nethack_decoder_reg_train,
        .reg_rollout = nethack_decoder_reg_rollout,
        .create_weights = nethack_decoder_create_weights,
        .hidden_dim = dec->hidden_dim, .output_dim = dec->output_dim,
        .continuous = dec->continuous,
        .activation_size = (int)sizeof(NethackDecoderActivations),
    };
}

// Frozen RND input. Hash the public glyph and coordinate to generate the same
// four random values every run without allocating or seeding a policy table.
#define NH_RND_SIZE 512

__device__ int nh_rnd_stat(const unsigned char* bl, int index) {
    const unsigned char* p = bl + 4 * index;
    return (int)(p[0] | (p[1] << 8) | (p[2] << 16) | ((unsigned)p[3] << 24));
}

__global__ void nh_rnd_features_kernel(float* x, const unsigned char* obs,
    const int* kept, const unsigned char* terrain) {
    int row = blockIdx.x;
    int i = threadIdx.x;
    const unsigned char* src = obs + (long)(kept ? kept[row] : row) * NH_OBS_SIZE;
    const unsigned char* bl = src + NETHACK_OFF_BLSTATS;
    int hx = nh_rnd_stat(bl, NLE_BL_X), hy = nh_rnd_stat(bl, NLE_BL_Y);
    float* out = x + (long)row * NH_RND_SIZE;
    // 324 local features. Collapse objects to a single token even if a
    // hidden type would otherwise be distinguishable by its glyph.
    for (int j = i; j < 4 * NH_CGRID; j += blockDim.x) {
        int col = hx + j / 4 % NH_CROP - NH_CHALF;
        int y = hy + j / 4 / NH_CROP - NH_CHALF;
        int g = NH_PAD_GLYPH;
        if ((unsigned)col < NH_MAPW && (unsigned)y < NH_MAPH) {
            int k = 2 * (y * NH_MAPW + col);
            g = src[k] | (src[k + 1] << 8);
            if (g >= NETHACK_GLYPH_OBJ_LO && g < NETHACK_GLYPH_OBJ_HI) {
                g = NETHACK_GLYPH_OBJ_LO;
            }
        }
        unsigned h = (4 * g + j % 4) ^ 0x9e3779b9u;
        h = (h ^ (h >> 16)) * 0x7feb352du;
        h = (h ^ (h >> 15)) * 0x846ca68bu;
        h ^= h >> 16;
        out[j] = (h >> 8) * (1.0f / 8388608.0f) - 1.0f;
    }

    // 8x4 map bins of explored cells, floor and landmarks, then 17 terrain
    // counts and five distance bands for items actually shown on the map.
    __shared__ int counts[96 + 17 + 5];
    if (i < 118) {
        counts[i] = 0;
    }
    __syncthreads();
    for (int k = i; k < NH_MGRID; k += blockDim.x) {
        int col = k % NH_MAPW, y = k / NH_MAPW;
        int g = src[2 * k] | (src[2 * k + 1] << 8);
        int t = col == hx && y == hy ? 13 : terrain[min(g, NH_PAD_GLYPH)];
        if (t == 255) {
            continue;
        }
        atomicAdd(&counts[96 + t], 1);
        int bin = y * 4 / NH_MAPH * 8 + col * 8 / NH_MAPW;
        if (t != 12) {
            atomicAdd(&counts[bin], 1);
        }
        if (t == 13) {
            atomicAdd(&counts[32 + bin], 1);
        } else if (t < 10) {
            atomicAdd(&counts[64 + bin], 1);
        } else if (t == 14) {
            int d = max(abs(col - hx), abs(y - hy));
            atomicAdd(&counts[113 + (d > 1) + (d > 3) + (d > 7) + (d > 15)], 1);
        }
    }
    __syncthreads();
    out += 4 * NH_CGRID;
    if (i < 118) {
        out[i] = log1pf(counts[i]) / logf(1660.0f);
    }
    out += 118;
    if (i == 0) {
        int hp = nh_rnd_stat(bl, NLE_BL_HPMAX), pw = nh_rnd_stat(bl, NLE_BL_ENEMAX);
        out[0] = (float)nh_rnd_stat(bl, NLE_BL_HP) / max(1, hp);
        out[1] = (float)nh_rnd_stat(bl, NLE_BL_ENE) / max(1, pw);
        out[2] = nh_rnd_stat(bl, NLE_BL_AC) / 20.0f;
        out[3] = nh_rnd_stat(bl, NLE_BL_DEPTH) / 50.0f;
        out[4] = nh_rnd_stat(bl, NLE_BL_DLEVEL) / 50.0f;
        out[5] = nh_rnd_stat(bl, NLE_BL_XP) / 30.0f;
        out[6] = hp / 200.0f;
        out[7] = pw / 100.0f;
    }
    if (i < 7) {
        out[8 + i] = nh_rnd_stat(bl, NLE_BL_HUNGER) == i;
    }
    if (i < 13) {
        out[15 + i] = (nh_rnd_stat(bl, NLE_BL_CONDITION) >> i) & 1;
    }
    if (i < 8) {
        out[28 + i] = nh_rnd_stat(bl, NLE_BL_DNUM) == i;
    }
    if (i < NH_OCLASSES) {
        out[36 + i] = nh_rnd_stat(src + NETHACK_OFF_EXTRA, 2 + i) / (float)NH_INV;
    }
    if (i < 4) {
        const unsigned char* m = src + NH_TOKM_OFF + i * NH_V3_MONF;
        float* mon = out + 54 + 4 * i;
        mon[0] = (signed char)m[2] / 78.0f;
        mon[1] = (signed char)m[3] / 20.0f;
        mon[2] = (m[4] & 1) - ((m[4] >> 1) & 1);
        mon[3] = m[5] / 50.0f;
    }
}
