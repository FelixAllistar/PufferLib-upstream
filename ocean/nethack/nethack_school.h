#ifndef NETHACK_SCHOOL_H
#define NETHACK_SCHOOL_H

// v8 Concurrent-Slot Auto-School for PufferHack (NetHack 3.6.6)
// Zero human demos, zero hidden-state carry on restore, hard concurrent slot cap
// K = floor(total_envs * min(1, M) / 3) driven strictly by normal-game failure mass M.
// Uses PufferHack's native in-memory ph_ckpt_save_into / ph_ckpt_load / ph_set_seed.

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "pufferhack.h"

#define NH_SCH_STAGES 32
#define NH_SCH_BUCKETS 32
#define NH_SCH_MAX_SNAPS_DEFAULT 2048

typedef struct {
    void* buf;
    size_t len;
    size_t cap;
    int stage;          // 0..NH_SCH_STAGES-1 (depth - 1 clamped)
    int bucket;         // 0..NH_SCH_BUCKETS-1
    int is_arrival;     // 1 = first arrival on this stage, 0 = mid-stage bucket
    int visits;         // practice starts from this snapshot
    int wins;           // practice episodes that advanced past stage
    // Wrapper high-water marks so inherited progress is NEVER double-paid
    long prev_score;
    long prev_exp;
    long prev_gold;
    long start_gold;
    int max_depth;
    int max_xp;
    int min_ac;
    int special_seen;
    unsigned long long floors_bits[16];
} NhSchoolSnap;

typedef struct {
    pthread_mutex_t mu;
    int inited;
    int enabled;
    float share;            // -1.0 = auto (M / 3), else fixed fraction in [0, 1]
    int max_steps;          // 0 = disabled (native episode horizon)
    float reseed_prob;      // probability of ph_set_seed() after ph_ckpt_load()
    int max_snaps;          // global cap on live snapshots (memory bounded)
    int total_envs;         // registered worker envs
    int active_practice;    // current concurrent practice slots in flight
    int n_snaps;            // currently populated snapshots (<= max_snaps)
    int write_cursor;       // ring cursor once full
    NhSchoolSnap* snaps;

    // Per-stage normal-game tracking (drives v8 failure mass M)
    double norm_reached[NH_SCH_STAGES];
    double norm_cleared[NH_SCH_STAGES];
    int arrivals_per_stage[NH_SCH_STAGES];
    int buckets_per_stage[NH_SCH_STAGES];
    uint64_t norm_episodes;
    uint64_t prac_episodes;
    uint64_t prac_advances;
    uint64_t saves;
    uint64_t loads;
    uint64_t total_steps;
    uint64_t next_log_steps;
    int max_stage_seen;
    uint64_t rng;
} NhSchool;

static NhSchool g_nh_school = { PTHREAD_MUTEX_INITIALIZER };

static inline uint64_t nh_sch_rand(NhSchool* s) {
    uint64_t x = s->rng ? s->rng : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    s->rng = x;
    return x * 2685821657736338717ULL;
}

static inline float nh_sch_randf(NhSchool* s) {
    return (float)((nh_sch_rand(s) >> 40) * (1.0 / 16777216.0));
}

static inline int nh_sch_stage_of(int depth) {
    int st = depth - 1;
    if (st < 0) st = 0;
    if (st >= NH_SCH_STAGES) st = NH_SCH_STAGES - 1;
    return st;
}

// 32-bucket general cell hash:
//   8 * log_time_bin(0..3) + 4 * ready(0..1) + branch_spatial(0..3)
static inline int nh_sch_bucket_of(int stage_steps, int hp, int hpmax, int ac,
                                   int hunger, int xp, int special_bits, int x, int y) {
    int tbin = 0;
    if (stage_steps >= 512) tbin = 3;
    else if (stage_steps >= 128) tbin = 2;
    else if (stage_steps >= 32) tbin = 1;

    // Coarse observable readiness: healthy HP (>60%), not weak/fainting, decent AC or XP
    int ready = (hpmax > 0 && hp * 10 >= hpmax * 6 && hunger < 3 && (ac <= 4 || xp >= 3)) ? 1 : 0;

    // 2-bit spatial/branch hash (distinct branch or coarse map quadrant)
    int b2 = (special_bits != 0) ? ((special_bits & 1) ? 2 : 3)
                                 : (((x >= 40) ? 1 : 0) | ((y >= 10) ? 2 : 0));
    return (tbin << 3) | (ready << 2) | (b2 & 3);
}

static void nh_school_configure(int enabled, float share, int max_steps,
                                float reseed_prob, int max_snaps) {
    pthread_mutex_lock(&g_nh_school.mu);
    if (!g_nh_school.inited) {
        g_nh_school.inited = 1;
        g_nh_school.enabled = enabled;
        g_nh_school.share = share;
        g_nh_school.max_steps = max_steps;
        g_nh_school.reseed_prob = reseed_prob;
        g_nh_school.max_snaps = max_snaps > 64 ? max_snaps : NH_SCH_MAX_SNAPS_DEFAULT;
        g_nh_school.rng = 0xD1B54A32D192ED03ULL;
        g_nh_school.next_log_steps = 500000;
        if (enabled) {
            g_nh_school.snaps = (NhSchoolSnap*)calloc(
                (size_t)g_nh_school.max_snaps, sizeof(NhSchoolSnap));
            fprintf(stderr,
                "[nethack/school] v8 auto-school ENABLED: share=%.2f max_steps=%d "
                "reseed=%.2f max_snaps=%d (stages=%d buckets=%d)\n",
                share, max_steps, reseed_prob, g_nh_school.max_snaps,
                NH_SCH_STAGES, NH_SCH_BUCKETS);
        }
    }
    g_nh_school.total_envs++;
    pthread_mutex_unlock(&g_nh_school.mu);
}

// Compute normal-game failure mass M in [0, 1] and per-stage sampling weights
static double nh_school_compute_mass(const NhSchool* s, double* weights) {
    double total_w = 0.0;
    int top_populated = -1;
    for (int st = 0; st < NH_SCH_STAGES; st++) {
        weights[st] = 0.0;
        if (s->arrivals_per_stage[st] == 0 && s->buckets_per_stage[st] == 0) continue;
        top_populated = st;
        double r = s->norm_reached[st];
        double c = s->norm_cleared[st];
        double fail = (r > 1.0) ? fmax(0.0, 1.0 - c / r) : 1.0;
        // Weight by failure rate with small floor so mastered stages stay fresh
        double w = 0.05 + 0.95 * fail;
        weights[st] = w;
        total_w += w;
    }
    if (top_populated < 0 || total_w <= 0.0) return 0.0;
    // Frontier stage gets a slight boost so new depths get immediate practice
    weights[top_populated] += 0.25 * total_w;
    total_w *= 1.25;
    // Actionable failure mass M = weighted failure across populated stages
    double fail_sum = 0.0;
    int n_pop = 0;
    for (int st = 0; st < NH_SCH_STAGES; st++) {
        if (s->arrivals_per_stage[st] == 0 && s->buckets_per_stage[st] == 0) continue;
        double r = s->norm_reached[st];
        double c = s->norm_cleared[st];
        double fail = (r > 1.0) ? fmax(0.0, 1.0 - c / r) : 1.0;
        fail_sum += fail;
        n_pop++;
    }
    double M = n_pop > 0 ? (fail_sum / (double)n_pop) : 0.0;
    if (M > 1.0) M = 1.0;
    return M;
}

static void nh_school_record_normal_episode(int max_depth) {
    if (!g_nh_school.enabled) return;
    pthread_mutex_lock(&g_nh_school.mu);
    g_nh_school.norm_episodes++;
    int max_st = nh_sch_stage_of(max_depth);
    if (max_st > g_nh_school.max_stage_seen) g_nh_school.max_stage_seen = max_st;
    // Exponential moving average so failure mass adapts cleanly as policy improves
    const double decay = 0.995;
    for (int st = 0; st <= max_st; st++) {
        g_nh_school.norm_reached[st] = g_nh_school.norm_reached[st] * decay + 1.0;
        if (st < max_st)
            g_nh_school.norm_cleared[st] = g_nh_school.norm_cleared[st] * decay + 1.0;
        else
            g_nh_school.norm_cleared[st] *= decay;
    }
    pthread_mutex_unlock(&g_nh_school.mu);
}

static void nh_school_record_practice_done(int snap_idx, int advanced) {
    if (!g_nh_school.enabled) return;
    pthread_mutex_lock(&g_nh_school.mu);
    if (g_nh_school.active_practice > 0) g_nh_school.active_practice--;
    g_nh_school.prac_episodes++;
    if (advanced) g_nh_school.prac_advances++;
    if (snap_idx >= 0 && snap_idx < g_nh_school.n_snaps) {
        g_nh_school.snaps[snap_idx].visits++;
        if (advanced) g_nh_school.snaps[snap_idx].wins++;
    }
    pthread_mutex_unlock(&g_nh_school.mu);
}

static void nh_school_save_snap(ph_game* game, int stage, int bucket, int is_arrival,
                                long prev_score, long prev_exp, long prev_gold, long start_gold,
                                int max_depth, int max_xp, int min_ac, int special_seen,
                                const unsigned long long floors_bits[16]) {
    if (!g_nh_school.enabled || !game) return;
    // Serialize outside mutex into a scratch buffer, then swap into pool under mutex
    void* tmp_buf = NULL;
    size_t tmp_cap = 0;
    size_t len = ph_ckpt_save_into(game, &tmp_buf, &tmp_cap);
    if (!tmp_buf || len == 0) {
        if (tmp_buf) ph_ckpt_free(tmp_buf);
        return;
    }

    pthread_mutex_lock(&g_nh_school.mu);
    int slot = -1;
    // First look for an existing slot in the same (stage, bucket) if pool is >= 50% full
    if (g_nh_school.n_snaps >= g_nh_school.max_snaps / 2) {
        int matches = 0, oldest = -1;
        for (int i = 0; i < g_nh_school.n_snaps; i++) {
            if (g_nh_school.snaps[i].stage == stage && g_nh_school.snaps[i].bucket == bucket) {
                matches++;
                if (oldest < 0 || g_nh_school.snaps[i].visits > g_nh_school.snaps[oldest].visits)
                    oldest = i;
            }
        }
        if (matches >= 2 && oldest >= 0) slot = oldest;
    }
    if (slot < 0) {
        if (g_nh_school.n_snaps < g_nh_school.max_snaps) {
            slot = g_nh_school.n_snaps++;
        } else {
            // Overwrite ring cursor, skipping the deepest frontier stage when possible
            for (int tries = 0; tries < 8; tries++) {
                int cand = g_nh_school.write_cursor++ % g_nh_school.max_snaps;
                if (g_nh_school.snaps[cand].stage < g_nh_school.max_stage_seen || tries == 7) {
                    slot = cand;
                    break;
                }
            }
        }
    }

    NhSchoolSnap* dst = &g_nh_school.snaps[slot];
    if (dst->buf) {
        if (dst->is_arrival) g_nh_school.arrivals_per_stage[dst->stage]--;
        else g_nh_school.buckets_per_stage[dst->stage]--;
        ph_ckpt_free(dst->buf);
    }
    dst->buf = tmp_buf;
    dst->len = len;
    dst->cap = tmp_cap;
    dst->stage = stage;
    dst->bucket = bucket;
    dst->is_arrival = is_arrival;
    dst->visits = 0;
    dst->wins = 0;
    dst->prev_score = prev_score;
    dst->prev_exp = prev_exp;
    dst->prev_gold = prev_gold;
    dst->start_gold = start_gold;
    dst->max_depth = max_depth;
    dst->max_xp = max_xp;
    dst->min_ac = min_ac;
    dst->special_seen = special_seen;
    memcpy(dst->floors_bits, floors_bits, sizeof(dst->floors_bits));
    if (is_arrival) g_nh_school.arrivals_per_stage[stage]++;
    else g_nh_school.buckets_per_stage[stage]++;
    if (stage > g_nh_school.max_stage_seen) g_nh_school.max_stage_seen = stage;
    g_nh_school.saves++;
    pthread_mutex_unlock(&g_nh_school.mu);
}

// Try to claim a practice slot and copy out a chosen snapshot into caller's scratch buffer.
// Returns snap_idx (>=0) if practice was granted, or -1 for a normal Turn-1 episode.
static int nh_school_try_claim(NhSchoolSnap* out_meta, void** out_buf, size_t* out_cap) {
    if (!g_nh_school.enabled) return -1;
    pthread_mutex_lock(&g_nh_school.mu);
    if (g_nh_school.n_snaps == 0) {
        pthread_mutex_unlock(&g_nh_school.mu);
        return -1;
    }
    double weights[NH_SCH_STAGES];
    double M = nh_school_compute_mass(&g_nh_school, weights);
    double target_share = (g_nh_school.share < 0.0f) ? (M / 3.0) : (double)g_nh_school.share;
    int K = (int)floor((double)g_nh_school.total_envs * target_share);
    if (K < 1 && target_share > 0.0 && g_nh_school.total_envs >= 4) K = 1;
    if (g_nh_school.active_practice >= K) {
        pthread_mutex_unlock(&g_nh_school.mu);
        return -1;
    }

    // Sample stage proportional to weights[]
    double sum = 0.0;
    for (int st = 0; st < NH_SCH_STAGES; st++) sum += weights[st];
    double u = nh_sch_randf(&g_nh_school) * sum;
    int chosen_stage = g_nh_school.max_stage_seen;
    double acc = 0.0;
    for (int st = 0; st < NH_SCH_STAGES; st++) {
        acc += weights[st];
        if (weights[st] > 0.0 && acc >= u) { chosen_stage = st; break; }
    }

    // Reservoir-sample a snapshot in chosen_stage (preferring less-visited / mixed-win ones)
    int best = -1;
    double best_score = -1e9;
    int seen = 0;
    for (int i = 0; i < g_nh_school.n_snaps; i++) {
        if (g_nh_school.snaps[i].stage != chosen_stage || !g_nh_school.snaps[i].buf) continue;
        seen++;
        // Learnability + low-visit bonus + jitter
        double n = (double)g_nh_school.snaps[i].visits;
        double p = (n > 0.0) ? ((double)g_nh_school.snaps[i].wins / n) : 0.5;
        double sc = 4.0 * p * (1.0 - p) + 1.0 / (1.0 + 0.1 * n) + 0.5 * nh_sch_randf(&g_nh_school);
        if (sc > best_score) { best_score = sc; best = i; }
    }
    if (best < 0) {
        pthread_mutex_unlock(&g_nh_school.mu);
        return -1;
    }

    NhSchoolSnap* src = &g_nh_school.snaps[best];
    if (*out_cap < src->len) {
        void* nb = realloc(*out_buf, src->len);
        if (!nb) {
            pthread_mutex_unlock(&g_nh_school.mu);
            return -1;
        }
        *out_buf = nb;
        *out_cap = src->len;
    }
    memcpy(*out_buf, src->buf, src->len);
    *out_meta = *src;
    out_meta->buf = *out_buf;
    g_nh_school.active_practice++;
    g_nh_school.loads++;
    pthread_mutex_unlock(&g_nh_school.mu);
    return best;
}

static void nh_school_tick_log(void) {
    if (!g_nh_school.enabled) return;
    pthread_mutex_lock(&g_nh_school.mu);
    g_nh_school.total_steps++;
    if (g_nh_school.total_steps >= g_nh_school.next_log_steps) {
        g_nh_school.next_log_steps += 2000000;
        double weights[NH_SCH_STAGES];
        double M = nh_school_compute_mass(&g_nh_school, weights);
        double target = (g_nh_school.share < 0.0f) ? (M / 3.0) : (double)g_nh_school.share;
        int K = (int)floor((double)g_nh_school.total_envs * target);
        fprintf(stderr,
            "[nethack/school] steps=%llu snaps=%d/%d max_depth=%d active=%d/%d (target=%.3f M=%.3f) "
            "norm_ep=%llu prac_ep=%llu prac_adv=%llu saves=%llu loads=%llu\n",
            (unsigned long long)g_nh_school.total_steps,
            g_nh_school.n_snaps, g_nh_school.max_snaps, g_nh_school.max_stage_seen + 1,
            g_nh_school.active_practice, K, target, M,
            (unsigned long long)g_nh_school.norm_episodes,
            (unsigned long long)g_nh_school.prac_episodes,
            (unsigned long long)g_nh_school.prac_advances,
            (unsigned long long)g_nh_school.saves,
            (unsigned long long)g_nh_school.loads);
    }
    pthread_mutex_unlock(&g_nh_school.mu);
}

#endif // NETHACK_SCHOOL_H
