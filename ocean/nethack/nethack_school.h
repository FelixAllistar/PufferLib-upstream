#ifndef NETHACK_SCHOOL_H
#define NETHACK_SCHOOL_H

// v8 Concurrent-Slot Auto-School for PufferHack (NetHack 3.6.6)
// Zero human demos, zero hidden-state carry on restore, hard concurrent slot cap
// K = floor(total_envs * min(1, M) / 3) driven strictly by normal-game failure mass M.
// Uses PufferHack's native in-memory ph_ckpt_save_into / ph_ckpt_load / ph_set_seed.

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "pufferhack.h"

#define NH_SCH_STAGES 32
#define NH_SCH_BUCKETS 32
#define NH_SCH_LINE_FLOOR 0.10
#define NH_SCH_ASCENDED 15  // NetHack 3.6.6 game_end_types (hack.h)
#define NH_SCH_MAX_SNAPS_DEFAULT 2048

typedef struct {
    void* buf;
    size_t len;
    size_t cap;
    int stage;          // 0..NH_SCH_STAGES-1 (depth - 1 clamped)
    int bucket;         // 0..NH_SCH_BUCKETS-1
    int is_arrival;     // 1 = first arrival on this stage, 0 = mid-stage bucket
    uint64_t gen;       // unique publication ID, even when a slot is reused
    int visits;         // completed attempts from this generation
    int wins;           // attempts exceeding the inherited max_depth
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
    float share;            // -1.0 = auto (M / 3), else fixed fraction in [0, 1]
    int max_snaps;          // global cap on live snapshots (memory bounded)
    int total_envs;         // registered worker envs
    int active_practice;    // current concurrent practice slots in flight
    int n_snaps;            // currently populated snapshots (<= max_snaps)
    int active_per_stage[NH_SCH_STAGES];
    NhSchoolSnap* snaps;

    // Per-stage normal-game tracking (drives v8 failure mass M)
    double mass[NH_SCH_STAGES];
    int filled[NH_SCH_STAGES];
    uint64_t norm_episodes;
    uint64_t prac_episodes;
    uint64_t prac_advances;
    uint64_t saves;
    uint64_t loads;
    uint64_t total_steps;
    uint64_t next_log_steps;
    int norm_max_d, prac_max_d;
    uint64_t rng;
} NhSchool;

static pthread_mutex_t nh_school_mu = PTHREAD_MUTEX_INITIALIZER;
static NhSchool g_nh_school;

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

// All access to the archive and admission counters is serialized by mu.
// Disabled environments never register, including trainer configuration probes.
static void nh_school_configure(float share, int max_steps, float reseed_prob, int max_snaps) {
    NhSchool* s = &g_nh_school;
    pthread_mutex_lock(&nh_school_mu);
    if (s->total_envs++ == 0) {
        s->share = share;
        // Keep the default for capacities too small to cover every stage.
        s->max_snaps = max_snaps >= NH_SCH_STAGES ? max_snaps : NH_SCH_MAX_SNAPS_DEFAULT;
        s->snaps = (NhSchoolSnap*)calloc((size_t)s->max_snaps, sizeof(NhSchoolSnap));
        if (!s->snaps) abort();
        s->rng = 0xD1B54A32D192ED03ULL;
        s->next_log_steps = 500000;
        fprintf(stderr, "[nethack/school] v8 enabled share=%.2f max_steps=%d "
                "reseed=%.2f max_snaps=%d stages=%d buckets=%d\n",
                share, max_steps, reseed_prob, s->max_snaps, NH_SCH_STAGES, NH_SCH_BUCKETS);
    }
    pthread_mutex_unlock(&nh_school_mu);
}

static void nh_school_unregister(void) {
    NhSchool* s = &g_nh_school;
    pthread_mutex_lock(&nh_school_mu);
    if (--s->total_envs == 0) {
        assert(s->active_practice == 0);
        for (int i = 0; i < s->max_snaps; i++)
            if (s->snaps[i].buf) ph_ckpt_free(s->snaps[i].buf);
        free(s->snaps);
        memset(s, 0, sizeof(*s));
    }
    pthread_mutex_unlock(&nh_school_mu);
}

// One failure per unsuccessful normal game. Every stage decays on every game.
static void nh_school_record_normal_episode(int max_depth, int won) {
    NhSchool* s = &g_nh_school;
    int high = nh_sch_stage_of(max_depth);
    pthread_mutex_lock(&nh_school_mu);
    double alpha = s->norm_episodes++ ? 0.002 : 1.0;
    for (int st = 0; st < NH_SCH_STAGES; st++)
        s->mass[st] += alpha * ((!won && high == st) - s->mass[st]);
    pthread_mutex_unlock(&nh_school_mu);
}

// Called under mu. Unavailable lines contribute neither mass nor sampling floor.
static double nh_school_compute_mass(const NhSchool* s, double* weights) {
    double M = 0.0;
    int eligible = 0;
    for (int st = 0; st < NH_SCH_STAGES; st++) {
        if (!s->filled[st]) continue;
        M += s->mass[st];
        eligible++;
    }
    for (int st = 0; st < NH_SCH_STAGES; st++) {
        weights[st] = 0;
        if (!s->filled[st]) continue;
        double w = M > 0 ? s->mass[st] / M : 1.0 / eligible;
        weights[st] = NH_SCH_LINE_FLOOR / eligible + (1.0 - NH_SCH_LINE_FLOOR) * w;
    }
    return M;
}

static double nh_school_target(const NhSchool* s, double M) {
    return s->share < 0 ? fmin(1.0, M) / 3.0 : s->share;
}

// A failed load, forced reset or close releases its original charge without
// inventing an episode. Replacement during play invalidates only slot credit.
static void nh_school_release(int stage, int idx, uint64_t gen, int completed, int advanced) {
    NhSchool* s = &g_nh_school;
    pthread_mutex_lock(&nh_school_mu);
    assert(s->active_practice > 0 && s->active_per_stage[stage] > 0);
    s->active_practice--;
    s->active_per_stage[stage]--;
    if (completed) {
        s->prac_episodes++;
        s->prac_advances += advanced;
        NhSchoolSnap* snap = &s->snaps[idx];
        if (snap->gen == gen) {
            snap->visits++;
            snap->wins += advanced;
        }
    }
    pthread_mutex_unlock(&nh_school_mu);
}

// Disjoint ranges reserve capacity for every depth. The remainder goes to
// the first stages. Slots within each range are filled contiguously.
static int nh_school_begin(const NhSchool* s, int stage) {
    int extra = s->max_snaps % NH_SCH_STAGES;
    return stage * (s->max_snaps / NH_SCH_STAGES) + (stage < extra ? stage : extra);
}

// On overflow rotate the oldest member of the most represented cell.
// Treat genuine arrivals as a separate cell, protecting its last member.
static int nh_school_slot(NhSchool* s, int stage, int arrival) {
    int begin = nh_school_begin(s, stage), end = nh_school_begin(s, stage + 1);
    if (begin + s->filled[stage] < end) {
        s->n_snaps++;
        return begin + s->filled[stage]++;
    }
    int count[NH_SCH_BUCKETS + 1] = {0};
    int victim = -1, largest = 0;
    for (int i = begin; i < end; i++) {
        NhSchoolSnap* x = &s->snaps[i];
        count[x->is_arrival ? NH_SCH_BUCKETS : x->bucket]++;
    }
    for (int i = begin; i < end; i++) {
        NhSchoolSnap* x = &s->snaps[i];
        int n = count[x->is_arrival ? NH_SCH_BUCKETS : x->bucket];
        if (!arrival && x->is_arrival && n == 1) continue;
        if (victim < 0 || n > largest || (n == largest && x->gen < s->snaps[victim].gen)) {
            victim = i;
            largest = n;
        }
    }
    return victim;
}

static void nh_school_save_snap(ph_game* game, int stage, int bucket, int is_arrival,
                                long prev_score, long prev_exp, long prev_gold, long start_gold,
                                int max_depth, int max_xp, int min_ac, int special_seen,
                                const unsigned long long floors_bits[16]) {
    // Serialize outside mutex into a scratch buffer, then swap into pool under mutex
    void* tmp_buf = NULL;
    size_t tmp_cap = 0;
    size_t len = ph_ckpt_save_into(game, &tmp_buf, &tmp_cap);
    if (!tmp_buf || len == 0) {
        if (tmp_buf) ph_ckpt_free(tmp_buf);
        return;
    }

    pthread_mutex_lock(&nh_school_mu);
    int slot = nh_school_slot(&g_nh_school, stage, is_arrival);
    if (slot < 0) {
        pthread_mutex_unlock(&nh_school_mu);
        ph_ckpt_free(tmp_buf);
        return;
    }
    NhSchoolSnap* dst = &g_nh_school.snaps[slot];
    void* retired = dst->buf;
    dst->gen = ++g_nh_school.saves;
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
    pthread_mutex_unlock(&nh_school_mu);
    if (retired) ph_ckpt_free(retired);
}

// Try to claim a practice slot and copy out a chosen snapshot into caller's scratch buffer.
// Returns snap_idx (>=0) if practice was granted, or -1 for a normal Turn-1 episode.
static int nh_school_try_claim(NhSchoolSnap* out_meta, void** out_buf, size_t* out_cap) {
    pthread_mutex_lock(&nh_school_mu);
    if (g_nh_school.n_snaps == 0) {
        pthread_mutex_unlock(&nh_school_mu);
        return -1;
    }
    double weights[NH_SCH_STAGES];
    double M = nh_school_compute_mass(&g_nh_school, weights);
    int K = (int)floor(g_nh_school.total_envs * nh_school_target(&g_nh_school, M));
    // If the cap falls, let current practice episodes drain naturally.
    int chosen_stage = -1;
    double best_shortage = 0;
    if (g_nh_school.active_practice < K) {
        for (int st = 0; st < NH_SCH_STAGES; st++) {
            double shortage = K * weights[st] - g_nh_school.active_per_stage[st];
            if (shortage > best_shortage) {
                chosen_stage = st;
                best_shortage = shortage;
            }
        }
    }
    if (chosen_stage < 0) {
        pthread_mutex_unlock(&nh_school_mu);
        return -1;
    }

    int best = -1;
    double best_score = -1e9;
    int begin = nh_school_begin(&g_nh_school, chosen_stage);
    int end = begin + g_nh_school.filled[chosen_stage];
    for (int i = begin; i < end; i++) {
        // Learnability + low-visit bonus + jitter
        double n = (double)g_nh_school.snaps[i].visits;
        double p = (n > 0.0) ? ((double)g_nh_school.snaps[i].wins / n) : 0.5;
        double sc = 4.0 * p * (1.0 - p) + 1.0 / (1.0 + 0.1 * n) + 0.5 * nh_sch_randf(&g_nh_school);
        if (sc > best_score) { best_score = sc; best = i; }
    }
    if (best < 0) {
        pthread_mutex_unlock(&nh_school_mu);
        return -1;
    }

    NhSchoolSnap* src = &g_nh_school.snaps[best];
    if (*out_cap < src->len) {
        void* nb = realloc(*out_buf, src->len);
        if (!nb) {
            pthread_mutex_unlock(&nh_school_mu);
            return -1;
        }
        *out_buf = nb;
        *out_cap = src->len;
    }
    memcpy(*out_buf, src->buf, src->len);
    *out_meta = *src;
    out_meta->buf = *out_buf;
    g_nh_school.active_practice++;
    g_nh_school.active_per_stage[chosen_stage]++;
    g_nh_school.loads++;
    pthread_mutex_unlock(&nh_school_mu);
    return best;
}

// Log raw depth reached during play, excluding inherited high-water marks.
static void nh_school_tick_log(int practice, int depth) {
    NhSchool* s = &g_nh_school;
    pthread_mutex_lock(&nh_school_mu);
    int* peak = practice ? &s->prac_max_d : &s->norm_max_d;
    if (depth > *peak) *peak = depth;
    if (++s->total_steps >= s->next_log_steps) {
        s->next_log_steps += 2000000;
        double weights[NH_SCH_STAGES];
        double M = nh_school_compute_mass(s, weights);
        double target = nh_school_target(s, M);
        int K = (int)floor(s->total_envs * target);
        char top[160] = "";
        size_t used = 0;
        uint32_t shown = 0;
        for (int rank = 0; rank < 3; rank++) {
            int best = -1;
            for (int st = 0; st < NH_SCH_STAGES; st++) {
                if ((shown & (1u << st)) || s->mass[st] <= 0) continue;
                if (best < 0 || s->mass[st] > s->mass[best]) best = st;
            }
            if (best < 0) break;
            shown |= 1u << best;
            used += snprintf(top + used, sizeof(top) - used, "%sD%d=%.4f(%d%s)",
                             rank ? "," : "", best + 1, s->mass[best],
                             s->active_per_stage[best], s->filled[best] ? "" : ",empty");
        }
        fprintf(stderr, "[nethack/school] steps=%llu snaps=%d/%d norm_max_d=%d prac_max_d=%d "
                "active=%d/%d M=%.4f target=%.4f top_mass(active)=%s "
                "norm_ep=%llu prac_ep=%llu prac_adv=%llu saves=%llu loads=%llu\n",
                (unsigned long long)s->total_steps, s->n_snaps, s->max_snaps,
                s->norm_max_d, s->prac_max_d, s->active_practice, K, M, target,
                used ? top : "-", (unsigned long long)s->norm_episodes,
                (unsigned long long)s->prac_episodes, (unsigned long long)s->prac_advances,
                (unsigned long long)s->saves, (unsigned long long)s->loads);
    }
    pthread_mutex_unlock(&nh_school_mu);
}

#endif // NETHACK_SCHOOL_H
