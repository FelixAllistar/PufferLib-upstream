#ifndef NETHACK_SCHOOL_H
#define NETHACK_SCHOOL_H

// v9 Concurrent-Slot Auto-School for PufferHack (NetHack 3.6.6)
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
    unsigned char visited[NH_GRID]; // Scout credit on the starting floor
} NhSchoolSnap;

enum { NH_CLEAN, NH_BURST, NH_ARRIVAL, NH_STARTS };

typedef struct {
    uint64_t attempts, wins;
} NhSchoolResults;

typedef struct {
    NhSchoolResults results[NH_SCH_STAGES][NH_STARTS];
    float share;            // -1.0 = auto (M / 3), else fixed fraction in [0, 1]
    int max_snaps;          // global cap on live snapshots (memory bounded)
    int total_envs;         // registered worker envs
    int active_practice;    // current concurrent practice slots in flight
    int n_snaps;            // currently populated snapshots (<= max_snaps)
    int active_per_stage[NH_SCH_STAGES];
    NhSchoolSnap* snaps;

    // Per-stage normal-game tracking (drives v9 failure mass M)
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
        fprintf(stderr, "[nethack/school] v9 enabled share=%.2f max_steps=%d "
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
static void nh_school_release(Nethack* env, int completed) {
    int stage = env->prac_start_stage;
    NhSchool* s = &g_nh_school;
    pthread_mutex_lock(&nh_school_mu);
    assert(s->active_practice > 0 && s->active_per_stage[stage] > 0);
    env->in_practice = 0;
    s->active_practice--;
    s->active_per_stage[stage]--;
    if (completed) {
        int advanced = env->stats.max_depth > env->prac_start_max_depth;
        NhSchoolResults* r = &s->results[stage][env->prac_start_kind];
        r->attempts++;
        r->wins += advanced;
        s->prac_episodes++;
        s->prac_advances += advanced;
        NhSchoolSnap* snap = &s->snaps[env->prac_snap_idx];
        if (snap->gen == env->prac_snap_gen) {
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

static void nh_school_save_snap(Nethack* env, int stage, int bucket, int is_arrival) {
    // Serialize privately, then recycle the replaced slot on the next save.
    size_t len = ph_ckpt_save_into((ph_game*)env->ctx, &env->sch_buf, &env->sch_cap);
    if (!len) {
        return;
    }

    pthread_mutex_lock(&nh_school_mu);
    int slot = nh_school_slot(&g_nh_school, stage, is_arrival);
    if (slot < 0) {
        pthread_mutex_unlock(&nh_school_mu);
        return;
    }
    NhSchoolSnap* dst = &g_nh_school.snaps[slot];
    void* retired = dst->buf;
    size_t capacity = dst->cap;
    dst->gen = ++g_nh_school.saves;
    dst->buf = env->sch_buf;
    dst->len = len;
    dst->cap = env->sch_cap;
    env->sch_buf = retired;
    env->sch_cap = capacity;
    dst->stage = stage;
    dst->bucket = bucket;
    dst->is_arrival = is_arrival;
    dst->visits = 0;
    dst->wins = 0;
    dst->prev_score = env->prev_score;
    dst->prev_exp = env->prev_exp;
    dst->prev_gold = env->prev_gold;
    dst->start_gold = env->start_gold;
    dst->max_depth = env->stats.max_depth;
    dst->max_xp = env->stats.max_xp;
    dst->min_ac = env->stats.min_ac;
    dst->special_seen = env->special_seen;
    memcpy(dst->floors_bits, env->stats.floors_bits, sizeof(dst->floors_bits));
    memset(dst->visited, 0, NH_GRID);
    for (int i = 0; i < env->stats.n_visited_floors; i++) {
        if (env->stats.visited_key[i] == env->prev_floor) {
            memcpy(dst->visited, env->stats.visited[i], NH_GRID);
            break;
        }
    }
    pthread_mutex_unlock(&nh_school_mu);
}

// Only clean bucket outcomes estimate failure. Use the conservative prior
// until there are 16 completed attempts on this stage.
static double nh_school_burst_probability(const NhSchoolResults* r) {
    double fail = r->attempts < 16 ? 1.0 : 1.0 - (double)r->wins / r->attempts;
    return 0.5 * fail * fail;
}

// Claim under the archive lock. The caller owns a private copy for rollback.
static int nh_school_try_claim(Nethack* env, NhSchoolSnap* meta) {
    pthread_mutex_lock(&nh_school_mu);
    if (g_nh_school.n_snaps == 0) {
        pthread_mutex_unlock(&nh_school_mu);
        return 0;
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
        return 0;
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
        return 0;
    }

    NhSchoolSnap* src = &g_nh_school.snaps[best];
    if (env->sch_cap < src->len) {
        void* nb = realloc(env->sch_buf, src->len);
        if (!nb) {
            pthread_mutex_unlock(&nh_school_mu);
            return 0;
        }
        env->sch_buf = nb;
        env->sch_cap = src->len;
    }
    memcpy(env->sch_buf, src->buf, src->len);
    *meta = *src;
    meta->buf = env->sch_buf;
    env->in_practice = 1;
    env->prac_snap_idx = best;
    env->prac_start_stage = chosen_stage;
    env->prac_start_max_depth = meta->max_depth;
    env->prac_snap_gen = meta->gen;
    env->prac_start_kind = meta->is_arrival ? NH_ARRIVAL : NH_CLEAN;
    if (!meta->is_arrival && env->pool_burst > 0) {
        NhSchoolResults* clean = &g_nh_school.results[chosen_stage][NH_CLEAN];
        if (nh_sch_randf(&g_nh_school) < nh_school_burst_probability(clean)) {
            env->prac_start_kind = NH_BURST;
        }
    }
    g_nh_school.active_practice++;
    g_nh_school.active_per_stage[chosen_stage]++;
    g_nh_school.loads++;
    pthread_mutex_unlock(&nh_school_mu);
    return 1;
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
