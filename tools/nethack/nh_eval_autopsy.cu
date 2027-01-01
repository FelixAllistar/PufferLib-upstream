// Fast, low-VRAM, parallelized NetHack Mastery Autopsy + Deterministic Hero Tape Recorder.
// Reuses PufferLib 5.0's exact CUDA encoder/MinGRU/decoder/sampler forward-only (NO rollout
// history, NO training activations, NO gradients, NO Muon) with double-buffered GPU graphs
// and OpenMP parallel PufferHack stepping.

#ifndef NH_AUTOPSY_EMBEDDED
#define NH_AUDIT_HOOKS 1

#include <assert.h>
#include <cuda_fp16.h>
#include <math.h>
#include <omp.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "pufferl.cu"
#endif
#include "nh_tape_fmt.h"

/* NetHack 3.6.6 known healing potion glyphs = NETHACK_GLYPH_OBJ_LO (1906) + otyp */
#define NH_GLYPH_POT_HEALING       (NETHACK_GLYPH_OBJ_LO + 282)
#define NH_GLYPH_POT_EXTRA_HEALING (NETHACK_GLYPH_OBJ_LO + 283)
#define NH_GLYPH_POT_FULL_HEALING  (NETHACK_GLYPH_OBJ_LO + 290)

/* 7 key arrival gates for CLEARED vs DIED HERE vs RETREATED analysis */
enum {
    GATE_MAIN_D5 = 0,
    GATE_MAIN_D10,
    GATE_MINES_ENTRY,
    GATE_MINETOWN,
    GATE_SOKO_ENTRY,
    GATE_SOKO_S3,
    GATE_CASTLE,
    NUM_GATES
};

static const char* GATE_NAMES[NUM_GATES] = {
    "Main D5", "Main D10", "Mines M1", "Minetown",
    "Sokoban S1", "Sokoban S3", "Castle"
};

/* 16 death buckets: 8 Main depth bands + 8 branches/landmarks */
enum {
    DB_D1_2 = 0, DB_D3_4, DB_D5_7, DB_D8_10, DB_D11_15, DB_D16_20, DB_D21_25, DB_D26P,
    DB_MINES, DB_MINETOWN, DB_SOKOBAN, DB_QUEST, DB_MEDUSA, DB_CASTLE, DB_GEHENNOM, DB_OTHER,
    NUM_DEATH_BUCKETS
};

static const char* DEATH_BUCKET_NAMES[NUM_DEATH_BUCKETS] = {
    "Main D1-2", "Main D3-4", "Main D5-7", "Main D8-10",
    "Main D11-15", "Main D16-20", "Main D21-25", "Main D26+",
    "Mines", "Minetown", "Sokoban", "Quest", "Medusa", "Castle", "Gehennom", "Other/Planes"
};

#define NH_TRAP_TYPES 24
static const char* NH_TRAP_NAMES[NH_TRAP_TYPES] = {
    "none", "arrow trap", "dart trap", "falling rock", "squeaky board",
    "bear trap", "land mine", "rolling boulder", "sleeping gas", "rust trap",
    "fire trap", "pit", "spiked pit", "hole", "trap door",
    "teleport trap", "level teleporter", "magic portal", "web", "statue trap",
    "magic trap", "anti-magic", "polymorph trap", "vibrating square"
};

static inline int death_bucket_of(int dnum, int dlevel, int depth, int special_now) {
    if (special_now & 1) return DB_MEDUSA;
    if (special_now & 2) return DB_CASTLE;
    if (dnum == NH_DNUM_MINES) return (special_now & 64) ? DB_MINETOWN : DB_MINES;
    if (dnum == NH_DNUM_SOKOBAN) return DB_SOKOBAN;
    if (dnum == NH_DNUM_QUEST) return DB_QUEST;
    if (dnum == NH_DNUM_GEHENNOM) return DB_GEHENNOM;
    if (dnum != NH_DNUM_MAIN) return DB_OTHER;
    int d = depth > 0 ? depth : dlevel;
    if (d <= 2) return DB_D1_2;
    if (d <= 4) return DB_D3_4;
    if (d <= 7) return DB_D5_7;
    if (d <= 10) return DB_D8_10;
    if (d <= 15) return DB_D11_15;
    if (d <= 20) return DB_D16_20;
    if (d <= 25) return DB_D21_25;
    return DB_D26P;
}

typedef struct {
    int dnum, dlevel, depth, special_now;
    int xl, ac, hp, hpmax;
    int hunger, burden;
    int prayer_timeout;
    int food_units;
    int heal_known;
    int pot_unid;
    int discoveries;
    int enhances;
    int worn_armor_mask;
    int better_unworn_armor;
    int escape_mask;
    int known_props;
    int utrap;
    int utraptype;
    int unid_sw_mask;
    int elbereth_underfoot;
    int on_known_trap;
    long gold, score, turns;
} LastLive;

typedef struct {
    uint8_t entered;
    uint8_t cleared;
    int xl, xl_deficit, ac, hp, hpmax, hunger, burden;
    int food_units, heal_known, pot_unid, prayer_ready;
    int discoveries, enhances, step, turn;
    float mastery;
} GateSnap;

static const char* NH_REW_NAMES[NH_REW_N] = {
    "exp", "gold", "xp", "score", "descent", "floor", "scout",
    "ac", "special", "gear", "disc", "surv", "soko", "death"
};

#define NH_MSG_TAB 32
typedef struct {
    uint64_t hash;
    int count;
    char text[96];
} MsgSlot;

#define NH_FLOOR_TAB 64
typedef struct {
    int used;
    int dnum, dlevel;
    int steps;
} FloorVisit;

typedef struct {
    int ep_id;
    uint64_t game_seed;
    uint64_t policy_seed;
    uint64_t final_hash;
    int role_idx, race_idx, gend_idx;
    int how_done;
    int max_depth, main_max_depth, max_xp, min_ac, start_ac;
    int floors, mines_floors, soko_floors, soko_max_s;
    int special_seen;
    int steps, turns;
    int valid_moves, illegal_actions, new_tiles;
    int discoveries, enhances, floor_eats, reads_scroll, reads_book, buys, sells;
    float burdened_frac;
    long gold, score, exp_points;
    float ep_return;
    float rew_comp[NH_REW_N];
    int max_same_verb_streak, max_same_verb;
    int max_same_action_streak;
    int max_stationary_streak;
    float zero_turn_frac;
    float max_single_floor_frac;
    int max_floor_dnum, max_floor_dlevel;
    float wt_gt600_frac;
    int inv_full_msgs;
    int cant_squeeze_msgs;
    int top_repeated_msg_cnt;
    char top_repeated_msg[96];
    float mastery, balrog;
    NhMasteryDecomp md;
    int weak_at_death;
    int death_bucket;
    int killer_mlev;
    int killer_mnum;
    int is_self_kill;
    int trap_direct;
    int trap_assisted;
    int utrap_at_death;
    int utrap_turns;
    int last_trap_ttyp;
    int last_trap_seen;
    int last_trap_age;
    int known_traps_stepped;
    int unseen_traps_triggered;
    int quarantined;
    int ready_max_stage;
    LastLive death_live;
    char killer[96];
    char raw_killer[96];
} EpRecord;

typedef struct {
    int env_idx;
    int active;
    int ep_id;
    uint64_t game_seed;
    uint64_t policy_seed;
    uint64_t state_hash;
    uint8_t need_reseed;
    uint8_t finalized_this_step;
    int start_ac;
    int main_max_depth;
    int soko_max_s;
    int prev_dn, prev_dl, prev_depth;
    int prev_verb;
    int streak_verb, streak_verb_len, max_verb_streak, max_verb_id;
    int streak_slot, streak_dir, streak_act_len, max_act_streak;
    int prev_px, prev_py, prev_pdn, prev_pdl, stat_len, max_stat_streak;
    long zt_steps, wt_gt600_steps;
    int inv_full_msgs, cant_squeeze_msgs;
    MsgSlot msg_tab[NH_MSG_TAB];
    FloorVisit floor_tab[NH_FLOOR_TAB];
    int prev_trap_seen_tot[NH_TRAP_TYPES];
    int trap_known_move[NH_TRAP_TYPES];
    int trap_known_run[NH_TRAP_TYPES];
    int probe_ep_samples;
    int quarantined;
    int ready_max_stage;
    LastLive last_live;
    GateSnap gates[NUM_GATES];
    uint8_t stage_seen[NH_SCH_STAGES];
    uint8_t stage_ready[NH_SCH_STAGES];
    int stage_steps[NH_SCH_STAGES];
    int stage_first_turn[NH_SCH_STAGES];
    int stage_first_xl[NH_SCH_STAGES];
    int stage_first_ac[NH_SCH_STAGES];
    float stage_first_hp_frac[NH_SCH_STAGES];
    int bucket_steps[NUM_DEATH_BUCKETS];
    long verb_sel[NETHACK_NUM_ACTIONS];
    long verb_adv[NETHACK_NUM_ACTIONS];
    long verb_zt[NETHACK_NUM_ACTIONS];
    long verb_bad[NETHACK_NUM_ACTIONS];
    uint8_t* tape;
    uint32_t tape_len;
    uint32_t tape_cap;
} EnvAudit;

/* Aggregate accumulators */
typedef struct {
    int count;
    double sum_xl, sum_def, sum_ac, sum_hp_frac, sum_weak, sum_burd;
    double sum_food, sum_heal, sum_unid, sum_pray, sum_disc, sum_enh, sum_step, sum_turn;
} GateAgg;

typedef struct {
    long steps;
    int deaths;
    int combat, starved, poisoned, other, truncated, ascended, weak;
    double sum_mlev, sum_mlev_gap, sum_ac, sum_hp_frac, sum_xl;
    int has_food, has_heal, has_unid, has_prayer;
    int combat_mlev_n;
} DeathBucketAgg;

#define MAX_KILLER_TYPES 512
typedef struct {
    char name[96];
    int count;
    double sum_depth, sum_xl, sum_ac, sum_mlev;
} KillerAgg;

typedef struct {
    int used;
    double rank_val;
    NhTapeHeader hdr;
    uint8_t* tape;
} HeroSlot;

#define HERO_CATS 7 /* Mastery, Deepest, Sokoban, Mines, Score, TrapBlunder, LoopOutlier */
#define HERO_MAX_K 8
static const char* HERO_CAT_NAMES[HERO_CATS] = {
    "mastery", "deepest", "sokoban", "mines", "score", "trap_blunder", "loop_outlier"
};

typedef struct {
    long unseen_trig;
    long known_trig;
    long known_move;
    long known_run;
    long direct_deaths;
    long assist_deaths;
    double sum_death_age;
    int death_age_n;
} TrapAgg;

#define NH_PROBE_NLABELS 40
typedef struct {
    int enabled;
    char out_path[1024];
    int max_samples;
    int max_per_ep;
    int count;
    int raw_dim;
    int concat_dim;
    int enc_dim;
    int rnn_dim;
    int32_t* ep_ids;
    int32_t* turns;
    uint8_t* raw_obs;
    uint16_t* enc_concat;
    uint16_t* enc_out;
    uint16_t* rnn_h;
    int32_t* labels;
} ProbeDump;

typedef struct {
    pthread_mutex_t mu;
    int target_episodes;
    int next_ep_id;
    int completed;
    uint64_t base_seed;
    int top_k;
    int multi_role;
    int role_valkyrie;
    int mask_search20;
    int mask_run;
    EpRecord* eps;
    int heat_dx[26][16];
    long how_counts[18]; /* index = how + 2 (-2..15) */
    long self_kills;
    long trap_direct_total;
    long trap_assist_total;
    long utrap_deaths_total;
    long utrap_turns_total;
    long eps_with_known_trap;
    TrapAgg traps[NH_TRAP_TYPES];
    /* Survival & unused-resources-at-death aggregates */
    long dead_total;
    long dead_worn_slot[7];
    long dead_better_armor;
    long dead_escape[5]; /* tele, dig, lizard, ring, amulet */
    long dead_any_escape;
    long dead_heal_known;
    long dead_pot_unid;
    long dead_scr_unid;
    long dead_wand_unid;
    long dead_pray_ready;
    long dead_food_weak;
    long dead_on_elbereth;
    long ep_known_props[32];
    ProbeDump probe;
    long stage_reached[NH_SCH_STAGES];
    long stage_ready_cnt[NH_SCH_STAGES];
    long stage_steps_tot[NH_SCH_STAGES];
    double stage_sum_turn[NH_SCH_STAGES];
    double stage_sum_xl[NH_SCH_STAGES];
    double stage_sum_ac[NH_SCH_STAGES];
    double stage_sum_hp[NH_SCH_STAGES];
    GateAgg gate_cleared[NUM_GATES];
    GateAgg gate_died[NUM_GATES];
    GateAgg gate_other[NUM_GATES];
    DeathBucketAgg db[NUM_DEATH_BUCKETS];
    long verb_sel[NETHACK_NUM_ACTIONS];
    long verb_adv[NETHACK_NUM_ACTIONS];
    long verb_zt[NETHACK_NUM_ACTIONS];
    long verb_bad[NETHACK_NUM_ACTIONS];
    KillerAgg killers[MAX_KILLER_TYPES];
    int n_killers;
    HeroSlot heroes[HERO_CATS][HERO_MAX_K];
} AutopsyState;

static AutopsyState g_au;

static inline void capture_last_live(Nethack* env, LastLive* out) {
    out->dnum = (int)env->blstats[NLE_BL_DNUM];
    out->dlevel = (int)env->blstats[NLE_BL_DLEVEL];
    out->depth = (int)env->blstats[NLE_BL_DEPTH];
    out->special_now = env->ctx ? ph_special_level((ph_game*)env->ctx) : 0;
    out->xl = (int)env->blstats[NLE_BL_XP];
    out->ac = (int)env->blstats[NLE_BL_AC];
    out->hp = (int)env->blstats[NLE_BL_HP];
    out->hpmax = (int)env->blstats[NLE_BL_HPMAX];
    out->hunger = (int)env->blstats[NLE_BL_HUNGER];
    out->burden = (int)env->blstats[NLE_BL_CAP];
    out->gold = env->blstats[NLE_BL_GOLD];
    out->score = env->blstats[NLE_BL_SCORE];
    out->turns = env->blstats[NLE_BL_TIME];
    out->discoveries = env->ctx ? (nle_discoveries(env->ctx) - env->disc0) : 0;
    out->enhances = (int)env->stats.enhances;
    int probe[4] = {0, -1, -1, 0};
    if (env->ctx) nle_probe_state(env->ctx, probe);
    out->prayer_timeout = probe[0];
    int food = 0, heal = 0, unid = 0;
    for (int i = 0; i < NETHACK_INV_SLOTS; i++) {
        unsigned char oc = env->inv_oclasses[i];
        if (oc >= NETHACK_NUM_OCLASSES) continue;
        int q = (int)env->inv_state[i * NLE_INV_STATE_FIELDS + 2];
        if (q <= 0) q = 1;
        if (oc == 7) {
            food += q;
        } else if (oc == 8) {
            int known = env->inv_state[i * NLE_INV_STATE_FIELDS + 6];
            if (known) {
                int tg = env->inv_true[i];
                if (tg == NH_GLYPH_POT_HEALING || tg == NH_GLYPH_POT_EXTRA_HEALING
                    || tg == NH_GLYPH_POT_FULL_HEALING) {
                    heal += q;
                }
            } else {
                unid += q;
            }
        }
    }
    out->food_units = food;
    out->heal_known = heal;
    out->pot_unid = unid;
    int snap[10] = {0, 0, 0, 0, 0, -1, 0, 0, 0, 0};
    if (env->ctx) nle_autopsy_snap(env->ctx, snap, 10);
    out->worn_armor_mask = snap[0];
    out->better_unworn_armor = snap[1];
    out->escape_mask = snap[2];
    out->known_props = snap[3];
    out->utrap = snap[4];
    out->utraptype = snap[5];
    out->unid_sw_mask = snap[6];
    out->elbereth_underfoot = snap[7];
    out->on_known_trap = snap[8];
}

static inline uint64_t hash_live_state(const Nethack* env, uint64_t h) {
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_TIME]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_X]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_Y]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_DEPTH]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_HP]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_AC]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_XP]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_SCORE]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_DNUM]);
    h = nh_fnv1a_u64(h, (uint64_t)env->blstats[NLE_BL_DLEVEL]);
    return h;
}

static inline void maybe_enter_gate(EnvAudit* a, int g, const LastLive* ll, int step, float mastery) {
    if (a->gates[g].entered) return;
    GateSnap* s = &a->gates[g];
    s->entered = 1;
    s->cleared = 0;
    s->xl = ll->xl;
    int req = 1 + ((ll->depth > 1 ? ll->depth : 1) - 1) / 2;
    if (req > 12) req = 12;
    s->xl_deficit = req - ll->xl;
    s->ac = ll->ac;
    s->hp = ll->hp;
    s->hpmax = ll->hpmax;
    s->hunger = ll->hunger;
    s->burden = ll->burden;
    s->food_units = ll->food_units;
    s->heal_known = ll->heal_known;
    s->pot_unid = ll->pot_unid;
    s->prayer_ready = (ll->prayer_timeout == 0) ? 1 : 0;
    s->discoveries = ll->discoveries;
    s->enhances = ll->enhances;
    s->step = step;
    s->turn = (int)ll->turns;
    s->mastery = mastery;
}

static inline void update_gates_and_stages(Nethack* env, EnvAudit* a, const LastLive* ll) {
    int dn = ll->dnum, dl = ll->dlevel, depth = ll->depth;
    int st = nh_sch_stage_of(dn, dl);
    if (dn == NH_DNUM_MAIN && dl > a->main_max_depth) a->main_max_depth = dl;
    if (dn == NH_DNUM_SOKOBAN) {
        int s = 5 - dl; /* dl=4 -> S1, dl=1 -> S4 */
        if (s < 1) s = 1;
        if (s > 4) s = 4;
        if (s > a->soko_max_s) a->soko_max_s = s;
    }
    if (!a->quarantined && a->prev_depth > 0 && !nh_school_ready(depth, ll->xl)
            && dn == a->prev_dn
            && (abs(dl - a->prev_dl) > 1 || abs(depth - a->prev_depth) > 3)) {
        a->quarantined = 1;
    }
    a->prev_dn = dn;
    a->prev_dl = dl;
    a->prev_depth = depth;

    int ready = (!a->quarantined) && nh_school_ready(depth, ll->xl);
    if ((unsigned)st < NH_SCH_STAGES) {
        if (!a->stage_seen[st]) {
            a->stage_seen[st] = 1;
            a->stage_first_turn[st] = (int)ll->turns;
            a->stage_first_xl[st] = ll->xl;
            a->stage_first_ac[st] = ll->ac;
            a->stage_first_hp_frac[st] = ll->hpmax > 0 ? (float)ll->hp / (float)ll->hpmax : 0.0f;
        }
        if (ready) {
            a->stage_ready[st] = 1;
            if (st > a->ready_max_stage) a->ready_max_stage = st;
        }
        a->stage_steps[st]++;
    }
    int db = death_bucket_of(dn, dl, depth, ll->special_now);
    if ((unsigned)db < NUM_DEATH_BUCKETS) a->bucket_steps[db]++;

    int soko_f = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_SOKOBAN]);
    int mines_m2 = !!(env->stats.floors_bits[NH_DNUM_MINES] & ~1ULL);
    int soko_s2  = !!(env->stats.floors_bits[NH_DNUM_SOKOBAN] & ~(1ULL << 3));
    float m_now = nh_compute_mastery_decomp(
        env->stats.max_depth, env->stats.max_xp, env->stats.min_ac,
        (unsigned)env->special_seen, mines_m2, soko_s2, soko_f, -1).total;

    /* Gate entries */
    if (dn == NH_DNUM_MAIN && dl >= 5) maybe_enter_gate(a, GATE_MAIN_D5, ll, env->stats.length, m_now);
    if (dn == NH_DNUM_MAIN && dl >= 10) maybe_enter_gate(a, GATE_MAIN_D10, ll, env->stats.length, m_now);
    if (dn == NH_DNUM_MINES && dl >= 1) maybe_enter_gate(a, GATE_MINES_ENTRY, ll, env->stats.length, m_now);
    if ((env->special_seen & 64) || (ll->special_now & 64)) maybe_enter_gate(a, GATE_MINETOWN, ll, env->stats.length, m_now);
    if (dn == NH_DNUM_SOKOBAN) maybe_enter_gate(a, GATE_SOKO_ENTRY, ll, env->stats.length, m_now);
    if (dn == NH_DNUM_SOKOBAN && dl <= 2) maybe_enter_gate(a, GATE_SOKO_S3, ll, env->stats.length, m_now);
    if (env->special_seen & 2) maybe_enter_gate(a, GATE_CASTLE, ll, env->stats.length, m_now);

    /* Gate clears */
    if (a->gates[GATE_MAIN_D5].entered && dn == NH_DNUM_MAIN && dl >= 6) a->gates[GATE_MAIN_D5].cleared = 1;
    if (a->gates[GATE_MAIN_D10].entered && dn == NH_DNUM_MAIN && dl >= 11) a->gates[GATE_MAIN_D10].cleared = 1;
    if (a->gates[GATE_MINES_ENTRY].entered && dn == NH_DNUM_MINES && dl >= 2) a->gates[GATE_MINES_ENTRY].cleared = 1;
    if (a->gates[GATE_MINETOWN].entered && dn == NH_DNUM_MINES && dl >= 5) a->gates[GATE_MINETOWN].cleared = 1;
    if (a->gates[GATE_SOKO_ENTRY].entered && dn == NH_DNUM_SOKOBAN && dl <= 3) a->gates[GATE_SOKO_ENTRY].cleared = 1;
    if (a->gates[GATE_SOKO_S3].entered && dn == NH_DNUM_SOKOBAN && dl <= 1) a->gates[GATE_SOKO_S3].cleared = 1;
    if (a->gates[GATE_CASTLE].entered && (env->special_seen & (16 | 32))) a->gates[GATE_CASTLE].cleared = 1;
}

static inline void gate_agg_add(GateAgg* ga, const GateSnap* s) {
    ga->count++;
    ga->sum_xl += s->xl;
    ga->sum_def += s->xl_deficit;
    ga->sum_ac += s->ac;
    ga->sum_hp_frac += s->hpmax > 0 ? (double)s->hp / (double)s->hpmax : 0.0;
    ga->sum_weak += (s->hunger >= NETHACK_HUNGER_WEAK) ? 1.0 : 0.0;
    ga->sum_burd += (s->burden > 0) ? 1.0 : 0.0;
    ga->sum_food += s->food_units;
    ga->sum_heal += s->heal_known;
    ga->sum_unid += s->pot_unid;
    ga->sum_pray += s->prayer_ready;
    ga->sum_disc += s->discoveries;
    ga->sum_enh += s->enhances;
    ga->sum_step += s->step;
    ga->sum_turn += s->turn;
}

static inline void hero_try_insert(int cat, double rank_val, const NhTapeHeader* hdr, const uint8_t* tape) {
    int K = g_au.top_k;
    if (K <= 0) return;
    if (K > HERO_MAX_K) K = HERO_MAX_K;
    HeroSlot* arr = g_au.heroes[cat];
    int pos = -1;
    for (int i = 0; i < K; i++) {
        if (!arr[i].used || rank_val > arr[i].rank_val) {
            pos = i;
            break;
        }
    }
    if (pos < 0) return;
    if (arr[K - 1].used && arr[K - 1].tape) free(arr[K - 1].tape);
    for (int i = K - 1; i > pos; i--) arr[i] = arr[i - 1];
    arr[pos].used = 1;
    arr[pos].rank_val = rank_val;
    arr[pos].hdr = *hdr;
    size_t tbytes = (size_t)hdr->num_steps * NH_TAPE_HEADS;
    arr[pos].tape = (uint8_t*)malloc(tbytes > 0 ? tbytes : 1);
    if (tbytes > 0 && tape) memcpy(arr[pos].tape, tape, tbytes);
}

static void record_killer(const char* name, int depth, int xl, int ac, int mlev) {
    const char* key = (name && name[0]) ? name : "(unknown)";
    for (int i = 0; i < g_au.n_killers; i++) {
        if (strcmp(g_au.killers[i].name, key) == 0) {
            g_au.killers[i].count++;
            g_au.killers[i].sum_depth += depth;
            g_au.killers[i].sum_xl += xl;
            g_au.killers[i].sum_ac += ac;
            g_au.killers[i].sum_mlev += mlev;
            return;
        }
    }
    if (g_au.n_killers < MAX_KILLER_TYPES) {
        KillerAgg* ka = &g_au.killers[g_au.n_killers++];
        snprintf(ka->name, sizeof(ka->name), "%s", key);
        ka->count = 1;
        ka->sum_depth = depth;
        ka->sum_xl = xl;
        ka->sum_ac = ac;
        ka->sum_mlev = mlev;
    }
}

/* ===== NH_AUDIT_HOOKS implementations ===== */

static void nh_audit_on_seed(Env* env) {
    EnvAudit* a = (EnvAudit*)env->audit;
    if (!a || !a->active) return;
    env->seed = (unsigned long)a->game_seed;
}

static void nh_msg_count(EnvAudit* a, const char* raw) {
    if (!raw || !raw[0]) return;
    char norm[96];
    int len = 0;
    while (raw[len] && len < 95) {
        norm[len] = raw[len];
        len++;
    }
    while (len > 0 && (norm[len - 1] == ' ' || norm[len - 1] == '\n' || norm[len - 1] == '\r'))
        len--;
    norm[len] = '\0';
    if (!len) return;
    if (strstr(norm, "carrying too much to get through")) a->cant_squeeze_msgs++;
    if (strstr(norm, "no room") || strstr(norm, "pack is full")
        || strstr(norm, "cannot carry any more") || strstr(norm, "too much to carry"))
        a->inv_full_msgs++;
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= (unsigned char)norm[i];
        h *= 1099511628211ULL;
    }
    int slot = (int)(h & (NH_MSG_TAB - 1));
    int min_idx = slot;
    for (int k = 0; k < NH_MSG_TAB; k++) {
        int i = (slot + k) & (NH_MSG_TAB - 1);
        if (a->msg_tab[i].count == 0) {
            a->msg_tab[i].hash = h;
            a->msg_tab[i].count = 1;
            snprintf(a->msg_tab[i].text, sizeof(a->msg_tab[i].text), "%s", norm);
            return;
        }
        if (a->msg_tab[i].hash == h && strcmp(a->msg_tab[i].text, norm) == 0) {
            a->msg_tab[i].count++;
            return;
        }
        if (a->msg_tab[i].count < a->msg_tab[min_idx].count) min_idx = i;
    }
    if (a->msg_tab[min_idx].count <= 2) {
        a->msg_tab[min_idx].hash = h;
        a->msg_tab[min_idx].count = 1;
        snprintf(a->msg_tab[min_idx].text, sizeof(a->msg_tab[min_idx].text), "%s", norm);
    }
}

static void nh_floor_count(EnvAudit* a, int dn, int dl) {
    int slot = (int)(((unsigned)dn * 31u + (unsigned)dl) & (NH_FLOOR_TAB - 1));
    for (int k = 0; k < NH_FLOOR_TAB; k++) {
        int i = (slot + k) & (NH_FLOOR_TAB - 1);
        if (!a->floor_tab[i].used) {
            a->floor_tab[i].used = 1;
            a->floor_tab[i].dnum = dn;
            a->floor_tab[i].dlevel = dl;
            a->floor_tab[i].steps = 1;
            return;
        }
        if (a->floor_tab[i].dnum == dn && a->floor_tab[i].dlevel == dl) {
            a->floor_tab[i].steps++;
            return;
        }
    }
}

static void nh_audit_on_reset(Env* env) {
    EnvAudit* a = (EnvAudit*)env->audit;
    if (!a || !a->active) return;
    memset(env->rew_comp, 0, sizeof(env->rew_comp));
    env->audit_msg[0] = '\0';
    a->tape_len = 0;
    a->main_max_depth = 0;
    a->soko_max_s = 0;
    a->prev_dn = -1;
    a->prev_dl = -1;
    a->prev_depth = 0;
    a->prev_verb = -1;
    a->streak_verb = -1;
    a->streak_verb_len = 0;
    a->max_verb_streak = 0;
    a->max_verb_id = 0;
    a->streak_slot = -1;
    a->streak_dir = -1;
    a->streak_act_len = 0;
    a->max_act_streak = 0;
    a->prev_px = -1;
    a->prev_py = -1;
    a->prev_pdn = -1;
    a->prev_pdl = -1;
    a->stat_len = 0;
    a->max_stat_streak = 0;
    a->zt_steps = 0;
    a->wt_gt600_steps = 0;
    a->inv_full_msgs = 0;
    a->cant_squeeze_msgs = 0;
    memset(a->msg_tab, 0, sizeof(a->msg_tab));
    memset(a->floor_tab, 0, sizeof(a->floor_tab));
    memset(a->prev_trap_seen_tot, 0, sizeof(a->prev_trap_seen_tot));
    memset(a->trap_known_move, 0, sizeof(a->trap_known_move));
    memset(a->trap_known_run, 0, sizeof(a->trap_known_run));
    a->probe_ep_samples = 0;
    a->quarantined = 0;
    a->ready_max_stage = 0;
    memset(a->gates, 0, sizeof(a->gates));
    memset(a->stage_seen, 0, sizeof(a->stage_seen));
    memset(a->stage_ready, 0, sizeof(a->stage_ready));
    memset(a->stage_steps, 0, sizeof(a->stage_steps));
    memset(a->bucket_steps, 0, sizeof(a->bucket_steps));
    memset(a->verb_sel, 0, sizeof(a->verb_sel));
    memset(a->verb_adv, 0, sizeof(a->verb_adv));
    memset(a->verb_zt, 0, sizeof(a->verb_zt));
    memset(a->verb_bad, 0, sizeof(a->verb_bad));
    capture_last_live(env, &a->last_live);
    a->start_ac = a->last_live.ac;
    a->state_hash = hash_live_state(env, 14695981039346656037ULL);
    update_gates_and_stages(env, a, &a->last_live);
}

static void nh_audit_on_before_step(Env* env, int verb, int slot, int dirkey) {
    EnvAudit* a = (EnvAudit*)env->audit;
    if (!a || !a->active) return;
    a->prev_verb = verb;
    if (verb == a->streak_verb) a->streak_verb_len++;
    else { a->streak_verb = verb; a->streak_verb_len = 1; }
    if (a->streak_verb_len > a->max_verb_streak) {
        a->max_verb_streak = a->streak_verb_len;
        a->max_verb_id = verb;
    }
    if (verb == a->streak_verb && a->streak_verb_len > 1 && slot == a->streak_slot && dirkey == a->streak_dir)
        a->streak_act_len++;
    else {
        a->streak_slot = slot;
        a->streak_dir = dirkey;
        a->streak_act_len = 1;
    }
    if (a->streak_act_len > a->max_act_streak) a->max_act_streak = a->streak_act_len;
    if (!env->obs.done) {
        capture_last_live(env, &a->last_live);
    }
    if ((unsigned)verb < NETHACK_NUM_ACTIONS) a->verb_sel[verb]++;
    /* Append all 20 action heads to deterministic tape */
    if (a->tape_len >= a->tape_cap) {
        uint32_t ncap = a->tape_cap ? a->tape_cap * 2 : 4096;
        a->tape = (uint8_t*)realloc(a->tape, (size_t)ncap * NH_TAPE_HEADS);
        assert(a->tape != NULL);
        a->tape_cap = ncap;
    }
    uint8_t* dst = a->tape + (size_t)a->tape_len * NH_TAPE_HEADS;
    for (int h = 0; h < NH_TAPE_HEADS; h++) {
        int v = (int)env->agents[0].actions[h];
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        dst[h] = (uint8_t)v;
    }
    a->tape_len++;
}

static void nh_audit_on_live_step(Env* env, int verb, int bad_pick, long time_before, float reward) {
    (void)reward;
    EnvAudit* a = (EnvAudit*)env->audit;
    if (!a || !a->active) return;
    if ((unsigned)verb < NETHACK_NUM_ACTIONS) {
        if (env->blstats[NLE_BL_TIME] > time_before) a->verb_adv[verb]++;
        else if (!env->obs.done) {
            a->verb_zt[verb]++;
            a->zt_steps++;
        }
        if (bad_pick) a->verb_bad[verb]++;
    }
    nh_msg_count(a, env->audit_msg);
    if (!env->obs.done) {
        int dn = (int)env->blstats[NLE_BL_DNUM], dl = (int)env->blstats[NLE_BL_DLEVEL];
        int px = (int)env->blstats[NLE_BL_X], py = (int)env->blstats[NLE_BL_Y];
        if (dn == a->prev_pdn && dl == a->prev_pdl && px == a->prev_px && py == a->prev_py)
            a->stat_len++;
        else {
            a->prev_pdn = dn; a->prev_pdl = dl; a->prev_px = px; a->prev_py = py;
            a->stat_len = 1;
        }
        if (a->stat_len > a->max_stat_streak) a->max_stat_streak = a->stat_len;
        nh_floor_count(a, dn, dl);
        if (env->ctx) {
            int wt = 0, cap = 0;
            nle_weight(env->ctx, &wt, &cap);
            if (wt > 600) a->wt_gt600_steps++;
            nle_death_info_t di;
            nle_death_info(env->ctx, &di);
            for (int t = 1; t < NH_TRAP_TYPES; t++) {
                int delta = di.trap_seen[t] - a->prev_trap_seen_tot[t];
                if (delta > 0) {
                    if (verb == 0) a->trap_known_move[t] += delta;
                    else if (verb == 1) a->trap_known_run[t] += delta;
                    a->prev_trap_seen_tot[t] = di.trap_seen[t];
                }
            }
        }
        capture_last_live(env, &a->last_live);
        a->state_hash = hash_live_state(env, a->state_hash);
        update_gates_and_stages(env, a, &a->last_live);
    }
}

static void nh_audit_on_done(Env* env, int how) {
    EnvAudit* a = (EnvAudit*)env->audit;
    if (!a || !a->active) return;
    a->finalized_this_step = 1;

    int mines_f = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_MINES]);
    int soko_f  = __builtin_popcountll(env->stats.floors_bits[NH_DNUM_SOKOBAN]);
    int mines_m2 = !!(env->stats.floors_bits[NH_DNUM_MINES] & ~1ULL);
    int soko_s2  = !!(env->stats.floors_bits[NH_DNUM_SOKOBAN] & ~(1ULL << 3));
    NhMasteryDecomp md = nh_compute_mastery_decomp(
        env->stats.max_depth, env->stats.max_xp, env->stats.min_ac,
        (unsigned)env->special_seen, mines_m2, soko_s2, soko_f, how);
    float auth_m = nethack_mastery(env, how);
    assert(fabsf(md.total - auth_m) < 1e-3f && "Mastery decomposition mismatch vs nethack_mastery()");
    float bal = nethack_balrog_progress(env->stats.max_depth, env->stats.max_xp, how);

    nle_death_info_t di;
    memset(&di, 0, sizeof(di));
    di.actor_mnum = -1;
    di.last_trap_age = -1;
    char killer_buf[96] = "";
    char raw_buf[96] = "";
    if (env->ctx) {
        nle_death_info(env->ctx, &di);
        for (int t = 1; t < NH_TRAP_TYPES; t++) {
            int delta = di.trap_seen[t] - a->prev_trap_seen_tot[t];
            if (delta > 0) {
                if (a->prev_verb == 0) a->trap_known_move[t] += delta;
                else if (a->prev_verb == 1) a->trap_known_run[t] += delta;
                a->prev_trap_seen_tot[t] = di.trap_seen[t];
            }
        }
    }
    if (how >= 0 && how != 15 && env->ctx) {
        snprintf(killer_buf, sizeof(killer_buf), "%s", di.full_killer);
        snprintf(raw_buf, sizeof(raw_buf), "%s", di.raw_killer);
    } else if (how == -1) {
        snprintf(killer_buf, sizeof(killer_buf), "(truncated)");
    } else if (how == 15) {
        snprintf(killer_buf, sizeof(killer_buf), "(ascended)");
    }
    if (!killer_buf[0] && how >= 0) {
        snprintf(killer_buf, sizeof(killer_buf), "(%s)", nh_how_name(how));
    }

    EpRecord rec;
    memset(&rec, 0, sizeof(rec));
    rec.ep_id = a->ep_id;
    rec.game_seed = a->game_seed;
    rec.policy_seed = a->policy_seed;
    rec.final_hash = a->state_hash;
    rec.role_idx = env->role_idx;
    rec.race_idx = env->race_idx;
    rec.gend_idx = env->gend_idx;
    rec.how_done = how;
    rec.max_depth = env->stats.max_depth;
    rec.main_max_depth = a->main_max_depth;
    rec.max_xp = env->stats.max_xp;
    rec.min_ac = env->stats.min_ac;
    rec.start_ac = a->start_ac;
    rec.floors = env->stats.floors;
    rec.mines_floors = mines_f;
    rec.soko_floors = soko_f;
    rec.soko_max_s = a->soko_max_s;
    rec.special_seen = env->special_seen;
    rec.steps = env->stats.length;
    rec.turns = (int)env->prev_time;
    rec.valid_moves = (int)env->stats.valid_moves;
    rec.illegal_actions = (int)env->stats.illegal_actions;
    rec.new_tiles = (int)env->stats.new_tiles;
    rec.discoveries = env->ctx ? (nle_discoveries(env->ctx) - env->disc0) : a->last_live.discoveries;
    rec.enhances = (int)env->stats.enhances;
    rec.floor_eats = (int)env->stats.floor_eats;
    rec.reads_scroll = (int)env->stats.reads_scroll;
    rec.reads_book = (int)env->stats.reads_book;
    rec.buys = (int)env->stats.buys;
    rec.sells = (int)env->stats.sells;
    rec.burdened_frac = env->stats.length > 0 ? (float)env->stats.burdened_steps / (float)env->stats.length : 0.0f;
    rec.gold = env->stats.last_gold - env->start_gold;
    rec.score = env->prev_score;
    rec.exp_points = env->stats.last_exp;
    rec.ep_return = env->stats.ret;
    float rw_sum = 0.0f;
    for (int k = 0; k < NH_REW_N; k++) {
        rec.rew_comp[k] = env->rew_comp[k];
        rw_sum += env->rew_comp[k];
    }
    assert(fabsf(rw_sum - rec.ep_return) < 1e-2f + 1e-4f * fabsf(rec.ep_return)
        && "Reward component sum mismatch vs ep_return");
    rec.max_same_verb_streak = a->max_verb_streak;
    rec.max_same_verb = a->max_verb_id;
    rec.max_same_action_streak = a->max_act_streak;
    rec.max_stationary_streak = a->max_stat_streak;
    rec.zero_turn_frac = rec.steps > 0 ? (float)a->zt_steps / (float)rec.steps : 0.0f;
    rec.wt_gt600_frac = rec.steps > 0 ? (float)a->wt_gt600_steps / (float)rec.steps : 0.0f;
    rec.inv_full_msgs = a->inv_full_msgs;
    rec.cant_squeeze_msgs = a->cant_squeeze_msgs;
    int mf_steps = 0, mf_dn = 0, mf_dl = 0;
    for (int k = 0; k < NH_FLOOR_TAB; k++) {
        if (a->floor_tab[k].used && a->floor_tab[k].steps > mf_steps) {
            mf_steps = a->floor_tab[k].steps;
            mf_dn = a->floor_tab[k].dnum;
            mf_dl = a->floor_tab[k].dlevel;
        }
    }
    rec.max_single_floor_frac = rec.steps > 0 ? (float)mf_steps / (float)rec.steps : 0.0f;
    rec.max_floor_dnum = mf_dn;
    rec.max_floor_dlevel = mf_dl;
    int best_msg = 0;
    for (int k = 0; k < NH_MSG_TAB; k++) {
        if (a->msg_tab[k].count > best_msg) {
            best_msg = a->msg_tab[k].count;
            snprintf(rec.top_repeated_msg, sizeof(rec.top_repeated_msg), "%s", a->msg_tab[k].text);
        }
    }
    rec.top_repeated_msg_cnt = best_msg;
    rec.mastery = auth_m;
    rec.balrog = bal;
    rec.md = md;
    rec.death_live = a->last_live;
    rec.weak_at_death = (how >= 0 && how < 13 && a->last_live.hunger >= NETHACK_HUNGER_WEAK) ? 1 : 0;
    rec.death_bucket = death_bucket_of(a->last_live.dnum, a->last_live.dlevel, a->last_live.depth, a->last_live.special_now);
    rec.killer_mnum = di.actor_mnum >= 0 ? (di.actor_mnum + 1) : env->internal[9];
    rec.killer_mlev = di.actor_mnum >= 0 ? di.actor_mlev : env->internal[NETHACK_INTERNAL_KILLER_MLEV];
    rec.utrap_at_death = di.utrap;
    rec.utrap_turns = di.utrap_turns;
    rec.last_trap_ttyp = di.last_trap_ttyp;
    rec.last_trap_seen = di.last_trap_seen;
    rec.last_trap_age = di.last_trap_age;
    int sum_known_tr = 0, sum_unseen_tr = 0;
    for (int t = 1; t < NH_TRAP_TYPES; t++) {
        sum_known_tr += di.trap_seen[t];
        sum_unseen_tr += di.trap_unseen[t];
    }
    rec.known_traps_stepped = sum_known_tr;
    rec.unseen_traps_triggered = sum_unseen_tr;
    int is_dead = (how >= 0 && how < 13);
    rec.trap_direct = (is_dead && di.last_trap_age == 0 && di.last_trap_ttyp > 0 && di.actor_mnum < 0) ? 1 : 0;
    rec.trap_assisted = (is_dead && !rec.trap_direct
        && (di.utrap > 0 || (di.last_trap_age >= 0 && di.last_trap_age <= 30 && di.last_trap_ttyp > 0))) ? 1 : 0;
    rec.is_self_kill = (is_dead && (di.is_self || how == 1
        || strstr(raw_buf, "rotten") || strstr(raw_buf, "tainted")
        || strstr(raw_buf, "boulder") || strstr(raw_buf, "wrath")
        || strstr(raw_buf, "own"))) ? 1 : 0;
    rec.quarantined = a->quarantined;
    rec.ready_max_stage = a->ready_max_stage;
    snprintf(rec.killer, sizeof(rec.killer), "%s", killer_buf);
    snprintf(rec.raw_killer, sizeof(rec.raw_killer), "%s", raw_buf);

    /* Commit to global aggregator + grab next predetermined ep_id */
    pthread_mutex_lock(&g_au.mu);
    if (rec.ep_id >= 0 && rec.ep_id < g_au.target_episodes) {
        g_au.eps[rec.ep_id] = rec;
        g_au.completed++;
    }
    int hd = rec.max_depth < 1 ? 1 : (rec.max_depth > 25 ? 25 : rec.max_depth);
    int hx = rec.max_xp < 1 ? 1 : (rec.max_xp > 15 ? 15 : rec.max_xp);
    g_au.heat_dx[hd][hx]++;

    int hidx = how + 2;
    if (hidx >= 0 && hidx < 18) g_au.how_counts[hidx]++;
    g_au.utrap_turns_total += rec.utrap_turns;
    if (rec.known_traps_stepped > 0) g_au.eps_with_known_trap++;
    for (int t = 1; t < NH_TRAP_TYPES; t++) {
        g_au.traps[t].unseen_trig += di.trap_unseen[t];
        g_au.traps[t].known_trig += di.trap_seen[t];
        g_au.traps[t].known_move += a->trap_known_move[t];
        g_au.traps[t].known_run += a->trap_known_run[t];
    }
    if (rec.is_self_kill) g_au.self_kills++;
    if (rec.trap_direct) {
        g_au.trap_direct_total++;
        if (di.last_trap_ttyp > 0 && di.last_trap_ttyp < NH_TRAP_TYPES) {
            g_au.traps[di.last_trap_ttyp].direct_deaths++;
        }
    }
    if (rec.trap_assisted) {
        g_au.trap_assist_total++;
        if (di.last_trap_ttyp > 0 && di.last_trap_ttyp < NH_TRAP_TYPES) {
            g_au.traps[di.last_trap_ttyp].assist_deaths++;
            if (di.last_trap_age >= 0) {
                g_au.traps[di.last_trap_ttyp].sum_death_age += di.last_trap_age;
                g_au.traps[di.last_trap_ttyp].death_age_n++;
            }
        }
    }
    if (is_dead && rec.utrap_at_death > 0) g_au.utrap_deaths_total++;
    for (int b = 0; b < 32; b++) {
        if (a->last_live.known_props & (1U << b)) g_au.ep_known_props[b]++;
    }
    if (is_dead) {
        g_au.dead_total++;
        for (int s = 0; s < 7; s++) {
            if (a->last_live.worn_armor_mask & (1 << s)) g_au.dead_worn_slot[s]++;
        }
        if (a->last_live.better_unworn_armor) g_au.dead_better_armor++;
        if (a->last_live.escape_mask) g_au.dead_any_escape++;
        for (int e = 0; e < 5; e++) {
            if (a->last_live.escape_mask & (1 << e)) g_au.dead_escape[e]++;
        }
        if (a->last_live.heal_known > 0) g_au.dead_heal_known++;
        if (a->last_live.pot_unid > 0) g_au.dead_pot_unid++;
        if (a->last_live.unid_sw_mask & 1) g_au.dead_scr_unid++;
        if (a->last_live.unid_sw_mask & 2) g_au.dead_wand_unid++;
        if (a->last_live.prayer_timeout == 0) g_au.dead_pray_ready++;
        if (rec.weak_at_death && a->last_live.food_units > 0) g_au.dead_food_weak++;
        if (a->last_live.elbereth_underfoot) g_au.dead_on_elbereth++;
    }

    for (int st = 0; st < NH_SCH_STAGES; st++) {
        g_au.stage_steps_tot[st] += a->stage_steps[st];
        if (a->stage_seen[st]) {
            g_au.stage_reached[st]++;
            if (a->stage_ready[st]) g_au.stage_ready_cnt[st]++;
            g_au.stage_sum_turn[st] += a->stage_first_turn[st];
            g_au.stage_sum_xl[st] += a->stage_first_xl[st];
            g_au.stage_sum_ac[st] += a->stage_first_ac[st];
            g_au.stage_sum_hp[st] += a->stage_first_hp_frac[st];
        }
    }
    for (int b = 0; b < NUM_DEATH_BUCKETS; b++) {
        g_au.db[b].steps += a->bucket_steps[b];
    }
    for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) {
        g_au.verb_sel[v] += a->verb_sel[v];
        g_au.verb_adv[v] += a->verb_adv[v];
        g_au.verb_zt[v]  += a->verb_zt[v];
        g_au.verb_bad[v] += a->verb_bad[v];
    }
    for (int g = 0; g < NUM_GATES; g++) {
        if (!a->gates[g].entered) continue;
        if (a->gates[g].cleared) {
            gate_agg_add(&g_au.gate_cleared[g], &a->gates[g]);
        } else {
            int died_here = 0;
            if (how >= 0 && how < 13) {
                int dn = a->last_live.dnum, dl = a->last_live.dlevel;
                if (g == GATE_MAIN_D5 && dn == NH_DNUM_MAIN && dl == 5) died_here = 1;
                else if (g == GATE_MAIN_D10 && dn == NH_DNUM_MAIN && dl == 10) died_here = 1;
                else if (g == GATE_MINES_ENTRY && dn == NH_DNUM_MINES && dl == 1) died_here = 1;
                else if (g == GATE_MINETOWN && dn == NH_DNUM_MINES && (a->last_live.special_now & 64)) died_here = 1;
                else if (g == GATE_SOKO_ENTRY && dn == NH_DNUM_SOKOBAN && dl == 4) died_here = 1;
                else if (g == GATE_SOKO_S3 && dn == NH_DNUM_SOKOBAN && dl == 2) died_here = 1;
                else if (g == GATE_CASTLE && (a->last_live.special_now & 2)) died_here = 1;
            }
            if (died_here) gate_agg_add(&g_au.gate_died[g], &a->gates[g]);
            else gate_agg_add(&g_au.gate_other[g], &a->gates[g]);
        }
    }

    DeathBucketAgg* d = &g_au.db[rec.death_bucket];
    if (how == -1) {
        d->truncated++;
    } else if (how == 15) {
        d->ascended++;
    } else {
        d->deaths++;
        if (how == 0) d->combat++;
        else if (how == 3) d->starved++;
        else if (how == 2) d->poisoned++;
        else d->other++;
        if (rec.weak_at_death) d->weak++;
        if (rec.killer_mnum > 0 && rec.killer_mlev >= 0) {
            d->sum_mlev += rec.killer_mlev;
            d->sum_mlev_gap += (rec.killer_mlev - a->last_live.xl);
            d->combat_mlev_n++;
        }
        d->sum_ac += a->last_live.ac;
        d->sum_xl += a->last_live.xl;
        d->sum_hp_frac += a->last_live.hpmax > 0 ? (double)a->last_live.hp / (double)a->last_live.hpmax : 0.0;
        if (a->last_live.food_units > 0) d->has_food++;
        if (a->last_live.heal_known > 0) d->has_heal++;
        if (a->last_live.pot_unid > 0) d->has_unid++;
        if (a->last_live.prayer_timeout == 0) d->has_prayer++;
        record_killer(rec.killer, a->last_live.depth, a->last_live.xl, a->last_live.ac, rec.killer_mlev);
    }

    /* Update Hero Leaderboards */
    NhTapeHeader th;
    memset(&th, 0, sizeof(th));
    th.magic = NHTAPE_MAGIC;
    th.version = NHTAPE_VER;
    th.episode_id = (uint32_t)rec.ep_id;
    th.num_steps = a->tape_len;
    th.game_seed = rec.game_seed;
    th.policy_seed = rec.policy_seed;
    th.final_hash = rec.final_hash;
    th.multi_role = g_au.multi_role;
    th.role_valkyrie = g_au.role_valkyrie;
    th.mask_search20 = g_au.mask_search20;
    th.mask_run = g_au.mask_run;
    th.role_idx = rec.role_idx;
    th.race_idx = rec.race_idx;
    th.gend_idx = rec.gend_idx;
    th.how_done = rec.how_done;
    th.max_depth = rec.max_depth;
    th.max_xp = rec.max_xp;
    th.min_ac = rec.min_ac;
    th.special_seen = rec.special_seen;
    th.soko_floors = rec.soko_floors;
    th.mines_floors = rec.mines_floors;
    th.final_score = (int32_t)rec.score;
    th.final_turns = rec.turns;
    th.mastery = rec.mastery;
    th.balrog = rec.balrog;
    snprintf(th.killer, sizeof(th.killer), "%s", rec.killer);

    hero_try_insert(0, (double)rec.mastery + 1e-6 * rec.score, &th, a->tape);
    hero_try_insert(1, (double)rec.max_depth * 1000.0 + (double)rec.mastery, &th, a->tape);
    if (rec.soko_floors > 0)
        hero_try_insert(2, (double)rec.soko_max_s * 10000.0 + (double)rec.soko_floors * 1000.0 + (double)rec.mastery, &th, a->tape);
    if (rec.mines_floors > 0)
        hero_try_insert(3, (double)rec.mines_floors * 1000.0 + ((rec.special_seen & 64) ? 500.0 : 0.0) + (double)rec.mastery, &th, a->tape);
    hero_try_insert(4, (double)rec.score + 1e-3 * rec.mastery, &th, a->tape);
    if (rec.trap_direct || rec.trap_assisted || rec.known_traps_stepped >= 2)
        hero_try_insert(5, (double)rec.trap_direct * 10000.0 + (double)rec.trap_assisted * 5000.0
            + (double)rec.known_traps_stepped * 100.0 + (double)rec.mastery, &th, a->tape);
    double loop_sev = (double)rec.max_same_verb_streak * 2.0 + (double)rec.max_stationary_streak * 3.0
        + (double)rec.zero_turn_frac * 500.0 + (double)rec.max_single_floor_frac * 200.0
        + (double)rec.steps * 0.01;
    if (rec.max_same_verb_streak >= 100 || rec.max_stationary_streak >= 100
        || rec.zero_turn_frac >= 0.4f || rec.steps >= 15000)
        hero_try_insert(6, loop_sev, &th, a->tape);

    /* Assign next predetermined episode ID, or mark slot drained! */
    if (g_au.next_ep_id < g_au.target_episodes) {
        a->ep_id = g_au.next_ep_id++;
        a->game_seed = nh_splitmix64(g_au.base_seed + (uint64_t)a->ep_id);
        a->policy_seed = nh_splitmix64(a->game_seed ^ 0x517cc1b727220a95ULL);
        a->need_reseed = 1;
        env->audit_skip_reset = 0;
    } else {
        a->active = 0;
        env->audit_skip_reset = 1;
    }
    pthread_mutex_unlock(&g_au.mu);
}

/* ===== Forward-only CUDA inference engine (NO rollout history / NO gradients / NO Muon) ===== */

__global__ void nh_reseed_rows(curandStatePhilox4_32_10_t* rng, const uint64_t* seeds, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && seeds[idx] != 0ULL) {
        curand_init(seeds[idx], 0, 0, &rng[idx]);
    }
}

__global__ void nh_prec_to_f16(uint16_t* dst, const precision_t* src, long n) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __half_as_ushort(__float2half(to_float(src[idx])));
    }
}

typedef struct {
    cudaStream_t stream;
    cudaGraphExec_t graph;
    Activations acts;
    Prec state;          /* (L, B, H) */
    Byte obs_u8;         /* (B, OBS_SIZE) device */
    Prec obs_prec;       /* (B, OBS_SIZE) device */
    Byte mask_u8;        /* (B, act_n) device */
    Prec mask_prec;      /* (B, act_n) device */
    Float actions_out;   /* (B, NUM_ATNS) device */
    Float actions_env;   /* (B, NUM_ATNS) device */
    Float terminals;     /* (B,) device */
    Prec logprobs;       /* (B,) device */
    Prec values;         /* (B,) device */
    uint64_t* d_reseed;  /* (B,) device */
    curandStatePhilox4_32_10_t* rng_states;
    uint16_t* d_prb_concat; /* (B, NH_CONCAT) */
    uint16_t* d_prb_enc;    /* (B, H) */
    uint16_t* d_prb_rnn;    /* (B, H) */

    /* Pinned host staging */
    unsigned char* h_obs;
    unsigned char* h_mask;
    float* h_actions;
    float* h_terminals;
    uint64_t* h_reseed;
    uint16_t* h_prb_concat;
    uint16_t* h_prb_enc;
    uint16_t* h_prb_rnn;
} NhInferBuf;

typedef struct {
    int num_buffers;
    int batch_size;
    int act_n;
    int hidden_size;
    int num_layers;
    int use_graphs;
    Arch arch;
    Weights weights;
    Allocator params_alloc;
    Allocator activ_alloc;
    Prec param;
    int* d_act_sizes;
    NhInferBuf* bufs;
} NhInfer;

static void nh_infer_init(NhInfer* inf, Ini* ini, const char* model_path,
                          int total_agents, int num_buffers, int use_graphs) {
    memset(inf, 0, sizeof(*inf));
    inf->num_buffers = num_buffers;
    inf->batch_size = total_agents / num_buffers;
    inf->hidden_size = (int)puf_ini_get(ini, "policy", "hidden_size");
    inf->num_layers = (int)puf_ini_get(ini, "policy", "num_layers");
    inf->use_graphs = use_graphs;

    int act_sizes[] = ACT_SIZES;
    int act_n = 0;
    for (int i = 0; i < NUM_ATNS; i++) act_n += act_sizes[i];
    inf->act_n = act_n;

    assert(cudaSetDevice(0) == cudaSuccess);
    cublas_init_handle();

    /* Ensure verb_eps is strictly 0 and consumed-head map is loaded */
    puf_ini_put(ini, "train.verb_eps", "0.0");
    nethack_policy_init(ini);

    inf->arch = build_arch(OBS_SIZE, inf->hidden_size, inf->num_layers, act_n, 0, 1);
    inf->weights = weights_create(&inf->arch, &inf->params_alloc);
    alloc_create(&inf->params_alloc);
    inf->param = {.data = (precision_t*)inf->params_alloc.mem, .shape = {inf->params_alloc.total_elems}};

    /* Load weights using temporary FP32 staging if BF16, else directly into param */
    cudaStream_t load_stream;
    assert(cudaStreamCreate(&load_stream) == cudaSuccess);
    Float mw = {0};
    long n_params = numel(inf->param.shape);
    if (USE_BF16) {
        mw = (Float){.shape = {n_params}};
        assert(cudaMalloc((void**)&mw.data, (size_t)n_params * sizeof(float)) == cudaSuccess);
    } else {
        mw = (Float){.data = (float*)inf->param.data, .shape = {n_params}};
    }
    puf_load_weights_into(mw, inf->param, load_stream, model_path);
    assert(cudaStreamSynchronize(load_stream) == cudaSuccess);
    if (USE_BF16) cudaFree(mw.data);
    cudaStreamDestroy(load_stream);

    assert(cudaMalloc((void**)&inf->d_act_sizes, NUM_ATNS * sizeof(int)) == cudaSuccess);
    assert(cudaMemcpy(inf->d_act_sizes, act_sizes, NUM_ATNS * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess);

    inf->bufs = (NhInferBuf*)calloc((size_t)num_buffers, sizeof(NhInferBuf));
    int B = inf->batch_size;
    for (int i = 0; i < num_buffers; i++) {
        NhInferBuf* b = &inf->bufs[i];
        assert(cudaStreamCreateWithFlags(&b->stream, cudaStreamNonBlocking) == cudaSuccess);
        cublas_init_stream(b->stream);
        b->acts = arch_reg_rollout(&inf->arch, inf->weights, &inf->activ_alloc, B);
        b->state = {.shape = {inf->num_layers, B, inf->hidden_size}};
        alloc_register(&inf->activ_alloc, &b->state);
        b->obs_u8 = {.shape = {B, OBS_SIZE}};
        alloc_register(&inf->activ_alloc, &b->obs_u8);
        b->obs_prec = {.shape = {B, OBS_SIZE}};
        alloc_register(&inf->activ_alloc, &b->obs_prec);
        b->mask_u8 = {.shape = {B, act_n}};
        alloc_register(&inf->activ_alloc, &b->mask_u8);
        b->mask_prec = {.shape = {B, act_n}};
        alloc_register(&inf->activ_alloc, &b->mask_prec);
        b->actions_out = {.shape = {B, NUM_ATNS}};
        alloc_register(&inf->activ_alloc, &b->actions_out);
        b->actions_env = {.shape = {B, NUM_ATNS}};
        alloc_register(&inf->activ_alloc, &b->actions_env);
        b->terminals = {.shape = {B}};
        alloc_register(&inf->activ_alloc, &b->terminals);
        b->logprobs = {.shape = {B}};
        alloc_register(&inf->activ_alloc, &b->logprobs);
        b->values = {.shape = {B}};
        alloc_register(&inf->activ_alloc, &b->values);

        assert(cudaMalloc((void**)&b->d_reseed, (size_t)B * sizeof(uint64_t)) == cudaSuccess);
        assert(cudaMalloc((void**)&b->rng_states, (size_t)B * sizeof(curandStatePhilox4_32_10_t)) == cudaSuccess);
        assert(cudaMemset(b->rng_states, 0, (size_t)B * sizeof(curandStatePhilox4_32_10_t)) == cudaSuccess);

        assert(cudaMallocHost((void**)&b->h_obs, (size_t)B * OBS_SIZE) == cudaSuccess);
        assert(cudaMallocHost((void**)&b->h_mask, (size_t)B * act_n) == cudaSuccess);
        assert(cudaMallocHost((void**)&b->h_actions, (size_t)B * NUM_ATNS * sizeof(float)) == cudaSuccess);
        assert(cudaMallocHost((void**)&b->h_terminals, (size_t)B * sizeof(float)) == cudaSuccess);
        assert(cudaMallocHost((void**)&b->h_reseed, (size_t)B * sizeof(uint64_t)) == cudaSuccess);
        if (g_au.probe.enabled) {
            assert(cudaMalloc((void**)&b->d_prb_concat, (size_t)B * NH_CONCAT * sizeof(uint16_t)) == cudaSuccess);
            assert(cudaMalloc((void**)&b->d_prb_enc, (size_t)B * inf->hidden_size * sizeof(uint16_t)) == cudaSuccess);
            assert(cudaMalloc((void**)&b->d_prb_rnn, (size_t)B * inf->hidden_size * sizeof(uint16_t)) == cudaSuccess);
            assert(cudaMallocHost((void**)&b->h_prb_concat, (size_t)B * NH_CONCAT * sizeof(uint16_t)) == cudaSuccess);
            assert(cudaMallocHost((void**)&b->h_prb_enc, (size_t)B * inf->hidden_size * sizeof(uint16_t)) == cudaSuccess);
            assert(cudaMallocHost((void**)&b->h_prb_rnn, (size_t)B * inf->hidden_size * sizeof(uint16_t)) == cudaSuccess);
        }
    }
    alloc_create(&inf->activ_alloc);
    for (int i = 0; i < num_buffers; i++) {
        size_t st_bytes = (size_t)inf->num_layers * B * inf->hidden_size * sizeof(precision_t);
        cudaMemset(inf->bufs[i].state.data, 0, st_bytes);
    }
}

static void nh_infer_run_kernels(NhInfer* inf, NhInferBuf* b) {
    int B = inf->batch_size;
    cudaStream_t s = b->stream;
    zero_term_state<<<grid_size(B * 32), BLOCK_SIZE, 0, s>>>(b->state, b->terminals, 0, 0, B);
    nh_reseed_rows<<<grid_size(B), BLOCK_SIZE, 0, s>>>(b->rng_states, b->d_reseed, B);
    cast<<<grid_size(B * OBS_SIZE), BLOCK_SIZE, 0, s>>>(b->obs_prec.data, b->obs_u8.data, B * OBS_SIZE);
    cast<<<grid_size(B * inf->act_n), BLOCK_SIZE, 0, s>>>(b->mask_prec.data, b->mask_u8.data, B * inf->act_n);
    Prec dec = arch_forward(&inf->arch, inf->weights, b->acts, b->obs_prec, b->state, s);
    Prec no_logstd = {};
    sample_logits<<<grid_size(B), BLOCK_SIZE, 0, s>>>(
        dec, no_logstd, inf->d_act_sizes,
        b->actions_out.data, b->actions_env.data,
        b->logprobs.data, b->values.data,
        b->rng_states, b->mask_prec.data, inf->act_n);
    if (g_au.probe.enabled) {
        NethackEncoderActivations* ea = (NethackEncoderActivations*)b->acts.encoder;
        Prec rnn_top = mingru_state_layer(b->state, inf->num_layers - 1, 0, B);
        long nc = (long)B * NH_CONCAT;
        long nh = (long)B * inf->hidden_size;
        nh_prec_to_f16<<<grid_size(nc), BLOCK_SIZE, 0, s>>>(b->d_prb_concat, ea->concat.data, nc);
        nh_prec_to_f16<<<grid_size(nh), BLOCK_SIZE, 0, s>>>(b->d_prb_enc, ea->out.data, nh);
        nh_prec_to_f16<<<grid_size(nh), BLOCK_SIZE, 0, s>>>(b->d_prb_rnn, rnn_top.data, nh);
    }
}

static void nh_infer_submit(NhInfer* inf, int buf_idx) {
    NhInferBuf* b = &inf->bufs[buf_idx];
    int B = inf->batch_size;
    cudaStream_t s = b->stream;

    cudaMemcpyAsync(b->obs_u8.data, b->h_obs, (size_t)B * OBS_SIZE, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b->mask_u8.data, b->h_mask, (size_t)B * inf->act_n, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b->terminals.data, b->h_terminals, (size_t)B * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b->d_reseed, b->h_reseed, (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, s);

    if (inf->use_graphs) {
        if (!b->graph) {
            assert(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            nh_infer_run_kernels(inf, b);
            cudaGraph_t g;
            assert(cudaStreamEndCapture(s, &g) == cudaSuccess);
            assert(cudaGraphInstantiate(&b->graph, g, 0) == cudaSuccess);
            cudaGraphDestroy(g);
        }
        assert(cudaGraphLaunch(b->graph, s) == cudaSuccess);
    } else {
        nh_infer_run_kernels(inf, b);
    }
    cudaMemcpyAsync(b->h_actions, b->actions_env.data,
                    (size_t)B * NUM_ATNS * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (g_au.probe.enabled) {
        cudaMemcpyAsync(b->h_prb_concat, b->d_prb_concat,
                        (size_t)B * NH_CONCAT * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(b->h_prb_enc, b->d_prb_enc,
                        (size_t)B * inf->hidden_size * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(b->h_prb_rnn, b->d_prb_rnn,
                        (size_t)B * inf->hidden_size * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
    }
}

/* ===== Reporting & Statistics Helpers ===== */

static int cmp_double_asc(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da > db) - (da < db);
}

static int cmp_killer_desc(const void* a, const void* b) {
    const KillerAgg* ka = (const KillerAgg*)a;
    const KillerAgg* kb = (const KillerAgg*)b;
    return (kb->count > ka->count) - (kb->count < ka->count);
}

typedef struct {
    double mean, sd, p25, p50, p75, p90, p95, maxv;
} DistStats;

static DistStats compute_dist(double* vals, int n) {
    DistStats s;
    memset(&s, 0, sizeof(s));
    if (n <= 0) return s;
    qsort(vals, (size_t)n, sizeof(double), cmp_double_asc);
    double sum = 0.0, sq = 0.0;
    for (int i = 0; i < n; i++) sum += vals[i];
    s.mean = sum / n;
    for (int i = 0; i < n; i++) {
        double d = vals[i] - s.mean;
        sq += d * d;
    }
    s.sd = sqrt(sq / n);
    auto pct = [&](double q) {
        double idx = q * (n - 1);
        int lo = (int)idx, hi = lo + 1 < n ? lo + 1 : n - 1;
        return vals[lo] + (idx - lo) * (vals[hi] - vals[lo]);
    };
    s.p25 = pct(0.25); s.p50 = pct(0.50); s.p75 = pct(0.75);
    s.p90 = pct(0.90); s.p95 = pct(0.95); s.maxv = vals[n - 1];
    return s;
}

static void print_dist_row(FILE* f, const char* name, double* buf, int n) {
    DistStats s = compute_dist(buf, n);
    fprintf(f, "  %-22s %8.3f %7.3f | %7.2f %7.2f %7.2f %7.2f %7.2f %8.2f\n",
            name, s.mean, s.sd, s.p25, s.p50, s.p75, s.p90, s.p95, s.maxv);
}

static void write_gate_row(FILE* f, const char* label, const GateAgg* g) {
    if (g->count == 0) {
        fprintf(f, "    %-11s n=%4d\n", label, 0);
        return;
    }
    double n = g->count;
    fprintf(f, "    %-11s n=%4d | XL=%4.1f (def=%+4.1f) AC=%+5.1f HP=%4.0f%% Weak=%4.1f%% Burd=%4.1f%% "
               "Food=%4.1f Heal=%4.2f Unid=%4.1f Pray=%4.0f%% Disc=%4.1f Enh=%4.1f T=%5.0f\n",
            label, g->count,
            g->sum_xl / n, g->sum_def / n, g->sum_ac / n, 100.0 * g->sum_hp_frac / n,
            100.0 * g->sum_weak / n, 100.0 * g->sum_burd / n,
            g->sum_food / n, g->sum_heal / n, g->sum_unid / n, 100.0 * g->sum_pray / n,
            g->sum_disc / n, g->sum_enh / n, g->sum_turn / n);
}

static void write_json_escaped(FILE* f, const char* s) {
    fputc('"', f);
    for (; s && *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        if ((unsigned char)*s >= 32) fputc(*s, f);
    }
    fputc('"', f);
}

static double outlier_metric(const EpRecord* e, int mi) {
    if (mi == 0) return e->steps;
    if (mi == 1) return e->turns;
    if (mi == 2) return (double)e->score;
    if (mi == 3) return e->ep_return;
    if (mi == 4) return e->zero_turn_frac;
    if (mi == 5) return e->max_same_verb_streak;
    if (mi == 6) return e->max_stationary_streak;
    if (mi == 7) return e->max_single_floor_frac;
    return e->rew_comp[mi - 8];
}

static const char* outlier_name(int mi) {
    static const char* const names[8] = {
        "steps", "turns", "score", "ep_return", "zero_turn_frac",
        "max_same_verb_streak", "max_stationary_streak", "max_single_floor_frac"
    };
    return mi < 8 ? names[mi] : NH_REW_NAMES[mi - 8];
}

static void write_report_and_artifacts(const char* out_dir, const char* model_path,
                                       double elapsed, long total_decisions,
                                       int n_envs, int n_bufs, int n_threads,
                                       size_t vram_used_mb, size_t vram_total_mb) {
    char path[1024];
    mkdir_p(out_dir);
    snprintf(path, sizeof(path), "%s/heroes", out_dir);
    mkdir_p(path);

    int N = g_au.completed;
    double Nd = N > 0 ? (double)N : 1.0;
    EpRecord* eps = g_au.eps;
    double* tmp = (double*)malloc((size_t)(N > 0 ? N : 1) * sizeof(double));

    snprintf(path, sizeof(path), "%s/summary.txt", out_dir);
    FILE* sf = fopen(path, "w");
    assert(sf != NULL);
    FILE* outs[2] = {stdout, sf};

    for (int oi = 0; oi < 2; oi++) {
        FILE* f = outs[oi];
        fprintf(f, "\n================================================================================\n");
        fprintf(f, "NETHACK MASTERY AUTOPSY  |  N=%d episodes  |  %.2fs  |  %.0f dec/s\n",
                N, elapsed, total_decisions / (elapsed > 1e-6 ? elapsed : 1.0));
        fprintf(f, "Model: %s  |  envs=%d bufs=%d threads=%d  |  VRAM=%zu/%zu MiB\n",
                model_path, n_envs, n_bufs, n_threads, vram_used_mb, vram_total_mb);
        fprintf(f, "Protocol: pool=0 verb_eps=0 multi_role=%d valk=%d mask_s20=%d mask_run=%d seed=%llu\n",
                g_au.multi_role, g_au.role_valkyrie, g_au.mask_search20, g_au.mask_run,
                (unsigned long long)g_au.base_seed);
        fprintf(f, "================================================================================\n");

        fprintf(f, "\n=== 1. MASTERY (0..100) & CORE DISTRIBUTIONS ===\n");
        fprintf(f, "  %-22s %8s %7s | %7s %7s %7s %7s %7s %8s\n",
                "Metric", "Mean", "Std", "p25", "p50", "p75", "p90", "p95", "Max");
        #define DROW(LABEL, EXPR) do { for (int i = 0; i < N; i++) tmp[i] = (double)(EXPR); print_dist_row(f, LABEL, tmp, N); } while (0)
        DROW("Mastery Total (/100)", eps[i].mastery);
        DROW("  5d   Explore (/5)",  eps[i].md.c_explore);
        DROW("  35m  Ready   (/35)", eps[i].md.c_ready);
        DROW("  15dx Depth*XL(/15)", eps[i].md.c_dx);
        DROW("  10ma Armor   (/10)", eps[i].md.c_armor);
        DROW("  mB   Branch  (/15)", eps[i].md.c_branch);
        DROW("  10gx Deep    (/10)", eps[i].md.c_deep);
        DROW("  B    RawBranch(/15)",eps[i].md.B);
        DROW("BALROG Progress",      eps[i].balrog);
        DROW("Raw Score",            eps[i].score);
        DROW("Max Depth",            eps[i].max_depth);
        DROW("Max Main Depth",       eps[i].main_max_depth);
        DROW("Max XL",               eps[i].max_xp);
        DROW("Best (Min) AC",        eps[i].min_ac);
        DROW("Distinct Floors",      eps[i].floors);
        DROW("Episode Decisions",    eps[i].steps);
        DROW("Game Turns",           eps[i].turns);
        DROW("Discoveries",          eps[i].discoveries);
        #undef DROW

        /* 2. Readiness Coupling Diagnosis */
        int n_rush = 0, n_srush = 0, n_bal = 0, n_farm = 0, n_sfarm = 0, n_quar = 0;
        double sum_gap = 0, sum_closs = 0, sum_aopp = 0, sum_bopp = 0;
        for (int i = 0; i < N; i++) {
            double gap = eps[i].md.d - eps[i].md.x;
            double mx = eps[i].md.d > eps[i].md.x ? eps[i].md.d : eps[i].md.x;
            sum_gap += gap;
            sum_closs += 35.0 * (mx - eps[i].md.m);
            sum_aopp += 10.0 * eps[i].md.m * (1.0 - eps[i].md.a);
            sum_bopp += eps[i].md.m * (15.0 - eps[i].md.B);
            if (gap > 0.25) n_srush++;
            if (gap > 0.10) n_rush++;
            else if (gap < -0.10) n_farm++;
            else n_bal++;
            if (gap < -0.25) n_sfarm++;
            if (eps[i].quarantined) n_quar++;
        }
        fprintf(f, "\n=== 2. READINESS-COUPLING DIAGNOSIS (d vs x) ===\n");
        fprintf(f, "  Mean (d - x) gap     : %+.4f  (positive = stair-rushing underleveled)\n", sum_gap / Nd);
        fprintf(f, "  Coupling loss 35|d-x|: %.2f pts/ep  |  Armor gap 10m(1-a): %.2f  |  Branch gap m(15-B): %.2f\n",
                sum_closs / Nd, sum_aopp / Nd, sum_bopp / Nd);
        fprintf(f, "  Cohorts: Stair-rush (>0.10)=%5.1f%% (severe >0.25: %5.1f%%) | Balanced=%5.1f%% | Shallow-farm (<-0.10)=%5.1f%% (severe: %5.1f%%)\n",
                100.0 * n_rush / Nd, 100.0 * n_srush / Nd, 100.0 * n_bal / Nd,
                100.0 * n_farm / Nd, 100.0 * n_sfarm / Nd);
        fprintf(f, "  Jump-quarantined eps : %d / %d (%.2f%%)\n", n_quar, N, 100.0 * n_quar / Nd);

        /* 3. Dungeon & Branch Funnel */
        fprintf(f, "\n=== 3. DUNGEON & BRANCH FUNNEL (Special Milestones + 32 School Stages) ===\n");
        int c_d5 = 0, c_d10 = 0, c_d15 = 0, c_d20 = 0, c_d25 = 0;
        int c_mines = 0, c_mt = 0, c_soko = 0, c_s4 = 0, c_med = 0, c_cas = 0, c_val = 0, c_geh = 0, c_asc = 0;
        for (int i = 0; i < N; i++) {
            if (eps[i].max_depth >= 5) c_d5++;
            if (eps[i].max_depth >= 10) c_d10++;
            if (eps[i].max_depth >= 15) c_d15++;
            if (eps[i].max_depth >= 20) c_d20++;
            if (eps[i].max_depth >= 25) c_d25++;
            if (eps[i].special_seen & 8) c_mines++;
            if (eps[i].special_seen & 64) c_mt++;
            if (eps[i].special_seen & 4) c_soko++;
            if (eps[i].soko_floors >= 4) c_s4++;
            if (eps[i].special_seen & 1) c_med++;
            if (eps[i].special_seen & 2) c_cas++;
            if (eps[i].special_seen & 16) c_val++;
            if (eps[i].special_seen & 32) c_geh++;
            if (eps[i].how_done == 15) c_asc++;
        }
        fprintf(f, "  Depth Reach : D5=%5.1f%%  D10=%5.1f%%  D15=%5.1f%%  D20=%5.1f%%  D25=%5.1f%%\n",
                100.0 * c_d5 / Nd, 100.0 * c_d10 / Nd, 100.0 * c_d15 / Nd, 100.0 * c_d20 / Nd, 100.0 * c_d25 / Nd);
        fprintf(f, "  Specials    : Mines=%5.1f%%  Minetown=%5.1f%%  Sokoban=%5.1f%% (All4=%4.1f%%)  Medusa=%4.1f%%  Castle=%4.1f%%  Valley=%4.1f%%  Gehennom=%4.1f%%  Asc=%4.1f%%\n",
                100.0 * c_mines / Nd, 100.0 * c_mt / Nd, 100.0 * c_soko / Nd, 100.0 * c_s4 / Nd,
                100.0 * c_med / Nd, 100.0 * c_cas / Nd, 100.0 * c_val / Nd, 100.0 * c_geh / Nd, 100.0 * c_asc / Nd);
        fprintf(f, "  %-8s %7s %7s %7s | %6s %5s %6s %6s %9s\n",
                "Stage", "Reach", "Reach%", "Ready%", "ArrT", "ArrXL", "ArrAC", "ArrHP%", "Steps/ep");
        for (int st = 0; st < NH_SCH_STAGES; st++) {
            if (g_au.stage_reached[st] == 0) continue;
            double r = (double)g_au.stage_reached[st];
            fprintf(f, "  %-8s %7ld %6.1f%% %6.1f%% | %6.0f %5.1f %+6.1f %5.0f%% %9.1f\n",
                    nh_stage_name(st), g_au.stage_reached[st],
                    100.0 * r / Nd, 100.0 * g_au.stage_ready_cnt[st] / r,
                    g_au.stage_sum_turn[st] / r, g_au.stage_sum_xl[st] / r,
                    g_au.stage_sum_ac[st] / r, 100.0 * g_au.stage_sum_hp[st] / r,
                    (double)g_au.stage_steps_tot[st] / Nd);
        }

        /* 4. Arrival Analysis: CLEARED vs DIED HERE vs RETREATED */
        fprintf(f, "\n=== 4. ARRIVAL AUTOPSY: CLEARED vs DIED HERE vs RETREATED ===\n");
        for (int g = 0; g < NUM_GATES; g++) {
            int tot = g_au.gate_cleared[g].count + g_au.gate_died[g].count + g_au.gate_other[g].count;
            if (tot == 0) continue;
            fprintf(f, "  [%s] entered=%d (%.1f%%) | cleared=%.1f%% died_here=%.1f%% retreated/other=%.1f%%\n",
                    GATE_NAMES[g], tot, 100.0 * tot / Nd,
                    100.0 * g_au.gate_cleared[g].count / tot,
                    100.0 * g_au.gate_died[g].count / tot,
                    100.0 * g_au.gate_other[g].count / tot);
            write_gate_row(f, "CLEARED",   &g_au.gate_cleared[g]);
            write_gate_row(f, "DIED HERE", &g_au.gate_died[g]);
            write_gate_row(f, "RETREATED", &g_au.gate_other[g]);
        }

        /* 5. Per-Role Performance */
        fprintf(f, "\n=== 5. PER-ROLE MASTERY & SURVIVAL (All 13 Roles) ===\n");
        fprintf(f, "  %-4s %5s | %7s %7s %7s %7s | %6s %6s %5s %5s %5s | %5s %5s %5s | %5s %5s %5s\n",
                "Role", "N", "Mast", "p50", "p95", "Max", "BALR", "Score", "MaxD", "XL", "MinAC",
                "D10%", "Mine%", "Soko%", "Comb%", "Star%", "Weak%");
        for (int r = 0; r < 13; r++) {
            int rn = 0;
            double s_m = 0, s_b = 0, s_sc = 0, s_d = 0, s_xl = 0, s_ac = 0;
            int r_d10 = 0, r_mi = 0, r_so = 0, r_co = 0, r_st = 0, r_wk = 0;
            for (int i = 0; i < N; i++) {
                if (eps[i].role_idx != r) continue;
                tmp[rn++] = eps[i].mastery;
                s_m += eps[i].mastery; s_b += eps[i].balrog; s_sc += eps[i].score;
                s_d += eps[i].max_depth; s_xl += eps[i].max_xp; s_ac += eps[i].min_ac;
                if (eps[i].max_depth >= 10) r_d10++;
                if (eps[i].special_seen & 8) r_mi++;
                if (eps[i].special_seen & 4) r_so++;
                if (eps[i].how_done == 0) r_co++;
                if (eps[i].how_done == 3) r_st++;
                if (eps[i].weak_at_death) r_wk++;
            }
            if (rn == 0) continue;
            DistStats ds = compute_dist(tmp, rn);
            double rd = (double)rn;
            fprintf(f, "  %-4s %5d | %7.2f %7.2f %7.2f %7.2f | %6.3f %6.0f %5.1f %5.1f %+5.1f | %4.0f%% %4.0f%% %4.0f%% | %4.0f%% %4.0f%% %4.0f%%\n",
                    NH_ROLE_SHORT[r], rn, ds.mean, ds.p50, ds.p95, ds.maxv,
                    s_b / rd, s_sc / rd, s_d / rd, s_xl / rd, s_ac / rd,
                    100.0 * r_d10 / rd, 100.0 * r_mi / rd, 100.0 * r_so / rd,
                    100.0 * r_co / rd, 100.0 * r_st / rd, 100.0 * r_wk / rd);
        }

        /* 6. Death Autopsy by Depth Band & Branch */
        fprintf(f, "\n=== 6. DEATH AUTOPSY BY DEPTH BAND & BRANCH ===\n");
        fprintf(f, "  %-13s %5s %5s %6s | %5s %5s %5s %5s | %5s %6s %5s %5s | %5s %5s %5s %5s\n",
                "Zone", "Dead", "%All", "D/1kD", "Comb%", "Star%", "Oth%", "Weak%",
                "KMLv", "K-XL", "AC", "HP%", "Food%", "Heal%", "Unid%", "Pray%");
        for (int b = 0; b < NUM_DEATH_BUCKETS; b++) {
            const DeathBucketAgg* d = &g_au.db[b];
            if (d->deaths == 0 && d->truncated == 0) continue;
            double dd = d->deaths > 0 ? (double)d->deaths : 1.0;
            double d1k = d->steps > 0 ? 1000.0 * d->deaths / (double)d->steps : 0.0;
            fprintf(f, "  %-13s %5d %4.1f%% %6.2f | %4.0f%% %4.0f%% %4.0f%% %4.0f%% | %5.1f %+6.1f %+5.1f %4.0f%% | %4.0f%% %4.0f%% %4.0f%% %4.0f%%\n",
                    DEATH_BUCKET_NAMES[b], d->deaths, 100.0 * d->deaths / Nd, d1k,
                    100.0 * d->combat / dd, 100.0 * d->starved / dd,
                    100.0 * (d->poisoned + d->other) / dd, 100.0 * d->weak / dd,
                    d->combat_mlev_n > 0 ? d->sum_mlev / d->combat_mlev_n : 0.0,
                    d->combat_mlev_n > 0 ? d->sum_mlev_gap / d->combat_mlev_n : 0.0,
                    d->sum_ac / dd, 100.0 * d->sum_hp_frac / dd,
                    100.0 * d->has_food / dd, 100.0 * d->has_heal / dd,
                    100.0 * d->has_unid / dd, 100.0 * d->has_prayer / dd);
        }

        /* 7. Full Cause-of-Death (how_done) & Top 25 Exact Attributed Killers */
        if (oi == 0) qsort(g_au.killers, (size_t)g_au.n_killers, sizeof(KillerAgg), cmp_killer_desc);
        fprintf(f, "\n=== 7. CAUSE-OF-DEATH TAXONOMY (how_done) & TOP 25 ATTRIBUTED KILLERS ===\n");
        fprintf(f, "  Outcomes:");
        for (int h = -1; h <= 15; h++) {
            long cnt = g_au.how_counts[h + 2];
            if (cnt > 0) fprintf(f, " %s=%ld(%.1f%%)", nh_how_name(h), cnt, 100.0 * cnt / Nd);
        }
        fprintf(f, "\n  Self/Unforced=%ld (%.1f%%)  |  Trap-Direct=%ld (%.1f%%)  Trap-Assisted=%ld (%.1f%%)  Died-While-Trapped=%ld (%.1f%%)\n",
                g_au.self_kills, 100.0 * g_au.self_kills / Nd,
                g_au.trap_direct_total, 100.0 * g_au.trap_direct_total / Nd,
                g_au.trap_assist_total, 100.0 * g_au.trap_assist_total / Nd,
                g_au.utrap_deaths_total, 100.0 * g_au.utrap_deaths_total / Nd);
        fprintf(f, "  %-42s %5s %6s | %5s %5s %6s %5s\n",
                "Killer (<Actor> via <Mechanism>)", "Count", "%Eps", "Depth", "HeroXL", "HeroAC", "MLev");
        int kshow = g_au.n_killers < 25 ? g_au.n_killers : 25;
        for (int i = 0; i < kshow; i++) {
            const KillerAgg* k = &g_au.killers[i];
            double c = (double)k->count;
            fprintf(f, "  %-42.42s %5d %5.1f%% | %5.1f %6.1f %+6.1f %5.1f\n",
                    k->name, k->count, 100.0 * c / Nd,
                    k->sum_depth / c, k->sum_xl / c, k->sum_ac / c, k->sum_mlev / c);
        }

        /* 8. Trap Interaction Matrix */
        long tot_unseen = 0, tot_known = 0, tot_km = 0, tot_kr = 0;
        for (int t = 1; t < NH_TRAP_TYPES; t++) {
            tot_unseen += g_au.traps[t].unseen_trig;
            tot_known += g_au.traps[t].known_trig;
            tot_km += g_au.traps[t].known_move;
            tot_kr += g_au.traps[t].known_run;
        }
        fprintf(f, "\n=== 8. TRAP INTERACTION MATRIX (Unseen vs Known MOVE/RUN + Deaths) ===\n");
        fprintf(f, "  Total Triggers: unseen=%ld (%.2f/ep)  KNOWN=%ld (%.2f/ep: MOVE=%ld, RUN=%ld)  "
                   "Eps-Stepped-Known=%.1f%%  utrap_turns=%.2f/ep\n",
                tot_unseen, (double)tot_unseen / Nd, tot_known, (double)tot_known / Nd,
                tot_km, tot_kr, 100.0 * g_au.eps_with_known_trap / Nd,
                (double)g_au.utrap_turns_total / Nd);
        fprintf(f, "  %-18s %7s %7s | %6s %6s | %6s %6s %7s\n",
                "Trap Type", "Unseen", "Known", "KnMOVE", "KnRUN", "DirDth", "AstDth", "AvgAge");
        for (int t = 1; t < NH_TRAP_TYPES; t++) {
            const TrapAgg* ta = &g_au.traps[t];
            if (ta->unseen_trig + ta->known_trig + ta->direct_deaths + ta->assist_deaths == 0) continue;
            fprintf(f, "  %-18s %7ld %7ld | %6ld %6ld | %6ld %6ld %7.1f\n",
                    NH_TRAP_NAMES[t], ta->unseen_trig, ta->known_trig,
                    ta->known_move, ta->known_run, ta->direct_deaths, ta->assist_deaths,
                    ta->death_age_n > 0 ? ta->sum_death_age / ta->death_age_n : 0.0);
        }

        /* 9. Survival Mechanics & Unused Resources at Death (Craftax Parity) */
        double dtot = g_au.dead_total > 0 ? (double)g_au.dead_total : 1.0;
        static const char* ARM_SLOTS[7] = {"Suit", "Shirt", "Cloak", "Helm", "Gloves", "Boots", "Shield"};
        static const char* PROP_NAMES[16] = {
            "Poison", "Fire", "Cold", "Sleep", "Shock", "Telepat", "SeeInv", "Fast",
            "Disint", "Stone", "Acid", "Drain", "Reflect", "MR", "FreeAct", "TeleCtrl"
        };
        fprintf(f, "\n=== 9. SURVIVAL MECHANICS & UNUSED RESOURCES AT DEATH (N_dead=%ld) ===\n", g_au.dead_total);
        fprintf(f, "  Armor Worn @Death :");
        for (int s = 0; s < 7; s++) {
            fprintf(f, " %s=%.0f%%", ARM_SLOTS[s], 100.0 * g_au.dead_worn_slot[s] / dtot);
        }
        fprintf(f, "\n  Unused @Death     : BetterUnwornArmor=%.1f%%  KnownHeal=%.1f%%  PrayerReady=%.1f%%  "
                   "FoodWhileWeak=%.1f%%  OnElbereth=%.1f%%\n",
                100.0 * g_au.dead_better_armor / dtot, 100.0 * g_au.dead_heal_known / dtot,
                100.0 * g_au.dead_pray_ready / dtot, 100.0 * g_au.dead_food_weak / dtot,
                100.0 * g_au.dead_on_elbereth / dtot);
        fprintf(f, "  Unid/Esc @Death   : UnidPot=%.1f%%  UnidScr=%.1f%%  UnidWand=%.1f%%  "
                   "AnyEscape=%.1f%% (Tele=%.1f%% Dig=%.1f%% Liz=%.1f%% Ring=%.1f%% Amul=%.1f%%)\n",
                100.0 * g_au.dead_pot_unid / dtot, 100.0 * g_au.dead_scr_unid / dtot,
                100.0 * g_au.dead_wand_unid / dtot, 100.0 * g_au.dead_any_escape / dtot,
                100.0 * g_au.dead_escape[0] / dtot, 100.0 * g_au.dead_escape[1] / dtot,
                100.0 * g_au.dead_escape[2] / dtot, 100.0 * g_au.dead_escape[3] / dtot,
                100.0 * g_au.dead_escape[4] / dtot);
        fprintf(f, "  Known Props (All) :");
        for (int p = 0; p < 16; p++) {
            if (g_au.ep_known_props[p] > 0)
                fprintf(f, " %s=%.0f%%", PROP_NAMES[p], 100.0 * g_au.ep_known_props[p] / Nd);
        }
        fprintf(f, "\n");

        /* 10. Action / Verb Audit */
        long tot_sel = 0;
        for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) tot_sel += g_au.verb_sel[v];
        double tsd = tot_sel > 0 ? (double)tot_sel : 1.0;
        fprintf(f, "\n=== 10. ACTION VERB AUDIT (All 26 Verbs) ===\n");
        fprintf(f, "  %-11s %9s %6s %7s | %6s %6s %6s\n",
                "Verb", "Selected", "%All", "PerEp", "Turn%", "ZeroT%", "Bad%");
        for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) {
            if (g_au.verb_sel[v] == 0) continue;
            double sv = (double)g_au.verb_sel[v];
            fprintf(f, "  %-11s %9ld %5.2f%% %7.1f | %5.1f%% %5.1f%% %5.1f%%\n",
                    NH_VERB_NAME[v], g_au.verb_sel[v], 100.0 * sv / tsd, sv / Nd,
                    100.0 * g_au.verb_adv[v] / sv, 100.0 * g_au.verb_zt[v] / sv,
                    100.0 * g_au.verb_bad[v] / sv);
        }

        /* 11. Reward Component Sums */
        double rw_sum[NH_REW_N] = {0};
        double rw_pos_tot = 0.0, rw_net_tot = 0.0;
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < NH_REW_N; k++) {
                double v = (double)eps[i].rew_comp[k];
                rw_sum[k] += v;
                rw_net_tot += v;
                if (v > 0.0) rw_pos_tot += v;
            }
        }
        fprintf(f, "\n=== 11. REWARD COMPONENT SUMS (Mean/Ep & %% of Positive Reward) ===\n");
        fprintf(f, "  %-10s %10s %8s\n", "Term", "Mean/Ep", "%PosRew");
        for (int k = 0; k < NH_REW_N; k++) {
            double m = rw_sum[k] / Nd;
            if (fabs(m) < 1e-6 && (k == 1 || k == 3)) continue;
            fprintf(f, "  %-10s %+10.4f %7.1f%%\n", NH_REW_NAMES[k], m,
                    rw_pos_tot > 1e-9 ? 100.0 * rw_sum[k] / rw_pos_tot : 0.0);
        }
        fprintf(f, "  %-10s %+10.4f %7.1f%%  (pos_total=%.4f/ep)\n",
                "TOTAL", rw_net_tot / Nd,
                rw_pos_tot > 1e-9 ? 100.0 * rw_net_tot / rw_pos_tot : 0.0,
                rw_pos_tot / Nd);

        /* 12. Repeat-Chain & Loop Telemetry */
        fprintf(f, "\n=== 12. REPEAT-CHAIN & LOOP TELEMETRY ===\n");
        fprintf(f, "  %-22s %8s %7s | %7s %7s %7s %7s %7s %8s\n",
                "Metric", "Mean", "Std", "p25", "p50", "p75", "p90", "p95", "Max");
        #define LROW(LABEL, EXPR) do { for (int i = 0; i < N; i++) tmp[i] = (double)(EXPR); print_dist_row(f, LABEL, tmp, N); } while (0)
        LROW("MaxSameVerbStreak",  eps[i].max_same_verb_streak);
        LROW("MaxSameActStreak",   eps[i].max_same_action_streak);
        LROW("MaxStationaryStrk",  eps[i].max_stationary_streak);
        LROW("ZeroTurnFrac",       eps[i].zero_turn_frac);
        LROW("MaxSingleFloorFrac", eps[i].max_single_floor_frac);
        LROW("WeightGt600Frac",    eps[i].wt_gt600_frac);
        LROW("InvFullMsgs",        eps[i].inv_full_msgs);
        LROW("CantSqueezeMsgs",    eps[i].cant_squeeze_msgs);
        #undef LROW

        /* 13. Severe Outliers (> 3*sd or > 3*p50) */
        fprintf(f, "\n=== 13. SEVERE OUTLIERS (> mean+3*sd OR > 3*p50) ===\n");
        static const int OUT_N = 8 + NH_REW_N;
        int out_shown = 0;
        for (int mi = 0; mi < OUT_N; mi++) {
            for (int i = 0; i < N; i++) tmp[i] = outlier_metric(&eps[i], mi);
            DistStats ds = compute_dist(tmp, N);
            double thr_sd = ds.mean + 3.0 * ds.sd;
            double thr_p = ds.p50 > 0.0 ? 3.0 * ds.p50 : 1e30;
            if (ds.sd < 1e-6 && ds.p50 <= 0.0) continue;
            double best_v = -1e30;
            int cnt = 0;
            int top_idx[3] = {-1, -1, -1};
            for (int i = 0; i < N; i++) {
                double v = outlier_metric(&eps[i], mi);
                if (v <= thr_sd && v <= thr_p) continue;
                cnt++;
                if (v > best_v) best_v = v;
                for (int s = 0; s < 3; s++) {
                    if (top_idx[s] < 0 || v > outlier_metric(&eps[top_idx[s]], mi)) {
                        for (int q = 2; q > s; q--) top_idx[q] = top_idx[q - 1];
                        top_idx[s] = i;
                        break;
                    }
                }
            }
            if (!cnt) continue;
            out_shown++;
            fprintf(f, "  %-22s n=%-3d (mean=%.2f sd=%.2f p50=%.2f max=%.2f):",
                    outlier_name(mi), cnt, ds.mean, ds.sd, ds.p50, best_v);
            for (int s = 0; s < 3 && top_idx[s] >= 0; s++) {
                const EpRecord* e = &eps[top_idx[s]];
                fprintf(f, " ep%d(%s,st=%d,v=%s:%d,zt=%.2f,fl=%d:%d/%.2f,msg=\"%.28s\"x%d)",
                        e->ep_id, NH_ROLE_SHORT[e->role_idx % 13], e->steps,
                        NH_VERB_NAME[e->max_same_verb % NETHACK_NUM_ACTIONS], e->max_same_verb_streak,
                        e->zero_turn_frac, e->max_floor_dnum, e->max_floor_dlevel,
                        e->max_single_floor_frac, e->top_repeated_msg, e->top_repeated_msg_cnt);
            }
            fprintf(f, "\n");
        }
        if (!out_shown) fprintf(f, "  (none)\n");

        /* 14. Hero Leaderboards */
        fprintf(f, "\n=== 14. DETERMINISTIC HERO LEADERBOARDS (Saved to %s/heroes/*.nhtape) ===\n", out_dir);
        for (int c = 0; c < HERO_CATS; c++) {
            if (!g_au.heroes[c][0].used) continue;
            fprintf(f, "  [%s]\n", HERO_CAT_NAMES[c]);
            int lim = g_au.top_k < 3 ? g_au.top_k : 3;
            for (int i = 0; i < lim && g_au.heroes[c][i].used; i++) {
                const NhTapeHeader* h = &g_au.heroes[c][i].hdr;
                fprintf(f, "    #%d ep=%-4u seed=%016llx %-3s Mast=%5.2f BALR=%.3f D=%2d XL=%2d AC=%+3d M=%d S=%d Sc=%5d steps=%5u how=%s (%s)\n",
                        i + 1, h->episode_id, (unsigned long long)h->game_seed,
                        NH_ROLE_SHORT[h->role_idx % 13], h->mastery, h->balrog,
                        h->max_depth, h->max_xp, h->min_ac, h->mines_floors, h->soko_floors,
                        h->final_score, h->num_steps, nh_how_name(h->how_done), h->killer);
            }
        }
    }
    fclose(sf);

    /* Save Hero .nhtape files */
    for (int c = 0; c < HERO_CATS; c++) {
        for (int i = 0; i < g_au.top_k && i < HERO_MAX_K && g_au.heroes[c][i].used; i++) {
            snprintf(path, sizeof(path), "%s/heroes/%s_%03d.nhtape", out_dir, HERO_CAT_NAMES[c], i + 1);
            FILE* tf = fopen(path, "wb");
            if (tf) {
                NhTapeHeader h = g_au.heroes[c][i].hdr;
                snprintf(h.label, sizeof(h.label), "%s #%d", HERO_CAT_NAMES[c], i + 1);
                fwrite(&h, sizeof(h), 1, tf);
                if (h.num_steps > 0 && g_au.heroes[c][i].tape) {
                    fwrite(g_au.heroes[c][i].tape, NH_TAPE_HEADS, h.num_steps, tf);
                }
                fclose(tf);
            }
        }
    }

    /* Write episodes.csv */
    snprintf(path, sizeof(path), "%s/episodes.csv", out_dir);
    FILE* cf = fopen(path, "w");
    if (cf) {
        fprintf(cf, "ep_id,game_seed,role,how_done,mastery,c_explore,c_ready,c_dx,c_armor,c_branch,c_deep,balrog,score,max_depth,main_max_depth,max_xp,min_ac,floors,mines_floors,soko_floors,special_seen,steps,turns,discoveries,enhances,weak_death,killer_mlev,ep_return,max_same_verb_streak,max_same_verb,max_same_action_streak,max_stationary_streak,zero_turn_frac,max_single_floor_frac,max_floor_dnum,max_floor_dlevel,wt_gt600_frac,inv_full_msgs,cant_squeeze_msgs,top_repeated_msg_cnt,top_repeated_msg,rew_exp,rew_gold,rew_xp,rew_score,rew_descent,rew_floor,rew_scout,rew_ac,rew_special,rew_gear,rew_disc,rew_surv,rew_soko,rew_death,killer\n");
        for (int i = 0; i < N; i++) {
            char cmsg[96];
            snprintf(cmsg, sizeof(cmsg), "%s", eps[i].top_repeated_msg);
            for (char* p = cmsg; *p; p++) if (*p == '"') *p = '\'';
            fprintf(cf, "%d,%016llx,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%ld,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%d,%s,%d,%d,%.4f,%.4f,%d,%d,%.4f,%d,%d,%d,\"%s\"",
                    eps[i].ep_id, (unsigned long long)eps[i].game_seed, NH_ROLE_SHORT[eps[i].role_idx % 13],
                    eps[i].how_done, eps[i].mastery, eps[i].md.c_explore, eps[i].md.c_ready,
                    eps[i].md.c_dx, eps[i].md.c_armor, eps[i].md.c_branch, eps[i].md.c_deep,
                    eps[i].balrog, eps[i].score, eps[i].max_depth, eps[i].main_max_depth,
                    eps[i].max_xp, eps[i].min_ac, eps[i].floors, eps[i].mines_floors, eps[i].soko_floors,
                    eps[i].special_seen, eps[i].steps, eps[i].turns, eps[i].discoveries, eps[i].enhances,
                    eps[i].weak_at_death, eps[i].killer_mlev, eps[i].ep_return,
                    eps[i].max_same_verb_streak, NH_VERB_NAME[eps[i].max_same_verb % NETHACK_NUM_ACTIONS],
                    eps[i].max_same_action_streak, eps[i].max_stationary_streak, eps[i].zero_turn_frac,
                    eps[i].max_single_floor_frac, eps[i].max_floor_dnum, eps[i].max_floor_dlevel,
                    eps[i].wt_gt600_frac, eps[i].inv_full_msgs, eps[i].cant_squeeze_msgs,
                    eps[i].top_repeated_msg_cnt, cmsg);
            for (int k = 0; k < NH_REW_N; k++) fprintf(cf, ",%.4f", eps[i].rew_comp[k]);
            fprintf(cf, ",\"%s\"\n", eps[i].killer);
        }
        fclose(cf);
    }

    /* Write summary.json */
    snprintf(path, sizeof(path), "%s/summary.json", out_dir);
    FILE* jf = fopen(path, "w");
    if (jf) {
        for (int i = 0; i < N; i++) tmp[i] = eps[i].mastery;
        DistStats dm = compute_dist(tmp, N);
        for (int i = 0; i < N; i++) tmp[i] = eps[i].balrog;
        DistStats db_s = compute_dist(tmp, N);
        for (int i = 0; i < N; i++) tmp[i] = (double)eps[i].score;
        DistStats dsc = compute_dist(tmp, N);
        for (int i = 0; i < N; i++) tmp[i] = (double)eps[i].max_depth;
        DistStats dd = compute_dist(tmp, N);

        fprintf(jf, "{\n");
        fprintf(jf, "  \"model\": "); write_json_escaped(jf, model_path); fprintf(jf, ",\n");
        fprintf(jf, "  \"episodes\": %d,\n", N);
        fprintf(jf, "  \"elapsed_sec\": %.3f,\n", elapsed);
        fprintf(jf, "  \"decisions_per_sec\": %.1f,\n", total_decisions / (elapsed > 1e-6 ? elapsed : 1.0));
        fprintf(jf, "  \"vram_used_mib\": %zu,\n", vram_used_mb);
        fprintf(jf, "  \"mastery\": {\"mean\": %.4f, \"std\": %.4f, \"p50\": %.4f, \"p90\": %.4f, \"p95\": %.4f, \"max\": %.4f},\n",
                dm.mean, dm.sd, dm.p50, dm.p90, dm.p95, dm.maxv);
        fprintf(jf, "  \"balrog\": {\"mean\": %.5f, \"p50\": %.5f, \"p95\": %.5f, \"max\": %.5f},\n",
                db_s.mean, db_s.p50, db_s.p95, db_s.maxv);
        fprintf(jf, "  \"score\": {\"mean\": %.2f, \"p50\": %.2f, \"p95\": %.2f, \"max\": %.2f},\n",
                dsc.mean, dsc.p50, dsc.p95, dsc.maxv);
        fprintf(jf, "  \"max_depth\": {\"mean\": %.3f, \"p50\": %.1f, \"p95\": %.1f, \"max\": %.1f},\n",
                dd.mean, dd.p50, dd.p95, dd.maxv);
        fprintf(jf, "  \"top_killers\": [\n");
        int kj = g_au.n_killers < 15 ? g_au.n_killers : 15;
        for (int i = 0; i < kj; i++) {
            fprintf(jf, "    {\"name\": "); write_json_escaped(jf, g_au.killers[i].name);
            fprintf(jf, ", \"count\": %d, \"pct\": %.2f}%s\n",
                    g_au.killers[i].count, 100.0 * g_au.killers[i].count / Nd, i + 1 < kj ? "," : "");
        }
        fprintf(jf, "  ],\n");
        fprintf(jf, "  \"heroes\": {\n");
        for (int c = 0; c < HERO_CATS; c++) {
            fprintf(jf, "    \"%s\": [", HERO_CAT_NAMES[c]);
            int lim = g_au.top_k < HERO_MAX_K ? g_au.top_k : HERO_MAX_K;
            int first = 1;
            for (int i = 0; i < lim && g_au.heroes[c][i].used; i++) {
                const NhTapeHeader* h = &g_au.heroes[c][i].hdr;
                fprintf(jf, "%s{\"file\": \"heroes/%s_%03d.nhtape\", \"ep_id\": %u, \"seed\": \"%016llx\", \"role\": \"%s\", \"mastery\": %.3f, \"depth\": %d, \"xl\": %d, \"ac\": %d, \"soko\": %d, \"mines\": %d, \"score\": %d}",
                        first ? "" : ", ", HERO_CAT_NAMES[c], i + 1, h->episode_id,
                        (unsigned long long)h->game_seed, NH_ROLE_SHORT[h->role_idx % 13],
                        h->mastery, h->max_depth, h->max_xp, h->min_ac, h->soko_floors, h->mines_floors, h->final_score);
                first = 0;
            }
            fprintf(jf, "]%s\n", c + 1 < HERO_CATS ? "," : "");
        }
        fprintf(jf, "  }\n}\n");
        fclose(jf);
    }

    /* Write Observatory-native report_observatory.json (puffertel report attach) */
    snprintf(path, sizeof(path), "%s/report_observatory.json", out_dir);
    FILE* of = fopen(path, "w");
    if (of) {
        for (int i = 0; i < N; i++) tmp[i] = eps[i].mastery;
        DistStats dm = compute_dist(tmp, N);
        for (int i = 0; i < N; i++) tmp[i] = eps[i].balrog;
        DistStats db_s = compute_dist(tmp, N);
        for (int i = 0; i < N; i++) tmp[i] = (double)eps[i].score;
        DistStats dsc = compute_dist(tmp, N);
        for (int i = 0; i < N; i++) tmp[i] = (double)eps[i].max_depth;
        DistStats dd = compute_dist(tmp, N);
        double dtot = g_au.dead_total > 0 ? (double)g_au.dead_total : 1.0;
        long tot_known_tr = 0, tot_unseen_tr = 0, tot_kr = 0;
        for (int t = 1; t < NH_TRAP_TYPES; t++) {
            tot_known_tr += g_au.traps[t].known_trig;
            tot_unseen_tr += g_au.traps[t].unseen_trig;
            tot_kr += g_au.traps[t].known_run;
        }
        int c_d5 = 0, c_d10 = 0, c_d15 = 0, c_d20 = 0;
        int c_mines = 0, c_mt = 0, c_soko = 0, c_s4 = 0, c_med = 0, c_cas = 0, c_geh = 0;
        for (int i = 0; i < N; i++) {
            if (eps[i].max_depth >= 5) c_d5++;
            if (eps[i].max_depth >= 10) c_d10++;
            if (eps[i].max_depth >= 15) c_d15++;
            if (eps[i].max_depth >= 20) c_d20++;
            if (eps[i].special_seen & 8) c_mines++;
            if (eps[i].special_seen & 64) c_mt++;
            if (eps[i].special_seen & 4) c_soko++;
            if (eps[i].soko_floors >= 4) c_s4++;
            if (eps[i].special_seen & 1) c_med++;
            if (eps[i].special_seen & 2) c_cas++;
            if (eps[i].special_seen & 32) c_geh++;
        }
        fprintf(of, "{\n");
        fprintf(of, "  \"title\": \"NetHack Autopsy (N=%d, pool=0, verb_eps=0)\",\n", N);
        fprintf(of, "  \"summary\": {\n");
        fprintf(of, "    \"Mastery\": \"%.2f (p50 %.1f / p95 %.1f / max %.1f)\",\n", dm.mean, dm.p50, dm.p95, dm.maxv);
        fprintf(of, "    \"BALROG\": \"%.4f (max %.3f)\",\n", db_s.mean, db_s.maxv);
        fprintf(of, "    \"Score\": \"%.0f (p50 %.0f / p95 %.0f / max %.0f)\",\n", dsc.mean, dsc.p50, dsc.p95, dsc.maxv);
        fprintf(of, "    \"Depth\": \"%.2f (p50 %.0f / p95 %.0f / max %.0f)\",\n", dd.mean, dd.p50, dd.p95, dd.maxv);
        fprintf(of, "    \"Known Traps/Ep\": \"%.2f (%.0f%% eps, %ld via RUN)\",\n",
                (double)tot_known_tr / Nd, 100.0 * g_au.eps_with_known_trap / Nd, tot_kr);
        fprintf(of, "    \"Trap Deaths\": \"%.1f%% (Direct %.1f%% + Assist %.1f%%)\",\n",
                100.0 * (g_au.trap_direct_total + g_au.trap_assist_total) / Nd,
                100.0 * g_au.trap_direct_total / Nd, 100.0 * g_au.trap_assist_total / Nd);
        fprintf(of, "    \"Self/Unforced\": \"%.1f%% (%ld/%d)\",\n", 100.0 * g_au.self_kills / Nd, g_au.self_kills, N);
        fprintf(of, "    \"Unused @Death\": \"Heal %.0f%% | Esc %.0f%% | Arm %.0f%% | Pray %.0f%%\"\n",
                100.0 * g_au.dead_heal_known / dtot, 100.0 * g_au.dead_any_escape / dtot,
                100.0 * g_au.dead_better_armor / dtot, 100.0 * g_au.dead_pray_ready / dtot);
        fprintf(of, "  },\n");
        fprintf(of, "  \"bars\": [\n");
        fprintf(of, "    {\"label\": \"Main D5+\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_d5 / Nd, c_d5, N);
        fprintf(of, "    {\"label\": \"Main D10+\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_d10 / Nd, c_d10, N);
        fprintf(of, "    {\"label\": \"Main D15+\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_d15 / Nd, c_d15, N);
        fprintf(of, "    {\"label\": \"Main D20+\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_d20 / Nd, c_d20, N);
        fprintf(of, "    {\"label\": \"Mines\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_mines / Nd, c_mines, N);
        fprintf(of, "    {\"label\": \"Minetown\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_mt / Nd, c_mt, N);
        fprintf(of, "    {\"label\": \"Sokoban\", \"pct\": %.1f, \"detail\": \"%d/%d (4/4: %d)\"},\n", 100.0 * c_soko / Nd, c_soko, N, c_s4);
        fprintf(of, "    {\"label\": \"Medusa\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_med / Nd, c_med, N);
        fprintf(of, "    {\"label\": \"Castle\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_cas / Nd, c_cas, N);
        fprintf(of, "    {\"label\": \"Gehennom\", \"pct\": %.1f, \"detail\": \"%d/%d\"},\n", 100.0 * c_geh / Nd, c_geh, N);
        fprintf(of, "    {\"label\": \"Stepped Known Trap\", \"pct\": %.1f, \"detail\": \"%ld/%d eps (%.2f/ep)\"},\n",
                100.0 * g_au.eps_with_known_trap / Nd, g_au.eps_with_known_trap, N, (double)tot_known_tr / Nd);
        fprintf(of, "    {\"label\": \"Held Unused Better Armor\", \"pct\": %.1f, \"detail\": \"%ld/%ld deaths\"},\n",
                100.0 * g_au.dead_better_armor / dtot, g_au.dead_better_armor, g_au.dead_total);
        fprintf(of, "    {\"label\": \"Held Unused Escape Item\", \"pct\": %.1f, \"detail\": \"%ld/%ld deaths\"},\n",
                100.0 * g_au.dead_any_escape / dtot, g_au.dead_any_escape, g_au.dead_total);
        fprintf(of, "    {\"label\": \"Held Unused Heal Potion\", \"pct\": %.1f, \"detail\": \"%ld/%ld deaths\"}\n",
                100.0 * g_au.dead_heal_known / dtot, g_au.dead_heal_known, g_au.dead_total);
        fprintf(of, "  ],\n");
        fprintf(of, "  \"sections\": [\n");
        /* Section A: Top Attributed Killers */
        char sbuf[8192];
        int off = 0;
        int klim = g_au.n_killers < 20 ? g_au.n_killers : 20;
        for (int i = 0; i < klim && off + 160 < (int)sizeof(sbuf); i++) {
            const KillerAgg* k = &g_au.killers[i];
            double c = (double)k->count;
            char clean_k[96];
            snprintf(clean_k, sizeof(clean_k), "%s", k->name);
            for (char* p = clean_k; *p; p++) {
                if (*p == '"' || *p == '\\') *p = '\'';
            }
            off += snprintf(sbuf + off, sizeof(sbuf) - (size_t)off,
                "%-36.36s %3d (%4.1f%%) | D=%4.1f XL=%4.1f AC=%+5.1f MLev=%4.1f\\n",
                clean_k, k->count, 100.0 * c / Nd,
                k->sum_depth / c, k->sum_xl / c, k->sum_ac / c, k->sum_mlev / c);
        }
        fprintf(of, "    {\"heading\": \"Top 20 Attributed Killers (<Actor> via <Mechanism>)\", \"body\": \"%s\"},\n", sbuf);
        /* Section B: Trap Matrix */
        off = 0;
        off += snprintf(sbuf + off, sizeof(sbuf) - (size_t)off,
            "Unseen=%ld (%.2f/ep) | KNOWN=%ld (%.2f/ep) | Direct=%ld | Assist=%ld | utrap_turns=%.2f/ep\\n",
            tot_unseen_tr, (double)tot_unseen_tr / Nd, tot_known_tr, (double)tot_known_tr / Nd,
            g_au.trap_direct_total, g_au.trap_assist_total, (double)g_au.utrap_turns_total / Nd);
        for (int t = 1; t < NH_TRAP_TYPES && off + 120 < (int)sizeof(sbuf); t++) {
            const TrapAgg* ta = &g_au.traps[t];
            if (ta->unseen_trig + ta->known_trig + ta->direct_deaths + ta->assist_deaths == 0) continue;
            off += snprintf(sbuf + off, sizeof(sbuf) - (size_t)off,
                "%-16s unseen=%4ld known=%4ld (M=%ld R=%ld) dir=%ld ast=%ld\\n",
                NH_TRAP_NAMES[t], ta->unseen_trig, ta->known_trig,
                ta->known_move, ta->known_run, ta->direct_deaths, ta->assist_deaths);
        }
        fprintf(of, "    {\"heading\": \"Trap Interaction Matrix\", \"body\": \"%s\"},\n", sbuf);
        /* Section C: Death Zones */
        off = 0;
        for (int b = 0; b < NUM_DEATH_BUCKETS && off + 140 < (int)sizeof(sbuf); b++) {
            const DeathBucketAgg* d = &g_au.db[b];
            if (d->deaths == 0) continue;
            double dd_b = (double)d->deaths;
            off += snprintf(sbuf + off, sizeof(sbuf) - (size_t)off,
                "%-12s %3d (%4.1f%%) | Comb=%.0f%% Star=%.0f%% AC=%+4.1f MLev=%4.1f Heal=%.0f%% Pray=%.0f%%\\n",
                DEATH_BUCKET_NAMES[b], d->deaths, 100.0 * dd_b / Nd,
                100.0 * d->combat / dd_b, 100.0 * d->starved / dd_b,
                d->sum_ac / dd_b, d->combat_mlev_n > 0 ? d->sum_mlev / d->combat_mlev_n : 0.0,
                100.0 * d->has_heal / dd_b, 100.0 * d->has_prayer / dd_b);
        }
        fprintf(of, "    {\"heading\": \"Deaths by Zone & Branch\", \"body\": \"%s\"},\n", sbuf);
        /* Section D: Reward Component Sums */
        double rw_sum[NH_REW_N] = {0}, rw_pos = 0.0;
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < NH_REW_N; k++) {
                double v = eps[i].rew_comp[k];
                rw_sum[k] += v;
                if (v > 0.0) rw_pos += v;
            }
        }
        off = 0;
        for (int k = 0; k < NH_REW_N && off + 80 < (int)sizeof(sbuf); k++) {
            double m = rw_sum[k] / Nd;
            if (fabs(m) < 1e-6 && (k == 1 || k == 3)) continue;
            off += snprintf(sbuf + off, sizeof(sbuf) - (size_t)off,
                "%-9s %+8.4f (%5.1f%%)\\n", NH_REW_NAMES[k], m,
                rw_pos > 1e-9 ? 100.0 * rw_sum[k] / rw_pos : 0.0);
        }
        fprintf(of, "    {\"heading\": \"Reward Component Sums (Mean/Ep, %%Pos)\", \"body\": \"%s\"},\n", sbuf);
        /* Section E: Severe Outliers */
        off = 0;
        int out_n = 0;
        for (int mi = 0; mi < 8 + NH_REW_N && off + 180 < (int)sizeof(sbuf); mi++) {
            for (int i = 0; i < N; i++) tmp[i] = outlier_metric(&eps[i], mi);
            DistStats ds = compute_dist(tmp, N);
            if (ds.sd < 1e-6 && ds.p50 <= 0.0) continue;
            double thr_sd = ds.mean + 3.0 * ds.sd;
            double thr_p = ds.p50 > 0.0 ? 3.0 * ds.p50 : 1e30;
            int cnt = 0, top = -1;
            double best = -1e30;
            for (int i = 0; i < N; i++) {
                double v = outlier_metric(&eps[i], mi);
                if (v > thr_sd || v > thr_p) {
                    cnt++;
                    if (v > best) { best = v; top = i; }
                }
            }
            if (!cnt || top < 0) continue;
            out_n++;
            char cmsg[32];
            snprintf(cmsg, sizeof(cmsg), "%.28s", eps[top].top_repeated_msg);
            for (char* p = cmsg; *p; p++) if (*p == '"' || *p == '\\') *p = '\'';
            off += snprintf(sbuf + off, sizeof(sbuf) - (size_t)off,
                "%-16s n=%-3d max=%.2f (mean=%.2f p50=%.2f) top=ep%d st=%d zt=%.2f msg='%s'x%d\\n",
                outlier_name(mi), cnt, best, ds.mean, ds.p50, eps[top].ep_id, eps[top].steps,
                eps[top].zero_turn_frac, cmsg, eps[top].top_repeated_msg_cnt);
        }
        if (!out_n) snprintf(sbuf, sizeof(sbuf), "(none)\\n");
        fprintf(of, "    {\"heading\": \"Severe Outliers (> mean+3sd or > 3*p50)\", \"body\": \"%s\"}\n", sbuf);
        fprintf(of, "  ]\n}\n");
        fclose(of);
    }

    free(tmp);
    fprintf(stderr, "Saved report & hero tapes -> %s/{summary.txt,summary.json,report_observatory.json,episodes.csv,heroes/*.nhtape}\n", out_dir);
}

static void write_probe_dump(void) {
    ProbeDump* p = &g_au.probe;
    if (!p->enabled || !p->out_path[0]) return;
    FILE* f = fopen(p->out_path, "wb");
    assert(f != NULL && "Failed to open --dump-probes output path");
    uint32_t hdr[16];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 0x4252504Eu; /* "NPRB" */
    hdr[1] = 1u;
    hdr[2] = (uint32_t)p->count;
    hdr[3] = (uint32_t)p->raw_dim;
    hdr[4] = (uint32_t)p->concat_dim;
    hdr[5] = (uint32_t)p->enc_dim;
    hdr[6] = (uint32_t)p->rnn_dim;
    hdr[7] = (uint32_t)NH_PROBE_NLABELS;
    fwrite(hdr, sizeof(uint32_t), 16, f);
    if (p->count > 0) {
        fwrite(p->ep_ids, sizeof(int32_t), (size_t)p->count, f);
        fwrite(p->turns, sizeof(int32_t), (size_t)p->count, f);
        fwrite(p->raw_obs, 1, (size_t)p->count * (size_t)p->raw_dim, f);
        fwrite(p->enc_concat, sizeof(uint16_t), (size_t)p->count * (size_t)p->concat_dim, f);
        fwrite(p->enc_out, sizeof(uint16_t), (size_t)p->count * (size_t)p->enc_dim, f);
        fwrite(p->rnn_h, sizeof(uint16_t), (size_t)p->count * (size_t)p->rnn_dim, f);
        fwrite(p->labels, sizeof(int32_t), (size_t)p->count * NH_PROBE_NLABELS, f);
    }
    fclose(f);
    fprintf(stderr, "Saved Finlay probe dump -> %s (%d samples, raw=%d concat=%d enc=%d rnn=%d labels=%d)\n",
            p->out_path, p->count, p->raw_dim, p->concat_dim, p->enc_dim, p->rnn_dim, NH_PROBE_NLABELS);
}

static int nh_eval_autopsy_main(int argc, char** argv) {
    const char* model_path = NULL;
    int target_episodes = 256;
    int n_envs = -1;
    int n_bufs = 2;
    int n_threads = omp_get_max_threads();
    uint64_t base_seed = 73;
    int top_k = 3;
    int use_graphs = 1;
    const char* out_dir = "autopsy_out";
    const char* probe_path = NULL;
    int probe_max = 48000;

    /* Load default + nethack configs */
    Ini ini = {};
    puf_ini_load_file(&ini, "config/default.ini");
    puf_ini_load_file(&ini, "config/nethack.ini");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--headless") == 0 || strcmp(argv[i], "--autopsy") == 0) continue;
        else if (strcmp(argv[i], "--episodes") == 0 && i + 1 < argc) target_episodes = atoi(argv[++i]);
        else if (strcmp(argv[i], "--envs") == 0 && i + 1 < argc) n_envs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--buffers") == 0 && i + 1 < argc) n_bufs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) base_seed = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--dump-probes") == 0 && i + 1 < argc) probe_path = argv[++i];
        else if (strcmp(argv[i], "--probe-max") == 0 && i + 1 < argc) probe_max = atoi(argv[++i]);
        else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) puf_ini_load_file(&ini, argv[++i]);
        else if (strcmp(argv[i], "--no-graphs") == 0) use_graphs = 0;
        else if (strncmp(argv[i], "--", 2) == 0 && strchr(argv[i], '=')) {
            char buf[512];
            snprintf(buf, sizeof(buf), "%s", argv[i] + 2);
            char* eq = strchr(buf, '=');
            *eq = '\0';
            puf_ini_put(&ini, buf, eq + 1);
            if (strcmp(buf, "base.eval_episodes") == 0 && atoi(eq + 1) > 0) target_episodes = atoi(eq + 1);
            else if (strcmp(buf, "base.eval_agents") == 0 && atoi(eq + 1) > 0) n_envs = atoi(eq + 1);
            else if (strcmp(buf, "base.seed") == 0) base_seed = strtoull(eq + 1, NULL, 0);
        } else if (argv[i][0] != '-' && !model_path) {
            model_path = argv[i];
            puf_ini_put(&ini, "base.load_model_path", model_path);
        }
    }

    char resolved_model_path[2048];
    if (!model_path || strcmp(model_path, "latest") == 0) {
        model_path = puf_checkpoint_path_key(&ini, "load_model_path",
            resolved_model_path, sizeof(resolved_model_path));
    }

    if (!model_path || !model_path[0]) {
        fprintf(stderr,
            "Usage: %s <model.bin> [options]\n"
            "  --episodes N       Target episodes (default 256)\n"
            "  --envs N           Total concurrent envs (default 64 local / 512 remote)\n"
            "  --buffers B        CUDA double-buffers (default 2)\n"
            "  --threads T        OpenMP CPU workers (default auto nproc)\n"
            "  --seed S           Base seed (default 73)\n"
            "  --top-k K          Hero tapes saved per category (default 3)\n"
            "  --out DIR          Output directory (default autopsy_out)\n"
            "  --dump-probes F    Dump Finlay 40-label probe binary (.nhprobe)\n"
            "  --config FILE      Load experiment .ini overrides\n"
            "  --no-graphs        Disable CUDA graphs\n"
            "  --policy.hidden_size=H --policy.num_layers=L --env.multi_role=1 ...\n",
            argv[0]);
        return 1;
    }

    /* Auto-size concurrent envs cleanly to GPU VRAM & CPU cores */
    size_t v_free = 0, v_tot = 0;
    cudaSetDevice(0);
    cudaMemGetInfo(&v_free, &v_tot);
    if (n_envs <= 0) {
        if (v_tot < 5ULL * 1024 * 1024 * 1024) n_envs = 64;
        else if (n_threads >= 32) n_envs = 512;
        else n_envs = 256;
    }
    if (n_envs > target_episodes) n_envs = target_episodes;
    if (n_bufs < 1) n_bufs = 1;
    if (n_envs < n_bufs) n_bufs = 1;
    n_envs = (n_envs / n_bufs) * n_bufs;
    if (n_envs < 1) { n_envs = 1; n_bufs = 1; }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_envs) n_threads = n_envs;

    /* Force clean evaluation settings */
    puf_ini_put(&ini, "env.pool", "0");
    puf_ini_put(&ini, "env.pool_share", "0.0");
    puf_ini_put(&ini, "base.async", "0");
    puf_ini_put(&ini, "base.reset_every_horizon", "0");
    puf_ini_put(&ini, "train.verb_eps", "0.0");

    /* Serially initialize all static/process-global NetHack plumbing BEFORE spawning workers */
    setenv("PUFFER_HEAD_GATING", "1", 0);
    nethack_want_chars = 0;
    nethack_color_sink = NULL;
    nethack_invstr_sink = NULL;
    nethack_tty_chars_sink = NULL;
    nethack_tty_colors_sink = NULL;
    nethack_tty_cursor_sink = NULL;
    nethack_msg_tap = NULL;
    (void)nethack_vardir_base();
    (void)nethack_rc_path(NETHACK_DEFAULT_OPTIONS);
    char rc_tmp[512];
    (void)nethack_rc_path_opts(rc_tmp, sizeof(rc_tmp),
        "name:Agent,role:random,race:random,gender:random,align:random,"
        NETHACK_OPTIONS_TAIL "!status_updates");
    (void)nethack_rc_path_opts(rc_tmp, sizeof(rc_tmp),
        "name:Agent,role:Val,race:dwa,gender:fem,align:law,"
        NETHACK_OPTIONS_TAIL "!status_updates");
    (void)nethack_zt_mask_on();
    { int nv, na; (void)env_head_consume_map(&nv, &na); }

    /* Initialize global autopsy state */
    memset(&g_au, 0, sizeof(g_au));
    pthread_mutex_init(&g_au.mu, NULL);
    g_au.target_episodes = target_episodes;
    g_au.next_ep_id = 0;
    g_au.completed = 0;
    g_au.base_seed = base_seed;
    g_au.top_k = top_k > HERO_MAX_K ? HERO_MAX_K : top_k;
    g_au.multi_role = (int)puf_ini_get(&ini, "env", "multi_role");
    g_au.role_valkyrie = (int)puf_ini_get(&ini, "env", "role_valkyrie");
    g_au.mask_search20 = (int)puf_ini_get(&ini, "env", "mask_search20");
    g_au.mask_run = (int)puf_ini_get(&ini, "env", "mask_run");
    g_au.eps = (EpRecord*)calloc((size_t)target_episodes, sizeof(EpRecord));
    if (probe_path && probe_path[0]) {
        ProbeDump* p = &g_au.probe;
        p->enabled = 1;
        snprintf(p->out_path, sizeof(p->out_path), "%s", probe_path);
        p->max_samples = probe_max > 0 ? probe_max : 48000;
        p->max_per_ep = (p->max_samples / (target_episodes > 0 ? target_episodes : 1)) * 2 + 64;
        p->raw_dim = OBS_SIZE;
        p->concat_dim = NH_CONCAT;
        p->enc_dim = (int)puf_ini_get(&ini, "policy", "hidden_size");
        p->rnn_dim = p->enc_dim;
        p->ep_ids = (int32_t*)malloc((size_t)p->max_samples * sizeof(int32_t));
        p->turns = (int32_t*)malloc((size_t)p->max_samples * sizeof(int32_t));
        p->raw_obs = (uint8_t*)malloc((size_t)p->max_samples * (size_t)p->raw_dim);
        p->enc_concat = (uint16_t*)malloc((size_t)p->max_samples * (size_t)p->concat_dim * sizeof(uint16_t));
        p->enc_out = (uint16_t*)malloc((size_t)p->max_samples * (size_t)p->enc_dim * sizeof(uint16_t));
        p->rnn_h = (uint16_t*)malloc((size_t)p->max_samples * (size_t)p->rnn_dim * sizeof(uint16_t));
        p->labels = (int32_t*)malloc((size_t)p->max_samples * NH_PROBE_NLABELS * sizeof(int32_t));
        assert(p->ep_ids && p->turns && p->raw_obs && p->enc_concat && p->enc_out && p->rnn_h && p->labels);
    }

    /* Build forward-only low-VRAM GPU inference engine */
    NhInfer inf;
    nh_infer_init(&inf, &ini, model_path, n_envs, n_bufs, use_graphs);
    int B = inf.batch_size;
    int act_n = inf.act_n;

    size_t v_free_after = 0;
    cudaMemGetInfo(&v_free_after, &v_tot);
    size_t vram_used_mb = (v_tot - v_free_after) / (1024 * 1024);
    size_t vram_total_mb = v_tot / (1024 * 1024);
    fprintf(stderr, "[nh_eval_autopsy] Loaded %s | H=%d L=%d | envs=%d bufs=%d(B=%d) threads=%d | VRAM=%zu/%zu MiB\n",
            model_path, inf.hidden_size, inf.num_layers, n_envs, n_bufs, B, n_threads,
            vram_used_mb, vram_total_mb);

    /* Allocate & serially initialize environments + private vardirs */
    Dict* env_kwargs = puf_ini_section(&ini, "env", 0);
    Env* envs = (Env*)calloc((size_t)n_envs, sizeof(Env));
    EnvAudit* audits = (EnvAudit*)calloc((size_t)n_envs, sizeof(EnvAudit));
    unsigned char* obs_pool = (unsigned char*)calloc((size_t)n_envs * OBS_SIZE, 1);
    unsigned char* mask_pool = (unsigned char*)calloc((size_t)n_envs * act_n, 1);
    float* act_pool = (float*)calloc((size_t)n_envs * NUM_ATNS, sizeof(float));
    float* rew_pool = (float*)calloc((size_t)n_envs, sizeof(float));
    float* term_pool = (float*)calloc((size_t)n_envs, sizeof(float));

    for (int e = 0; e < n_envs; e++) {
        envs[e].rng = (unsigned)(base_seed + e);
        envs[e].agents[0].observations = obs_pool + (size_t)e * OBS_SIZE;
        envs[e].agents[0].action_mask  = mask_pool + (size_t)e * act_n;
        envs[e].agents[0].actions      = act_pool + (size_t)e * NUM_ATNS;
        envs[e].agents[0].rewards      = &rew_pool[e];
        envs[e].agents[0].terminals    = &term_pool[e];
        puf_init(&envs[e], env_kwargs);
        assert(envs[e].vardir[0] != '\0' && "Private vardir creation failed");

        audits[e].env_idx = e;
        audits[e].active = 1;
        audits[e].ep_id = g_au.next_ep_id++;
        audits[e].game_seed = nh_splitmix64(base_seed + (uint64_t)audits[e].ep_id);
        audits[e].policy_seed = nh_splitmix64(audits[e].game_seed ^ 0x517cc1b727220a95ULL);
        audits[e].need_reseed = 1;
        envs[e].audit = &audits[e];
        envs[e].audit_skip_reset = 0;
    }

    /* Materialize ALL initial resets in parallel BEFORE first GPU inference (zero dummy actions!) */
    struct timespec t0, tnow;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 2)
    for (int e = 0; e < n_envs; e++) {
        nethack_sync_buffers(&envs[e]);
        envs[e].pending_reset = 0;
        nethack_do_reset(&envs[e]);
    }

    /* Prime GPU pipeline across all buffers */
    for (int bi = 0; bi < n_bufs; bi++) {
        NhInferBuf* buf = &inf.bufs[bi];
        int base = bi * B;
        for (int i = 0; i < B; i++) {
            int e = base + i;
            memcpy(buf->h_obs + (size_t)i * OBS_SIZE, envs[e].agents[0].observations, OBS_SIZE);
            memcpy(buf->h_mask + (size_t)i * act_n, envs[e].agents[0].action_mask, act_n);
            buf->h_terminals[i] = 1.0f; /* zero initial RNN state */
            buf->h_reseed[i] = audits[e].policy_seed;
            audits[e].need_reseed = 0;
        }
        nh_infer_submit(&inf, bi);
    }

    long total_decisions = 0;
    int last_reported = 0;
    double last_log_t = 0.0;

    /* Main pipelined CPU-step / GPU-infer loop */
    int round = 0;
    while (g_au.completed < target_episodes) {
        int bi = round % n_bufs;
        round++;
        NhInferBuf* buf = &inf.bufs[bi];
        int base = bi * B;

        assert(cudaStreamSynchronize(buf->stream) == cudaSuccess);

        int any_active = 0;
        for (int i = 0; i < B; i++) {
            if (audits[base + i].active) { any_active = 1; break; }
        }
        if (!any_active) continue;

        /* Step active games in buffer bi across CPU threads in parallel */
        long round_decs = 0;
        #pragma omp parallel for schedule(dynamic, 2) reduction(+:round_decs)
        for (int i = 0; i < B; i++) {
            int e = base + i;
            if (!audits[e].active) {
                buf->h_terminals[i] = 0.0f;
                buf->h_reseed[i] = 0ULL;
                continue;
            }
            audits[e].finalized_this_step = 0;
            if (g_au.probe.enabled && envs[e].ctx && !envs[e].obs.done
                    && audits[e].probe_ep_samples < g_au.probe.max_per_ep) {
                int lbl[NH_PROBE_NLABELS];
                nle_probe_full(envs[e].ctx, lbl, NH_PROBE_NLABELS);
                int rare = lbl[0] || lbl[2] || lbl[3] || lbl[9] || lbl[12] || lbl[13]
                        || lbl[14] || lbl[15] || lbl[16] || lbl[20] >= 0 || lbl[22]
                        || lbl[23] || lbl[24] || lbl[28] >= 0 || lbl[29] >= 0 || lbl[30]
                        || lbl[32] || lbl[33] || lbl[34] || lbl[36] || lbl[38];
                int keep = rare ? ((audits[e].tape_len % 3) == 0) : ((audits[e].tape_len % 23) == 0);
                if (keep) {
                    int slot = __atomic_fetch_add(&g_au.probe.count, 1, __ATOMIC_RELAXED);
                    if (slot < g_au.probe.max_samples) {
                        ProbeDump* p = &g_au.probe;
                        p->ep_ids[slot] = audits[e].ep_id;
                        p->turns[slot] = (int32_t)envs[e].blstats[NLE_BL_TIME];
                        memcpy(p->raw_obs + (size_t)slot * (size_t)p->raw_dim,
                               buf->h_obs + (size_t)i * OBS_SIZE, (size_t)p->raw_dim);
                        memcpy(p->enc_concat + (size_t)slot * (size_t)p->concat_dim,
                               buf->h_prb_concat + (size_t)i * (size_t)p->concat_dim,
                               (size_t)p->concat_dim * sizeof(uint16_t));
                        memcpy(p->enc_out + (size_t)slot * (size_t)p->enc_dim,
                               buf->h_prb_enc + (size_t)i * (size_t)p->enc_dim,
                               (size_t)p->enc_dim * sizeof(uint16_t));
                        memcpy(p->rnn_h + (size_t)slot * (size_t)p->rnn_dim,
                               buf->h_prb_rnn + (size_t)i * (size_t)p->rnn_dim,
                               (size_t)p->rnn_dim * sizeof(uint16_t));
                        memcpy(p->labels + (size_t)slot * NH_PROBE_NLABELS,
                               lbl, NH_PROBE_NLABELS * sizeof(int32_t));
                        audits[e].probe_ep_samples++;
                    } else {
                        __atomic_store_n(&g_au.probe.count, g_au.probe.max_samples, __ATOMIC_RELAXED);
                    }
                }
            }
            memcpy(envs[e].agents[0].actions, buf->h_actions + (size_t)i * NUM_ATNS,
                   NUM_ATNS * sizeof(float));
            puf_step(&envs[e]);
            round_decs++;

            if (audits[e].active) {
                memcpy(buf->h_obs + (size_t)i * OBS_SIZE, envs[e].agents[0].observations, OBS_SIZE);
                memcpy(buf->h_mask + (size_t)i * act_n, envs[e].agents[0].action_mask, act_n);
                buf->h_terminals[i] = audits[e].finalized_this_step ? 1.0f : 0.0f;
                if (audits[e].need_reseed) {
                    buf->h_reseed[i] = audits[e].policy_seed;
                    audits[e].need_reseed = 0;
                } else {
                    buf->h_reseed[i] = 0ULL;
                }
            } else {
                buf->h_terminals[i] = 0.0f;
                buf->h_reseed[i] = 0ULL;
            }
        }
        total_decisions += round_decs;

        if (g_au.completed < target_episodes) {
            nh_infer_submit(&inf, bi);
        }

        clock_gettime(CLOCK_MONOTONIC, &tnow);
        double el = (tnow.tv_sec - t0.tv_sec) + (tnow.tv_nsec - t0.tv_nsec) * 1e-9;
        if (g_au.completed >= target_episodes || (el - last_log_t >= 2.0 && g_au.completed != last_reported)) {
            fprintf(stderr, "  [%5.1fs] eps=%d/%d | decisions=%ld (%.0f dec/s)\n",
                    el, g_au.completed, target_episodes, total_decisions,
                    total_decisions / (el > 1e-6 ? el : 1.0));
            last_log_t = el;
            last_reported = g_au.completed;
        }
    }

    for (int bi = 0; bi < n_bufs; bi++) cudaStreamSynchronize(inf.bufs[bi].stream);

    clock_gettime(CLOCK_MONOTONIC, &tnow);
    double elapsed = (tnow.tv_sec - t0.tv_sec) + (tnow.tv_nsec - t0.tv_nsec) * 1e-9;

    write_report_and_artifacts(out_dir, model_path, elapsed, total_decisions,
                               n_envs, n_bufs, n_threads, vram_used_mb, vram_total_mb);
    write_probe_dump();

    /* Clean up all envs & tmpfs vardirs */
    for (int e = 0; e < n_envs; e++) {
        puf_close(&envs[e]);
        free(audits[e].tape);
    }
    free(envs);
    free(audits);
    free(obs_pool);
    free(mask_pool);
    free(act_pool);
    free(rew_pool);
    free(term_pool);
    free(g_au.eps);
    return 0;
}

#ifndef NH_AUTOPSY_EMBEDDED
int main(int argc, char** argv) {
    return nh_eval_autopsy_main(argc, argv);
}
#endif
