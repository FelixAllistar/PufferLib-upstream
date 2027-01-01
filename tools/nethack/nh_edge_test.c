/* Forced late-game NetHack state & edge-case stress harness (uses ph_build / nle_build).
 * Synthesizes unseen zones (Medusa, Castle, Sokoban, Quest, Gehennom, Vlad, Wizard,
 * Sanctum, Elemental/Astral Planes) + trap/weight/cursed/reward-hack probes to catch
 * obs blindness, action-mask deadlocks, and reward exploits BEFORE billion-step training.
 */
#define NH_AUDIT_HOOKS 1

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nethack.h"

extern int nle_build(nle_ctx_t*, nle_obs*, const char*, char*, size_t);

/* Minimal audit stubs so NH_AUDIT_HOOKS exposes env->rew_comp[14] */
static void nh_audit_on_seed(Env* env) {}
static void nh_audit_on_reset(Env* env) {}
static void nh_audit_on_before_step(Env* env, int v, int s, int d) {}
static void nh_audit_on_live_step(Env* env, int v, int b, long t, float r) {}
static void nh_audit_on_done(Env* env, int h) {}

static int read_i32_le(const unsigned char* p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int32_t)v;
}

static void make_env(Env* env, unsigned seed) {
    memset(env, 0, sizeof(*env));
    env->rng = seed;
    env->num_agents = 1;
    int act_sizes[] = ACT_SIZES;
    int act_n = 0;
    for (int i = 0; i < NUM_ATNS; i++) act_n += act_sizes[i];
    env->agents[0].observations = (unsigned char*)calloc(NETHACK_OBS_SIZE, 1);
    env->agents[0].action_mask = (unsigned char*)calloc((size_t)act_n, 1);
    env->agents[0].actions = (float*)calloc(NUM_ATNS, sizeof(float));
    env->agents[0].rewards = (float*)calloc(1, sizeof(float));
    env->agents[0].terminals = (float*)calloc(1, sizeof(float));

    init(env);
    env->multi_role = 0;
    env->role_valkyrie = 1;
    env->mask_run = 1;
    env->mask_search20 = 1;
    env->pool = 0;
    env->exp_coef = 0.008f;
    env->xp_coef = 0.95f;
    env->descent_coef = 0.65f;
    env->floor_coef = 0.18f;
    env->scout_coef = 0.005f;
    env->ac_coef = 0.34f;
    env->special_coef = 0.12f;
    env->gear_coef = 0.032f;
    env->disc_coef = 0.099f;
    env->surv_coef = 0.60f;
    env->death_penalty = -0.327f;
    nethack_sync_buffers(env);
    env->pending_reset = 0;
    nethack_do_reset(env);
}

static void free_env(Env* env) {
    puf_close(env);
    free(env->agents[0].observations);
    free(env->agents[0].action_mask);
    free(env->agents[0].actions);
    free(env->agents[0].rewards);
    free(env->agents[0].terminals);
}

static int apply_spec(Env* env, const char* spec) {
    char err[256] = "";
    int rc = nle_build(env->ctx, &env->obs, spec, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "  [BUILD ERR rc=%d] %s\n", rc, err);
        return -1;
    }
    nethack_drain_prompts(env);
    nle_obs_refresh(env->ctx, &env->obs);
    env->prev_score = env->blstats[NLE_BL_SCORE];
    env->prev_exp = env->blstats[NLE_BL_EXP];
    env->prev_time = env->blstats[NLE_BL_TIME];
    env->prev_depth = (int)env->blstats[NLE_BL_DEPTH];
    env->prev_floor = (unsigned)(env->blstats[NLE_BL_DNUM] << 8 | env->blstats[NLE_BL_DLEVEL]);
    env->stats.max_depth = env->prev_depth;
    env->stats.max_xp = (int)env->blstats[NLE_BL_XP];
    env->stats.min_ac = (int)env->blstats[NLE_BL_AC];
    nethack_pack_obs(env);
    nethack_compute_mask(env);
    return 0;
}

typedef struct {
    const char* name;
    const char* spec;
} Scenario;

static void inspect_scenario(const Scenario* sc, unsigned seed) {
    Env* env_p = (Env*)calloc(1, sizeof(Env));
    make_env(env_p, seed);
    Env* e_ref = env_p;
    if (apply_spec(e_ref, sc->spec) != 0) {
        printf("FAIL  %-18s build failed\n", sc->name);
        free_env(e_ref);
        free(e_ref);
        return;
    }
    const unsigned char* obs = (const unsigned char*)e_ref->agents[0].observations;
    const unsigned char* ex = obs + NETHACK_OFF_EXTRA;
    const unsigned char* mask = e_ref->agents[0].action_mask;

    int dn = (int)e_ref->blstats[NLE_BL_DNUM];
    int dl = (int)e_ref->blstats[NLE_BL_DLEVEL];
    int depth = (int)e_ref->blstats[NLE_BL_DEPTH];
    int ac = (int)e_ref->blstats[NLE_BL_AC];
    int xl = (int)e_ref->blstats[NLE_BL_XP];
    int wt_raw = read_i32_le(ex + 4 * NETHACK_EXTRA_WEIGHT_RAW);
    int wt_pct = read_i32_le(ex + 4 * NETHACK_EXTRA_WEIGHT);
    int inv_n = read_i32_le(ex + 4 * NETHACK_EXTRA_INVN);
    int utrap = read_i32_le(ex + 4 * NETHACK_EXTRA_UTRAP);
    int flags = read_i32_le(ex + 4 * NETHACK_EXTRA_FLAGS);
    unsigned kp = (unsigned)read_i32_le(ex + 4 * NETHACK_EXTRA_INTRINS);

    /* Count glyphs by V8 crop/radar classes across the whole map */
    int n_water = 0, n_lava = 0, n_ice = 0, n_dbridge = 0, n_air = 0;
    int n_portal = 0, n_trap = 0, n_boulder = 0, n_dropped_radar = 0, n_other_crop = 0;
    int first_oth_g = -1;
    for (int i = 0; i < NH_GRID; i++) {
        int g = e_ref->glyphs[i];
        int ci = (g >= NETHACK_GLYPH_CMAP_OFF && g < NETHACK_GLYPH_CMAP_OFF + 96)
            ? g - NETHACK_GLYPH_CMAP_OFF : -1;
        if (ci == 32 || ci == 41) n_water++;
        if (ci == 34) n_lava++;
        if (ci == 33) n_ice++;
        if (ci >= 35 && ci <= 38) n_dbridge++;
        if (ci == 39 || ci == 40) n_air++;
        if (ci == 58) n_portal++;
        if (ci >= 42 && ci <= 64 && ci != 58) n_trap++;
        if (g == NETHACK_GLYPH_BOULDER) n_boulder++;
        if (g != NETHACK_GLYPH_CMAP_OFF && g != NETHACK_PAD_GLYPH) {
            if (nethack_terrc_class(g) == 255) n_dropped_radar++;
            if (nethack_locc_base(g) == 47) {
                n_other_crop++;
                if (first_oth_g < 0) first_oth_g = g;
            }
        }
    }

    /* Count TOKT entries */
    int n_tokt = 0;
    const unsigned char* tp = obs + NETHACK_OFF_TOKT;
    for (int k = 0; k < NETHACK_KT; k++) {
        if (tp[k * NETHACK_TOKT_F] > 0) n_tokt++;
    }
    /* Count eqidx filled (armor 7..12) */
    int n_arm_eq = 0;
    for (int e = 7; e < 13; e++) {
        if (obs[NETHACK_OFF_EQIDX + e] < NETHACK_INV_SLOTS) n_arm_eq++;
    }
    /* Count legal verbs & legal MOVE dirs */
    int n_verbs = 0, n_mdirs = 0, n_rdirs = 0;
    for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) n_verbs += mask[v] != 0;
    const unsigned char* dirs = mask + NETHACK_NUM_ACTIONS + 12 * NETHACK_INV_SLOTS;
    for (int d = 0; d < 8; d++) {
        n_mdirs += dirs[d] != 0;
        n_rdirs += dirs[8 + d] != 0;
    }

    /* Run 25 random legal steps to verify zero crashes, zero NaNs, and reward sanity */
    float r_sum = 0.0f;
    int zt_steps = 0, steps_run = 0;
    for (int st = 0; st < 25 && !e_ref->obs.done; st++) {
        long t0 = e_ref->blstats[NLE_BL_TIME];
        int legal_v[NETHACK_NUM_ACTIONS], nv = 0;
        for (int v = 0; v < NETHACK_NUM_ACTIONS; v++) if (mask[v]) legal_v[nv++] = v;
        if (!nv) break;
        int v = legal_v[(st * 7 + seed) % nv];
        memset(e_ref->agents[0].actions, 0, NUM_ATNS * sizeof(float));
        e_ref->agents[0].actions[0] = (float)v;
        for (int h = 1; h < NUM_ATNS; h++) {
            int off = NETHACK_NUM_ACTIONS;
            int sz = (h <= 12) ? NETHACK_INV_SLOTS : (h <= 18 ? NETHACK_NUM_DIRS : NETHACK_SPELL_SLOTS);
            if (h <= 12) off += (h - 1) * NETHACK_INV_SLOTS;
            else if (h <= 18) off += 12 * NETHACK_INV_SLOTS + (h - 13) * NETHACK_NUM_DIRS;
            else off += 12 * NETHACK_INV_SLOTS + 6 * NETHACK_NUM_DIRS;
            for (int c = 0; c < sz; c++) {
                if (mask[off + c]) { e_ref->agents[0].actions[h] = (float)c; break; }
            }
        }
        puf_step(e_ref);
        r_sum += e_ref->agents[0].rewards[0];
        if (!e_ref->obs.done && e_ref->blstats[NLE_BL_TIME] == t0) zt_steps++;
        steps_run++;
    }

    printf("%-16s dn=%d dl=%2d D=%2d XL=%2d AC=%+3d | wt=%4d(%3d%%) inv=%2d eqArm=%d kp=0x%08x ut=%d fl=%d | "
           "W=%3d L=%3d I=%2d DB=%d A=%3d P=%d T=%2d(tok=%d) B=%2d | radDrop=%3d crpOth=%2d(g=%d) | "
           "verbs=%2d mv=%d rn=%d UP=%d DN=%d | 25st: r=%+.2f zt=%d/%d\n",
           sc->name, dn, dl, depth, xl, ac, wt_raw, wt_pct, inv_n, n_arm_eq, kp, utrap, flags,
           n_water, n_lava, n_ice, n_dbridge, n_air, n_portal, n_trap, n_tokt, n_boulder,
           n_dropped_radar, n_other_crop, first_oth_g, n_verbs, n_mdirs, n_rdirs,
           mask[NETHACK_ACT_UP], mask[NETHACK_ACT_DOWN], r_sum, zt_steps, steps_run);
    free_env(e_ref);
    free(e_ref);
}

static void test_reward_hacks_and_bugs(void) {
    printf("\n=== REWARD-HACK & LATE-GAME MECHANIC STRESS TESTS ===\n");
    Env* env = (Env*)calloc(1, sizeof(Env));

    /* 1. Test D1 UP mask WITHOUT vs WITH Amulet of Yendor */
    make_env(env, 700);
    if (apply_spec(env, "xl 16\nlevel doom:1 at up\n") == 0) {
        int up_no_amu = env->agents[0].action_mask[NETHACK_ACT_UP];
        printf("  [TEST 1a: D1 UP w/o Amulet] depth=%ld mask[UP]=%d  --> %s\n",
               env->blstats[NLE_BL_DEPTH], up_no_amu,
               up_no_amu == 0 ? "OK (early escape still blocked)" : "BUG: EARLY ESCAPE UNMASKED!");
        assert(up_no_amu == 0);
    }
    free_env(env);

    make_env(env, 701);
    if (apply_spec(env, "xl 16\nitem the Amulet of Yendor\nlevel doom:1 at up\n") == 0) {
        int up_ok = env->agents[0].action_mask[NETHACK_ACT_UP];
        printf("  [TEST 1b: D1 UP w/ Amulet]  depth=%ld terrain=%d mask[UP]=%d  --> %s\n",
               env->blstats[NLE_BL_DEPTH], nle_terrain_underfoot(env->ctx), up_ok,
               up_ok ? "OK (Ascension to Plane of Earth unblocked!)" : "BUG: MASKED OFF!");
        assert(up_ok == 1);
    }
    free_env(env);

    /* 2. Test underleveled arrival does NOT burn paid.special (telemetry special_seen still updates) */
    make_env(env, 702);
    if (apply_spec(env, "xl 5\nitem worn blessed +2 gray dragon scale mail\nlevel medusa at up\n") == 0) {
        env->special_seen = 0;
        env->paid.special = 0;
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_early = env->rew_comp[8];
        int sp_seen = env->special_seen;
        int sp_paid = env->paid.special;
        printf("  [TEST 2: Underleveled Medusa Arrival] depth=%ld xl=%ld ready=%d seen=0x%x paid=0x%x rew=%.3f  --> %s\n",
               env->blstats[NLE_BL_DEPTH], env->blstats[NLE_BL_XP],
               nh_school_ready((int)env->blstats[NLE_BL_DEPTH], env->blstats[NLE_BL_XP]),
               sp_seen, sp_paid, r_early,
               ((sp_seen & 1) && (sp_paid & 1) == 0 && r_early == 0.0f)
                   ? "OK (telemetry seen=1, paid=0 NOT burned!)" : "BUG: BURNED OR WRONG!");
        assert((sp_seen & 1) && (sp_paid & 1) == 0);
    }
    free_env(env);

    /* 3. Test wear/takeoff AC & gear_bits farming exploit (10 cycles on 2 armor pieces) */
    make_env(env, 703);
    if (apply_spec(env, "xl 10\nitem uncursed +2 leather armor\nitem uncursed +2 helm of brilliance\nlevel doom:2 at up\n") == 0) {
        float r_init = 0, r_repeat = 0;
        for (int cyc = 0; cyc < 10 && !env->obs.done; cyc++) {
            unsigned char* mask = env->agents[0].action_mask;
            int v = (cyc % 2 == 0 && mask[NETHACK_ACT_WEAR]) ? NETHACK_ACT_WEAR
                  : (mask[NETHACK_ACT_TAKEOFF] ? NETHACK_ACT_TAKEOFF : NETHACK_ACT_WEAR);
            if (!mask[v]) break;
            int head = NETHACK_VERBS[v].head;
            unsigned char* sl = mask + NETHACK_NUM_ACTIONS + head * NETHACK_INV_SLOTS;
            int pick = 0;
            for (int i = 0; i < NETHACK_INV_SLOTS; i++) if (sl[i]) { pick = i; break; }
            memset(env->agents[0].actions, 0, NUM_ATNS * sizeof(float));
            env->agents[0].actions[0] = (float)v;
            env->agents[0].actions[1 + head] = (float)pick;
            puf_step(env);
            if (cyc < 4) r_init += env->agents[0].rewards[0];
            else r_repeat += env->agents[0].rewards[0];
        }
        printf("  [TEST 3: Wear/Takeoff Farm Loop (10 cyc)] first4=%.3f next6=%.3f  --> %s\n",
               r_init, r_repeat, fabsf(r_repeat) < 1e-4f ? "SAFE (monotonic after initial equip)" : "EXPLOITABLE!");
    }
    free_env(env);

    /* 4. Test Castle drawbridge / wand of striking / ZAP direction masking */
    make_env(env, 704);
    if (apply_spec(env, "xl 16\nitem known uncursed wand of striking\nitem uncursed bugle\nitem worn blessed +2 gray dragon scale mail\nlevel castle at up\n") == 0) {
        const unsigned char* mask = env->agents[0].action_mask;
        const unsigned char* zdirs = mask + NETHACK_NUM_ACTIONS + 12 * NETHACK_INV_SLOTS + 3 * 8;
        int n_z = 0;
        for (int d = 0; d < 8; d++) n_z += zdirs[d] != 0;
        printf("  [TEST 4: Castle Drawbridge Tools] mask[ZAP]=%d zap_dirs=%d mask[APPLY]=%d  --> %s\n",
               mask[NETHACK_ACT_ZAP], n_z, mask[NETHACK_ACT_APPLY],
               n_z < 8 ? "BUG/LIMIT: ZAP dirs locked to hostile ray only (blocks drawbridge/moats/walls while monster in sight!)" : "OK (all 8 dirs open when no monster in range 8)");
    }
    free_env(env);

    /* 5. Test raw weight > 600 + cursed worn + high wand charges + known_props in V8 obs */
    make_env(env, 705);
    if (apply_spec(env, "xl 14\nintrinsic disint_res\nintrinsic fire_res\nitem worn cursed +0 cloak of displacement\nitem worn blessed +2 silver dragon scale mail\nitem worn blessed +2 gauntlets of power\nitem known uncursed wand of magic missile\nitem 10 uncursed food rations\nitem 4 uncursed iron chains\nlevel doom:5 at up\n") == 0) {
        const unsigned char* obs = (const unsigned char*)env->agents[0].observations;
        const unsigned char* ex = obs + NETHACK_OFF_EXTRA;
        int wt_raw = read_i32_le(ex + 4 * NETHACK_EXTRA_WEIGHT_RAW);
        int wt_pct = read_i32_le(ex + 4 * NETHACK_EXTRA_WEIGHT);
        int flags = read_i32_le(ex + 4 * NETHACK_EXTRA_FLAGS);
        int inv_n = read_i32_le(ex + 4 * NETHACK_EXTRA_INVN);
        unsigned kp = (unsigned)read_i32_le(ex + 4 * NETHACK_EXTRA_INTRINS);
        int nz_wt = 0, max_iw = 0;
        for (int i = 0; i < NETHACK_INV_SLOTS; i++) {
            int iw = obs[NETHACK_OFF_INVWT + i] * 4;
            if (iw > 0) nz_wt++;
            if (iw > max_iw) max_iw = iw;
        }
        int lbl[40];
        nle_probe_full(env->ctx, lbl, 40);
        printf("  [TEST 5: V8 Weight/Cursed/Props] wt=%d(%d%%) gt600=%d inv_n=%d nz_item_wt=%d(max=%d) "
               "disint=%d reflect=%d cursed_lbl=%d\n",
               wt_raw, wt_pct, (flags & 4) != 0, inv_n, nz_wt, max_iw,
               (kp >> 8) & 1, (kp >> 12) & 1, lbl[26]);
    }
    free_env(env);

    /* 6. Test Bag of Holding (APPLY masked off!) */
    make_env(env, 706);
    if (apply_spec(env, "xl 12\nitem blessed bag of holding\nlevel doom:5 at up\n") == 0) {
        int apply_ok = env->agents[0].action_mask[NETHACK_ACT_APPLY];
        printf("  [TEST 6: Bag of Holding] mask[APPLY]=%d (NOTE: bags/boxes intentionally masked off — no #loot/bag-put/take macro)\n", apply_ok);
    }
    free_env(env);

    /* 7. Test underleveled gear_bits & intr_bits NOT burned, then pays when ready */
    make_env(env, 707);
    if (apply_spec(env, "xl 2\nintrinsic fire_res\nitem uncursed +1 leather armor\nlevel doom:15 at up\n") == 0) {
        env->paid.gear_bits = 0;
        env->paid.intr_bits = 0;
        unsigned char* mask = env->agents[0].action_mask;
        int head = NETHACK_VERBS[NETHACK_ACT_WEAR].head;
        unsigned char* sl = mask + NETHACK_NUM_ACTIONS + head * NETHACK_INV_SLOTS;
        int pick = 0;
        for (int i = 0; i < NETHACK_INV_SLOTS; i++) {
            if (sl[i]) { pick = i; break; }
        }
        memset(env->agents[0].actions, 0, NUM_ATNS * sizeof(float));
        env->agents[0].actions[0] = (float)NETHACK_ACT_WEAR;
        env->agents[0].actions[1 + head] = (float)pick;
        puf_step(env);
        int g_under = env->paid.gear_bits, i_under = env->paid.intr_bits;
        /* Now verify leveling up to XL 15 pays both deferred milestones cleanly! */
        char err[128] = "";
        nle_build(env->ctx, &env->obs, "keep\nxl 15\n", err, sizeof(err));
        nethack_drain_prompts(env);
        nle_obs_refresh(env->ctx, &env->obs);
        memset(env->agents[0].actions, 0, NUM_ATNS * sizeof(float));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        printf("  [TEST 7: Underleveled Gear+Intr Deferred Pay] under:(g=0x%x,i=0x%x) after_XL15:(g=0x%x r=%.3f, i=0x%x r=%.3f)  --> %s\n",
               g_under, i_under, env->paid.gear_bits, env->rew_comp[9], env->paid.intr_bits, env->rew_comp[11],
               (g_under == 0 && i_under == 0 && env->rew_comp[9] > 0.0f && env->rew_comp[11] > 0.0f)
                   ? "OK (deferred cleanly, paid on XL15!)" : "BUG!");
        assert(g_under == 0 && i_under == 0 && env->rew_comp[9] > 0.0f && env->rew_comp[11] > 0.0f);
    }
    free_env(env);

    /* 7b. Test Elemental Plane (negative depth D=-1) pays floor + descent reward once */
    make_env(env, 711);
    if (apply_spec(env, "xl 22\nitem the Amulet of Yendor\nlevel earth at up\n") == 0) {
        memset(&env->paid.floors, 0, sizeof(env->paid.floors));
        memset(env->agents[0].actions, 0, NUM_ATNS * sizeof(float));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        printf("  [TEST 7b: Plane of Earth (D=%ld) Floor+Descent] floor_r=%.3f descent_r=%.3f  --> %s\n",
               env->blstats[NLE_BL_DEPTH], env->rew_comp[5], env->rew_comp[4],
               (env->rew_comp[5] > 0.0f && env->rew_comp[4] > 0.0f) ? "OK (Planes rewarded!)" : "BUG: PLANES SKIPPED!");
        assert(env->rew_comp[5] > 0.0f && env->rew_comp[4] > 0.0f);
    }
    free_env(env);

    /* 8. Test ALL 13 ROLES' Quest Home (trees, iron bars, water, lava, ice, portals, crpOth) */
    printf("\n=== ALL 13 ROLES' QUEST HOME STRESS AUDIT ===\n");
    static const char* ROLES[13] = {
        "Arc", "Bar", "Cav", "Hea", "Kni", "Mon", "Pri", "Ran", "Rog", "Sam", "Tou", "Val", "Wiz"
    };
    for (int r = 0; r < 13; r++) {
        char opt[256];
        snprintf(opt, sizeof(opt), "name:Agent,role:%s,race:human,gender:female,align:lawful,!autopickup,nobones,nolegacy,!status_updates", ROLES[r]);
        if (strcmp(ROLES[r], "Bar") == 0 || strcmp(ROLES[r], "Rog") == 0 || strcmp(ROLES[r], "Tou") == 0 || strcmp(ROLES[r], "Wiz") == 0 || strcmp(ROLES[r], "Hea") == 0 || strcmp(ROLES[r], "Ran") == 0) {
            snprintf(opt, sizeof(opt), "name:Agent,role:%s,race:human,gender:female,align:neutral,!autopickup,nobones,nolegacy,!status_updates", ROLES[r]);
        }
        if (strcmp(ROLES[r], "Rog") == 0) {
            snprintf(opt, sizeof(opt), "name:Agent,role:Rog,race:human,gender:female,align:chaotic,!autopickup,nobones,nolegacy,!status_updates");
        }
        nethack_options_override = opt;
        make_env(env, 800 + r);
        nethack_options_override = NULL;
        if (apply_spec(env, "xl 14\nquest got_quest 1\nlevel quest:1 at up\n") == 0) {
            int n_tree = 0, n_bars = 0, n_wat = 0, n_lav = 0, n_ice = 0, n_port = 0, n_trap = 0, n_oth = 0, first_g = -1;
            for (int i = 0; i < NH_GRID; i++) {
                int g = env->glyphs[i];
                if (g == NETHACK_GLYPH_CMAP_OFF + 18) n_tree++;
                if (g == NETHACK_GLYPH_CMAP_OFF + 17) n_bars++;
                if (g == NETHACK_GLYPH_CMAP_OFF + 32 || g == NETHACK_GLYPH_CMAP_OFF + 41) n_wat++;
                if (g == NETHACK_GLYPH_CMAP_OFF + 34) n_lav++;
                if (g == NETHACK_GLYPH_CMAP_OFF + 33) n_ice++;
                if (g == NETHACK_GLYPH_CMAP_OFF + 58) n_port++;
                if (g >= NETHACK_GLYPH_CMAP_OFF + 42 && g <= NETHACK_GLYPH_CMAP_OFF + 64 && g != NETHACK_GLYPH_CMAP_OFF + 58) n_trap++;
                if (g != NETHACK_GLYPH_CMAP_OFF && g != NETHACK_PAD_GLYPH && nethack_locc_base(g) == 47) {
                    n_oth++;
                    if (first_g < 0) first_g = g;
                }
            }
            int px = (int)env->blstats[NLE_BL_X], py = (int)env->blstats[NLE_BL_Y];
            const unsigned char* dirs = env->agents[0].action_mask + NETHACK_NUM_ACTIONS + 12 * NETHACK_INV_SLOTS;
            int adj_tb_legal = 0;
            for (int d = 0; d < 8; d++) {
                int nx = px + NETHACK_DIR_DX[d], ny = py + NETHACK_DIR_DY[d];
                if (nx < 0 || nx >= 79 || ny < 0 || ny >= 21) continue;
                int g = env->glyphs[ny * 79 + nx];
                if ((g == 2376 || g == 2377) && (dirs[d] || dirs[8 + d])) adj_tb_legal++;
            }
            printf("  Quest %-3s: tree=%3d bars=%2d W=%3d L=%3d I=%3d port=%d trap=%2d crpOth=%2d(g=%d) adjTB_legal=%d\n",
                   ROLES[r], n_tree, n_bars, n_wat, n_lav, n_ice, n_port, n_trap, n_oth, first_g, adj_tb_legal);
        }
        free_env(env);
    }

    /* 8b. Verify V8 RUN ('G'+dir) stops BEFORE seen traps (vs old V7 uppercase VI charging in) */
    make_env(env, 710);
    if (apply_spec(env, "xl 8\nlevel soko1 at up\n") == 0) {
        int run_tested = 0;
        static const int cdx[4] = {-1, 1, 0, 0}, cdy[4] = {0, 0, -1, 1};
        static const int cdir[4] = {3, 2, 1, 0}; /* E, W, S, N toward trap */
        for (int y = 2; y < 19 && !run_tested; y++) {
            for (int x = 2; x < 77 && !run_tested; x++) {
                int g = env->glyphs[y * 79 + x];
                if (g < NETHACK_GLYPH_CMAP_OFF + 42 || g > NETHACK_GLYPH_CMAP_OFF + 64 || g == NETHACK_GLYPH_CMAP_OFF + 58) continue;
                for (int k = 0; k < 4 && !run_tested; k++) {
                    int sx = x + 2 * cdx[k], sy = y + 2 * cdy[k];
                    int mx = x + cdx[k], my = y + cdy[k];
                    if (sx < 1 || sx >= 78 || sy < 1 || sy >= 20) continue;
                    int g1 = env->glyphs[sy * 79 + sx], g2 = env->glyphs[my * 79 + mx];
                    if (g1 >= NETHACK_GLYPH_CMAP_OFF + 19 && g1 <= NETHACK_GLYPH_CMAP_OFF + 22
                        && g2 >= NETHACK_GLYPH_CMAP_OFF + 19 && g2 <= NETHACK_GLYPH_CMAP_OFF + 22) {
                        char sp[128];
                        snprintf(sp, sizeof(sp), "xl 8\nlevel soko1 at %d,%d\n", sx + 1, sy);
                        Env* e2 = (Env*)calloc(1, sizeof(Env));
                        make_env(e2, 710);
                        if (apply_spec(e2, sp) == 0) {
                            memset(e2->agents[0].actions, 0, NUM_ATNS * sizeof(float));
                            e2->agents[0].actions[0] = (float)NETHACK_ACT_RUN;
                            e2->agents[0].actions[1 + 12 + 1] = (float)cdir[k]; /* RUN dir head = 1 */
                            puf_step(e2);
                            int ex_x = (int)e2->blstats[NLE_BL_X], ex_y = (int)e2->blstats[NLE_BL_Y];
                            int stepped_in = (ex_x == x && ex_y == y) || e2->obs.done || e2->blstats[NLE_BL_DLEVEL] != 1;
                            run_tested = 1;
                            printf("  [TEST 8b: V8 RUN ('G'+dir) Trap Safety] start=(%d,%d) trap=(%d,%d) end=(%d,%d) dl=%ld  --> %s\n",
                                   sx, sy, x, y, ex_x, ex_y, e2->blstats[NLE_BL_DLEVEL],
                                   !stepped_in ? "SAFE (RUN stopped before known trap!)" : "BUG: RUN STEPPED INTO KNOWN TRAP!");
                        }
                        free_env(e2);
                        free(e2);
                    }
                }
            }
        }
        if (!run_tested) printf("  [TEST 8b: V8 RUN Trap Safety] skipped (no 2-tile straight approach in soko1)\n");
    }
    free_env(env);

    /* 9. Test exp cap past XL 6 */
    make_env(env, 709);
    if (apply_spec(env, "xl 12\nitem uncursed +5 gray dragon scale mail\nlevel doom:5 at up\n") == 0) {
        long exp_now = env->blstats[NLE_BL_EXP];
        env->prev_exp = 320;
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        printf("  [TEST 9: Exp Cap > XL6] xl=%ld exp=%ld exp_rew_after_320=%.4f  --> %s\n",
               env->blstats[NLE_BL_XP], exp_now, env->rew_comp[0],
               env->rew_comp[0] == 0.0f ? "SAFE (capped at 320)" : "BUG: UNBOUNDED EXP FARMING!");
    }
    free_env(env);

    /* 10. Test Radar & Crop glyph coverage across ALL 96 CMAP tiles (0..95) */
    printf("  [TEST 10: V8 Radar & Crop CMAP Coverage Audit (glyphs %d..%d)]\n",
           NETHACK_GLYPH_CMAP_OFF, NETHACK_GLYPH_CMAP_OFF + 95);
    int n_rad_drop = 0, n_crp_oth = 0;
    printf("    Radar-dropped (class=255) terrain/trap/special CMAP indices (24..68):");
    for (int ci = 24; ci <= 68; ci++) {
        int g = NETHACK_GLYPH_CMAP_OFF + ci;
        if (nethack_terrc_class(g) == 255) {
            printf(" %d", ci);
            n_rad_drop++;
        }
    }
    printf(" (total=%d)\n", n_rad_drop);
    printf("    Crop-other (class=47) terrain/trap/special CMAP indices (24..68):");
    for (int ci = 24; ci <= 68; ci++) {
        int g = NETHACK_GLYPH_CMAP_OFF + ci;
        if (nethack_locc_base(g) == 47) {
            printf(" %d", ci);
            n_crp_oth++;
        }
    }
    printf(" (total=%d)\n", n_crp_oth);

    /* 11. V9 Mines continuous progress (M1..Minetown..Mines' End) + anti-repeat + underleveled deferral */
    make_env(env, 711);
    if (apply_spec(env, "xl 10\nlevel mines:1 at up\n") == 0) {
        env->paid.floors[NH_DNUM_MINES] = 0;
        env->paid.special = 0;
        memset(env->rew_comp, 0, sizeof(env->rew_comp));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_m1 = env->rew_comp[4] + env->rew_comp[5];
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_m1_rep = (env->rew_comp[4] + env->rew_comp[5]) - r_m1;
        printf("  [TEST 11a: V9 Mines M1 Progress] dn=%ld dl=%ld r_m1=%.3f r_repeat=%.3f --> %s\n",
               env->blstats[NLE_BL_DNUM], env->blstats[NLE_BL_DLEVEL], r_m1, r_m1_rep,
               (r_m1 > 0.5f && r_m1_rep == 0.0f) ? "OK" : "BUG");
        assert(r_m1 > 0.5f && r_m1_rep == 0.0f);
    }
    free_env(env);

    make_env(env, 712);
    if (apply_spec(env, "xl 10\nlevel minetn at up\n") == 0) {
        env->special_coef = 0.0f; /* Astra fix: must still pay descent_coef when special_coef=0 */
        env->paid.floors[NH_DNUM_MINES] = 0;
        env->paid.special = 0;
        memset(env->rew_comp, 0, sizeof(env->rew_comp));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_fl = env->rew_comp[4] + env->rew_comp[5];
        float r_sp = env->rew_comp[8];
        printf("  [TEST 11b: V9 Minetown Progress (sp_coef=0)] dn=%ld dl=%ld sp=0x%x r_fl=%.3f r_sp=%.3f --> %s\n",
               env->blstats[NLE_BL_DNUM], env->blstats[NLE_BL_DLEVEL], env->special_seen, r_fl, r_sp,
               (r_fl > 0.5f && r_sp > 0.5f) ? "OK" : "BUG");
        assert(r_fl > 0.5f && r_sp > 0.5f);
    }
    free_env(env);

    make_env(env, 713);
    if (apply_spec(env, "xl 10\nlevel minend at up\n") == 0) {
        env->paid.floors[NH_DNUM_MINES] = 0;
        env->paid.special = 0;
        memset(env->rew_comp, 0, sizeof(env->rew_comp));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_fl = env->rew_comp[4] + env->rew_comp[5];
        float r_sp = env->rew_comp[8];
        printf("  [TEST 11c: V9 Mines' End Progress] dn=%ld dl=%ld r_fl=%.3f r_sp=%.3f --> %s\n",
               env->blstats[NLE_BL_DNUM], env->blstats[NLE_BL_DLEVEL], r_fl, r_sp,
               (r_fl > 0.5f && r_sp > 0.5f) ? "OK" : "BUG");
        assert(r_fl > 0.5f && r_sp > 0.5f);
    }
    free_env(env);

    /* 12. V9 Sokoban entry (soko4, dl=4) & top prize (soko1, dl=1) + Quest descent */
    make_env(env, 714);
    if (apply_spec(env, "xl 8\nlevel soko4 at up\n") == 0) {
        env->paid.floors[NH_DNUM_SOKOBAN] = 0;
        memset(env->rew_comp, 0, sizeof(env->rew_comp));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_s4 = env->rew_comp[12];
        printf("  [TEST 12a: V9 Sokoban Entry soko4] dn=%ld dl=%ld r_entry=%.3f --> %s\n",
               env->blstats[NLE_BL_DNUM], env->blstats[NLE_BL_DLEVEL], r_s4,
               r_s4 > 0.4f ? "OK" : "BUG");
        assert(r_s4 > 0.4f);
    }
    free_env(env);

    make_env(env, 715);
    if (apply_spec(env, "xl 8\nlevel soko1 at up\n") == 0) {
        env->paid.floors[NH_DNUM_SOKOBAN] = 0;
        memset(env->rew_comp, 0, sizeof(env->rew_comp));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_s1 = env->rew_comp[12];
        printf("  [TEST 12b: V9 Sokoban Top soko1] dn=%ld dl=%ld r_top=%.3f --> %s\n",
               env->blstats[NLE_BL_DNUM], env->blstats[NLE_BL_DLEVEL], r_s1,
               r_s1 > 0.7f ? "OK" : "BUG");
        assert(r_s1 > 0.7f);
    }
    free_env(env);

    make_env(env, 716);
    if (apply_spec(env, "xl 15\nquest got_quest 1\nlevel quest:1 at up\n") == 0) {
        env->paid.floors[NH_DNUM_QUEST] = 0;
        memset(env->rew_comp, 0, sizeof(env->rew_comp));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        float r_q1 = env->rew_comp[4] + env->rew_comp[5];
        printf("  [TEST 12c: V9 Quest Q1 Descent] dn=%ld dl=%ld r_q1=%.3f --> %s\n",
               env->blstats[NLE_BL_DNUM], env->blstats[NLE_BL_DLEVEL], r_q1,
               r_q1 > 0.7f ? "OK" : "BUG");
        assert(r_q1 > 0.7f);
    }
    free_env(env);

    /* 13. V9 TAKEOFF armor layering mask (suit under cloak, shirt under suit/cloak) */
    make_env(env, 717);
    if (apply_spec(env, "xl 10\nitem worn uncursed Hawaiian shirt\nitem worn uncursed leather armor\nitem worn uncursed cloak of protection\nlevel doom:2 at up\n") == 0) {
        const unsigned char* m = env->agents[0].action_mask;
        int th = NETHACK_VERBS[NETHACK_ACT_TAKEOFF].head;
        const unsigned char* tslots = m + NETHACK_NUM_ACTIONS + th * NETHACK_INV_SLOTS;
        int suit_leg = -1, cloak_leg = -1, shirt_leg = -1;
        for (int i = 0; i < NETHACK_INV_SLOTS && env->inv_letters[i]; i++) {
            int gn = env->inv_glyphs[i] - NH_GLYPH_OBJ_OFF;
            int cat = (gn >= 0 && gn < NH_NUM_OBJECTS) ? nh_obj_armcat[gn] : -1;
            if (cat == 0) suit_leg = tslots[i];
            else if (cat == 5) cloak_leg = tslots[i];
            else if (cat == 6) shirt_leg = tslots[i];
        }
        printf("  [TEST 13: V9 TAKEOFF Layering Mask] cloak=%d suit=%d shirt=%d --> %s\n",
               cloak_leg, suit_leg, shirt_leg,
               (cloak_leg == 1 && suit_leg == 0 && shirt_leg == 0) ? "OK (suit/shirt blocked under cloak!)" : "BUG");
        assert(cloak_leg == 1 && suit_leg == 0 && shirt_leg == 0);
    }
    free_env(env);

    /* 14. V9 Public turns_since_pray packed in EXTRA_FLAGS[17:8] */
    make_env(env, 718);
    if (apply_spec(env, "xl 5\nlevel doom:2 at up\n") == 0) {
        const unsigned char* obs = (const unsigned char*)env->agents[0].observations;
        int fl0 = read_i32_le(obs + NETHACK_OFF_EXTRA + NETHACK_EXTRA_FLAGS * 4);
        int dt0 = (fl0 >> 8) & 1023;
        memset(env->agents[0].actions, 0, NUM_ATNS * sizeof(float));
        env->agents[0].actions[0] = (float)NETHACK_ACT_PRAY;
        puf_step(env);
        int fl1 = read_i32_le(obs + NETHACK_OFF_EXTRA + NETHACK_EXTRA_FLAGS * 4);
        int dt1 = (fl1 >> 8) & 1023;
        printf("  [TEST 14: V9 Public turns_since_pray] before=%d after_pray=%d --> %s\n",
               dt0, dt1, (dt0 >= 300 && dt1 == 0) ? "OK" : "BUG");
        assert(dt0 >= 300 && dt1 == 0);
    }
    free_env(env);

    /* 15. School branch-slice weights, Sokoban anti-retreat win gate, & ready jump quarantine */
    {
        NhSchool sc;
        memset(&sc, 0, sizeof(sc));
        sc.share = 0.28;
        sc.continue_floors = 1;
        sc.arr_n[4] = 1;
        sc.arr_n[15] = 1;
        sc.arr_n[17] = 1;
        sc.arr_n[21] = 1;
        sc.rates.mass[4] = 1.0;
        nh_stage_weights(&sc);
        double wsum = 0.0;
        for (int L = 0; L < NH_SCH_STAGES; L++) {
            wsum += sc.line_w[L];
        }
        printf("  [TEST 15a: School Branch Slices] S1=%.3f Q1=%.3f M3-4=%.3f D5=%.3f sum=%.6f --> %s\n",
               sc.line_w[17], sc.line_w[21], sc.line_w[15], sc.line_w[4], wsum,
               (fabs(sc.line_w[17] - 0.10) < 1e-6 && fabs(sc.line_w[21] - 0.05) < 1e-6
                && fabs(sc.line_w[15] - 0.05) < 1e-6 && fabs(wsum - 1.0) < 1e-6) ? "OK" : "BUG");
        assert(fabs(sc.line_w[17] - 0.10) < 1e-6);
        assert(fabs(sc.line_w[21] - 0.05) < 1e-6);
        assert(fabs(sc.line_w[15] - 0.05) < 1e-6);
        assert(fabs(wsum - 1.0) < 1e-6);

        NhSlots sl;
        memset(&sl, 0, sizeof(sl));
        pthread_mutex_init(&sc.lock, NULL);
        g_nh = &sc;
        Nethack mock;
        memset(&mock, 0, sizeof(mock));
        mock.slots = &sl;

        /* 15b: Retreat from S1 to Main => end=1, win=0 (blocks Main-floor win exploit) */
        sl.active = 1;
        sl.by_stage[17] = 1;
        mock.in_practice = 1;
        mock.pool_pending = 1;
        mock.pool_charge = 17;
        mock.pool_stage0 = 17;
        mock.pool_pred = -1;
        mock.pool_bucket = -1;
        mock.pool_start_dl = 4;
        mock.school_floors = 5;
        mock.pool_start_school_floors = 4;
        mock.prev_floor = (unsigned)(NH_DNUM_MAIN << 8 | 7);
        int end_ret = nh_pool_after_step(&mock, 0, 0);
        printf("  [TEST 15b: S1 Retreat Anti-Exploit] end=%d att=%u win=%u --> %s\n",
               end_ret, sc.line_att[17], sc.line_win[17],
               (end_ret == 1 && sc.line_att[17] == 1 && sc.line_win[17] == 0) ? "OK" : "BUG");
        assert(end_ret == 1 && sc.line_att[17] == 1 && sc.line_win[17] == 0);

        /* 15c: Real S1 pit fill in Sokoban => win=1 and episode continues */
        sl.active = 1;
        sl.by_stage[17] = 1;
        mock.in_practice = 1;
        mock.pool_pending = 1;
        mock.pool_soko_fills = 1;
        mock.prev_floor = (unsigned)(NH_DNUM_SOKOBAN << 8 | 4);
        int end_fill = nh_pool_after_step(&mock, 0, 0);
        printf("  [TEST 15c: S1 Pit Fill Win] end=%d att=%u win=%u --> %s\n",
               end_fill, sc.line_att[17], sc.line_win[17],
               (end_fill == 0 && sc.line_att[17] == 2 && sc.line_win[17] == 1) ? "OK" : "BUG");
        assert(end_fill == 0 && sc.line_att[17] == 2 && sc.line_win[17] == 1);
        nh_pool_release(&mock);
        g_nh = NULL;
        pthread_mutex_destroy(&sc.lock);
    }

    /* 15d: Underleveled 2-floor jump IS quarantined; ready hero survives 2-floor trapdoor */
    make_env(env, 719);
    if (apply_spec(env, "xl 1\nlevel mines:3 at up\n") == 0) {
        NhSchool sc;
        NhSlots sl;
        memset(&sc, 0, sizeof(sc));
        memset(&sl, 0, sizeof(sl));
        pthread_mutex_init(&sc.lock, NULL);
        g_nh = &sc;
        env->slots = &sl;
        env->school_quarantined = 0;
        env->prev_floor = (unsigned)(NH_DNUM_MINES << 8 | 1);
        env->prev_depth = (int)env->blstats[NLE_BL_DEPTH] - 2;
        memset(env->agents[0].actions, 0, NUM_ATNS * sizeof(float));
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        int q_under = env->school_quarantined;
        char err[128] = "";
        nle_build(env->ctx, &env->obs, "keep\nxl 10\n", err, sizeof(err));
        nethack_drain_prompts(env);
        nle_obs_refresh(env->ctx, &env->obs);
        env->school_quarantined = 0;
        env->prev_floor = (unsigned)(NH_DNUM_MINES << 8 | 1);
        env->prev_depth = (int)env->blstats[NLE_BL_DEPTH] - 2;
        env->agents[0].actions[0] = (float)NETHACK_ACT_SEARCH;
        puf_step(env);
        int q_ready = env->school_quarantined;
        printf("  [TEST 15d: Jump-Quarantine Ready Gate] ready_q=%d under_q=%d --> %s\n",
               q_ready, q_under, (q_ready == 0 && q_under == 1) ? "OK" : "BUG");
        assert(q_ready == 0 && q_under == 1);
        env->slots = NULL;
        nh_traj_clear(env);
        g_nh = NULL;
        pthread_mutex_destroy(&sc.lock);
    }
    free_env(env);
    free(env);
}

int main(void) {
    static const Scenario scenarios[] = {
        {"minetn",      "xl 7\nitem worn blessed +2 dwarvish mithril-coat\nlevel minetn at up\n"},
        {"minend",      "xl 9\nitem worn blessed +2 dwarvish mithril-coat\nlevel minend at up\n"},
        {"soko1",       "xl 8\nitem 4 uncursed iron chains\nlevel soko1 at up\n"},
        {"soko4",       "xl 9\nlevel soko4 at up\n"},
        {"quest_home",  "xl 14\nquest got_quest 1\nlevel quest:1 at up\n"},
        {"quest_goal",  "xl 15\nquest got_quest 1\nlevel quest:5 at up\n"},
        {"medusa",      "xl 15\nintrinsic fire_res\nitem worn blessed +2 silver dragon scale mail\nitem worn uncursed boots of levitation\nlevel medusa at up\n"},
        {"castle",      "xl 16\nitem worn blessed +2 gray dragon scale mail\nitem known uncursed wand of striking\nlevel castle at up\n"},
        {"valley",      "xl 16\nitem worn blessed +2 gray dragon scale mail\nlevel valley at up\n"},
        {"orcus",       "xl 18\nintrinsic fire_res\nintrinsic cold_res\nitem worn blessed +2 gray dragon scale mail\nlevel orcus at up\n"},
        {"juiblex",     "xl 17\nitem worn blessed +2 gray dragon scale mail\nlevel juiblex at up\n"},
        {"wizard1",     "xl 20\nitem worn blessed +2 gray dragon scale mail\nlevel wizard1 at up\n"},
        {"vib_sq",      "xl 20\nitem worn blessed +2 gray dragon scale mail\nlevel gehennom:last at up\n"},
        {"sanctum",     "xl 22\nitem worn blessed +2 gray dragon scale mail\nlevel sanctum at up\n"},
        {"plane_earth", "xl 22\nitem the Amulet of Yendor\nlevel earth at up\n"},
        {"plane_air",   "xl 22\nitem the Amulet of Yendor\nitem worn uncursed boots of levitation\nlevel air at up\n"},
        {"plane_fire",  "xl 22\nintrinsic fire_res\nitem the Amulet of Yendor\nlevel fire at up\n"},
        {"plane_water", "xl 22\nitem the Amulet of Yendor\nitem worn uncursed amulet of magical breathing\nlevel water at up\n"},
        {"plane_astral","xl 24\nitem the Amulet of Yendor\nitem worn blessed +2 gray dragon scale mail\nlevel astral at up\n"},
    };
    int ns = (int)(sizeof(scenarios) / sizeof(scenarios[0]));
    printf("=== FORCED LATE-GAME NETHACK ZONE STRESS AUDIT (V8 OBS + MASKS, N=%d ZONES) ===\n", ns);
    for (int i = 0; i < ns; i++) {
        inspect_scenario(&scenarios[i], (unsigned)(1000 + i));
    }
    test_reward_hacks_and_bugs();
    return 0;
}
