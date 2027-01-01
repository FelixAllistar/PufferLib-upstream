/* DawnLike Option B (Carved Oak Wood & Aged Parchment Grimoire) NetHack Renderer.
 * 1920x1080 @ 30fps, 3x (48x48) DawnLike sprites, smooth 2D hero camera,
 * baked Kenney CC0 oak/parchment backdrop + proportional pixel-gothic/RPG fonts,
 * dynamic slow-mo pacing, parchment Achievement scroll toasts, and frame-exact
 * audio event export (--events-out) for CC0 RPG SFX & dungeon ambience mixing.
 */
#include <assert.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nh_tape_fmt.h"

#define W 1920
#define H 1080
#define FPS 30
#define TS 48
#define VP_X 20
#define VP_Y 92
#define VP_W 1400
#define VP_H 738
#define VIS_COLS 29
#define VIS_ROWS 15
#define MAP_OX (VP_X + (VP_W - VIS_COLS * TS) / 2)
#define MAP_OY (VP_Y + (VP_H - VIS_ROWS * TS) / 2)

#define DLNK_MAGIC 0x4B4E4C44u
#define DLNK_VER 1u
#define UI_MAGIC 0x42495544u
#define UI_VER 1u
#define UI_TOAST_W 560
#define UI_TOAST_H 82
#define UI_CARD_W 1060
#define UI_CARD_H 560
#define UI_NFONTS 6

#define NH_NUMMONS 381
#define NH_NUMOBJS 453
#define NH_NCMAP 96
#define NH_G_PET 381
#define NH_G_INVIS 762
#define NH_G_DETECT 763
#define NH_G_BODY 1144
#define NH_G_RIDDEN 1525
#define NH_G_OBJ 1906
#define NH_G_CMAP 2359
#define NH_G_EXPLODE 2455
#define NH_G_ZAP 2518
#define NH_G_STATUE 5595

typedef struct { uint8_t r, g, b; } RGB;

RGB rgb(uint8_t r, uint8_t g, uint8_t b) {
    RGB c = {.r = r, .g = g, .b = b};
    return c;
}

#define COL_VOID rgb(15, 14, 13)
#define COL_INK rgb(36, 26, 17)
#define COL_INK_MID rgb(66, 52, 38)
#define COL_INK_MUTE rgb(78, 62, 46)
#define COL_INK_RED rgb(146, 42, 38)
#define COL_INK_ACH rgb(118, 72, 26)
#define COL_BONE rgb(238, 229, 211)
#define COL_BONE_MUTE rgb(188, 174, 152)
#define COL_OAK_SHAD rgb(28, 20, 14)

enum {
    F_GOTHIC = 0,
    F_HEAD,
    F_BIG,
    F_SUB,
    F_TINY,
    F_LOG
};

typedef struct __attribute__((packed)) {
    int16_t adv, ox, oy;
    uint16_t gw, gh;
    uint32_t off;
} UiGlyph;
_Static_assert(sizeof(UiGlyph) == 14, "UiGlyph packed size");

typedef struct {
    uint32_t cell_h;
    uint32_t blob_len;
    UiGlyph g[95];
    uint8_t* blob;
} UiFont;

typedef struct {
    uint8_t* backdrop;
    uint8_t* toast_card;
    uint8_t* autopsy_card;
    uint8_t* icons32;
    uint8_t* stat16;
    uint8_t* decor48;
    uint8_t* pet_heart;
    UiFont fonts[UI_NFONTS];
} UiPack;

typedef struct {
    uint32_t n_tiles;
    uint16_t hero_role[13][2];
    uint16_t mon[NH_NUMMONS][2];
    uint16_t obj[NH_NUMOBJS][2];
    uint16_t corpse[16][2];
    uint16_t cmap[NH_NCMAP][2];
    uint16_t explode[7][2];
    uint16_t wall_theme[6][16];
    uint16_t floor_theme[6][4];
    uint16_t water_tile[2];
    uint16_t lava_tile[2];
    uint16_t invis_tile[2];
    char mon_names[NH_NUMMONS][32];
    uint8_t* pixels;
} DawnLikeAtlas;

uint8_t g_fb[W * H * 3];
DawnLikeAtlas g_dl;
UiPack g_ui;
float g_cam_x = -1.0f, g_cam_y = -1.0f;
int g_cam_dnum = -1, g_cam_dlevel = -1;
int g_poly_mon = -1;
char g_poly_label[40];

void load_dawnlike(const char* path) {
    FILE* f = fopen(path, "rb");
    assert(f && "Cannot open dawnlike_nh.bin");
    uint32_t hdr[3];
    assert(fread(hdr, 4, 3, f) == 3 && hdr[0] == DLNK_MAGIC && hdr[1] == DLNK_VER);
    g_dl.n_tiles = hdr[2];
    assert(fread(g_dl.hero_role, sizeof(g_dl.hero_role), 1, f) == 1);
    assert(fread(g_dl.mon, sizeof(g_dl.mon), 1, f) == 1);
    assert(fread(g_dl.obj, sizeof(g_dl.obj), 1, f) == 1);
    assert(fread(g_dl.corpse, sizeof(g_dl.corpse), 1, f) == 1);
    assert(fread(g_dl.cmap, sizeof(g_dl.cmap), 1, f) == 1);
    assert(fread(g_dl.explode, sizeof(g_dl.explode), 1, f) == 1);
    assert(fread(g_dl.wall_theme, sizeof(g_dl.wall_theme), 1, f) == 1);
    assert(fread(g_dl.floor_theme, sizeof(g_dl.floor_theme), 1, f) == 1);
    assert(fread(g_dl.water_tile, sizeof(g_dl.water_tile), 1, f) == 1);
    assert(fread(g_dl.lava_tile, sizeof(g_dl.lava_tile), 1, f) == 1);
    assert(fread(g_dl.invis_tile, sizeof(g_dl.invis_tile), 1, f) == 1);
    assert(fread(g_dl.mon_names, sizeof(g_dl.mon_names), 1, f) == 1);
    size_t nb = (size_t)g_dl.n_tiles * 1024u;
    g_dl.pixels = (uint8_t*)malloc(nb);
    assert(g_dl.pixels && fread(g_dl.pixels, 1, nb, f) == nb);
    fclose(f);
}

void load_ui_pack(const char* path) {
    FILE* f = fopen(path, "rb");
    assert(f && "Cannot open dawnlike_ui_b.bin");
    uint32_t h[9];
    assert(fread(h, 4, 9, f) == 9 && h[0] == UI_MAGIC && h[1] == UI_VER);
    assert(h[2] == W && h[3] == H && h[4] == UI_TOAST_W && h[5] == UI_TOAST_H);
    assert(h[6] == UI_CARD_W && h[7] == UI_CARD_H && h[8] == UI_NFONTS);
    size_t nb_bg = (size_t)W * H * 3;
    size_t nb_t = (size_t)UI_TOAST_W * UI_TOAST_H * 3;
    size_t nb_c = (size_t)UI_CARD_W * UI_CARD_H * 3;
    g_ui.backdrop = (uint8_t*)malloc(nb_bg);
    g_ui.toast_card = (uint8_t*)malloc(nb_t);
    g_ui.autopsy_card = (uint8_t*)malloc(nb_c);
    g_ui.icons32 = (uint8_t*)malloc(23u * 32u * 32u * 4u);
    g_ui.stat16 = (uint8_t*)malloc(4u * 16u * 16u * 4u);
    g_ui.decor48 = (uint8_t*)malloc(4u * 48u * 48u * 4u);
    g_ui.pet_heart = (uint8_t*)malloc(16u * 16u * 4u);
    assert(fread(g_ui.backdrop, 1, nb_bg, f) == nb_bg);
    assert(fread(g_ui.toast_card, 1, nb_t, f) == nb_t);
    assert(fread(g_ui.autopsy_card, 1, nb_c, f) == nb_c);
    assert(fread(g_ui.icons32, 1, 23u * 32u * 32u * 4u, f) == 23u * 32u * 32u * 4u);
    assert(fread(g_ui.stat16, 1, 4u * 16u * 16u * 4u, f) == 4u * 16u * 16u * 4u);
    assert(fread(g_ui.decor48, 1, 4u * 48u * 48u * 4u, f) == 4u * 48u * 48u * 4u);
    assert(fread(g_ui.pet_heart, 1, 16u * 16u * 4u, f) == 16u * 16u * 4u);
    for (int i = 0; i < UI_NFONTS; i++) {
        UiFont* fn = &g_ui.fonts[i];
        assert(fread(&fn->cell_h, 4, 1, f) == 1);
        assert(fread(&fn->blob_len, 4, 1, f) == 1);
        assert(fread(fn->g, sizeof(UiGlyph), 95, f) == 95);
        fn->blob = (uint8_t*)malloc(fn->blob_len ? fn->blob_len : 1);
        if (fn->blob_len) {
            assert(fread(fn->blob, 1, fn->blob_len, f) == fn->blob_len);
        }
    }
    fclose(f);
}

void fill_rect(int x, int y, int w, int h, RGB c) {
    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int x1 = x + w > W ? W : x + w;
    int y1 = y + h > H ? H : y + h;
    for (int yy = y0; yy < y1; yy++) {
        uint8_t* p = g_fb + ((size_t)yy * W + x0) * 3;
        for (int xx = x0; xx < x1; xx++) {
            p[0] = c.r;
            p[1] = c.g;
            p[2] = c.b;
            p += 3;
        }
    }
}

void fill_rect_alpha(int x, int y, int w, int h, RGB c, int alpha) {
    if (alpha <= 0) {
        return;
    }
    if (alpha >= 255) {
        fill_rect(x, y, w, h, c);
        return;
    }
    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int x1 = x + w > W ? W : x + w;
    int y1 = y + h > H ? H : y + h;
    int inv = 255 - alpha;
    for (int yy = y0; yy < y1; yy++) {
        uint8_t* p = g_fb + ((size_t)yy * W + x0) * 3;
        for (int xx = x0; xx < x1; xx++) {
            p[0] = (uint8_t)((p[0] * inv + c.r * alpha) >> 8);
            p[1] = (uint8_t)((p[1] * inv + c.g * alpha) >> 8);
            p[2] = (uint8_t)((p[2] * inv + c.b * alpha) >> 8);
            p += 3;
        }
    }
}

void stroke_rect(int x, int y, int w, int h, int t, RGB c) {
    fill_rect(x, y, w, t, c);
    fill_rect(x, y + h - t, w, t, c);
    fill_rect(x, y, t, h, c);
    fill_rect(x + w - t, y, t, h, c);
}

void blit_rgb_alpha(int dx, int dy, const uint8_t* src, int sw, int sh, int alpha) {
    if (alpha <= 0) {
        return;
    }
    int inv = 255 - alpha;
    for (int sy = 0; sy < sh; sy++) {
        int py = dy + sy;
        if ((unsigned)py >= (unsigned)H) {
            continue;
        }
        const uint8_t* sr = src + (size_t)sy * sw * 3;
        uint8_t* dr = g_fb + (size_t)py * W * 3;
        for (int sx = 0; sx < sw; sx++) {
            int px = dx + sx;
            if ((unsigned)px >= (unsigned)W) {
                continue;
            }
            uint8_t* p = dr + px * 3;
            const uint8_t* q = sr + sx * 3;
            if (alpha >= 255) {
                p[0] = q[0];
                p[1] = q[1];
                p[2] = q[2];
            } else {
                p[0] = (uint8_t)((p[0] * inv + q[0] * alpha) >> 8);
                p[1] = (uint8_t)((p[1] * inv + q[1] * alpha) >> 8);
                p[2] = (uint8_t)((p[2] * inv + q[2] * alpha) >> 8);
            }
        }
    }
}

void blit_rgba_clip(int dx, int dy, const uint8_t* src, int sw, int sh,
        int vx0, int vy0, int vx1, int vy1, int alpha_mul) {
    if (alpha_mul <= 0) {
        return;
    }
    for (int sy = 0; sy < sh; sy++) {
        int py = dy + sy;
        if (py < vy0 || py >= vy1) {
            continue;
        }
        const uint8_t* sr = src + (size_t)sy * sw * 4;
        uint8_t* dr = g_fb + (size_t)py * W * 3;
        for (int sx = 0; sx < sw; sx++) {
            int px = dx + sx;
            if (px < vx0 || px >= vx1) {
                continue;
            }
            uint32_t a = sr[sx * 4 + 3];
            if (!a) {
                continue;
            }
            if (alpha_mul < 255) {
                a = (a * (uint32_t)alpha_mul) >> 8;
            }
            if (!a) {
                continue;
            }
            uint8_t* p = dr + px * 3;
            if (a >= 255) {
                p[0] = sr[sx * 4 + 0];
                p[1] = sr[sx * 4 + 1];
                p[2] = sr[sx * 4 + 2];
            } else {
                uint32_t inv = 255u - a;
                p[0] = (uint8_t)((p[0] * inv + sr[sx * 4 + 0] * a) >> 8);
                p[1] = (uint8_t)((p[1] * inv + sr[sx * 4 + 1] * a) >> 8);
                p[2] = (uint8_t)((p[2] * inv + sr[sx * 4 + 2] * a) >> 8);
            }
        }
    }
}

void blit_tile_3x(int dx, int dy, uint16_t tid, int vx0, int vy0, int vx1, int vy1,
        int mr, int mg, int mb, int alpha_mul) {
    if (tid >= g_dl.n_tiles) {
        return;
    }
    const uint8_t* src = g_dl.pixels + (size_t)tid * 1024u;
    for (int sy = 0; sy < 16; sy++) {
        int py0 = dy + sy * 3;
        if (py0 + 2 < vy0 || py0 >= vy1) {
            continue;
        }
        const uint8_t* sr = src + sy * 64;
        for (int sx = 0; sx < 16; sx++) {
            uint32_t a = sr[sx * 4 + 3];
            if (!a) {
                continue;
            }
            if (alpha_mul < 255) {
                a = (a * (uint32_t)alpha_mul) >> 8;
            }
            if (!a) {
                continue;
            }
            int px0 = dx + sx * 3;
            if (px0 + 2 < vx0 || px0 >= vx1) {
                continue;
            }
            int rr = (sr[sx * 4 + 0] * mr) >> 8;
            int gg = (sr[sx * 4 + 1] * mg) >> 8;
            int bb = (sr[sx * 4 + 2] * mb) >> 8;
            if (rr > 255) { rr = 255; }
            if (gg > 255) { gg = 255; }
            if (bb > 255) { bb = 255; }
            for (int oy = 0; oy < 3; oy++) {
                int py = py0 + oy;
                if (py < vy0 || py >= vy1) {
                    continue;
                }
                uint8_t* dr = g_fb + (size_t)py * W * 3;
                for (int ox = 0; ox < 3; ox++) {
                    int px = px0 + ox;
                    if (px < vx0 || px >= vx1) {
                        continue;
                    }
                    uint8_t* p = dr + px * 3;
                    if (a >= 255) {
                        p[0] = (uint8_t)rr;
                        p[1] = (uint8_t)gg;
                        p[2] = (uint8_t)bb;
                    } else {
                        uint32_t inv = 255u - a;
                        p[0] = (uint8_t)((p[0] * inv + rr * a) >> 8);
                        p[1] = (uint8_t)((p[1] * inv + gg * a) >> 8);
                        p[2] = (uint8_t)((p[2] * inv + bb * a) >> 8);
                    }
                }
            }
        }
    }
}

int measure_text(int fid, const char* s) {
    const UiFont* fn = &g_ui.fonts[fid];
    int w = 0;
    for (; *s; s++) {
        int c = (unsigned char)*s;
        if (c < 32 || c > 126) {
            c = ' ';
        }
        w += fn->g[c - 32].adv;
    }
    return w;
}

void draw_text_a(int fid, int x, int y, const char* s, RGB fg, int alpha, int max_x) {
    if (alpha <= 0) {
        return;
    }
    const UiFont* fn = &g_ui.fonts[fid];
    int cx = x;
    for (; *s; s++) {
        int c = (unsigned char)*s;
        if (c < 32 || c > 126) {
            c = ' ';
        }
        const UiGlyph* gl = &fn->g[c - 32];
        if (max_x > 0 && cx + gl->adv > max_x) {
            break;
        }
        if (gl->gw > 0 && gl->gh > 0) {
            const uint8_t* mask = fn->blob + gl->off;
            for (int gy = 0; gy < (int)gl->gh; gy++) {
                int py = y + gl->oy + gy;
                if ((unsigned)py >= (unsigned)H) {
                    continue;
                }
                uint8_t* dr = g_fb + (size_t)py * W * 3;
                const uint8_t* mr = mask + gy * gl->gw;
                for (int gx = 0; gx < (int)gl->gw; gx++) {
                    uint32_t a = mr[gx];
                    if (!a) {
                        continue;
                    }
                    if (alpha < 255) {
                        a = (a * (uint32_t)alpha) >> 8;
                    }
                    if (!a) {
                        continue;
                    }
                    int px = cx + gl->ox + gx;
                    if ((unsigned)px >= (unsigned)W) {
                        continue;
                    }
                    uint8_t* p = dr + px * 3;
                    if (a >= 255) {
                        p[0] = fg.r;
                        p[1] = fg.g;
                        p[2] = fg.b;
                    } else {
                        uint32_t inv = 255u - a;
                        p[0] = (uint8_t)((p[0] * inv + fg.r * a) >> 8);
                        p[1] = (uint8_t)((p[1] * inv + fg.g * a) >> 8);
                        p[2] = (uint8_t)((p[2] * inv + fg.b * a) >> 8);
                    }
                }
            }
        }
        cx += gl->adv;
    }
}

void draw_text(int fid, int x, int y, const char* s, RGB fg) {
    draw_text_a(fid, x, y, s, fg, 255, 0);
}

void draw_text_shad(int fid, int x, int y, const char* s, RGB fg, RGB sh) {
    draw_text_a(fid, x + 2, y + 2, s, sh, 255, 0);
    draw_text_a(fid, x, y, s, fg, 255, 0);
}

void draw_wood_bar(int x, int y, int w, int h, float frac, RGB hi, RGB md, RGB dk) {
    if (frac < 0.0f) { frac = 0.0f; }
    if (frac > 1.0f) { frac = 1.0f; }
    fill_rect(x, y, w, h, rgb(56, 41, 29));
    stroke_rect(x, y, w, h, 2, rgb(92, 68, 48));
    fill_rect(x + 2, y + 2, w - 4, h - 4, rgb(42, 31, 22));
    int fw = (int)roundf((float)(w - 6) * frac);
    if (fw > 0) {
        int ih = h - 6;
        int bh = ih / 4;
        if (bh < 1) { bh = 1; }
        fill_rect(x + 3, y + 3, fw, ih, md);
        fill_rect(x + 3, y + 3, fw, bh, hi);
        fill_rect(x + 3, y + h - 3 - bh, fw, bh, dk);
    }
}

void draw_wood_pill(int x, int y, int w, int h, const char* txt, int fid,
        RGB fg, RGB bg, RGB bd) {
    fill_rect(x, y, w, h, bg);
    stroke_rect(x, y, w, h, 2, bd);
    fill_rect(x + 2, y + 2, w - 4, 1, rgb(104, 78, 55));
    int tw = measure_text(fid, txt);
    int ty = y + (h - (int)g_ui.fonts[fid].cell_h) / 2 + 2;
    draw_text_a(fid, x + (w - tw) / 2 + 1, ty + 1, txt, rgb(34, 24, 16), 255, 0);
    draw_text_a(fid, x + (w - tw) / 2, ty, txt, fg, 255, 0);
}

int is_wall_glyph(uint16_t g) {
    int ci = (int)g - NH_G_CMAP;
    return g >= NH_G_CMAP && g < NH_G_CMAP + NH_NCMAP && ci >= 1 && ci <= 11;
}

int is_wall_or_door(uint16_t g) {
    int ci = (int)g - NH_G_CMAP;
    return g >= NH_G_CMAP && g < NH_G_CMAP + NH_NCMAP && ci >= 1 && ci <= 16;
}

int select_branch_theme(const NhRecFrame* fr) {
    if (fr->dnum == 1 || fr->dnum == 6 || fr->dnum == 7) { return 5; }
    if (fr->dnum == 4 || ((fr->special_seen & 1) && fr->dnum == 0 && fr->dlevel >= 21)) {
        return 4;
    }
    if (fr->dnum == 3) { return 3; }
    if (fr->dnum == 2) {
        return ((fr->special_seen & 64) && fr->dlevel >= 3 && fr->dlevel <= 5) ? 3 : 2;
    }
    return fr->dlevel >= 12 ? 1 : 0;
}

int ci_contains(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) {
        return 0;
    }
    size_t nl = strlen(needle);
    for (const char* p = hay; *p; p++) {
        size_t k = 0;
        while (k < nl && p[k] &&
                tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) {
            k++;
        }
        if (k == nl) {
            return 1;
        }
    }
    return 0;
}

void update_polymorph_state(const NhRecFrame* fr) {
    int hidx = (fr->hero_y >= 0 && fr->hero_y < NH_REC_ROWS &&
            fr->hero_x >= 0 && fr->hero_x < NH_REC_COLS)
            ? (fr->hero_y * NH_REC_COLS + fr->hero_x) : -1;
    for (int m = 0; m < fr->msg_count; m++) {
        const char* s = fr->msgs[m];
        if (strstr(s, "You return to ") || strstr(s, "You feel like a new ")) {
            g_poly_mon = -1;
            g_poly_label[0] = '\0';
        }
        const char* p = strstr(s, "You turn into a ");
        if (!p) {
            p = strstr(s, "You turn into an ");
        }
        if (p) {
            p += (p[14] == 'a' && p[15] == 'n') ? 17 : 16;
            char mname[40];
            int k = 0;
            while (p[k] && p[k] != '!' && p[k] != '.' && k < 38) {
                mname[k] = (char)tolower((unsigned char)p[k]);
                k++;
            }
            mname[k] = '\0';
            int found = -1;
            for (int i = 0; i < NH_NUMMONS; i++) {
                if (strcmp(g_dl.mon_names[i], mname) == 0) {
                    found = i;
                    break;
                }
            }
            if (found < 0) {
                for (int i = 0; i < NH_NUMMONS; i++) {
                    if (g_dl.mon_names[i][0] && strstr(mname, g_dl.mon_names[i])) {
                        found = i;
                        break;
                    }
                }
            }
            if (found >= 0) {
                g_poly_mon = found;
                snprintf(g_poly_label, sizeof(g_poly_label), "%s", g_dl.mon_names[found]);
                g_poly_label[0] = (char)toupper((unsigned char)g_poly_label[0]);
            }
        }
    }
    if (hidx >= 0 && fr->chars[hidx] == '@') {
        g_poly_mon = -1;
        g_poly_label[0] = '\0';
    }
}

void render_dungeon_3x(const NhRecHeader* rh, const NhRecFrame* fr,
        int out_fi, int is_danger) {
    int anim = (out_fi / 8) & 1;
    int theme = select_branch_theme(fr);
    float tx = (float)fr->hero_x - (float)(VIS_COLS / 2);
    float ty = (float)fr->hero_y - (float)(VIS_ROWS / 2);
    if (tx < 0.0f) { tx = 0.0f; }
    if (tx > (float)(NH_REC_COLS - VIS_COLS)) { tx = (float)(NH_REC_COLS - VIS_COLS); }
    if (ty < 0.0f) { ty = 0.0f; }
    if (ty > (float)(NH_REC_ROWS - VIS_ROWS)) { ty = (float)(NH_REC_ROWS - VIS_ROWS); }
    if (g_cam_x < 0.0f || fr->dnum != g_cam_dnum || fr->dlevel != g_cam_dlevel) {
        g_cam_x = tx;
        g_cam_y = ty;
        g_cam_dnum = fr->dnum;
        g_cam_dlevel = fr->dlevel;
    } else {
        g_cam_x += (tx - g_cam_x) * 0.24f;
        g_cam_y += (ty - g_cam_y) * 0.24f;
        if (fabsf(tx - g_cam_x) < 0.02f) { g_cam_x = tx; }
        if (fabsf(ty - g_cam_y) < 0.02f) { g_cam_y = ty; }
    }
    int cam_px = (int)roundf(g_cam_x * (float)TS);
    int cam_py = (int)roundf(g_cam_y * (float)TS);
    int c0 = cam_px / TS;
    int c1 = c0 + VIS_COLS + 2;
    int r0 = cam_py / TS;
    int r1 = r0 + VIS_ROWS + 2;
    if (c0 < 0) { c0 = 0; }
    if (c1 > NH_REC_COLS) { c1 = NH_REC_COLS; }
    if (r0 < 0) { r0 = 0; }
    if (r1 > NH_REC_ROWS) { r1 = NH_REC_ROWS; }

    int vx0 = VP_X, vy0 = VP_Y, vx1 = VP_X + VP_W, vy1 = VP_Y + VP_H;
    fill_rect(vx0, vy0, VP_W, VP_H, COL_VOID);

    const uint8_t* torch_spr = g_ui.decor48 + (size_t)anim * 48u * 48u * 4u;
    const uint8_t* peb1_spr = g_ui.decor48 + 2u * 48u * 48u * 4u;
    const uint8_t* peb2_spr = g_ui.decor48 + 3u * 48u * 48u * 4u;

    for (int r = r0; r < r1; r++) {
        int dy = MAP_OY + r * TS - cam_py;
        for (int c = c0; c < c1; c++) {
            int idx = r * NH_REC_COLS + c;
            uint16_t g = fr->glyphs[idx];
            unsigned char ch = fr->chars[idx];
            int dx = MAP_OX + c * TS - cam_px;
            if (g == NH_G_CMAP && (ch == 0 || ch == ' ') &&
                    !(c == fr->hero_x && r == fr->hero_y)) {
                continue;
            }
            float dd = hypotf((float)(c - fr->hero_x), (float)(r - fr->hero_y));
            int mr = 210, mg = 208, mb = 206;
            if (dd < 6.5f) {
                float u = 1.0f - dd / 6.5f;
                mr = 236 + (int)(32.0f * u);
                mg = 232 + (int)(24.0f * u);
                mb = 224 + (int)(12.0f * u);
            }
            if (is_wall_glyph(g)) {
                int mask = 0;
                if (r > 0 && is_wall_or_door(fr->glyphs[(r - 1) * NH_REC_COLS + c])) { mask |= 1; }
                if (c + 1 < NH_REC_COLS && is_wall_or_door(fr->glyphs[r * NH_REC_COLS + c + 1])) { mask |= 2; }
                if (r + 1 < NH_REC_ROWS && is_wall_or_door(fr->glyphs[(r + 1) * NH_REC_COLS + c])) { mask |= 4; }
                if (c > 0 && is_wall_or_door(fr->glyphs[r * NH_REC_COLS + c - 1])) { mask |= 8; }
                blit_tile_3x(dx, dy, g_dl.wall_theme[theme][mask], vx0, vy0, vx1, vy1, mr, mg, mb, 255);
                if ((mask & 4) == 0 && (mask & 10) == 10 && r + 1 < NH_REC_ROWS) {
                    uint16_t bel = fr->glyphs[(r + 1) * NH_REC_COLS + c];
                    if ((bel == 2378 || bel == 2379) &&
                            ((c * 31 + r * 17 + fr->dlevel * 7) % 8 == 0)) {
                        blit_rgba_clip(dx, dy + 6, torch_spr, 48, 48, vx0, vy0, vx1, vy1, 255);
                    }
                }
                continue;
            }
            int ci = (g >= NH_G_CMAP && g < NH_G_CMAP + NH_NCMAP) ? ((int)g - NH_G_CMAP) : -1;
            if (ci != 32 && ci != 33 && ci != 34 && ci != 41) {
                int is_corr = (ci == 21 || ci == 22 || ch == '#');
                int wall_ab = (r > 0 && is_wall_glyph(fr->glyphs[(r - 1) * NH_REC_COLS + c]));
                uint16_t ft = g_dl.floor_theme[theme][is_corr ? 2 : (wall_ab ? 1 : 0)];
                int fm = (is_corr || ci == 20) ? 200 : 256;
                blit_tile_3x(dx, dy, ft, vx0, vy0, vx1, vy1,
                    (mr * fm) >> 8, (mg * fm) >> 8, (mb * fm) >> 8, 255);
                if (ci == 19 && !wall_ab && ((c * 73 + r * 41 + fr->dlevel * 13) % 16 == 0)) {
                    blit_rgba_clip(dx, dy, ((c + r) & 1) ? peb1_spr : peb2_spr,
                        48, 48, vx0, vy0, vx1, vy1, 255);
                }
            }
            if (ci >= 0) {
                if (ci == 32 || ci == 41) {
                    blit_tile_3x(dx, dy, g_dl.water_tile[anim], vx0, vy0, vx1, vy1, mr, mg, mb, 255);
                } else if (ci == 34) {
                    blit_tile_3x(dx, dy, g_dl.lava_tile[anim], vx0, vy0, vx1, vy1, 255, 255, 255, 255);
                } else if (ci != 0 && ci != 19 && ci != 20 && ci != 21 && ci != 22) {
                    blit_tile_3x(dx, dy, g_dl.cmap[ci][anim], vx0, vy0, vx1, vy1, mr, mg, mb, 255);
                }
            } else if (g >= NH_G_OBJ && g < NH_G_OBJ + NH_NUMOBJS) {
                blit_tile_3x(dx, dy, g_dl.obj[g - NH_G_OBJ][anim], vx0, vy0, vx1, vy1, mr, mg, mb, 255);
            } else if (g >= NH_G_BODY && g < NH_G_BODY + NH_NUMMONS) {
                blit_tile_3x(dx, dy, g_dl.corpse[(g - NH_G_BODY) & 15][anim], vx0, vy0, vx1, vy1, mr, mg, mb, 255);
            } else if (g >= NH_G_STATUE && g < NH_G_STATUE + NH_NUMMONS) {
                blit_tile_3x(dx, dy, g_dl.obj[448][anim], vx0, vy0, vx1, vy1, mr, mg, mb, 255);
            } else if (g == NH_G_INVIS) {
                blit_tile_3x(dx, dy, g_dl.invis_tile[anim], vx0, vy0, vx1, vy1, 210, 210, 220, 180);
            } else if (g < NH_G_INVIS || (g >= NH_G_DETECT && g < NH_G_BODY) ||
                    (g >= NH_G_RIDDEN && g < NH_G_OBJ)) {
                int is_pet = (g >= NH_G_PET && g < NH_G_INVIS);
                int is_det = (g >= NH_G_DETECT && g < NH_G_BODY);
                int m = is_pet ? ((int)g - NH_G_PET)
                    : (is_det ? ((int)g - NH_G_DETECT)
                    : (g >= NH_G_RIDDEN ? ((int)g - NH_G_RIDDEN) : (int)g));
                if (m >= 0 && m < NH_NUMMONS) {
                    fill_rect_alpha(dx + 9, dy + 40, 30, 5, rgb(0, 0, 0), 105);
                    blit_tile_3x(dx, dy, g_dl.mon[m][anim], vx0, vy0, vx1, vy1,
                        is_det ? 215 : 255, is_det ? 220 : 255, 255, 255);
                    if (is_pet) {
                        blit_rgba_clip(dx + 30, dy + 2, g_ui.pet_heart, 16, 16, vx0, vy0, vx1, vy1, 255);
                    }
                }
            } else if (g >= NH_G_EXPLODE && g < NH_G_ZAP) {
                int et = ((int)g - NH_G_EXPLODE) / 9;
                if (et < 0 || et >= 7) { et = 5; }
                blit_tile_3x(dx, dy, g_dl.explode[et][anim], vx0, vy0, vx1, vy1, 255, 255, 255, 255);
            } else if (g >= NH_G_ZAP && g < NH_G_ZAP + 32) {
                blit_tile_3x(dx, dy, g_dl.cmap[65][anim], vx0, vy0, vx1, vy1, 255, 255, 255, 255);
            }
        }
    }

    if (fr->hero_x >= 0 && fr->hero_x < NH_REC_COLS &&
            fr->hero_y >= 0 && fr->hero_y < NH_REC_ROWS) {
        int hx = MAP_OX + fr->hero_x * TS - cam_px;
        int hy = MAP_OY + fr->hero_y * TS - cam_py;
        RGB tc = is_danger ? rgb(196, 74, 66) : rgb(224, 214, 194);
        fill_rect(hx + 1, hy + 1, 8, 2, tc);
        fill_rect(hx + 1, hy + 1, 2, 8, tc);
        fill_rect(hx + TS - 9, hy + 1, 8, 2, tc);
        fill_rect(hx + TS - 3, hy + 1, 2, 8, tc);
        fill_rect(hx + 1, hy + TS - 3, 8, 2, tc);
        fill_rect(hx + 1, hy + TS - 9, 2, 8, tc);
        fill_rect(hx + TS - 9, hy + TS - 3, 8, 2, tc);
        fill_rect(hx + TS - 3, hy + TS - 9, 2, 8, tc);
        fill_rect_alpha(hx + 9, hy + 40, 30, 5, rgb(0, 0, 0), 120);
        uint16_t htid = (g_poly_mon >= 0 && g_poly_mon < NH_NUMMONS)
            ? g_dl.mon[g_poly_mon][anim]
            : g_dl.hero_role[rh->role_idx % 13][anim];
        blit_tile_3x(hx, hy, htid, vx0, vy0, vx1, vy1, 255, 255, 255, 255);
    }
}

/* Achievement System & Parchment Scroll Toast Queue */
enum {
    ICON_TROPHY = 0,
    ICON_CROWN,
    ICON_SHIELD,
    ICON_SWORD,
    ICON_HEART,
    ICON_STAIRS,
    ICON_STAR
};

enum {
    ACH_FIRST_BLOOD = 0,
    ACH_DEPTH_5,
    ACH_DEPTH_10,
    ACH_DEPTH_15,
    ACH_DEPTH_20,
    ACH_DEPTH_25,
    ACH_MINES,
    ACH_MINES_DEEP,
    ACH_MINETOWN,
    ACH_SOKOBAN,
    ACH_SOKOBAN_2,
    ACH_SOKOBAN_ALL,
    ACH_ORACLE,
    ACH_QUEST,
    ACH_MEDUSA,
    ACH_CASTLE,
    ACH_GEHENNOM,
    ACH_XL_5,
    ACH_XL_10,
    ACH_XL_14,
    ACH_AC_0,
    ACH_AC_M5,
    ACH_AC_M10,
    ACH_PRAY_SAVE,
    ACH_HEAL_SAVE,
    ACH_INTRINSIC,
    ACH_DISC_5,
    ACH_DISC_12,
    ACH_BIG_KILL,
    ACH_SCORE_5K,
    ACH_SCORE_15K,
    ACH_SCORE_30K,
    ACH_SCORE_50K,
    ACH_POLY,
    ACH_ASCEND
};

typedef struct {
    char title[64];
    char subtitle[96];
    int icon;
    int major;
} AchEvent;

typedef struct {
    AchEvent ev;
    int age;
    int duration;
    int active;
} ActiveToast;

#define MAX_TOAST_Q 32
uint64_t g_ach_mask = 0;
int g_ach_total = 0;
AchEvent g_toast_q[MAX_TOAST_Q];
int g_tq_head = 0, g_tq_tail = 0;
ActiveToast g_toasts[2];

void enqueue_toast(const char* title, const char* subtitle, int icon, int major) {
    if ((g_tq_tail - g_tq_head) >= MAX_TOAST_Q) {
        return;
    }
    AchEvent* e = &g_toast_q[g_tq_tail % MAX_TOAST_Q];
    g_tq_tail++;
    snprintf(e->title, sizeof(e->title), "%s", title);
    snprintf(e->subtitle, sizeof(e->subtitle), "%s", subtitle);
    e->icon = icon;
    e->major = major;
}

void tick_toasts(void) {
    for (int i = 0; i < 2; i++) {
        if (g_toasts[i].active) {
            g_toasts[i].age++;
            if (g_toasts[i].age >= g_toasts[i].duration) {
                g_toasts[i].active = 0;
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        if (!g_toasts[i].active && g_tq_head < g_tq_tail) {
            g_toasts[i].ev = g_toast_q[g_tq_head % MAX_TOAST_Q];
            g_tq_head++;
            g_toasts[i].age = 0;
            g_toasts[i].duration = g_toasts[i].ev.major ? 96 : 78;
            g_toasts[i].active = 1;
        }
    }
}

float ease_out_cubic(float t) {
    if (t < 0.0f) { return 0.0f; }
    if (t > 1.0f) { return 1.0f; }
    float u = 1.0f - t;
    return 1.0f - u * u * u;
}

void draw_toasts(void) {
    int tx = VP_X + (VP_W - UI_TOAST_W) / 2;
    for (int i = 0; i < 2; i++) {
        if (!g_toasts[i].active) {
            continue;
        }
        const ActiveToast* st = &g_toasts[i];
        float vis = 1.0f;
        if (st->age < 11) {
            vis = ease_out_cubic((float)st->age / 11.0f);
        } else if (st->age > st->duration - 11) {
            vis = ease_out_cubic((float)(st->duration - st->age) / 11.0f);
        }
        int a = (int)roundf(255.0f * vis);
        int ty = VP_Y + 14 + i * (UI_TOAST_H + 10) - (int)roundf((1.0f - vis) * 38.0f);
        fill_rect_alpha(tx + 5, ty + 5, UI_TOAST_W, UI_TOAST_H, rgb(8, 7, 6), (int)(165.0f * vis));
        blit_rgb_alpha(tx, ty, g_ui.toast_card, UI_TOAST_W, UI_TOAST_H, a);
        int ic = (st->ev.icon >= 0 && st->ev.icon < 7) ? st->ev.icon : 0;
        const uint8_t* em = g_ui.icons32 + (size_t)(16 + ic) * 32u * 32u * 4u;
        blit_rgba_clip(tx + 25, ty + 25, em, 32, 32, 0, 0, W, H, a);
        draw_text_a(F_TINY, tx + 82, ty + 14,
            st->ev.major ? "MILESTONE REACHED" : "ACHIEVEMENT UNLOCKED",
            COL_INK_MUTE, a, tx + UI_TOAST_W - 14);
        draw_text_a(F_SUB, tx + 82, ty + 31, st->ev.title,
            COL_INK, a, tx + UI_TOAST_W - 14);
        draw_text_a(F_TINY, tx + 82, ty + 55, st->ev.subtitle,
            COL_INK_MUTE, a, tx + UI_TOAST_W - 14);
    }
}

/* Curated Chronicle Ring Buffer (Spam Filtered, Parchment Ink Palette) */
#define LOG_RING 8
typedef struct {
    char text[NH_REC_MSG_LEN];
    int turn;
    int kind; /* 0 normal, 1 danger/hit, 2 achievement */
} LogLine;

LogLine g_log[LOG_RING];
int g_log_n = 0;

int is_spam_msg(const char* m) {
    if (!m || !m[0]) { return 1; }
    if (strcmp(m, "Never mind.") == 0) { return 1; }
    if (strstr(m, "It's solid stone") || strstr(m, "It's a wall")) { return 1; }
    if (strstr(m, "There is nothing here") || strstr(m, "Nothing happens")) { return 1; }
    if (strstr(m, "In what direction") || strstr(m, "What do you want to")) { return 1; }
    if (strstr(m, "You don't have anything to")) { return 1; }
    if (strstr(m, "You hear someone counting money") || strstr(m, "You hear the chime")) { return 1; }
    if (strstr(m, "You miss") && g_log_n > 0 && strstr(g_log[g_log_n - 1].text, "You miss")) {
        return 1;
    }
    return 0;
}

void push_log_msg(const char* m, int turn, int force_kind) {
    if (!m || !m[0]) {
        return;
    }
    if (!force_kind && is_spam_msg(m)) {
        return;
    }
    if (g_log_n > 0 && strcmp(g_log[g_log_n - 1].text, m) == 0 &&
            g_log[g_log_n - 1].turn == turn) {
        return;
    }
    int kind = force_kind;
    if (!kind && (strstr(m, "You die") || strstr(m, "killed by") || strstr(m, "hits!") ||
            strstr(m, "bites!") || strstr(m, "stings!") || strstr(m, "strikes!") ||
            strstr(m, "poison") || strstr(m, "starve"))) {
        kind = 1;
    }
    if (g_log_n < LOG_RING) {
        snprintf(g_log[g_log_n].text, NH_REC_MSG_LEN, "%s", m);
        g_log[g_log_n].turn = turn;
        g_log[g_log_n].kind = kind;
        g_log_n++;
    } else {
        for (int i = 1; i < LOG_RING; i++) {
            g_log[i - 1] = g_log[i];
        }
        snprintf(g_log[LOG_RING - 1].text, NH_REC_MSG_LEN, "%s", m);
        g_log[LOG_RING - 1].turn = turn;
        g_log[LOG_RING - 1].kind = kind;
    }
}

int scan_frame_achievements(const NhRecFrame* prev, const NhRecFrame* fr,
        uint64_t* mask, int emit) {
    int tier = 0;
    char sub[96];

    #define UNLOCKF(id, ttl, ico, maj, fmt, ...) do { \
        if (!((*mask) & (1ULL << (id)))) { \
            (*mask) |= (1ULL << (id)); \
            int t_add = (maj) ? 2 : 1; \
            if (t_add > tier) { tier = t_add; } \
            if (emit) { \
                g_ach_total++; \
                snprintf(sub, sizeof(sub), fmt, ##__VA_ARGS__); \
                enqueue_toast((ttl), sub, (ico), (maj)); \
                char lbuf[NH_REC_MSG_LEN]; \
                snprintf(lbuf, sizeof(lbuf), "* %.32s -- %.48s", (ttl), sub); \
                push_log_msg(lbuf, fr->turn, 2); \
            } \
        } \
    } while (0)

    if (fr->event_flags & NH_EV_ASCEND)
        UNLOCKF(ACH_ASCEND, "ASCENDED!!", ICON_CROWN, 1,
            "Mastery 100.0 | Score %d | Turn %d", fr->score, fr->turn);
    if (fr->special_seen & 64)
        UNLOCKF(ACH_MINETOWN, "MINETOWN REACHED", ICON_CROWN, 1,
            "Arrived at Minetown (D%d, XL %d, AC %+d)", fr->depth, fr->xl, fr->ac);
    if (fr->dnum == 2 || (fr->special_seen & 8))
        UNLOCKF(ACH_MINES, "GNOMISH MINES", ICON_STAIRS, 1,
            "Entered the Gnomish Mines (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->mines_floors >= 2)
        UNLOCKF(ACH_MINES_DEEP, "DEEP IN THE MINES", ICON_STAIRS, 1,
            "Reached Mines Floor %d (D%d, XL %d)", fr->mines_floors, fr->depth, fr->xl);
    if (fr->dnum == 4 || (fr->special_seen & 4))
        UNLOCKF(ACH_SOKOBAN, "SOKOBAN BRANCH", ICON_STAIRS, 1,
            "Entered the Sokoban Puzzles (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->soko_floors >= 2)
        UNLOCKF(ACH_SOKOBAN_2, "SOKOBAN CLIMBER", ICON_STAR, 1,
            "Reached Sokoban Floor %d/4 (XL %d)", fr->soko_floors, fr->xl);
    if (fr->soko_floors >= 4)
        UNLOCKF(ACH_SOKOBAN_ALL, "SOKOBAN MASTER", ICON_TROPHY, 1,
            "Cleared all 4 Sokoban Floors (XL %d)", fr->xl);
    if (fr->dnum == 3)
        UNLOCKF(ACH_QUEST, "THE ROLE QUEST", ICON_CROWN, 1,
            "Entered the Role Quest Branch (XL %d)", fr->xl);
    if (fr->special_seen & 1)
        UNLOCKF(ACH_MEDUSA, "MEDUSA'S ISLAND", ICON_CROWN, 1,
            "Reached Medusa's Lair (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->special_seen & 2)
        UNLOCKF(ACH_CASTLE, "THE CASTLE", ICON_CROWN, 1,
            "Stormed the Castle (D%d, XL %d, AC %+d)", fr->depth, fr->xl, fr->ac);
    if (fr->special_seen & (16 | 32))
        UNLOCKF(ACH_GEHENNOM, "GEHENNOM REACHED", ICON_CROWN, 1,
            "Entered the Valley / Gehennom (D%d, XL %d)", fr->depth, fr->xl);
    if (fr->max_depth >= 5)
        UNLOCKF(ACH_DEPTH_5, "DUNGEON DEPTH 5", ICON_STAIRS, 0,
            "Descended to D5 (XL %d, AC %+d)", fr->xl, fr->ac);
    if (fr->max_depth >= 10)
        UNLOCKF(ACH_DEPTH_10, "DOUBLE-DIGIT DEPTH", ICON_STAIRS, 1,
            "Reached Depth 10 (XL %d, AC %+d)", fr->xl, fr->ac);
    if (fr->max_depth >= 15)
        UNLOCKF(ACH_DEPTH_15, "DEEP DELVER (D15)", ICON_STAIRS, 1,
            "Reached Depth 15 (XL %d, Score %d)", fr->xl, fr->score);
    if (fr->max_depth >= 20)
        UNLOCKF(ACH_DEPTH_20, "ABYSSAL EXPLORER (D20)", ICON_TROPHY, 1,
            "Reached Depth 20+ (XL %d, Score %d)", fr->xl, fr->score);
    if (fr->max_depth >= 25)
        UNLOCKF(ACH_DEPTH_25, "THE DEEPEST REACHES (D25)", ICON_CROWN, 1,
            "Reached Depth %d (XL %d, Score %d)", fr->max_depth, fr->xl, fr->score);
    if (fr->xl >= 5)
        UNLOCKF(ACH_XL_5, "SEASONED ADVENTURER", ICON_STAR, 0,
            "Reached Experience Level 5 (HP %d, D%d)", fr->hpmax, fr->depth);
    if (fr->xl >= 10)
        UNLOCKF(ACH_XL_10, "DUNGEON VETERAN (XL 10)", ICON_TROPHY, 1,
            "Reached Experience Level 10 (HP %d, AC %+d)", fr->hpmax, fr->ac);
    if (fr->xl >= 14)
        UNLOCKF(ACH_XL_14, "HEROIC CHAMPION (XL 14)", ICON_CROWN, 1,
            "Reached Experience Level %d (HP %d, AC %+d)", fr->xl, fr->hpmax, fr->ac);
    if (fr->min_ac <= 0 && prev && prev->min_ac > 0)
        UNLOCKF(ACH_AC_0, "ARMORED UP (AC 0)", ICON_SHIELD, 0,
            "Improved Armor Class to AC %+d (D%d)", fr->ac, fr->depth);
    if (fr->min_ac <= -5 && prev && prev->min_ac > -5)
        UNLOCKF(ACH_AC_M5, "STEEL FORTRESS (AC -5)", ICON_SHIELD, 1,
            "Improved Armor Class to AC %+d (D%d)", fr->ac, fr->depth);
    if (fr->min_ac <= -10 && prev && prev->min_ac > -10)
        UNLOCKF(ACH_AC_M10, "UNTOUCHABLE (AC -10)", ICON_SHIELD, 1,
            "Improved Armor Class to AC %+d (D%d)", fr->ac, fr->depth);
    if (fr->discoveries >= 5)
        UNLOCKF(ACH_DISC_5, "DUNGEON SCHOLAR", ICON_STAR, 0,
            "Identified %d item types (T:%d)", fr->discoveries, fr->turn);
    if (fr->discoveries >= 12)
        UNLOCKF(ACH_DISC_12, "GRAND ARCHIVIST", ICON_TROPHY, 1,
            "Identified %d item types (T:%d)", fr->discoveries, fr->turn);
    if (fr->score >= 5000)
        UNLOCKF(ACH_SCORE_5K, "5,000 SCORE MILESTONE", ICON_TROPHY, 0,
            "Score %d on D%d (XL %d)", fr->score, fr->depth, fr->xl);
    if (fr->score >= 15000)
        UNLOCKF(ACH_SCORE_15K, "15,000 SCORE MILESTONE", ICON_TROPHY, 1,
            "Score %d on D%d (XL %d, AC %+d)", fr->score, fr->depth, fr->xl, fr->ac);
    if (fr->score >= 30000)
        UNLOCKF(ACH_SCORE_30K, "30,000 SCORE LEGEND", ICON_CROWN, 1,
            "Score %d on D%d (XL %d, AC %+d)", fr->score, fr->depth, fr->xl, fr->ac);
    if (fr->score >= 50000)
        UNLOCKF(ACH_SCORE_50K, "50,000 SCORE SOTA", ICON_CROWN, 1,
            "Score %d on D%d (XL %d, AC %+d)", fr->score, fr->depth, fr->xl, fr->ac);
    if ((fr->event_flags & NH_EV_KILL) && fr->decision > 0)
        UNLOCKF(ACH_FIRST_BLOOD, "FIRST BLOOD", ICON_SWORD, 0,
            "First dungeon kill on D%d (T:%d)", fr->depth, fr->turn);
    if (prev && prev->hpmax > 0 && prev->hp > 0 && fr->hp > prev->hp) {
        float prev_f = (float)prev->hp / (float)prev->hpmax;
        float gain_f = (float)(fr->hp - prev->hp) / (float)prev->hpmax;
        if (prev_f <= 0.35f && gain_f >= 0.25f) {
            if (fr->verb == 10)
                UNLOCKF(ACH_PRAY_SAVE, "DIVINE INTERVENTION", ICON_HEART, 1,
                    "Clutch Prayer: HP %d -> %d/%d on D%d", prev->hp, fr->hp, fr->hpmax, fr->depth);
            else if (fr->verb == 9 || fr->verb == 25)
                UNLOCKF(ACH_HEAL_SAVE, "CLUTCH SURVIVAL SAVE", ICON_HEART, 1,
                    "Emergency %s: HP %d -> %d/%d on D%d",
                    fr->verb == 9 ? "Healing Potion" : "Heal Spell",
                    prev->hp, fr->hp, fr->hpmax, fr->depth);
        }
    }
    for (int m = 0; m < fr->msg_count; m++) {
        const char* msg = fr->msgs[m];
        if (ci_contains(msg, "You turn into a ") || ci_contains(msg, "You turn into an "))
            UNLOCKF(ACH_POLY, "POLYMORPH CHAOS", ICON_CROWN, 1, "%s", msg);
        if (ci_contains(msg, "Oracle"))
            UNLOCKF(ACH_ORACLE, "THE ORACLE OF DELPHI", ICON_STAR, 1,
                "Discovered the Oracle on D%d (T:%d)", fr->depth, fr->turn);
        if (ci_contains(msg, "You feel ") &&
                (ci_contains(msg, "warm") || ci_contains(msg, "cool") || ci_contains(msg, "tough") ||
                 ci_contains(msg, "fast") || ci_contains(msg, "healthy") || ci_contains(msg, "stealthy") ||
                 ci_contains(msg, "shock") || ci_contains(msg, "fire") || ci_contains(msg, "cold") ||
                 ci_contains(msg, "poison") || ci_contains(msg, "telepathic") || ci_contains(msg, "awake")))
            UNLOCKF(ACH_INTRINSIC, "INTRINSIC GAINED", ICON_STAR, 1, "%s", msg);
        if (ci_contains(msg, "You kill") || ci_contains(msg, "You destroy")) {
            static const char* BIG_FOES[] = {
                "dragon", "troll", "minotaur", "mind flayer", "mumak", "ogre",
                "vampire", "lich", "centaur", "captain", "sergeant", "lieutenant",
                "wraith", "giant", "cockatrice", "shopkeeper", "demon", "elemental",
                "owlbear", "yeti", "leocrotta", "wumpus", "ettin", "titan", NULL
            };
            for (int k = 0; BIG_FOES[k]; k++) {
                if (ci_contains(msg, BIG_FOES[k])) {
                    UNLOCKF(ACH_BIG_KILL, "ELITE MONSTER SLAIN", ICON_SWORD, 1,
                        "%s (D%d)", msg, fr->depth);
                    break;
                }
            }
        }
    }
    #undef UNLOCKF
    return tier;
}

void emit_audio_events(FILE* evf, long out_fi, const NhRecFrame* prev,
        const NhRecFrame* fr, int ach_tier) {
    if (!evf) {
        return;
    }
    if (fr->event_flags & NH_EV_ASCEND) {
        fprintf(evf, "%ld\tASCEND\n", out_fi);
        return;
    }
    if (fr->event_flags & NH_EV_DEATH) {
        fprintf(evf, "%ld\tDEATH\n", out_fi);
        return;
    }
    if (ach_tier >= 2) {
        fprintf(evf, "%ld\tACH_MAJ\n", out_fi);
    } else if (ach_tier == 1) {
        fprintf(evf, "%ld\tACH_MIN\n", out_fi);
    }
    if (fr->event_flags & NH_EV_NEW_FLOOR) {
        fprintf(evf, "%ld\tSTAIRS\n", out_fi);
    }
    if (fr->event_flags & NH_EV_LEVEL_UP) {
        fprintf(evf, "%ld\tLEVEL\n", out_fi);
    }
    if (fr->event_flags & NH_EV_KILL) {
        fprintf(evf, "%ld\tKILL\n", out_fi);
    } else if (fr->event_flags & NH_EV_DAMAGE_BIG) {
        fprintf(evf, "%ld\tHURT\n", out_fi);
    } else if (prev && fr->hp < prev->hp) {
        fprintf(evf, "%ld\tHURT\n", out_fi);
    }
    if (prev && fr->gold > prev->gold) {
        fprintf(evf, "%ld\tGOLD\n", out_fi);
    }
    for (int m = 0; m < fr->msg_count; m++) {
        const char* s = fr->msgs[m];
        if (ci_contains(s, "You hit") || ci_contains(s, "You strike")) {
            fprintf(evf, "%ld\tHIT\n", out_fi);
        } else if (ci_contains(s, "door opens") || ci_contains(s, "kick the door") ||
                ci_contains(s, "door crashes")) {
            fprintf(evf, "%ld\tDOOR\n", out_fi);
        } else if (ci_contains(s, "You turn into ") || ci_contains(s, "casts a spell") ||
                ci_contains(s, "zap") || ci_contains(s, "blast of")) {
            fprintf(evf, "%ld\tSPELL\n", out_fi);
        } else if (ci_contains(s, "You pray") || ci_contains(s, "surrounded by")) {
            fprintf(evf, "%ld\tPRAY\n", out_fi);
        }
    }
    if (fr->verb == 9) {
        fprintf(evf, "%ld\tPOTION\n", out_fi);
    } else if (fr->verb == 7) {
        fprintf(evf, "%ld\tEAT\n", out_fi);
    } else if (prev && (fr->hero_x != prev->hero_x || fr->hero_y != prev->hero_y)) {
        fprintf(evf, "%ld\tSTEP\n", out_fi);
    }
}

void draw_minimap(const NhRecFrame* fr, int x, int y, int w, int h) {
    fill_rect(x, y, w, h, rgb(30, 24, 18));
    int ms = w / NH_REC_COLS;
    if (h / NH_REC_ROWS < ms) { ms = h / NH_REC_ROWS; }
    if (ms < 2) { ms = 2; }
    int mx = x + (w - NH_REC_COLS * ms) / 2;
    int my = y + (h - NH_REC_ROWS * ms) / 2;
    for (int r = 0; r < NH_REC_ROWS; r++) {
        for (int c = 0; c < NH_REC_COLS; c++) {
            int idx = r * NH_REC_COLS + c;
            uint16_t g = fr->glyphs[idx];
            if (g == NH_G_CMAP && (fr->chars[idx] == 0 || fr->chars[idx] == ' ')) {
                continue;
            }
            RGB mc = rgb(72, 62, 48);
            if (is_wall_glyph(g)) {
                mc = rgb(166, 148, 118);
            } else if (g >= NH_G_CMAP && g < NH_G_CMAP + NH_NCMAP) {
                int ci = (int)g - NH_G_CMAP;
                if (ci >= 23 && ci <= 26) { mc = rgb(214, 198, 166); }
                else if (ci == 32 || ci == 41) { mc = rgb(70, 102, 140); }
                else if (ci == 34) { mc = rgb(166, 62, 54); }
            } else if (g < NH_G_PET) {
                mc = rgb(176, 68, 60);
            }
            fill_rect(mx + c * ms, my + r * ms, ms, ms, mc);
        }
    }
    int cvx = mx + (int)roundf(g_cam_x * (float)ms);
    int cvy = my + (int)roundf(g_cam_y * (float)ms);
    stroke_rect(cvx, cvy, VIS_COLS * ms, VIS_ROWS * ms, 1, rgb(204, 184, 146));
    if (fr->hero_x >= 0 && fr->hero_x < NH_REC_COLS &&
            fr->hero_y >= 0 && fr->hero_y < NH_REC_ROWS) {
        fill_rect(mx + fr->hero_x * ms - 1, my + fr->hero_y * ms - 1,
            ms + 2, ms + 2, rgb(244, 234, 212));
    }
}

void render_frame(const NhRecHeader* rh, const NhRecFrame* fr, int reps,
        int ach_tier, int out_fi, int show_end_card) {
    memcpy(g_fb, g_ui.backdrop, (size_t)W * H * 3);

    float hp_f = fr->hpmax > 0 ? (float)fr->hp / (float)fr->hpmax : 0.0f;
    int is_danger = (fr->hp > 0 && hp_f <= 0.30f) || ((fr->event_flags & NH_EV_DAMAGE_BIG) != 0);
    int anim = (out_fi / 8) & 1;

    /* 1. Top Carved Oak Header Bar */
    char buf[256];
    const char* rname = NH_ROLE_FULL[rh->role_idx % 13];
    snprintf(buf, sizeof(buf), "%s   |   EP #%u   |   SEED %08llX",
        rname, rh->episode_id, (unsigned long long)(rh->game_seed & 0xFFFFFFFFULL));
    for (char* p = buf; *p; p++) {
        *p = (char)toupper((unsigned char)*p);
    }
    draw_text_shad(F_SUB, 250, 28, buf, COL_BONE_MUTE, COL_OAK_SHAD);

    const char* br = ((unsigned)fr->dnum < 9) ? NH_BRANCH_NAME[fr->dnum] : "OTHER";
    char loc[64];
    if (fr->dnum == 0) { snprintf(loc, sizeof(loc), "MAIN  D%d", fr->dlevel); }
    else if (fr->dnum == 2) { snprintf(loc, sizeof(loc), "MINES M%d (D%d)", fr->dlevel, fr->depth); }
    else if (fr->dnum == 4) { snprintf(loc, sizeof(loc), "SOKO S%d (D%d)", 5 - fr->dlevel, fr->depth); }
    else { snprintf(loc, sizeof(loc), "%s L%d (D%d)", br, fr->dlevel, fr->depth); }
    for (char* p = loc; *p; p++) { *p = (char)toupper((unsigned char)*p); }
    draw_wood_pill(760, 20, 178, 38, loc, F_SUB, COL_BONE, rgb(74, 55, 39), rgb(122, 92, 64));

    snprintf(buf, sizeof(buf), "TURN %-6d  DEC %-5u", fr->turn, fr->decision);
    draw_text_shad(F_SUB, 956, 28, buf, COL_BONE_MUTE, COL_OAK_SHAD);

    snprintf(buf, sizeof(buf), "ACH  %d", g_ach_total);
    draw_wood_pill(1256, 20, 126, 38, buf, F_SUB, COL_BONE, rgb(74, 55, 39), rgb(122, 92, 64));

    const char* ptag = "3.0x  CRUISE";
    RGB pbg = rgb(74, 55, 39), pbd = rgb(122, 92, 64), pfg = COL_BONE_MUTE;
    if (fr->event_flags & NH_EV_ASCEND) {
        ptag = "ASCENDED!"; pbg = rgb(108, 76, 40); pfg = COL_BONE;
    } else if (fr->event_flags & NH_EV_DEATH) {
        ptag = "FATAL IMPACT"; pbg = rgb(112, 42, 36); pbd = rgb(154, 68, 58); pfg = COL_BONE;
    } else if (ach_tier >= 2) {
        ptag = "0.2x  MILESTONE"; pbg = rgb(98, 70, 42); pfg = COL_BONE;
    } else if (ach_tier == 1) {
        ptag = "0.3x  UNLOCK"; pbg = rgb(88, 64, 42); pfg = COL_BONE;
    } else if (is_danger) {
        ptag = "0.3x  DANGER"; pbg = rgb(112, 42, 36); pbd = rgb(154, 68, 58); pfg = COL_BONE;
    } else if (reps >= 5) {
        ptag = "0.4x  SLOW-MO"; pfg = COL_BONE;
    } else if (reps >= 3) {
        ptag = "0.6x  COMBAT"; pfg = COL_BONE;
    } else if (reps == 2) {
        ptag = "1.0x  LIVE"; pfg = COL_BONE_MUTE;
    }
    draw_wood_pill(1396, 20, 186, 38, ptag, F_SUB, pfg, pbg, pbd);

    snprintf(buf, sizeof(buf), "MASTERY  %5.1f", fr->mastery);
    draw_text_shad(F_HEAD, 1618, 24, buf, COL_BONE, COL_OAK_SHAD);

    /* 2. 3x Zoomed DawnLike Dungeon Viewport */
    render_dungeon_3x(rh, fr, out_fi, is_danger);
    if (!show_end_card) {
        draw_toasts();
    }
    if ((fr->event_flags & (NH_EV_DEATH | NH_EV_ASCEND)) && !show_end_card) {
        int bx = 120, by = 738, bw = 1200, bh = 72;
        fill_rect_alpha(bx + 5, by + 5, bw, bh, rgb(8, 7, 6), 170);
        fill_rect(bx, by, bw, bh, rgb(74, 55, 39));
        stroke_rect(bx, by, bw, bh, 3, rgb(122, 92, 64));
        fill_rect(bx + 6, by + 6, bw - 12, bh - 12, rgb(206, 190, 152));
        if (fr->event_flags & NH_EV_ASCEND) {
            snprintf(buf, sizeof(buf), "ASCENDED!   MASTERY 100.0 / 100   |   SCORE %d", rh->final_score);
            draw_text_a(F_HEAD, bx + 28, by + 20, buf, COL_INK, 255, bx + bw - 20);
        } else {
            snprintf(buf, sizeof(buf), "KILLED BY: %s  (%s on %s, XL %d, AC %+d)",
                rh->killer, nh_how_name(rh->how_done), loc, fr->xl, fr->ac);
            draw_text_a(F_SUB, bx + 28, by + 24, buf, COL_INK_RED, 255, bx + bw - 20);
        }
    }

    /* 3. Bottom Adventure Chronicle */
    if (fr->verb >= 0 && fr->verb < 26) {
        if (fr->dirkey > 0) {
            snprintf(buf, sizeof(buf), "ACTION: %s ('%c')", NH_VERB_NAME[fr->verb], (char)fr->dirkey);
        } else {
            snprintf(buf, sizeof(buf), "ACTION: %s", NH_VERB_NAME[fr->verb]);
        }
    } else {
        snprintf(buf, sizeof(buf), "EPISODE START");
    }
    fill_rect(1112, 864, 296, 30, rgb(184, 166, 130));
    stroke_rect(1112, 864, 296, 30, 2, rgb(120, 98, 70));
    draw_text_a(F_TINY, 1126, 870, buf, COL_INK, 255, 1400);

    int start_i = g_log_n > 5 ? g_log_n - 5 : 0;
    for (int i = start_i; i < g_log_n; i++) {
        int row = i - start_i;
        int ly = 911 + row * 26;
        int is_latest = (i == g_log_n - 1);
        RGB lc = is_latest ? COL_INK : (i >= g_log_n - 2 ? COL_INK_MID : COL_INK_MUTE);
        if (g_log[i].kind == 1 && is_latest) { lc = COL_INK_RED; }
        else if (g_log[i].kind == 2) { lc = COL_INK_ACH; }
        snprintf(buf, sizeof(buf), "[T%5d]", g_log[i].turn);
        draw_text(F_TINY, 30, ly + 2, buf, COL_INK_MUTE);
        draw_text_a(F_LOG, 114, ly, g_log[i].text, lc, 255, 1406);
    }

    /* 4. Right Character Sheet (Aged Parchment) */
    int px = 1466, pw = 420;
    uint16_t ptid = (g_poly_mon >= 0 && g_poly_mon < NH_NUMMONS)
        ? g_dl.mon[g_poly_mon][anim]
        : g_dl.hero_role[rh->role_idx % 13][anim];
    blit_tile_3x(px + 12, 116, ptid, 0, 0, W, H, 255, 255, 255, 255);

    const char* disp_name = (g_poly_mon >= 0 && g_poly_label[0]) ? g_poly_label : rname;
    draw_text_a(F_GOTHIC, px + 86, 102, disp_name, COL_INK, 255, px + pw);
    snprintf(buf, sizeof(buf), "XL %d  (MAX %d)     AC %+d", fr->xl, fr->max_xp, fr->ac);
    draw_text(F_SUB, px + 86, 136, buf, COL_INK_MUTE);
    snprintf(buf, sizeof(buf), "GOLD %d     SCORE %d", fr->gold, fr->score);
    draw_text(F_TINY, px + 86, 158, buf, COL_INK_MUTE);

    draw_text(F_SUB, px, 193, "HP", COL_INK);
    draw_wood_bar(px + 36, 194, pw - 132, 20, hp_f,
        rgb(176, 68, 62), rgb(146, 48, 44), rgb(104, 32, 30));
    snprintf(buf, sizeof(buf), "%3d/%-3d", fr->hp, fr->hpmax);
    draw_text(F_SUB, px + pw - 88, 193, buf, is_danger ? COL_INK_RED : COL_INK);

    float en_f = fr->enemax > 0 ? (float)fr->ene / (float)fr->enemax : 0.0f;
    draw_text(F_SUB, px, 223, "MP", COL_INK);
    draw_wood_bar(px + 36, 224, pw - 132, 20, en_f,
        rgb(84, 114, 152), rgb(58, 84, 120), rgb(38, 58, 86));
    snprintf(buf, sizeof(buf), "%3d/%-3d", fr->ene, fr->enemax);
    draw_text(F_SUB, px + pw - 88, 223, buf, COL_INK_MUTE);

    char stxt[4][32];
    snprintf(stxt[0], 32, "FOOD %d", fr->food_units);
    snprintf(stxt[1], 32, "HEAL %d", fr->heal_pots);
    snprintf(stxt[2], 32, "DISC %d", fr->discoveries);
    snprintf(stxt[3], 32, "MIN AC %+d", fr->min_ac);
    for (int i = 0; i < 4; i++) {
        int vx = px + (i % 2) * (pw / 2);
        int vy = 256 + (i / 2) * 24;
        blit_rgba_clip(vx, vy + 2, g_ui.stat16 + (size_t)i * 1024u, 16, 16, 0, 0, W, H, 255);
        draw_text(F_TINY, vx + 22, vy, stxt[i], COL_INK_MUTE);
    }

    /* Mastery Ledger */
    snprintf(buf, sizeof(buf), "BALROG  %.3f", fr->balrog);
    draw_text(F_TINY, px + pw - 132, 334, buf, COL_INK_MUTE);
    snprintf(buf, sizeof(buf), "%5.2f", fr->mastery);
    draw_text(F_BIG, px, 354, buf, COL_INK);
    draw_text(F_SUB, px + 108, 370, "/ 100", COL_INK_MUTE);

    int req_xl = 1 + ((fr->depth > 1 ? fr->depth : 1) - 1) / 2;
    if (req_xl > 12) { req_xl = 12; }
    int is_rdy = fr->xl >= req_xl;
    fill_rect(px + 186, 362, pw - 186, 30, rgb(184, 166, 130));
    stroke_rect(px + 186, 362, pw - 186, 30, 2, rgb(120, 98, 70));
    if (is_rdy) { snprintf(buf, sizeof(buf), "READY: XL %d >= %d", fr->xl, req_xl); }
    else { snprintf(buf, sizeof(buf), "LOW XL (%d < %d)", fr->xl, req_xl); }
    draw_text_a(F_TINY, px + 198, 368, buf, is_rdy ? COL_INK : COL_INK_RED, 255, px + pw - 6);

    draw_wood_bar(px, 400, pw, 18, fr->mastery / 100.0f,
        rgb(146, 104, 62), rgb(118, 80, 44), rgb(84, 56, 30));

    struct { const char* name; float val; float mx; } comps[6] = {
        {"EXPLORE", fr->c_explore, 5.0f},
        {"READINESS", fr->c_ready, 35.0f},
        {"DEPTH*XL", fr->c_dx, 15.0f},
        {"ARMOR", fr->c_armor, 10.0f},
        {"BRANCHES", fr->c_branch, 15.0f},
        {"GEHENNOM", fr->c_deep, 10.0f},
    };
    int sub_w = (pw - 18) / 2;
    for (int i = 0; i < 6; i++) {
        int cx = px + (i % 2) * (sub_w + 18);
        int cy = 428 + (i / 2) * 38;
        draw_text(F_TINY, cx, cy, comps[i].name, COL_INK_MUTE);
        snprintf(buf, sizeof(buf), "%4.1f/%3.0f", comps[i].val, comps[i].mx);
        draw_text(F_TINY, cx + sub_w - 66, cy, buf, COL_INK);
        draw_wood_bar(cx, cy + 18, sub_w, 11, comps[i].val / comps[i].mx,
            rgb(150, 114, 72), rgb(120, 88, 52), rgb(86, 62, 36));
    }

    /* Dungeon Milestones 4x2 */
    static const char* MS_LBL[8] = {
        "MINES", "TOWN", "SOKOBAN", "SOKO 4/4",
        "MEDUSA", "CASTLE", "GEHENNOM", "AMULET"
    };
    int ms_on[8] = {
        (fr->special_seen & 8) != 0,
        (fr->special_seen & 64) != 0,
        (fr->special_seen & 4) != 0,
        fr->soko_floors >= 4,
        (fr->special_seen & 1) != 0,
        (fr->special_seen & 2) != 0,
        (fr->special_seen & (16 | 32)) != 0,
        (fr->event_flags & NH_EV_ASCEND) != 0
    };
    int cell_w = pw / 4;
    for (int i = 0; i < 8; i++) {
        int cx = px + (i % 4) * cell_w + (cell_w - 54) / 2;
        int cy = 642 + (i / 4) * 84;
        RGB bg_s = ms_on[i] ? rgb(78, 60, 42) : rgb(178, 162, 128);
        RGB bd_s = ms_on[i] ? rgb(138, 96, 56) : rgb(136, 118, 88);
        fill_rect(cx, cy, 54, 54, bg_s);
        stroke_rect(cx, cy, 54, 54, 2, bd_s);
        const uint8_t* ic = g_ui.icons32 + (size_t)(ms_on[i] ? i : (i + 8)) * 32u * 32u * 4u;
        blit_rgba_clip(cx + 11, cy + 11, ic, 32, 32, 0, 0, W, H, 255);
        int lw = measure_text(F_TINY, MS_LBL[i]);
        draw_text(F_TINY, cx + (54 - lw) / 2, cy + 58, MS_LBL[i],
            ms_on[i] ? COL_INK : COL_INK_MUTE);
    }

    /* Floor Cartography Minimap */
    snprintf(buf, sizeof(buf), "CARTOGRAPHY   (D%d / MAX D%d)", fr->dlevel, fr->max_depth);
    draw_text(F_TINY, px, 828, buf, COL_INK_MUTE);
    draw_minimap(fr, px + 4, 856, pw - 8, 188);

    /* 5. Final Episode Mastery Parchment Card */
    if (show_end_card) {
        int cx = VP_X + (VP_W - UI_CARD_W) / 2;
        int cy = VP_Y + (VP_H - UI_CARD_H) / 2;
        fill_rect_alpha(cx + 8, cy + 8, UI_CARD_W, UI_CARD_H, rgb(8, 7, 6), 175);
        blit_rgb_alpha(cx, cy, g_ui.autopsy_card, UI_CARD_W, UI_CARD_H, 255);
        int tx = cx + 48, ty = cy + 118;
        snprintf(buf, sizeof(buf), "Role: %s   |   Episode #%u   |   Seed %016llx",
            rname, rh->episode_id, (unsigned long long)rh->game_seed);
        draw_text_a(F_HEAD, tx, ty, buf, COL_INK, 255, cx + UI_CARD_W - 40);
        ty += 44;
        snprintf(buf, sizeof(buf), "Killed by: %s   |   Outcome: %s",
            rh->killer, nh_how_name(rh->how_done));
        draw_text_a(F_HEAD, tx, ty, buf,
            rh->how_done == 15 ? COL_INK : COL_INK_RED, 255, cx + UI_CARD_W - 40);
        ty += 52;
        snprintf(buf, sizeof(buf), "MASTERY  %6.2f / 100     BALROG  %.4f     SCORE  %d",
            rh->mastery, rh->balrog, rh->final_score);
        draw_text_a(F_HEAD, tx, ty, buf, COL_INK, 255, cx + UI_CARD_W - 40);
        ty += 46;
        snprintf(buf, sizeof(buf),
            "Max Depth: D%d   |   Max XL: %d   |   Best AC: %+d   |   Turns: %d   |   Achievements: %d",
            rh->max_depth, rh->max_xp, rh->min_ac, rh->final_turns, g_ach_total);
        draw_text_a(F_SUB, tx, ty, buf, COL_INK_MID, 255, cx + UI_CARD_W - 40);
        ty += 46;
        snprintf(buf, sizeof(buf),
            "Exp %.1f/5 | Ready %.1f/35 | D*XL %.1f/15 | Arm %.1f/10 | Br %.1f/15 | Geh %.1f/10",
            fr->c_explore, fr->c_ready, fr->c_dx, fr->c_armor, fr->c_branch, fr->c_deep);
        draw_text_a(F_LOG, tx, ty, buf, COL_INK, 255, cx + UI_CARD_W - 40);
        ty += 42;
        snprintf(buf, sizeof(buf),
            "Branches: Mines=%d fl (%s)  |  Sokoban=%d/4  |  Medusa=%s  |  Castle=%s  |  Gehennom=%s",
            rh->mines_floors, (rh->special_seen & 64) ? "Minetown" : "no MT",
            rh->soko_floors,
            (rh->special_seen & 1) ? "YES" : "no",
            (rh->special_seen & 2) ? "YES" : "no",
            (rh->special_seen & (16 | 32)) ? "YES" : "no");
        draw_text_a(F_LOG, tx, ty, buf, COL_INK_MID, 255, cx + UI_CARD_W - 40);
        ty += 56;
        draw_text_a(F_TINY, tx, ty,
            "DawnLike 16x16 Tiles by DragonDePlatino & DawnBringer (CC-BY 4.0)  |  Kenney Pixel UI (CC0)  |  CC0 RPG Audio",
            COL_INK_MUTE, 255, cx + UI_CARD_W - 40);
    }
}

void save_ppm(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { return; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    fwrite(g_fb, 1, (size_t)W * H * 3, f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.nhrec> <out.mp4> [--max-seconds S] [--qa-dir DIR] "
            "[--tiles PATH] [--ui PATH] [--events-out PATH]\n", argv[0]);
        return 1;
    }
    const char* rec_path = argv[1];
    const char* mp4_path = argv[2];
    double max_seconds = 135.0;
    const char* qa_dir = NULL;
    const char* tiles_path = "resources/dawnlike/dawnlike_nh.bin";
    const char* ui_path = "resources/dawnlike/dawnlike_ui_b.bin";
    const char* events_path = NULL;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--max-seconds") == 0 && i + 1 < argc) { max_seconds = atof(argv[++i]); }
        else if (strcmp(argv[i], "--qa-dir") == 0 && i + 1 < argc) { qa_dir = argv[++i]; }
        else if (strcmp(argv[i], "--tiles") == 0 && i + 1 < argc) { tiles_path = argv[++i]; }
        else if (strcmp(argv[i], "--ui") == 0 && i + 1 < argc) { ui_path = argv[++i]; }
        else if (strcmp(argv[i], "--events-out") == 0 && i + 1 < argc) { events_path = argv[++i]; }
    }

    load_dawnlike(tiles_path);
    load_ui_pack(ui_path);

    FILE* rf = fopen(rec_path, "rb");
    assert(rf && "Cannot open .nhrec");
    NhRecHeader rh;
    assert(fread(&rh, sizeof(rh), 1, rf) == 1 && rh.magic == NHREC_MAGIC && rh.version == NHREC_VER);
    NhRecFrame* frames = (NhRecFrame*)malloc(
        (size_t)(rh.num_frames > 0 ? rh.num_frames : 1) * sizeof(NhRecFrame));
    assert(frames);
    if (rh.num_frames > 0) {
        assert(fread(frames, sizeof(NhRecFrame), rh.num_frames, rf) == rh.num_frames);
    }
    fclose(rf);

    int* ach_tiers = (int*)calloc((size_t)rh.num_frames, sizeof(int));
    int* reps = (int*)calloc((size_t)rh.num_frames, sizeof(int));
    uint64_t scan_mask = 0;
    for (uint32_t i = 0; i < rh.num_frames; i++) {
        ach_tiers[i] = scan_frame_achievements(i > 0 ? &frames[i - 1] : NULL, &frames[i], &scan_mask, 0);
    }
    for (uint32_t i = 0; i < rh.num_frames; i++) {
        uint32_t ev = frames[i].event_flags;
        int r = 1;
        if (i == 0) { r = 30; }
        if (ev & NH_EV_ASCEND) { r = 150; }
        else if (ev & NH_EV_DEATH) { r = 90; }
        else {
            if (ach_tiers[i] >= 2 && r < 24) { r = 24; }
            else if (ach_tiers[i] == 1 && r < 16) { r = 16; }
            if ((ev & NH_EV_SPECIAL) && r < 22) { r = 22; }
            if ((ev & NH_EV_NEW_BRANCH) && r < 20) { r = 20; }
            if ((ev & NH_EV_LEVEL_UP) && r < 14) { r = 14; }
            if ((ev & NH_EV_NEW_FLOOR) && r < 10) { r = 10; }
            if ((ev & NH_EV_AC_IMPROVE) && r < 9) { r = 9; }
            if ((ev & NH_EV_DAMAGE_BIG) && r < 8) { r = 8; }
            if ((ev & NH_EV_KILL) && r < 6) { r = 6; }
            if ((ev & NH_EV_LOW_HP) && r < 5) { r = 5; }
            if ((ev & (NH_EV_COMBAT | NH_EV_ITEM_ACTION)) && r < 3) { r = 3; }
        }
        reps[i] = r;
    }
    for (uint32_t i = 0; i < rh.num_frames; i++) {
        int is_peak = ach_tiers[i] >= 1 ||
            (frames[i].event_flags & (NH_EV_DEATH | NH_EV_ASCEND | NH_EV_SPECIAL | NH_EV_NEW_BRANCH));
        if (!is_peak) { continue; }
        int lead_pre = (ach_tiers[i] >= 2 || (frames[i].event_flags & NH_EV_DEATH)) ? 8 : 5;
        int lead_post = ach_tiers[i] >= 2 ? 12 : 7;
        for (int k = 1; k <= lead_pre && (int)i - k >= 1; k++) {
            int fr_min = k <= 3 ? 5 : 3;
            if (reps[i - (uint32_t)k] < fr_min) { reps[i - (uint32_t)k] = fr_min; }
        }
        for (int k = 1; k <= lead_post && i + (uint32_t)k < rh.num_frames; k++) {
            int fr_min = k <= 5 ? 5 : 3;
            if (reps[i + (uint32_t)k] < fr_min) { reps[i + (uint32_t)k] = fr_min; }
        }
    }

    long end_card_frames = 120;
    long cap_frames = max_seconds > 0.0 ? ((long)(max_seconds * (double)FPS) - end_card_frames) : 0;
    long tot_out = 0;
    for (uint32_t i = 0; i < rh.num_frames; i++) { tot_out += reps[i]; }
    if (cap_frames > 450 && tot_out > cap_frames) {
        long plain = 0;
        for (uint32_t i = 1; i + 1 < rh.num_frames; i++) {
            if (reps[i] == 1 && frames[i].event_flags == 0 && ach_tiers[i] == 0) { plain++; }
        }
        long need_drop = tot_out - cap_frames;
        if (plain > 0 && need_drop > 0) {
            double keep_p = 1.0 - (double)need_drop / (double)plain;
            if (keep_p < 0.22) { keep_p = 0.22; }
            double acc = 0.0;
            tot_out = 0;
            for (uint32_t i = 0; i < rh.num_frames; i++) {
                if (i > 0 && i + 1 < rh.num_frames && reps[i] == 1 &&
                        frames[i].event_flags == 0 && ach_tiers[i] == 0) {
                    acc += keep_p;
                    if (acc >= 1.0) { acc -= 1.0; reps[i] = 1; }
                    else { reps[i] = 0; }
                }
                tot_out += reps[i];
            }
        }
        if (tot_out > cap_frames) {
            double sc = (double)cap_frames / (double)tot_out;
            for (uint32_t i = 0; i < rh.num_frames; i++) {
                uint32_t ev = frames[i].event_flags;
                if (ev & (NH_EV_DEATH | NH_EV_ASCEND)) { continue; }
                int nr = (int)round((double)reps[i] * sc);
                if (ach_tiers[i] >= 2) { reps[i] = nr < 16 ? 16 : nr; }
                else if (ach_tiers[i] == 1 || (ev & (NH_EV_SPECIAL | NH_EV_NEW_BRANCH))) {
                    reps[i] = nr < 12 ? 12 : nr;
                } else if (reps[i] > 2) {
                    reps[i] = nr < 2 ? 2 : nr;
                }
            }
        }
    }

    FILE* evf = events_path ? fopen(events_path, "w") : NULL;
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
        "/home/felix/.local/bin/ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 "
        "-s %dx%d -r %d -i - -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p "
        "-movflags +faststart \"%s\"", W, H, FPS, mp4_path);
    FILE* ff = popen(cmd, "w");
    assert(ff && "popen ffmpeg failed");

    long written = 0;
    int saved_toast_qa = 0;
    uint32_t qa_mid = rh.num_frames / 2;
    uint32_t qa_hi = rh.num_frames > 2 ? rh.num_frames - 2 : 0;

    for (uint32_t i = 0; i < rh.num_frames; i++) {
        const NhRecFrame* prev = i > 0 ? &frames[i - 1] : NULL;
        for (int m = 0; m < frames[i].msg_count; m++) {
            push_log_msg(frames[i].msgs[m], frames[i].turn, 0);
        }
        update_polymorph_state(&frames[i]);
        int at = scan_frame_achievements(prev, &frames[i], &g_ach_mask, 1);
        if (reps[i] <= 0) { continue; }
        emit_audio_events(evf, written, prev, &frames[i], at);

        for (int r = 0; r < reps[i]; r++) {
            tick_toasts();
            render_frame(&rh, &frames[i], reps[i], at, (int)written, 0);
            if (qa_dir) {
                char qp[512];
                if (i == 0 && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_01_start.ppm", qa_dir);
                    save_ppm(qp);
                } else if (!saved_toast_qa && g_toasts[0].active && g_toasts[0].age == 14) {
                    snprintf(qp, sizeof(qp), "%s/qa_02_toast.ppm", qa_dir);
                    save_ppm(qp);
                    saved_toast_qa = 1;
                } else if (i == qa_mid && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_03_mid.ppm", qa_dir);
                    save_ppm(qp);
                } else if (i == qa_hi && r == 0) {
                    snprintf(qp, sizeof(qp), "%s/qa_04_predeath.ppm", qa_dir);
                    save_ppm(qp);
                }
            }
            assert(fwrite(g_fb, 1, (size_t)W * H * 3, ff) == (size_t)W * H * 3);
            written++;
        }
    }

    if (rh.num_frames > 0) {
        render_frame(&rh, &frames[rh.num_frames - 1], 120, 0, (int)written, 1);
        if (qa_dir) {
            char qp[512];
            snprintf(qp, sizeof(qp), "%s/qa_05_autopsy.ppm", qa_dir);
            save_ppm(qp);
        }
        for (int r = 0; r < end_card_frames; r++) {
            fwrite(g_fb, 1, (size_t)W * H * 3, ff);
            written++;
        }
    }
    if (evf) { fclose(evf); }
    int rc = pclose(ff);
    fprintf(stderr, "[nh_render OptionB] %s | %u dec -> %ld frames (%.1fs @ 30fps) | %d ach | rc=%d\n",
        mp4_path, rh.num_frames, written, (double)written / (double)FPS, g_ach_total, rc);
    return rc == 0 ? 0 : 1;
}
