#!/usr/bin/env python3
"""v2 Single-frame DawnLike cohesive medieval RPG UI mockup generator.
Generates TWO zero-neon, zero-purple, zero-yellow-dashboard candidates on the
exact same rich gameplay frame at 3x (48x48 px/tile) zoom:
  Option A: Stone & Hammered Bronze Pixel RPG UI (Michele "Buch" Bucelli's
            Golden UI — drawn in DawnBringer's DB32 palette, exact sibling of DawnLike!)
  Option B: Carved Oak Wood & Aged Parchment Grimoire UI (Kenney's CC0 Pixel UI Pack
            Ancient wood + parchment 9-slices with dark sepia ink!)
"""
import math
import os
import struct
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageEnhance

ROOT = "/home/felix/puffertank/puffer_nethack"
DL = os.path.join(ROOT, "resources/dawnlike")
FONTS = os.path.join(ROOT, "resources/fonts")
UI = os.path.join(ROOT, "resources/ui_packs")
OUT_DIR = "/home/felix/.gemini/antigravity/brain/7ab54e67-b232-47bb-846a-888436bed414"

W, H = 1920, 1080

# Load fonts — medieval pixel-blackletter title + crisp pixel-RPG body
F_GOTHIC_LG = ImageFont.truetype(os.path.join(FONTS, "Jacquard24-Regular.ttf"), 44)
F_GOTHIC_MD = ImageFont.truetype(os.path.join(FONTS, "Jacquard24-Regular.ttf"), 32)
F_HEAD_PX   = ImageFont.truetype(os.path.join(FONTS, "Jersey10-Regular.ttf"), 28)
F_SUB_PX    = ImageFont.truetype(os.path.join(FONTS, "Jersey10-Regular.ttf"), 22)
F_BODY_PX   = ImageFont.truetype(os.path.join(FONTS, "Jersey10-Regular.ttf"), 20)
F_TINY_PX   = ImageFont.truetype(os.path.join(FONTS, "Jersey10-Regular.ttf"), 17)
F_LOG_PX    = ImageFont.truetype(os.path.join(FONTS, "PixelifySans.ttf"), 19)
F_BIG_PX    = ImageFont.truetype(os.path.join(FONTS, "Jersey10-Regular.ttf"), 42)
F_SERIF_HD  = ImageFont.truetype(os.path.join(FONTS, "Almendra-Bold.ttf"), 24)
F_SERIF_LG  = ImageFont.truetype(os.path.join(FONTS, "Almendra-Bold.ttf"), 34)
F_SERIF_BD  = ImageFont.truetype(os.path.join(FONTS, "Almendra-Regular.ttf"), 20)
F_SERIF_SM  = ImageFont.truetype(os.path.join(FONTS, "Almendra-Bold.ttf"), 17)

# Load DawnLike sheets & compiled atlas
GUI0    = Image.open(os.path.join(DL, "GUI/GUI0.png")).convert("RGBA")
DECOR0  = Image.open(os.path.join(DL, "Objects/Decor0.png")).convert("RGBA")
GROUND0 = Image.open(os.path.join(DL, "Objects/Ground0.png")).convert("RGBA")
ITEMS = {
    "LongWep":  Image.open(os.path.join(DL, "Items/LongWep.png")).convert("RGBA"),
    "ShortWep": Image.open(os.path.join(DL, "Items/ShortWep.png")).convert("RGBA"),
    "Shield":   Image.open(os.path.join(DL, "Items/Shield.png")).convert("RGBA"),
    "Money":    Image.open(os.path.join(DL, "Items/Money.png")).convert("RGBA"),
    "Food":     Image.open(os.path.join(DL, "Items/Food.png")).convert("RGBA"),
    "Potion":   Image.open(os.path.join(DL, "Items/Potion.png")).convert("RGBA"),
    "Scroll":   Image.open(os.path.join(DL, "Items/Scroll.png")).convert("RGBA"),
    "Hat":      Image.open(os.path.join(DL, "Items/Hat.png")).convert("RGBA"),
    "Amulet":   Image.open(os.path.join(DL, "Items/Amulet.png")).convert("RGBA"),
    "Rock":     Image.open(os.path.join(DL, "Items/Rock.png")).convert("RGBA"),
    "Chest0":   Image.open(os.path.join(DL, "Items/Chest0.png")).convert("RGBA"),
}
HUM0 = Image.open(os.path.join(DL, "Characters/Humanoid0.png")).convert("RGBA")
PIT0 = Image.open(os.path.join(DL, "Objects/Pit0.png")).convert("RGBA")

# Load Buch Golden UI (strip pure white sheet background to alpha=0)
def load_buch_sheet():
    im = Image.open(os.path.join(UI, "golden_ui_0.png")).convert("RGBA")
    px = im.load()
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, a = px[x, y]
            if r == 255 and g == 255 and b == 255:
                px[x, y] = (0, 0, 0, 0)
    return im

BUCH = load_buch_sheet()

# Load Kenney Ancient 9-slices (CC0) + Lamoot parchment paper grain
K_BROWN = Image.open(os.path.join(UI, "pixel_ui_pack/9-Slice/Ancient/brown.png")).convert("RGBA")
K_TAN   = Image.open(os.path.join(UI, "pixel_ui_pack/9-Slice/Ancient/tan.png")).convert("RGBA")
K_GREY  = Image.open(os.path.join(UI, "pixel_ui_pack/9-Slice/Ancient/grey.png")).convert("RGBA")
PAPER_TEX = Image.open(os.path.join(UI, "rpg_gui_v1/paper background.png")).convert("RGB")

def load_atlas(path):
    data = open(path, "rb").read()
    off = 0
    magic, ver, n_tiles = struct.unpack_from("<III", data, off); off += 12
    def read_pairs(n):
        nonlocal off
        res = [struct.unpack_from("<HH", data, off + i*4) for i in range(n)]
        off += n * 4
        return res
    hero_role = read_pairs(13)
    mon = read_pairs(381)
    obj = read_pairs(453)
    corpse = read_pairs(16)
    cmap = read_pairs(96)
    explode = read_pairs(7)
    wall_theme = [struct.unpack_from("<16H", data, off + i*32) for i in range(6)]; off += 6*32
    floor_theme = [struct.unpack_from("<4H", data, off + i*8) for i in range(6)]; off += 6*8
    water_tile = struct.unpack_from("<HH", data, off); off += 4
    lava_tile = struct.unpack_from("<HH", data, off); off += 4
    invis_tile = struct.unpack_from("<HH", data, off); off += 4
    mon_names = [data[off+i*32:off+(i+1)*32].split(b"\x00",1)[0].decode("ascii","ignore") for i in range(381)]
    off += 381 * 32
    tiles = [Image.frombytes("RGBA", (16, 16), data[off + i*1024 : off + (i+1)*1024]) for i in range(n_tiles)]
    return dict(hero_role=hero_role, mon=mon, obj=obj, corpse=corpse, cmap=cmap,
                explode=explode, wall_theme=wall_theme, floor_theme=floor_theme,
                water_tile=water_tile, lava_tile=lava_tile, invis_tile=invis_tile,
                mon_names=mon_names, tiles=tiles)

ATLAS = load_atlas(os.path.join(DL, "dawnlike_nh.bin"))

def read_nhrec_frame(path, target_idx):
    data = open(path, "rb").read()
    magic, ver, nframes, ep_id = struct.unpack_from("<IIII", data, 0)
    hdr_sz, stride = 240, 7188
    off = hdr_sz + target_idx * stride
    f = struct.unpack_from("<II31i8f", data, off)
    base = off + 164
    chars = data[base : base + 1659]
    colors = data[base + 1659 : base + 3318]
    glyphs = struct.unpack_from("<1659H", data, base + 3318)
    # Gather recent real messages leading up to target_idx
    recent = []
    for fi in range(max(0, target_idx - 35), target_idx + 1):
        o = hdr_sz + fi * stride
        ff = struct.unpack_from("<II31i8f", data, o)
        b = o + 164
        mc = data[b + 6636]
        for m in range(min(mc, 4)):
            s = data[b + 6637 + m*96 : b + 6637 + (m+1)*96].split(b"\x00",1)[0].decode("latin1","replace").strip()
            if s and not s.startswith("What do you want to write") and not s.startswith("What do you want to put"):
                if not recent or recent[-1][1] != s:
                    recent.append((ff[2], s))
    return dict(
        nframes=nframes, ep_id=ep_id, dec=f[0], ev=f[1], turn=f[2], verb=f[3],
        dnum=f[6], dlevel=f[7], depth=f[8], hp=f[9], hpmax=f[10], ene=f[11], enemax=f[12],
        ac=f[13], xl=f[14], gold=f[16], score=f[17], hunger=f[18],
        hero_x=f[20], hero_y=f[21], special=f[22], soko=f[23], mines=f[24],
        max_depth=f[25], max_xp=f[26], min_ac=f[27], pray=f[28], food=f[29],
        heal=f[30], disc=f[31], enh=f[32],
        mastery=f[33], c_exp=f[34], c_rdy=f[35], c_dx=f[36], c_arm=f[37], c_br=f[38], c_dp=f[39], balrog=f[40],
        chars=chars, colors=colors, glyphs=glyphs, recent=recent[-6:]
    )

def tile16(sheet, c, r, scale=2):
    t = sheet.crop((c*16, r*16, (c+1)*16, (r+1)*16))
    return t.resize((16*scale, 16*scale), Image.NEAREST) if scale != 1 else t

def tint_tile(im, mr, mg, mb):
    out = im.copy()
    px = out.load()
    for y in range(out.height):
        for x in range(out.width):
            r, g, b, a = px[x, y]
            if a:
                px[x, y] = (min(255, (r*mr)>>8), min(255, (g*mg)>>8), min(255, (b*mb)>>8), a)
    return out

def desaturate_dim(im, factor=0.45):
    rgb = im.convert("RGB")
    a = im.getchannel("A")
    rgb = ImageEnhance.Color(rgb).enhance(0.15)
    rgb = ImageEnhance.Brightness(rgb).enhance(factor)
    rgb.putalpha(a)
    return rgb

def draw_text_shadow(draw, xy, text, font, fill, shadow=(14, 13, 12), off=(2, 2)):
    x, y = xy
    if shadow is not None:
        draw.text((x + off[0], y + off[1]), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=fill)

# ===== SHARED 3x (48x48) DAWNLIKE DUNGEON VIEWPORT RENDERER =====
def render_dungeon_3x(canvas, fr, vx, vy, vw, vh, void_col=(14, 14, 13), theme_override=None):
    """Render pure, lush 3x (48x48 px/tile) DawnLike dungeon centered smoothly on hero."""
    ts = 48
    vis_cols = vw // ts
    vis_rows = vh // ts
    # Center the tile grid cleanly inside (vx, vy, vw, vh)
    ox = vx + (vw - vis_cols * ts) // 2
    oy = vy + (vh - vis_rows * ts) // 2

    d = ImageDraw.Draw(canvas)
    d.rectangle([vx, vy, vx + vw - 1, vy + vh - 1], fill=void_col)

    cam_x = max(0, min(79 - vis_cols, fr['hero_x'] - vis_cols // 2))
    cam_y = max(0, min(21 - vis_rows, fr['hero_y'] - vis_rows // 2))
    theme = theme_override if theme_override is not None else (
        4 if (fr['special'] & 1 and fr['dlevel'] >= 21) else (1 if fr['dlevel'] >= 12 else 0)
    )

    def is_wall(g): return 2360 <= g <= 2370
    def is_wd(g): return 2360 <= g <= 2375
    torch_tile = tile16(DECOR0, 0, 8, 3)
    pebble1 = tile16(GROUND0, 3, 0, 3)
    pebble2 = tile16(GROUND0, 5, 0, 3)

    for vr in range(vis_rows):
        r = cam_y + vr
        dy = oy + vr * ts
        for vc in range(vis_cols):
            c = cam_x + vc
            idx = r * 79 + c
            g = fr['glyphs'][idx]
            ch = fr['chars'][idx]
            dx = ox + vc * ts
            if g == 2359 and ch in (0, 32) and not (c == fr['hero_x'] and r == fr['hero_y']):
                continue

            # Subtle neutral warm torchlight falloff around hero (no purple!)
            dd = math.hypot(c - fr['hero_x'], r - fr['hero_y'])
            if dd < 6.5:
                u = 1.0 - dd / 6.5
                mr, mg, mb = int(236 + 32*u), int(232 + 24*u), int(224 + 12*u)
            else:
                mr, mg, mb = 210, 208, 206

            if is_wall(g):
                mask = 0
                if r > 0 and is_wd(fr['glyphs'][(r-1)*79 + c]): mask |= 1
                if c < 78 and is_wd(fr['glyphs'][r*79 + c + 1]): mask |= 2
                if r < 20 and is_wd(fr['glyphs'][(r+1)*79 + c]): mask |= 4
                if c > 0 and is_wd(fr['glyphs'][r*79 + c - 1]): mask |= 8
                t = ATLAS['tiles'][ATLAS['wall_theme'][theme][mask]].resize((ts, ts), Image.NEAREST)
                t = tint_tile(t, mr, mg, mb)
                canvas.paste(t, (dx, dy), t)
                if (mask & 4) == 0 and (mask & 10) == 10 and r < 20:
                    below = fr['glyphs'][(r+1)*79 + c]
                    if below in (2378, 2379) and ((c * 31 + r * 17 + fr['dlevel'] * 7) % 8 == 0):
                        canvas.paste(torch_tile, (dx, dy + 6), torch_tile)
                continue

            ci = (g - 2359) if (2359 <= g < 2455) else -1
            if ci not in (32, 33, 34, 41):
                is_corr = (ci in (21, 22) or ch == ord('#'))
                wall_above = (r > 0 and is_wall(fr['glyphs'][(r-1)*79 + c]))
                ft_id = ATLAS['floor_theme'][theme][2 if is_corr else (1 if wall_above else 0)]
                ft = ATLAS['tiles'][ft_id].resize((ts, ts), Image.NEAREST)
                if is_corr or ci == 20:
                    ft = tint_tile(ft, int(mr*0.78), int(mg*0.78), int(mb*0.78))
                else:
                    ft = tint_tile(ft, mr, mg, mb)
                canvas.paste(ft, (dx, dy), ft)
                if ci == 19 and not wall_above and ((c * 73 + r * 41 + fr['dlevel'] * 13) % 16 == 0):
                    pb = pebble1 if ((c + r) & 1) else pebble2
                    canvas.paste(pb, (dx, dy), pb)

            if ci >= 0:
                if ci in (0, 19, 20, 21, 22):
                    pass
                elif ci in (32, 41):
                    t = ATLAS['tiles'][ATLAS['water_tile'][0]].resize((ts, ts), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
                elif ci == 34:
                    t = ATLAS['tiles'][ATLAS['lava_tile'][0]].resize((ts, ts), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
                else:
                    t = ATLAS['tiles'][ATLAS['cmap'][ci][0]].resize((ts, ts), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
            elif 1906 <= g < 2359:
                t = ATLAS['tiles'][ATLAS['obj'][g - 1906][0]].resize((ts, ts), Image.NEAREST)
                canvas.paste(t, (dx, dy), t)
            elif 1144 <= g < 1525:
                t = ATLAS['tiles'][ATLAS['corpse'][(g - 1144) & 15][0]].resize((ts, ts), Image.NEAREST)
                canvas.paste(t, (dx, dy), t)
            elif 5595 <= g < 5976:
                t = ATLAS['tiles'][ATLAS['obj'][448][0]].resize((ts, ts), Image.NEAREST)
                canvas.paste(t, (dx, dy), t)
            elif g < 762 or (763 <= g < 1144):
                is_pet = (381 <= g < 762)
                m = (g - 381) if is_pet else ((g - 763) if g >= 763 else g)
                if 0 <= m < 381:
                    t = ATLAS['tiles'][ATLAS['mon'][m][0]].resize((ts, ts), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)

    # Draw Hero cleanly (subtle dark-ground contact shadow + crisp 3x sprite, NO neon box!)
    hx = ox + (fr['hero_x'] - cam_x) * ts
    hy = oy + (fr['hero_y'] - cam_y) * ts
    h_tid = ATLAS['hero_role'][11][0]
    h_spr = ATLAS['tiles'][h_tid].resize((ts, ts), Image.NEAREST)
    # Subtle warm ivory ground bracket ticks (2px thin, understated!)
    tc = (224, 214, 194)
    for (bx, by, sx, sy) in [(hx+1, hy+1, 1, 1), (hx+ts-2, hy+1, -1, 1), (hx+1, hy+ts-2, 1, -1), (hx+ts-2, hy+ts-2, -1, -1)]:
        d.line([(bx, by), (bx + sx*7, by)], fill=tc, width=2)
        d.line([(bx, by), (bx, by + sy*7)], fill=tc, width=2)
    canvas.paste(h_spr, (hx, hy), h_spr)
    return cam_x, cam_y, vis_cols, vis_rows

def draw_minimap(canvas, fr, x, y, w, h, cam_x, cam_y, vis_cols, vis_rows, bg_col, wall_col, floor_col, hero_col, mon_col, box_col):
    d = ImageDraw.Draw(canvas)
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=bg_col)
    ms = min(w // 79, h // 21)
    ms = max(2, ms)
    mx = x + (w - 79 * ms) // 2
    my = y + (h - 21 * ms) // 2
    def is_wall(g): return 2360 <= g <= 2370
    for r in range(21):
        for c in range(79):
            g = fr['glyphs'][r*79 + c]
            if g == 2359 and fr['chars'][r*79 + c] in (0, 32): continue
            mc = floor_col
            if is_wall(g): mc = wall_col
            elif 2359 <= g < 2455:
                ci = g - 2359
                if ci in (23, 24, 25, 26): mc = (210, 195, 165)
                elif ci in (32, 41): mc = (70, 102, 140)
                elif ci == 34: mc = (166, 62, 54)
            elif g < 381: mc = mon_col
            d.rectangle([mx + c*ms, my + r*ms, mx + (c+1)*ms - 1, my + (r+1)*ms - 1], fill=mc)
    # Camera viewport box
    d.rectangle([mx + cam_x*ms, my + cam_y*ms, mx + (cam_x + vis_cols)*ms - 1, my + (cam_y + vis_rows)*ms - 1],
                outline=box_col, width=1)
    # Hero pip
    d.rectangle([mx + fr['hero_x']*ms - 1, my + fr['hero_y']*ms - 1,
                 mx + fr['hero_x']*ms + ms, my + fr['hero_y']*ms + ms], fill=hero_col)

# ==============================================================================
# OPTION A: BUCH STONE & HAMMERED BRONZE PIXEL RPG UI (DB32 Palette)
# ==============================================================================
# Extract exact 32x32 9-slice pieces from Buch's Golden UI (already 2x crisp pixel art!)
def buch_recolor_stone(im, target_fill=(56, 53, 50)):
    """Darken Buch's raw #595652 stone interior slightly for effortless crisp ivory text contrast."""
    out = im.copy()
    px = out.load()
    for y in range(out.height):
        for x in range(out.width):
            r, g, b, a = px[x, y]
            if a > 0 and (r, g, b) == (89, 86, 82):
                px[x, y] = (*target_fill, a)
    return out

BUCH_TL = buch_recolor_stone(BUCH.crop(( 16,  40,  48,  72)))
BUCH_TC = buch_recolor_stone(BUCH.crop(( 49,  40,  81,  72)))
BUCH_TR = buch_recolor_stone(BUCH.crop(( 82,  40, 114,  72)))
BUCH_ML = buch_recolor_stone(BUCH.crop((478,  24, 510,  56)))
BUCH_MC = buch_recolor_stone(BUCH.crop((511,  24, 543,  56)))
BUCH_MR = buch_recolor_stone(BUCH.crop((544,  24, 576,  56)))
BUCH_BL = buch_recolor_stone(BUCH.crop((478,  80, 510, 112)))
BUCH_BC = buch_recolor_stone(BUCH.crop((511,  80, 543, 112)))
BUCH_BR = buch_recolor_stone(BUCH.crop((544,  80, 576, 112)))

# Single riveted dark-stone inventory slot from Buch SLOT_3x3 (38x38)
BUCH_SLOT = buch_recolor_stone(BUCH.crop((190, 292, 228, 330)), target_fill=(44, 42, 40))
BUCH_SLOT_LIT = BUCH.crop((316, 368, 354, 406)) # lighter pewter-stone active slot

# Metal-capped fill bar endcaps & track from Buch FILL_BAR_METAL (259..333, 40..60)
BUCH_BAR_L = BUCH.crop((258, 40, 272, 59))
BUCH_BAR_M = BUCH.crop((272, 40, 320, 59))
BUCH_BAR_R = BUCH.crop((320, 40, 335, 59))

def draw_buch_panel(canvas, x, y, w, h, fill_col=(56, 53, 50), scale=1):
    cs = 32 * scale
    def sc(im): return im.resize((im.width*scale, im.height*scale), Image.NEAREST) if scale != 1 else im
    tl, tc, tr = sc(BUCH_TL), sc(BUCH_TC), sc(BUCH_TR)
    ml, mr = sc(BUCH_ML), sc(BUCH_MR)
    bl, bc, br = sc(BUCH_BL), sc(BUCH_BC), sc(BUCH_BR)
    d = ImageDraw.Draw(canvas)
    # Interior fill (inset by 6*scale so corners stay transparent outside bronze frame)
    d.rectangle([x + 5*scale, y + 5*scale, x + w - 5*scale - 1, y + h - 5*scale - 1], fill=fill_col)
    # Top & bottom edges
    for xx in range(x + cs, x + w - cs, cs):
        cw = min(cs, x + w - cs - xx)
        t_c = tc.crop((0, 0, cw, cs))
        b_c = bc.crop((0, 0, cw, cs))
        canvas.paste(t_c, (xx, y), t_c)
        canvas.paste(b_c, (xx, y + h - cs), b_c)
    # Left & right edges
    for yy in range(y + cs, y + h - cs, cs):
        ch = min(cs, y + h - cs - yy)
        l_c = ml.crop((0, 0, cs, ch))
        r_c = mr.crop((0, 0, cs, ch))
        canvas.paste(l_c, (x, yy), l_c)
        canvas.paste(r_c, (x + w - cs, yy), r_c)
    # Corners
    canvas.paste(tl, (x, y), tl)
    canvas.paste(tr, (x + w - cs, y), tr)
    canvas.paste(bl, (x, y + h - cs), bl)
    canvas.paste(br, (x + w - cs, y + h - cs), br)

def draw_buch_bar(canvas, x, y, w, h, frac, top_col, mid_col, bot_col):
    """Riveted Buch metal-capped pixel RPG gauge with muted earthy bar fill."""
    frac = max(0.0, min(1.0, frac))
    # Scale left/right bronze rivets to match bar height cleanly
    ew = max(10, int(round(BUCH_BAR_L.width * (h / BUCH_BAR_L.height))))
    bl = BUCH_BAR_L.resize((ew, h), Image.NEAREST)
    br = BUCH_BAR_R.resize((ew, h), Image.NEAREST)
    bm = BUCH_BAR_M.resize((max(1, w - 2*ew), h), Image.NEAREST)
    canvas.paste(bm, (x + ew, y), bm)
    canvas.paste(bl, (x, y), bl)
    canvas.paste(br, (x + w - ew, y), br)
    # Fill inside the recessed track
    ix0, ix1 = x + ew - 2, x + w - ew + 2
    iy0, iy1 = y + max(3, h // 5), y + h - max(3, h // 5)
    fw = int(round((ix1 - ix0) * frac))
    if fw > 0:
        d = ImageDraw.Draw(canvas)
        ih = iy1 - iy0
        d.rectangle([ix0, iy0, ix0 + fw - 1, iy1 - 1], fill=mid_col)
        d.rectangle([ix0, iy0, ix0 + fw - 1, iy0 + max(1, ih // 4)], fill=top_col)
        d.rectangle([ix0, iy1 - max(1, ih // 4) - 1, ix0 + fw - 1, iy1 - 1], fill=bot_col)

def draw_buch_plaque(canvas, x, y, w, h, text, font, fg, bg=(42, 39, 36), border=(136, 92, 56)):
    d = ImageDraw.Draw(canvas)
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=(18, 17, 16))
    d.rectangle([x + 1, y + 1, x + w - 2, y + h - 2], fill=bg, outline=border, width=2)
    # Inner top highlight & bottom shade
    d.line([(x + 3, y + 3), (x + w - 4, y + 3)], fill=(68, 63, 58), width=1)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw_text_shadow(d, (x + (w - tw)//2, y + (h - th)//2 - bbox[1]), text, font, fg, shadow=(16, 15, 14), off=(1, 1))

def render_option_a_stone_bronze(fr, out_path):
    # ZERO purple, ZERO neon, ZERO bright yellow!
    VOID       = (14, 14, 13)    # pure neutral matte black
    STONE_BG   = (52, 49, 46)    # warm charcoal stone (Buch DB32)
    STONE_DARK = (38, 36, 34)    # recessed stone well
    STONE_LINE = (82, 77, 71)    # stone masonry divider
    IVORY      = (232, 224, 210) # primary warm bone-ivory text
    MUTED      = (166, 159, 148) # secondary weathered stone-silver text
    BRONZE_HI  = (184, 128, 72)  # antique bronze fill
    BRONZE_MD  = (148, 96, 52)
    BRONZE_DK  = (104, 66, 36)
    HP_HI, HP_MD, HP_DK = (188, 78, 72), (154, 54, 50), (108, 36, 34)
    MP_HI, MP_MD, MP_DK = (96, 126, 168), (68, 94, 134), (46, 64, 96)
    DANGER_TXT = (206, 108, 98)

    canvas = Image.new("RGB", (W, H), VOID)
    draw = ImageDraw.Draw(canvas)

    # 1. TOP HEADER BAR (x=8..1912, y=6..74)
    draw_buch_panel(canvas, 8, 6, W - 16, 68, fill_col=STONE_BG)
    sw_ic = tile16(ITEMS["LongWep"], 2, 1, 2)
    canvas.paste(sw_ic, (24, 24), sw_ic)
    draw_text_shadow(draw, (66, 16), "NetHack", F_GOTHIC_LG, IVORY)
    draw_text_shadow(draw, (248, 28), f"VALKYRIE   |   EP #{fr['ep_id']}   |   SEED 49A27940", F_SUB_PX, MUTED)

    draw_buch_plaque(canvas, 780, 20, 150, 38, f"MAIN  D{fr['dlevel']}", F_SUB_PX, IVORY)
    draw_text_shadow(draw, (952, 28), f"TURN {fr['turn']}    DEC {fr['dec']}", F_SUB_PX, MUTED)
    draw_buch_plaque(canvas, 1256, 20, 126, 38, "ACH  14", F_SUB_PX, IVORY)
    draw_buch_plaque(canvas, 1396, 20, 170, 38, "1.0x  LIVE", F_SUB_PX, MUTED)
    draw_text_shadow(draw, (1618, 24), f"MASTERY  {fr['mastery']:5.1f}", F_HEAD_PX, IVORY)

    # 2. DUNGEON VIEWPORT (x=8..1432, y=80..842 -> 1424x762, 100% pure 3x dungeon!)
    vp_x, vp_y, vp_w, vp_h = 8, 80, 1424, 762
    cam_x, cam_y, vis_cols, vis_rows = render_dungeon_3x(canvas, fr, vp_x + 12, vp_y + 12, vp_w - 24, vp_h - 24, void_col=VOID)
    # Draw Buch riveted bronze border OVER the outer edge of the viewport!
    # We only paste the border strips + corners (leaving interior transparent so dungeon shows through!)
    cs = 32
    def strip_interior(im):
        out = im.copy(); p = out.load()
        for yy in range(out.height):
            for xx in range(out.width):
                if p[xx, yy][:3] == (56, 53, 50): p[xx, yy] = (0, 0, 0, 0)
        return out
    for xx in range(vp_x + cs, vp_x + vp_w - cs, cs):
        cw = min(cs, vp_x + vp_w - cs - xx)
        t_c = strip_interior(BUCH_TC).crop((0, 0, cw, cs))
        b_c = strip_interior(BUCH_BC).crop((0, 0, cw, cs))
        canvas.paste(t_c, (xx, vp_y), t_c)
        canvas.paste(b_c, (xx, vp_y + vp_h - cs), b_c)
    for yy in range(vp_y + cs, vp_y + vp_h - cs, cs):
        ch = min(cs, vp_y + vp_h - cs - yy)
        l_c = strip_interior(BUCH_ML).crop((0, 0, cs, ch))
        r_c = strip_interior(BUCH_MR).crop((0, 0, cs, ch))
        canvas.paste(l_c, (vp_x, yy), l_c)
        canvas.paste(r_c, (vp_x + vp_w - cs, yy), r_c)
    for im_c, pos in [(BUCH_TL, (vp_x, vp_y)), (BUCH_TR, (vp_x + vp_w - cs, vp_y)),
                      (BUCH_BL, (vp_x, vp_y + vp_h - cs)), (BUCH_BR, (vp_x + vp_w - cs, vp_y + vp_h - cs))]:
        sc = strip_interior(im_c)
        canvas.paste(sc, pos, sc)

    # Subtle Achievement Toast preview (clean stone & bronze plaque — ZERO neon yellow!)
    tw, th = 560, 82
    tx, ty = vp_x + (vp_w - tw) // 2, vp_y + 22
    draw.rectangle([tx + 5, ty + 5, tx + tw + 5, ty + th + 5], fill=(8, 8, 8))
    draw_buch_panel(canvas, tx, ty, tw, th, fill_col=(46, 43, 40))
    sl_em = BUCH_SLOT_LIT.resize((54, 54), Image.NEAREST)
    canvas.paste(sl_em, (tx + 16, ty + 14), sl_em)
    cr = tile16(ITEMS["Hat"], 2, 3, 2)
    canvas.paste(cr, (tx + 27, ty + 25), cr)
    draw_text_shadow(draw, (tx + 84, ty + 14), "MILESTONE REACHED", F_TINY_PX, MUTED)
    draw_text_shadow(draw, (tx + 84, ty + 32), "DEEP DUNGEON D22 — ARCH-DUNGEON", F_SUB_PX, IVORY)
    draw_text_shadow(draw, (tx + 84, ty + 56), "Valkyrie reaches Depth 22 at Experience Level 14", F_TINY_PX, MUTED)

    # 3. BOTTOM ADVENTURE CHRONICLE (x=8..1432, y=848..1072)
    draw_buch_panel(canvas, 8, 848, 1424, 224, fill_col=STONE_BG)
    sc_ic = tile16(ITEMS["Scroll"], 1, 0, 2)
    canvas.paste(sc_ic, (24, 860), sc_ic)
    draw_text_shadow(draw, (64, 862), "Adventure Chronicle", F_GOTHIC_MD, IVORY)
    draw_buch_plaque(canvas, 1140, 860, 270, 32, "LAST ACTION: MELEE ATTACK", F_TINY_PX, IVORY)
    draw.line([(24, 898), (1412, 898)], fill=STONE_LINE, width=2)

    lines = fr['recent'][-5:]
    for idx, (turn, txt) in enumerate(lines):
        ly = 908 + idx * 28
        is_latest = (idx == len(lines) - 1)
        is_hit = ("hits!" in txt.lower() or "stings!" in txt.lower() or "kill" in txt.lower())
        col = DANGER_TXT if (is_hit and is_latest) else (IVORY if is_latest else (196, 189, 178) if idx >= len(lines)-2 else MUTED)
        draw_text_shadow(draw, (28, ly + 2), f"[T{turn:5d}]", F_TINY_PX, MUTED, off=(1,1))
        draw_text_shadow(draw, (112, ly), txt, F_LOG_PX, col, off=(1,1))

    draw.text((28, 1046), "Tiles: DawnLike by DragonDePlatino & DawnBringer (CC-BY 4.0)   |   UI: Buch Golden UI (CC-BY-SA)   |   CC0 RPG Audio",
              font=F_TINY_PX, fill=(122, 117, 109))

    # 4. RIGHT CHARACTER SHEET (x=1440..1912, y=80..1072)
    sx, sy, sw, sh = 1440, 80, 472, 992
    draw_buch_panel(canvas, sx, sy, sw, sh, fill_col=STONE_BG)
    px, pw = sx + 22, sw - 44
    y = sy + 20

    # Portrait inside Buch riveted stone slot (72x72) + Character Name/Class
    p_slot = BUCH_SLOT.resize((74, 74), Image.NEAREST)
    canvas.paste(p_slot, (px, y), p_slot)
    h_spr = ATLAS['tiles'][ATLAS['hero_role'][11][0]].resize((48, 48), Image.NEAREST)
    canvas.paste(h_spr, (px + 13, y + 13), h_spr)
    draw_text_shadow(draw, (px + 88, y + 0), "Valkyrie", F_GOTHIC_MD, IVORY)
    draw_text_shadow(draw, (px + 88, y + 34), f"XL {fr['xl']}  (MAX {fr['max_xp']})     AC {fr['ac']:+d}", F_SUB_PX, MUTED)
    draw_text_shadow(draw, (px + 88, y + 56), f"GOLD {fr['gold']}     SCORE {fr['score']}", F_TINY_PX, MUTED)
    y += 88

    # Riveted Buch HP & MP Bars
    hp_f = fr['hp'] / max(1, fr['hpmax'])
    draw_text_shadow(draw, (px, y + 1), "HP", F_SUB_PX, IVORY, off=(1,1))
    draw_buch_bar(canvas, px + 36, y, pw - 134, 22, hp_f, HP_HI, HP_MD, HP_DK)
    draw_text_shadow(draw, (px + pw - 90, y + 1), f"{fr['hp']:3d}/{fr['hpmax']:<3d}", F_SUB_PX, IVORY, off=(1,1))
    y += 30

    en_f = fr['ene'] / max(1, fr['enemax'])
    draw_text_shadow(draw, (px, y + 1), "MP", F_SUB_PX, IVORY, off=(1,1))
    draw_buch_bar(canvas, px + 36, y, pw - 134, 22, en_f, MP_HI, MP_MD, MP_DK)
    draw_text_shadow(draw, (px + pw - 90, y + 1), f"{fr['ene']:3d}/{fr['enemax']:<3d}", F_SUB_PX, MUTED, off=(1,1))
    y += 34

    # Compact RPG vitals row with DawnLike 16x16 icons (uniform ivory/stone text!)
    vitals = [
        (tile16(ITEMS["Food"], 0, 4, 1),   f"FOOD {fr['food']}"),
        (tile16(ITEMS["Potion"], 0, 0, 1), f"HEAL {fr['heal']}"),
        (tile16(ITEMS["Scroll"], 2, 0, 1), f"DISC {fr['disc']}"),
        (tile16(ITEMS["Shield"], 1, 0, 1), f"MIN AC {fr['min_ac']:+d}"),
    ]
    cw_v = pw // 2
    for i, (ic, txt) in enumerate(vitals):
        vx_i = px + (i % 2) * cw_v
        vy_i = y + (i // 2) * 24
        canvas.paste(ic, (vx_i, vy_i + 2), ic)
        draw_text_shadow(draw, (vx_i + 22, vy_i), txt, F_TINY_PX, MUTED, off=(1,1))
    y += 56
    draw.line([(px, y), (px + pw, y)], fill=STONE_LINE, width=2)
    y += 12

    # Mastery Rating (clean antique-bronze bar + 2x3 compact stone breakdown — NO rainbow!)
    draw_text_shadow(draw, (px, y), "Mastery", F_GOTHIC_MD, IVORY)
    draw_text_shadow(draw, (px + pw - 132, y + 10), f"BALROG  {fr['balrog']:.3f}", F_TINY_PX, MUTED, off=(1,1))
    y += 34
    draw_text_shadow(draw, (px, y - 4), f"{fr['mastery']:5.2f}", F_BIG_PX, IVORY)
    draw_text_shadow(draw, (px + 108, y + 12), "/ 100", F_SUB_PX, MUTED)
    req_xl = min(12, 1 + (max(1, fr['depth']) - 1) // 2)
    is_rdy = fr['xl'] >= req_xl
    draw_buch_plaque(canvas, px + 186, y + 4, pw - 186, 30,
                     f"READY: XL {fr['xl']} >= {req_xl}" if is_rdy else f"LOW XL ({fr['xl']} < {req_xl})",
                     F_TINY_PX, IVORY if is_rdy else DANGER_TXT)
    y += 42
    draw_buch_bar(canvas, px, y, pw, 20, fr['mastery'] / 100.0, BRONZE_HI, BRONZE_MD, BRONZE_DK)
    y += 30

    # 2-column x 3-row compact sub-bars (ALL calm bronze/stone — zero rainbow!)
    comps = [
        ("EXPLORE",   fr['c_exp'],  5.0),
        ("READINESS", fr['c_rdy'], 35.0),
        ("DEPTH*XL",  fr['c_dx'],  15.0),
        ("ARMOR",     fr['c_arm'], 10.0),
        ("BRANCHES",  fr['c_br'],  15.0),
        ("GEHENNOM",  fr['c_dp'],  10.0),
    ]
    sub_w = (pw - 18) // 2
    for i, (cname, val, mx) in enumerate(comps):
        cx = px + (i % 2) * (sub_w + 18)
        cy = y + (i // 2) * 38
        draw_text_shadow(draw, (cx, cy), cname, F_TINY_PX, MUTED, off=(1,1))
        draw_text_shadow(draw, (cx + sub_w - 66, cy), f"{val:4.1f}/{mx:3.0f}", F_TINY_PX, IVORY, off=(1,1))
        draw_buch_bar(canvas, cx, cy + 18, sub_w, 12, val / mx, (162, 134, 96), (126, 102, 72), (86, 68, 48))
    y += 3 * 38 + 10
    draw.line([(px, y), (px + pw, y)], fill=STONE_LINE, width=2)
    y += 12

    # Dungeon Milestones — 4x2 REAL Buch riveted inventory slots holding DawnLike 2x sprites!
    draw_text_shadow(draw, (px, y), "Milestones", F_GOTHIC_MD, IVORY)
    y += 36
    milestones = [
        ("MINES",     (fr['special'] & 8) != 0,   tile16(ITEMS["ShortWep"], 2, 3, 2)),
        ("TOWN",      (fr['special'] & 64) != 0,  tile16(ITEMS["Chest0"], 0, 0, 2)),
        ("SOKOBAN",   (fr['special'] & 4) != 0,   tile16(ITEMS["Rock"], 2, 1, 2)),
        ("SOKO 4/4",  fr['soko'] >= 4,            tile16(ITEMS["Money"], 1, 2, 2)),
        ("MEDUSA",    (fr['special'] & 1) != 0,   tile16(HUM0, 0, 26, 2)),
        ("CASTLE",    (fr['special'] & 2) != 0,   tile16(ITEMS["Hat"], 2, 3, 2)),
        ("GEHENNOM",  (fr['special'] & 48) != 0,  tile16(PIT0, 1, 27, 2)),
        ("AMULET",    False,                      tile16(ITEMS["Amulet"], 1, 2, 2)),
    ]
    # Pretend Mines + Sokoban active on D22? No, show TRUE frame state (plus show 2 lit slots only if truly reached — wait, check fr['special']!)
    cell_w = pw // 4
    slot_sz = 56
    for i, (mlbl, active, mic) in enumerate(milestones):
        col_i, row_i = i % 4, i // 4
        cx = px + col_i * cell_w + (cell_w - slot_sz) // 2
        cy = y + row_i * 84
        sl = (BUCH_SLOT_LIT if active else BUCH_SLOT).resize((slot_sz, slot_sz), Image.NEAREST)
        canvas.paste(sl, (cx, cy), sl)
        ic_draw = mic if active else desaturate_dim(mic, 0.45)
        canvas.paste(ic_draw, (cx + (slot_sz - 32)//2, cy + (slot_sz - 32)//2), ic_draw)
        bbox = draw.textbbox((0, 0), mlbl, font=F_TINY_PX)
        lw = bbox[2] - bbox[0]
        draw_text_shadow(draw, (cx + (slot_sz - lw)//2, cy + slot_sz + 3), mlbl, F_TINY_PX, IVORY if active else (126, 121, 114), off=(1,1))
    y += 174
    draw.line([(px, y), (px + pw, y)], fill=STONE_LINE, width=2)
    y += 12

    # Clean Dungeon Minimap right in the sidebar!
    draw_text_shadow(draw, (px, y), f"FLOOR MAP   (D{fr['dlevel']} / MAX D{fr['max_depth']})", F_TINY_PX, MUTED, off=(1,1))
    y += 24
    mm_h = sy + sh - y - 22
    draw.rectangle([px, y, px + pw - 1, y + mm_h - 1], fill=(20, 19, 18), outline=(126, 86, 52), width=2)
    draw_minimap(canvas, fr, px + 4, y + 4, pw - 8, mm_h - 8, cam_x, cam_y, vis_cols, vis_rows,
                 bg_col=(20, 19, 18), wall_col=(136, 130, 122), floor_col=(58, 55, 52),
                 hero_col=(236, 228, 210), mon_col=(176, 74, 68), box_col=(184, 138, 86))

    canvas.save(out_path)
    print(f"Saved Option A (Stone & Bronze) -> {out_path}")

# ==============================================================================
# OPTION B: KENNEY CARVED OAK WOOD & AGED PARCHMENT GRIMOIRE UI (CC0)
# ==============================================================================
def draw_kenney_9slice(canvas, sheet48, x, y, w, h, border=16, scale=1, tint=None, tex_overlay=None, tex_alpha=0.14):
    """Draw a crisp pixel-art 9-slice from Kenney Ancient 48x48 png (16px corners/edges)."""
    src = sheet48.copy()
    if tint is not None:
        src = tint_tile(src, *tint)
    b = border * scale
    def crop_s(x0, y0, x1, y1, tw, th):
        c = src.crop((x0, y0, x1, y1))
        return c.resize((max(1, tw), max(1, th)), Image.NEAREST)
    # Center fill
    mid = crop_s(16, 16, 32, 32, max(1, w - 2*b), max(1, h - 2*b))
    if tex_overlay is not None:
        # Tile subtle paper grain onto parchment center!
        tw, th = mid.size
        tile_tex = tex_overlay.resize((tw, th), Image.BILINEAR)
        mid_rgb = Image.blend(mid.convert("RGB"), tile_tex, tex_alpha)
        mid = mid_rgb.convert("RGBA")
    canvas.paste(mid, (x + b, y + b), mid)
    # Edges
    top = crop_s(16,  0, 32, 16, max(1, w - 2*b), b)
    bot = crop_s(16, 32, 32, 48, max(1, w - 2*b), b)
    lft = crop_s( 0, 16, 16, 32, b, max(1, h - 2*b))
    rgt = crop_s(32, 16, 48, 32, b, max(1, h - 2*b))
    canvas.paste(top, (x + b, y), top)
    canvas.paste(bot, (x + b, y + h - b), bot)
    canvas.paste(lft, (x, y + b), lft)
    canvas.paste(rgt, (x + w - b, y + b), rgt)
    # Corners
    for cx0, cy0, dx, dy in [(0, 0, x, y), (32, 0, x + w - b, y), (0, 32, x, y + h - b), (32, 32, x + w - b, y + h - b)]:
        cr = crop_s(cx0, cy0, cx0 + 16, cy0 + 16, b, b)
        canvas.paste(cr, (dx, dy), cr)

def draw_wood_bar(canvas, x, y, w, h, frac, hi_col, md_col, dk_col):
    frac = max(0.0, min(1.0, frac))
    d = ImageDraw.Draw(canvas)
    # Carved dark oak recessed trough
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=(56, 41, 29), outline=(92, 68, 48), width=2)
    d.rectangle([x + 2, y + 2, x + w - 3, y + h - 3], fill=(42, 31, 22))
    fw = int(round((w - 6) * frac))
    if fw > 0:
        ih = h - 6
        d.rectangle([x + 3, y + 3, x + 3 + fw - 1, y + h - 4], fill=md_col)
        d.rectangle([x + 3, y + 3, x + 3 + fw - 1, y + 3 + max(1, ih // 4)], fill=hi_col)
        d.rectangle([x + 3, y + h - 4 - max(1, ih // 4), x + 3 + fw - 1, y + h - 4], fill=dk_col)

def draw_wood_pill(canvas, x, y, w, h, text, font, fg, bg=(74, 55, 39), border=(122, 92, 64)):
    d = ImageDraw.Draw(canvas)
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=bg, outline=border, width=2)
    d.line([(x + 2, y + 2), (x + w - 3, y + 2)], fill=(104, 78, 55), width=1)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw_text_shadow(d, (x + (w - tw)//2, y + (h - th)//2 - bbox[1]), text, font, fg, shadow=(34, 24, 16), off=(1, 1))

def render_option_b_wood_parchment(fr, out_path):
    VOID       = (15, 14, 13)    # pure neutral matte black
    OAK_TINT   = (165, 155, 145) # rich dark medieval oak wood
    PARCH_TINT = (242, 238, 228) # warm aged parchment tan
    INK        = (38, 28, 19)    # crisp dark sepia ink
    INK_MUTE   = (94, 77, 58)    # secondary walnut ink
    INK_LINE   = (146, 128, 100) # parchment ruled line
    BONE       = (238, 229, 211) # ivory text on dark oak header
    BONE_MUTE  = (188, 174, 152)
    HP_HI, HP_MD, HP_DK = (176, 68, 62), (146, 48, 44), (104, 32, 30)
    MP_HI, MP_MD, MP_DK = (84, 114, 152), (58, 84, 120), (38, 58, 86)
    MA_HI, MA_MD, MA_DK = (146, 104, 62), (118, 80, 44), (84, 56, 30)
    INK_CRIMSON = (146, 42, 38)

    # Subtle dark oak backing behind everything
    canvas = Image.new("RGB", (W, H), (34, 26, 19))
    draw = ImageDraw.Draw(canvas)

    # 1. TOP HEADER BAR — Carved Dark Oak Wood (x=8..1912, y=6..74)
    draw_kenney_9slice(canvas, K_BROWN, 8, 6, W - 16, 68, border=12, tint=OAK_TINT)
    sw_ic = tile16(ITEMS["LongWep"], 2, 1, 2)
    canvas.paste(sw_ic, (26, 24), sw_ic)
    draw_text_shadow(draw, (68, 16), "NetHack", F_GOTHIC_LG, BONE, shadow=(28, 20, 14))
    draw_text_shadow(draw, (250, 28), f"VALKYRIE   |   EP #{fr['ep_id']}   |   SEED 49A27940", F_SUB_PX, BONE_MUTE, shadow=(28, 20, 14))

    draw_wood_pill(canvas, 780, 20, 150, 38, f"MAIN  D{fr['dlevel']}", F_SUB_PX, BONE)
    draw_text_shadow(draw, (952, 28), f"TURN {fr['turn']}    DEC {fr['dec']}", F_SUB_PX, BONE_MUTE, shadow=(28, 20, 14))
    draw_wood_pill(canvas, 1256, 20, 126, 38, "ACH  14", F_SUB_PX, BONE)
    draw_wood_pill(canvas, 1396, 20, 170, 38, "1.0x  LIVE", F_SUB_PX, BONE_MUTE)
    draw_text_shadow(draw, (1618, 24), f"MASTERY  {fr['mastery']:5.1f}", F_HEAD_PX, BONE, shadow=(28, 20, 14))

    # 2. DUNGEON VIEWPORT — Carved Oak Frame around pure 3x DawnLike Dungeon!
    vp_x, vp_y, vp_w, vp_h = 8, 80, 1424, 762
    draw_kenney_9slice(canvas, K_BROWN, vp_x, vp_y, vp_w, vp_h, border=12, tint=OAK_TINT)
    cam_x, cam_y, vis_cols, vis_rows = render_dungeon_3x(canvas, fr, vp_x + 12, vp_y + 12, vp_w - 24, vp_h - 24, void_col=VOID)
    draw.rectangle([vp_x + 11, vp_y + 11, vp_x + vp_w - 12, vp_y + vp_h - 12], outline=(42, 31, 22), width=2)

    # Achievement Scroll Toast (Aged Parchment & Wax Seal — ZERO neon!)
    tw, th = 560, 82
    tx, ty = vp_x + (vp_w - tw) // 2, vp_y + 22
    draw.rectangle([tx + 5, ty + 5, tx + tw + 5, ty + th + 5], fill=(8, 7, 6))
    draw_kenney_9slice(canvas, K_BROWN, tx, ty, tw, th, border=10, tint=OAK_TINT)
    draw_kenney_9slice(canvas, K_TAN, tx + 6, ty + 6, tw - 12, th - 12, border=8, tint=PARCH_TINT, tex_overlay=PAPER_TEX, tex_alpha=0.18)
    draw.rectangle([tx + 16, ty + 16, tx + 66, ty + 66], fill=(166, 148, 114), outline=(104, 82, 56), width=2)
    cr = tile16(ITEMS["Hat"], 2, 3, 2)
    canvas.paste(cr, (tx + 25, ty + 25), cr)
    draw.text((tx + 82, ty + 14), "MILESTONE REACHED", font=F_TINY_PX, fill=INK_MUTE)
    draw.text((tx + 82, ty + 31), "DEEP DUNGEON D22 — ARCH-DUNGEON", font=F_SUB_PX, fill=INK)
    draw.text((tx + 82, ty + 55), "Valkyrie reaches Depth 22 at Experience Level 14", font=F_TINY_PX, fill=INK_MUTE)

    # 3. BOTTOM ADVENTURE CHRONICLE — Warm Aged Parchment framed in Carved Oak!
    draw_kenney_9slice(canvas, K_BROWN, 8, 848, 1424, 224, border=10, tint=OAK_TINT)
    draw_kenney_9slice(canvas, K_TAN, 14, 854, 1412, 212, border=10, tint=PARCH_TINT, tex_overlay=PAPER_TEX, tex_alpha=0.16)
    sc_ic = tile16(ITEMS["Scroll"], 1, 0, 2)
    canvas.paste(sc_ic, (28, 864), sc_ic)
    draw.text((68, 864), "Adventure Chronicle", font=F_GOTHIC_MD, fill=INK)
    draw.rectangle([1140, 864, 1408, 894], fill=(184, 166, 130), outline=(120, 98, 70), width=2)
    draw.text((1156, 870), "LAST ACTION: MELEE ATTACK", font=F_TINY_PX, fill=INK)
    draw.line([(28, 902), (1408, 902)], fill=INK_LINE, width=2)

    lines = fr['recent'][-5:]
    for idx, (turn, txt) in enumerate(lines):
        ly = 911 + idx * 27
        is_latest = (idx == len(lines) - 1)
        is_hit = ("hits!" in txt.lower() or "stings!" in txt.lower() or "kill" in txt.lower())
        col = INK_CRIMSON if (is_hit and is_latest) else (INK if is_latest else (66, 52, 38) if idx >= len(lines)-2 else INK_MUTE)
        draw.text((30, ly + 2), f"[T{turn:5d}]", font=F_TINY_PX, fill=INK_MUTE)
        draw.text((114, ly), txt, font=F_LOG_PX, fill=col)

    draw.text((30, 1044), "Tiles: DawnLike by DragonDePlatino & DawnBringer (CC-BY 4.0)   |   UI: Kenney Pixel UI (CC0)   |   CC0 RPG Audio",
              font=F_TINY_PX, fill=(116, 100, 76))

    # 4. RIGHT CHARACTER SHEET — Aged Parchment Ledger framed in Carved Oak!
    sx, sy, sw, sh = 1440, 80, 472, 992
    draw_kenney_9slice(canvas, K_BROWN, sx, sy, sw, sh, border=10, tint=OAK_TINT)
    draw_kenney_9slice(canvas, K_TAN, sx + 7, sy + 7, sw - 14, sh - 14, border=10, tint=PARCH_TINT, tex_overlay=PAPER_TEX, tex_alpha=0.16)
    px, pw = sx + 26, sw - 52
    y = sy + 24

    # Portrait box (carved oak frame with dark stone interior so pixel sprite pops!)
    draw.rectangle([px, y, px + 72, y + 72], fill=(42, 36, 31), outline=(96, 72, 48), width=3)
    h_spr = ATLAS['tiles'][ATLAS['hero_role'][11][0]].resize((48, 48), Image.NEAREST)
    canvas.paste(h_spr, (px + 12, y + 12), h_spr)
    draw.text((px + 86, y - 2), "Valkyrie", font=F_GOTHIC_MD, fill=INK)
    draw.text((px + 86, y + 32), f"XL {fr['xl']}  (MAX {fr['max_xp']})     AC {fr['ac']:+d}", font=F_SUB_PX, fill=INK_MUTE)
    draw.text((px + 86, y + 54), f"GOLD {fr['gold']}     SCORE {fr['score']}", font=F_TINY_PX, fill=INK_MUTE)
    y += 88

    # Carved Wood HP & MP Bars
    hp_f = fr['hp'] / max(1, fr['hpmax'])
    draw.text((px, y + 1), "HP", font=F_SUB_PX, fill=INK)
    draw_wood_bar(canvas, px + 36, y + 2, pw - 132, 20, hp_f, HP_HI, HP_MD, HP_DK)
    draw.text((px + pw - 88, y + 1), f"{fr['hp']:3d}/{fr['hpmax']:<3d}", font=F_SUB_PX, fill=INK)
    y += 30

    en_f = fr['ene'] / max(1, fr['enemax'])
    draw.text((px, y + 1), "MP", font=F_SUB_PX, fill=INK)
    draw_wood_bar(canvas, px + 36, y + 2, pw - 132, 20, en_f, MP_HI, MP_MD, MP_DK)
    draw.text((px + pw - 88, y + 1), f"{fr['ene']:3d}/{fr['enemax']:<3d}", font=F_SUB_PX, fill=INK_MUTE)
    y += 34

    # Compact RPG vitals row
    vitals = [
        (tile16(ITEMS["Food"], 0, 4, 1),   f"FOOD {fr['food']}"),
        (tile16(ITEMS["Potion"], 0, 0, 1), f"HEAL {fr['heal']}"),
        (tile16(ITEMS["Scroll"], 2, 0, 1), f"DISC {fr['disc']}"),
        (tile16(ITEMS["Shield"], 1, 0, 1), f"MIN AC {fr['min_ac']:+d}"),
    ]
    cw_v = pw // 2
    for i, (ic, txt) in enumerate(vitals):
        vx_i = px + (i % 2) * cw_v
        vy_i = y + (i // 2) * 24
        canvas.paste(ic, (vx_i, vy_i + 2), ic)
        draw.text((vx_i + 22, vy_i), txt, font=F_TINY_PX, fill=INK_MUTE)
    y += 56
    draw.line([(px, y), (px + pw, y)], fill=INK_LINE, width=2)
    y += 12

    # Mastery Ledger
    draw.text((px, y), "Mastery", font=F_GOTHIC_MD, fill=INK)
    draw.text((px + pw - 132, y + 10), f"BALROG  {fr['balrog']:.3f}", font=F_TINY_PX, fill=INK_MUTE)
    y += 34
    draw.text((px, y - 4), f"{fr['mastery']:5.2f}", font=F_BIG_PX, fill=INK)
    draw.text((px + 108, y + 12), "/ 100", font=F_SUB_PX, fill=INK_MUTE)
    req_xl = min(12, 1 + (max(1, fr['depth']) - 1) // 2)
    is_rdy = fr['xl'] >= req_xl
    draw.rectangle([px + 186, y + 4, px + pw, y + 34], fill=(184, 166, 130), outline=(120, 98, 70), width=2)
    rtxt = f"READY: XL {fr['xl']} >= {req_xl}" if is_rdy else f"LOW XL ({fr['xl']} < {req_xl})"
    draw.text((px + 200, y + 10), rtxt, font=F_TINY_PX, fill=INK if is_rdy else INK_CRIMSON)
    y += 42
    draw_wood_bar(canvas, px, y, pw, 18, fr['mastery'] / 100.0, MA_HI, MA_MD, MA_DK)
    y += 28

    # 2x3 compact sub-bars (uniform sepia-bronze ink!)
    comps = [
        ("EXPLORE",   fr['c_exp'],  5.0),
        ("READINESS", fr['c_rdy'], 35.0),
        ("DEPTH*XL",  fr['c_dx'],  15.0),
        ("ARMOR",     fr['c_arm'], 10.0),
        ("BRANCHES",  fr['c_br'],  15.0),
        ("GEHENNOM",  fr['c_dp'],  10.0),
    ]
    sub_w = (pw - 18) // 2
    for i, (cname, val, mx) in enumerate(comps):
        cx = px + (i % 2) * (sub_w + 18)
        cy = y + (i // 2) * 38
        draw.text((cx, cy), cname, font=F_TINY_PX, fill=INK_MUTE)
        draw.text((cx + sub_w - 66, cy), f"{val:4.1f}/{mx:3.0f}", font=F_TINY_PX, fill=INK)
        draw_wood_bar(canvas, cx, cy + 18, sub_w, 11, val / mx, (150, 114, 72), (120, 88, 52), (86, 62, 36))
    y += 3 * 38 + 10
    draw.line([(px, y), (px + pw, y)], fill=INK_LINE, width=2)
    y += 12

    # Dungeon Milestones — 4x2 stamped parchment/wood slots!
    draw.text((px, y), "Milestones", font=F_GOTHIC_MD, fill=INK)
    y += 36
    milestones = [
        ("MINES",     (fr['special'] & 8) != 0,   tile16(ITEMS["ShortWep"], 2, 3, 2)),
        ("TOWN",      (fr['special'] & 64) != 0,  tile16(ITEMS["Chest0"], 0, 0, 2)),
        ("SOKOBAN",   (fr['special'] & 4) != 0,   tile16(ITEMS["Rock"], 2, 1, 2)),
        ("SOKO 4/4",  fr['soko'] >= 4,            tile16(ITEMS["Money"], 1, 2, 2)),
        ("MEDUSA",    (fr['special'] & 1) != 0,   tile16(HUM0, 0, 26, 2)),
        ("CASTLE",    (fr['special'] & 2) != 0,   tile16(ITEMS["Hat"], 2, 3, 2)),
        ("GEHENNOM",  (fr['special'] & 48) != 0,  tile16(PIT0, 1, 27, 2)),
        ("AMULET",    False,                      tile16(ITEMS["Amulet"], 1, 2, 2)),
    ]
    cell_w = pw // 4
    slot_sz = 54
    for i, (mlbl, active, mic) in enumerate(milestones):
        col_i, row_i = i % 4, i // 4
        cx = px + col_i * cell_w + (cell_w - slot_sz) // 2
        cy = y + row_i * 84
        bg_s = (78, 60, 42) if active else (178, 162, 128)
        bd_s = (138, 96, 56) if active else (136, 118, 88)
        draw.rectangle([cx, cy, cx + slot_sz - 1, cy + slot_sz - 1], fill=bg_s, outline=bd_s, width=2)
        ic_draw = mic if active else desaturate_dim(mic, 0.55)
        canvas.paste(ic_draw, (cx + (slot_sz - 32)//2, cy + (slot_sz - 32)//2), ic_draw)
        bbox = draw.textbbox((0, 0), mlbl, font=F_TINY_PX)
        lw = bbox[2] - bbox[0]
        draw.text((cx + (slot_sz - lw)//2, cy + slot_sz + 4), mlbl, font=F_TINY_PX, fill=INK if active else INK_MUTE)
    y += 174
    draw.line([(px, y), (px + pw, y)], fill=INK_LINE, width=2)
    y += 12

    # Dungeon Minimap (drawn like an inked cartographer's parchment map!)
    draw.text((px, y), f"CARTOGRAPHY   (D{fr['dlevel']} / MAX D{fr['max_depth']})", font=F_TINY_PX, fill=INK_MUTE)
    y += 24
    mm_h = sy + sh - y - 24
    draw.rectangle([px, y, px + pw - 1, y + mm_h - 1], fill=(32, 26, 20), outline=(104, 80, 54), width=2)
    draw_minimap(canvas, fr, px + 4, y + 4, pw - 8, mm_h - 8, cam_x, cam_y, vis_cols, vis_rows,
                 bg_col=(32, 26, 20), wall_col=(166, 148, 118), floor_col=(72, 62, 48),
                 hero_col=(244, 234, 212), mon_col=(176, 68, 60), box_col=(204, 184, 146))

    canvas.save(out_path)
    print(f"Saved Option B (Wood & Parchment) -> {out_path}")

if __name__ == "__main__":
    fr = read_nhrec_frame("/tmp/t0_ep202_v2.nhrec", 1875)
    # Mark Mines & Sokoban in a preview copy ONLY? Wait: no, keep REAL frame state! Wait: on fi=1875 check special bits!
    print(f"Frame 1875: D={fr['dlevel']} XL={fr['xl']} HP={fr['hp']}/{fr['hpmax']} special={fr['special']} Mast={fr['mastery']:.2f}")
    render_option_a_stone_bronze(fr, os.path.join(OUT_DIR, "dawnlike_v2_option_a_stone_bronze.png"))
    render_option_b_wood_parchment(fr, os.path.join(OUT_DIR, "dawnlike_v2_option_b_wood_parchment.png"))
