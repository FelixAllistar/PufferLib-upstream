#!/usr/bin/env python3
"""Single-frame DawnLike / DawnBringer DB16 cohesive RPG UI mockup generator.
Uses 100% DawnLike GUI0.png 9-slice frames, beveled RPG bars, hearts, icons,
SDS_8x8 / Silkscreen / PixelifySans pixel fonts, wall torches, floor pebbles,
and strict DawnBringer DB16 colors (zero neon!).
"""
import math
import os
import struct
from PIL import Image, ImageDraw, ImageFont

ROOT = "/home/felix/puffertank/puffer_nethack"
DL = os.path.join(ROOT, "resources/dawnlike")
FONTS = os.path.join(ROOT, "resources/fonts")
OUT_DIR = "/home/felix/.gemini/antigravity/brain/7ab54e67-b232-47bb-846a-888436bed414"

W, H = 1920, 1080

# Exact DawnBringer DB16 Palette (sampled directly from DawnLike Wall.png)
DB_VOID      = ( 20,  12,  28)  # #140c1c deepest ink
DB_PANEL     = ( 27,  18,  36)  # warm dark obsidian interior
DB_PANEL_ALT = ( 35,  24,  46)  # subtle recessed fill
DB_PLUM      = ( 69,  36,  52)  # #442434 dark plum / mahogany
DB_SLATE     = ( 48,  52, 109)  # #30346d deep dungeon blue
DB_STONE_DK  = ( 77,  73,  77)  # #4e4a4e dark stone
DB_WOOD      = (134,  77,  48)  # #854c30 medieval wood/leather
DB_FOREST    = ( 52, 101,  36)  # #346524 deep moss green
DB_CRIMSON   = (211,  69,  73)  # #d04648 muted crimson
DB_TAUPE     = (117, 113,  97)  # #757161 warm stone taupe
DB_COBALT    = ( 89, 125, 207)  # #597dce muted mana cobalt
DB_AMBER     = (211, 125,  44)  # #d27d2c warm torch ochre
DB_STEEL     = (134, 150, 162)  # #8595a1 weathered silver/steel
DB_MOSS      = (109, 170,  44)  # #6daa2c life moss green
DB_PARCHMENT = (211, 170, 154)  # #d2aa99 warm parchment tan
DB_AQUA      = (109, 195, 203)  # #6dc2ca soft mystic aqua
DB_GOLD      = (219, 215,  93)  # #dad45e antique gold
DB_IVORY     = (223, 239, 215)  # #deeed6 warm parchment ivory

# Load fonts
F_TITLE  = ImageFont.truetype(os.path.join(DL, "GUI/SDS_8x8.ttf"), 24)
F_HEAD   = ImageFont.truetype(os.path.join(DL, "GUI/SDS_8x8.ttf"), 16)
F_LABEL  = ImageFont.truetype(os.path.join(FONTS, "Silkscreen-Bold.ttf"), 16)
F_STAT   = ImageFont.truetype(os.path.join(FONTS, "Silkscreen-Regular.ttf"), 15)
F_SMALL  = ImageFont.truetype(os.path.join(FONTS, "Silkscreen-Regular.ttf"), 13)
F_LOG    = ImageFont.truetype(os.path.join(FONTS, "PixelifySans.ttf"), 20)
F_BIGVAL = ImageFont.truetype(os.path.join(DL, "GUI/SDS_8x8.ttf"), 28)

# Load DawnLike GUI0 & sprites
GUI0 = Image.open(os.path.join(DL, "GUI/GUI0.png")).convert("RGBA")
DECOR0 = Image.open(os.path.join(DL, "Objects/Decor0.png")).convert("RGBA")
GROUND0 = Image.open(os.path.join(DL, "Objects/Ground0.png")).convert("RGBA")
ITEMS = {
    "LongWep": Image.open(os.path.join(DL, "Items/LongWep.png")).convert("RGBA"),
    "ShortWep": Image.open(os.path.join(DL, "Items/ShortWep.png")).convert("RGBA"),
    "Shield": Image.open(os.path.join(DL, "Items/Shield.png")).convert("RGBA"),
    "Money": Image.open(os.path.join(DL, "Items/Money.png")).convert("RGBA"),
    "Food": Image.open(os.path.join(DL, "Items/Food.png")).convert("RGBA"),
    "Potion": Image.open(os.path.join(DL, "Items/Potion.png")).convert("RGBA"),
    "Scroll": Image.open(os.path.join(DL, "Items/Scroll.png")).convert("RGBA"),
    "Hat": Image.open(os.path.join(DL, "Items/Hat.png")).convert("RGBA"),
    "Amulet": Image.open(os.path.join(DL, "Items/Amulet.png")).convert("RGBA"),
    "Rock": Image.open(os.path.join(DL, "Items/Rock.png")).convert("RGBA"),
    "Chest0": Image.open(os.path.join(DL, "Items/Chest0.png")).convert("RGBA"),
}
HUM0 = Image.open(os.path.join(DL, "Characters/Humanoid0.png")).convert("RGBA")
PIT0 = Image.open(os.path.join(DL, "Objects/Pit0.png")).convert("RGBA")

# Load compiled dawnlike_nh.bin for map rendering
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
    tiles = []
    for i in range(n_tiles):
        raw = data[off + i*1024 : off + (i+1)*1024]
        tiles.append(Image.frombytes("RGBA", (16, 16), raw))
    return dict(hero_role=hero_role, mon=mon, obj=obj, corpse=corpse, cmap=cmap,
                explode=explode, wall_theme=wall_theme, floor_theme=floor_theme,
                water_tile=water_tile, lava_tile=lava_tile, invis_tile=invis_tile,
                mon_names=mon_names, tiles=tiles)

ATLAS = load_atlas(os.path.join(DL, "dawnlike_nh.bin"))

def tile16(sheet, c, r, scale=2):
    t = sheet.crop((c*16, r*16, (c+1)*16, (r+1)*16))
    return t.resize((16*scale, 16*scale), Image.NEAREST) if scale != 1 else t

def draw_text_shadow(draw, xy, text, font, fill, shadow=DB_VOID, off=(2, 2)):
    x, y = xy
    draw.text((x + off[0], y + off[1]), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=fill)

def draw_9slice(canvas, x, y, w, h, gx, gy, scale=2, fill_override=None):
    """Draw a real DawnLike GUI0.png 3x3 9-slice RPG window frame at (x, y, w, h).
    (gx, gy) is the top-left tile col/row of the 3x3 block in GUI0.png:
      Steel dark:   (9, 10)   Taupe dark: (9, 13)   Iron dark: (9, 16)
      Ivory dark:   (9,  7)   Gold dark:  (1, 16)   Crimson:   (1,  7)
      Cobalt dark:  (1, 10)   Moss dark:  (1, 13)
    """
    cs = 16 * scale
    # Interior fill
    if fill_override is not None:
        d = ImageDraw.Draw(canvas)
        d.rectangle([x + 6, y + 6, x + w - 7, y + h - 7], fill=fill_override)
    else:
        mid = tile16(GUI0, gx + 1, gy + 1, scale)
        for yy in range(y + cs, y + h - cs, cs):
            for xx in range(x + cs, x + w - cs, cs):
                cw = min(cs, x + w - cs - xx)
                ch = min(cs, y + h - cs - yy)
                canvas.paste(mid.crop((0, 0, cw, ch)), (xx, yy), mid.crop((0, 0, cw, ch)))
        # Fill slightly inside borders too
        d = ImageDraw.Draw(canvas)
        d.rectangle([x + 6, y + 6, x + w - 7, y + h - 7], fill=DB_PANEL)

    # Edges (tiled cleanly)
    top = tile16(GUI0, gx + 1, gy, scale)
    bot = tile16(GUI0, gx + 1, gy + 2, scale)
    lft = tile16(GUI0, gx, gy + 1, scale)
    rgt = tile16(GUI0, gx + 2, gy + 1, scale)
    for xx in range(x + cs, x + w - cs, cs):
        cw = min(cs, x + w - cs - xx)
        canvas.paste(top.crop((0, 0, cw, cs)), (xx, y), top.crop((0, 0, cw, cs)))
        canvas.paste(bot.crop((0, 0, cw, cs)), (xx, y + h - cs), bot.crop((0, 0, cw, cs)))
    for yy in range(y + cs, y + h - cs, cs):
        ch = min(cs, y + h - cs - yy)
        canvas.paste(lft.crop((0, 0, cs, ch)), (x, yy), lft.crop((0, 0, cs, ch)))
        canvas.paste(rgt.crop((0, 0, cs, ch)), (x + w - cs, yy), rgt.crop((0, 0, cs, ch)))

    # 4 Corners
    tl = tile16(GUI0, gx, gy, scale)
    tr = tile16(GUI0, gx + 2, gy, scale)
    bl = tile16(GUI0, gx, gy + 2, scale)
    br = tile16(GUI0, gx + 2, gy + 2, scale)
    canvas.paste(tl, (x, y), tl)
    canvas.paste(tr, (x + w - cs, y), tr)
    canvas.paste(bl, (x, y + h - cs), bl)
    canvas.paste(br, (x + w - cs, y + h - cs), br)

def draw_dl_bar(canvas, x, y, w, h, frac, row_idx):
    """Draw a DawnLike beveled pixel-art RPG progress bar (GUI0 row 1=crimson, 2=cobalt, 3=moss, 4=gold, 5=steel)."""
    frac = max(0.0, min(1.0, frac))
    d = ImageDraw.Draw(canvas)
    # Recessed DB16 trough with crisp pixel bevel
    d.rectangle([x, y, x + w - 1, y + h - 1], fill=DB_VOID, outline=DB_STONE_DK)
    d.rectangle([x + 1, y + 1, x + w - 2, y + h - 2], fill=(22, 16, 30))
    fill_w = int(round(frac * (w - 4)))
    if fill_w > 0:
        # Sample exact DawnLike bar highlight/mid/shadow colors from GUI0 row_idx, col 6!
        src = GUI0.crop((6 * 16 + 2, row_idx * 16 + 4, 6 * 16 + 14, row_idx * 16 + 12))
        bar_img = src.resize((fill_w, h - 4), Image.NEAREST)
        canvas.paste(bar_img, (x + 2, y + 2), bar_img)

def draw_pill(canvas, x, y, w, h, text, frame_gx, frame_gy, fg_col, font=F_SMALL, icon=None):
    """Warm DB16 RPG pill using DawnLike 1x (16px) 9-slice frame."""
    draw_9slice(canvas, x, y, w, h, frame_gx, frame_gy, scale=1, fill_override=DB_PANEL_ALT)
    d = ImageDraw.Draw(canvas)
    tx_off = 0
    if icon is not None:
        canvas.paste(icon, (x + 8, y + (h - icon.height)//2), icon)
        tx_off = icon.width + 6
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = x + tx_off + (w - tx_off - tw) // 2
    ty = y + (h - th) // 2 - bbox[1]
    draw_text_shadow(d, (tx, ty), text, font, fg_col, off=(1, 1))

# Parse real frames from /tmp/t0_ep202_v2.nhrec
def read_nhrec_frame(path, target_idx):
    data = open(path, "rb").read()
    # NhRecHeader: 4*u32 + 1*u64 + 15*i32 + 2*f32 + 96s + 64s = 252 -> padded to 256? Check via stride!
    magic, ver, nframes, ep_id = struct.unpack_from("<IIII", data, 0)
    # NhRecFrame v2: 2*u32 + 31*i32 + 8*f32 (164) + 1659 + 1659 + 1659*2 (3318) + 1 + 384 = 7185 -> aligned to 4 = 7188!
    # Wait: uint16_t glyphs after 1659+1659=3318 (even!), so 164+3318=3482 (2-byte aligned!), +3318=6800, +1+384=7185 -> 7188!
    # Let's verify exact stride from file size
    for hdr_sz in (240, 248, 256, 264):
        rem = len(data) - hdr_sz
        if rem % nframes == 0:
            stride = rem // nframes
            break
    off = hdr_sz + target_idx * stride
    f = struct.unpack_from("<II31i8f", data, off)
    base = off + 164
    chars = data[base : base + 1659]
    colors = data[base + 1659 : base + 3318]
    glyphs = struct.unpack_from("<1659H", data, base + 3318)
    mc = data[base + 6636]
    msgs = []
    for m in range(min(mc, 4)):
        s = data[base + 6637 + m*96 : base + 6637 + (m+1)*96].split(b"\x00",1)[0].decode("latin1","replace").strip()
        if s: msgs.append(s)
    return dict(
        nframes=nframes, ep_id=ep_id, dec=f[0], ev=f[1], turn=f[2], verb=f[3],
        dnum=f[6], dlevel=f[7], depth=f[8], hp=f[9], hpmax=f[10], ene=f[11], enemax=f[12],
        ac=f[13], xl=f[14], gold=f[16], score=f[17], hunger=f[18],
        hero_x=f[20], hero_y=f[21], special=f[22], soko=f[23], mines=f[24],
        max_depth=f[25], max_xp=f[26], min_ac=f[27], pray=f[28], food=f[29],
        heal=f[30], disc=f[31], enh=f[32],
        mastery=f[33], c_exp=f[34], c_rdy=f[35], c_dx=f[36], c_arm=f[37], c_br=f[38], c_dp=f[39], balrog=f[40],
        chars=chars, colors=colors, glyphs=glyphs, msgs=msgs
    )

def tint_tile(im, mr, mg, mb):
    out = im.copy()
    px = out.load()
    for y in range(out.height):
        for x in range(out.width):
            r, g, b, a = px[x, y]
            if a:
                px[x, y] = (min(255, (r*mr)>>8), min(255, (g*mg)>>8), min(255, (b*mb)>>8), a)
    return out

def render_mockup(fr, out_path, toast=None, poly_name=None, poly_id=-1, log_lines=None, danger=False, theme_override=None):
    canvas = Image.new("RGB", (W, H), DB_VOID)
    draw = ImageDraw.Draw(canvas)

    # ===== 1. TOP HEADER BAR (DawnLike Dark-Steel 9-slice, y=6..74) =====
    draw_9slice(canvas, 8, 6, W - 16, 68, 9, 10, scale=2, fill_override=DB_PANEL)
    # Ornate sword icon + NETHACK title in antique gold (DB_GOLD)
    sw_ic = tile16(ITEMS["LongWep"], 2, 1, 2)
    canvas.paste(sw_ic, (24, 24), sw_ic)
    draw_text_shadow(draw, (64, 28), "NETHACK", F_TITLE, DB_GOLD)
    draw_text_shadow(draw, (268, 32), f"VALKYRIE  |  EP #{fr['ep_id']}  |  SEED 49A27940", F_LABEL, DB_PARCHMENT)

    loc = f"MAIN D{fr['dlevel']}" if fr['dnum'] == 0 else f"DEPTH D{fr['depth']}"
    draw_pill(canvas, 790, 20, 175, 38, loc, 9, 13, DB_IVORY, F_LABEL)
    draw_text_shadow(draw, (985, 32), f"T:{fr['turn']:<5d}  DEC:{fr['dec']:<4d}", F_STAT, DB_STEEL)

    draw_pill(canvas, 1275, 20, 118, 38, f"ACH {17 if danger else 6}", 1, 16, DB_GOLD, F_LABEL)
    if danger:
        draw_pill(canvas, 1405, 20, 195, 38, "0.3x DANGER!", 1, 7, DB_CRIMSON, F_LABEL)
    else:
        draw_pill(canvas, 1405, 20, 195, 38, "0.4x SLOW-MO", 9, 13, DB_AMBER, F_LABEL)

    draw_text_shadow(draw, (1625, 28), f"MAST {fr['mastery']:5.1f}", F_TITLE, DB_GOLD)

    # ===== 2. DUNGEON VIEWPORT (x=8..1432, y=80..842 -> 1424x762 framed in DawnLike 9-slice!) =====
    vp_x, vp_y, vp_w, vp_h = 8, 80, 1424, 762
    # Danger crimson frame or weathered steel dungeon frame!
    draw_9slice(canvas, vp_x, vp_y, vp_w, vp_h, 1 if danger else 9, 7 if danger else 10, scale=2, fill_override=DB_VOID)

    # Inner map area: 43 cols x 21 rows @ 32x32 = 1376 x 672 centered at (32, 96)
    map_x, map_y = 32, 96
    vis_cols = 43
    cam_x = max(0, min(79 - vis_cols, fr['hero_x'] - vis_cols // 2))
    theme = theme_override if theme_override is not None else (4 if (fr['special'] & 1 and fr['dlevel'] >= 21) else (1 if fr['dlevel'] >= 12 else 0))

    def is_wall(g): return 2360 <= g <= 2370
    def is_wd(g): return 2360 <= g <= 2375
    torch_tile = tile16(DECOR0, 0, 8, 2)
    pebble1 = tile16(GROUND0, 3, 0, 2)
    pebble2 = tile16(GROUND0, 5, 0, 2)

    for r in range(21):
        dy = map_y + r * 32
        for vc in range(vis_cols):
            c = cam_x + vc
            idx = r * 79 + c
            g = fr['glyphs'][idx]
            ch = fr['chars'][idx]
            dx = map_x + vc * 32
            if g == 2359 and ch in (0, 32) and not (c == fr['hero_x'] and r == fr['hero_y']):
                continue

            # Warm torchlight falloff around hero
            dd = math.hypot(c - fr['hero_x'], r - fr['hero_y'])
            if dd < 6.0:
                u = 1.0 - dd / 6.0
                mr, mg, mb = int(230 + 38*u), int(226 + 30*u), int(220 + 18*u)
            else:
                mr, mg, mb = 212, 210, 216

            if is_wall(g):
                mask = 0
                if r > 0 and is_wd(fr['glyphs'][(r-1)*79 + c]): mask |= 1
                if c < 78 and is_wd(fr['glyphs'][r*79 + c + 1]): mask |= 2
                if r < 20 and is_wd(fr['glyphs'][(r+1)*79 + c]): mask |= 4
                if c > 0 and is_wd(fr['glyphs'][r*79 + c - 1]): mask |= 8
                t = ATLAS['tiles'][ATLAS['wall_theme'][theme][mask]].resize((32, 32), Image.NEAREST)
                t = tint_tile(t, mr, mg, mb)
                canvas.paste(t, (dx, dy), t)
                # Periodic mounted wall torch on south-facing horizontal walls above room floors!
                if (mask & 4) == 0 and (mask & 10) == 10 and r < 20:
                    below = fr['glyphs'][(r+1)*79 + c]
                    if below in (2378, 2379) and ((c * 31 + r * 17 + fr['dlevel'] * 7) % 9 == 0):
                        canvas.paste(torch_tile, (dx, dy + 4), torch_tile)
                continue

            ci = (g - 2359) if (2359 <= g < 2455) else -1
            if ci not in (32, 33, 34, 41):
                is_corr = (ci in (21, 22) or ch == ord('#'))
                wall_above = (r > 0 and is_wall(fr['glyphs'][(r-1)*79 + c]))
                ft_id = ATLAS['floor_theme'][theme][2 if is_corr else (1 if wall_above else 0)]
                ft = ATLAS['tiles'][ft_id].resize((32, 32), Image.NEAREST)
                if is_corr or ci == 20:
                    ft = tint_tile(ft, int(mr*0.80), int(mg*0.80), int(mb*0.84))
                else:
                    ft = tint_tile(ft, mr, mg, mb)
                canvas.paste(ft, (dx, dy), ft)
                # Subtle deterministic floor pebbles on empty room tiles
                if ci == 19 and not wall_above and ((c * 73 + r * 41 + fr['dlevel'] * 13) % 17 == 0):
                    pb = pebble1 if ((c + r) & 1) else pebble2
                    canvas.paste(pb, (dx, dy), pb)

            if ci >= 0:
                if ci in (0, 19, 20, 21, 22):
                    pass
                elif ci in (32, 41):
                    t = ATLAS['tiles'][ATLAS['water_tile'][0]].resize((32, 32), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
                elif ci == 34:
                    t = ATLAS['tiles'][ATLAS['lava_tile'][0]].resize((32, 32), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
                else:
                    t = ATLAS['tiles'][ATLAS['cmap'][ci][0]].resize((32, 32), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
            elif 1906 <= g < 2359:
                t = ATLAS['tiles'][ATLAS['obj'][g - 1906][0]].resize((32, 32), Image.NEAREST)
                canvas.paste(t, (dx, dy), t)
            elif 1144 <= g < 1525:
                t = ATLAS['tiles'][ATLAS['corpse'][(g - 1144) & 15][0]].resize((32, 32), Image.NEAREST)
                canvas.paste(t, (dx, dy), t)
            elif 5595 <= g < 5976:
                t = ATLAS['tiles'][ATLAS['obj'][448][0]].resize((32, 32), Image.NEAREST)
                canvas.paste(t, (dx, dy), t)
            elif g < 762 or (763 <= g < 1144):
                is_pet = (381 <= g < 762)
                m = (g - 381) if is_pet else ((g - 763) if g >= 763 else g)
                if 0 <= m < 381:
                    t = ATLAS['tiles'][ATLAS['mon'][m][0]].resize((32, 32), Image.NEAREST)
                    canvas.paste(t, (dx, dy), t)
                    if is_pet:
                        # Subtle DawnLike heart icon from GUI0 (0,5) instead of a neon square!
                        ht = tile16(GUI0, 0, 5, 1)
                        canvas.paste(ht, (dx + 18, dy - 2), ht)

    # Draw Hero cleanly (NO neon square box! Just warm subtle antique-gold corner ticks + sprite!)
    hx = map_x + (fr['hero_x'] - cam_x) * 32
    hy = map_y + fr['hero_y'] * 32
    tick_col = DB_CRIMSON if danger else DB_GOLD
    # 4 tiny 5px pixel-art corner brackets around hero
    for (bx, by, sx, sy) in [(hx, hy, 1, 1), (hx+31, hy, -1, 1), (hx, hy+31, 1, -1), (hx+31, hy+31, -1, -1)]:
        draw.line([(bx, by), (bx + sx*5, by)], fill=tick_col, width=2)
        draw.line([(bx, by), (bx, by + sy*5)], fill=tick_col, width=2)
    h_tid = ATLAS['mon'][poly_id][0] if poly_id >= 0 else ATLAS['hero_role'][11][0]
    h_spr = ATLAS['tiles'][h_tid].resize((32, 32), Image.NEAREST)
    canvas.paste(h_spr, (hx, hy), h_spr)

    # Subtle bottom-of-viewport strip (y=774..830, INSIDE the steel 9-slice viewport!)
    strip_y = 772
    draw.line([(20, strip_y), (vp_x + vp_w - 20, strip_y)], fill=DB_STONE_DK, width=2)
    theme_lbl = ["MAIN DUNGEON", "DEEP DUNGEON", "GNOMISH MINES", "TOWN / QUEST", "MARBLE / MEDUSA", "GEHENNOM"][theme]
    draw_pill(canvas, 24, strip_y + 8, 184, 30, theme_lbl, 9, 13, DB_PARCHMENT, F_SMALL)
    if poly_name:
        draw_pill(canvas, 218, strip_y + 8, 290, 30, f"FORM: {poly_name.upper()}", 1, 16, DB_GOLD, F_SMALL)
    else:
        draw_pill(canvas, 218, strip_y + 8, 245, 30, "ROLE: VALKYRIE", 9, 13, DB_GOLD, F_SMALL)
    draw_text_shadow(draw, (28, strip_y + 44),
                     "DawnLike Tiles & Fonts by DragonDePlatino & DawnBringer (CC-BY 4.0)  |  CC0 RPG Audio",
                     F_SMALL, DB_TAUPE, off=(1, 1))

    # Compact Full-Floor Minimap (tucked cleanly inside bottom-right of viewport: 79x3 = 237 x 63? Or 79x3=237x63 @ y=774!)
    mm_s = 3
    mmw, mmh = 79 * mm_s, 21 * mm_s
    mmx, mmy = vp_x + vp_w - mmw - 24, strip_y + 3
    draw.rectangle([mmx - 3, mmy - 3, mmx + mmw + 2, mmy + mmh + 2], fill=DB_VOID, outline=DB_TAUPE, width=2)
    for r in range(21):
        for c in range(79):
            g = fr['glyphs'][r*79 + c]
            if g == 2359 and fr['chars'][r*79 + c] in (0, 32): continue
            mc = (48, 38, 56)
            if is_wall(g): mc = DB_TAUPE
            elif 2359 <= g < 2455:
                ci = g - 2359
                if ci in (23, 25): mc = DB_AQUA
                elif ci in (24, 26): mc = DB_GOLD
                elif ci in (32, 41): mc = DB_COBALT
                elif ci == 34: mc = DB_CRIMSON
                elif ci in (15, 16): mc = DB_WOOD
            elif 1906 <= g < 2359: mc = DB_AMBER
            elif g < 381: mc = DB_CRIMSON
            elif 381 <= g < 762: mc = DB_MOSS
            draw.rectangle([mmx + c*mm_s, mmy + r*mm_s, mmx + c*mm_s + mm_s - 1, mmy + r*mm_s + mm_s - 1], fill=mc)
    draw.rectangle([mmx + cam_x*mm_s, mmy, mmx + (cam_x + vis_cols)*mm_s - 1, mmy + mmh - 1], outline=DB_PARCHMENT, width=1)
    draw.rectangle([mmx + fr['hero_x']*mm_s - 1, mmy + fr['hero_y']*mm_s - 1,
                    mmx + fr['hero_x']*mm_s + 3, mmy + fr['hero_y']*mm_s + 3], fill=DB_GOLD)

    # Optional Achievement Toast (REAL DawnLike Antique-Gold 9-slice RPG Banner + 3x Sword/Crown Sprite!)
    if toast:
        tw, th = 620, 92
        tx, ty = vp_x + (vp_w - tw) // 2, 108
        # Drop shadow
        draw.rectangle([tx + 6, ty + 6, tx + tw + 6, ty + th + 6], fill=(10, 6, 14))
        draw_9slice(canvas, tx, ty, tw, th, 1, 16, scale=2, fill_override=DB_PANEL)
        # Inner emblem plaque
        draw_9slice(canvas, tx + 16, ty + 16, 60, 60, 9, 13, scale=1, fill_override=DB_VOID)
        em = tile16(ITEMS["Hat"], 2, 3, 3) # Golden Crown!
        canvas.paste(em, (tx + 22, ty + 22), em)
        draw_text_shadow(draw, (tx + 92, ty + 16), "ACHIEVEMENT UNLOCKED", F_SMALL, DB_GOLD, off=(1,1))
        draw_text_shadow(draw, (tx + 92, ty + 38), toast[0], F_HEAD, DB_IVORY)
        draw_text_shadow(draw, (tx + 92, ty + 62), toast[1], F_SMALL, DB_PARCHMENT, off=(1,1))

    # ===== 3. BOTTOM ADVENTURE CHRONICLE (DawnLike Dark-Iron 9-slice, x=8..1432, y=848..1072) =====
    draw_9slice(canvas, 8, 848, 1424, 224, 9, 16, scale=2, fill_override=DB_PANEL)
    sc_ic = tile16(ITEMS["Scroll"], 1, 0, 2)
    canvas.paste(sc_ic, (24, 860), sc_ic)
    draw_text_shadow(draw, (62, 868), "ADVENTURE CHRONICLE", F_HEAD, DB_PARCHMENT)
    draw_pill(canvas, 1110, 860, 302, 32, "ACTION: ELBERETH (dir 'k')" if danger else "ACTION: MOVE (dir 'u')", 9, 13, DB_GOLD, F_SMALL)
    draw.line([(24, 898), (1412, 898)], fill=DB_STONE_DK, width=2)

    lines = log_lines or []
    for idx, (turn, txt, col) in enumerate(lines[:6]):
        ly = 906 + idx * 25
        draw_text_shadow(draw, (28, ly), f"[T{turn:5d}]", F_SMALL, DB_TAUPE, off=(1, 1))
        draw_text_shadow(draw, (112, ly - 3), txt, F_LOG, col, off=(1, 1))

    # ===== 4. RIGHT CHARACTER SHEET & MASTERY GRIMOIRE (x=1440..1912, y=80..1072) =====
    sx, sy, sw, sh = 1440, 80, 472, 992
    draw_9slice(canvas, sx, sy, sw, sh, 9, 13, scale=2, fill_override=DB_PANEL)

    px, pw = sx + 22, sw - 44
    y = sy + 20

    # Hero Portrait Medallion (3x sprite = 48x48 inside Gold 9-slice!) + Name/Vitals header
    draw_9slice(canvas, px, y, 76, 76, 1, 16, scale=1, fill_override=DB_VOID)
    p_spr = ATLAS['tiles'][h_tid].resize((48, 48), Image.NEAREST)
    canvas.paste(p_spr, (px + 14, y + 14), p_spr)
    draw_text_shadow(draw, (px + 90, y + 6), "VALKYRIE", F_HEAD, DB_IVORY)
    draw_text_shadow(draw, (px + 90, y + 30), f"XL {fr['xl']:<2d} (MAX {fr['max_xp']})   AC {fr['ac']:+d}", F_STAT, DB_PARCHMENT)
    # 5 DawnLike RPG Hearts representing HP% cleanly!
    hp_f = fr['hp'] / max(1, fr['hpmax'])
    for hi in range(5):
        hf = hp_f * 5.0 - hi
        hc = 0 if hf >= 0.85 else (1 if hf >= 0.60 else (2 if hf >= 0.35 else (3 if hf >= 0.12 else 4)))
        heart = tile16(GUI0, hc, 1, 1)
        canvas.paste(heart, (px + 90 + hi * 20, y + 54), heart)
    draw_text_shadow(draw, (px + 198, y + 55), f"HP {fr['hp']}/{fr['hpmax']}", F_SMALL,
                     DB_CRIMSON if hp_f <= 0.30 else DB_MOSS, off=(1,1))
    y += 90

    # DawnLike Beveled HP & ENE Bars
    draw_text_shadow(draw, (px, y + 1), "HP", F_SMALL, DB_CRIMSON, off=(1,1))
    draw_dl_bar(canvas, px + 44, y, pw - 44, 18, hp_f, 1)
    y += 26
    en_f = fr['ene'] / max(1, fr['enemax'])
    draw_text_shadow(draw, (px, y + 1), "MP", F_SMALL, DB_COBALT, off=(1,1))
    draw_dl_bar(canvas, px + 44, y, pw - 44, 18, en_f, 2)
    y += 30

    # Compact RPG Stat Grid with real DawnLike 16x16 item icons!
    stat_rows = [
        (tile16(ITEMS["Money"], 0, 0, 1), f"GOLD {fr['gold']}", DB_GOLD,
         tile16(ITEMS["Hat"], 2, 3, 1),   f"SCORE {fr['score']}", DB_GOLD),
        (tile16(ITEMS["Food"], 0, 4, 1),  f"FOOD {fr['food']}", DB_PARCHMENT,
         tile16(ITEMS["Potion"], 0, 0, 1),f"HEAL {fr['heal']}", DB_MOSS),
        (tile16(ITEMS["Scroll"], 2, 0, 1),f"DISC {fr['disc']}", DB_AQUA,
         tile16(ITEMS["Shield"], 1, 0, 1),f"MIN AC {fr['min_ac']:+d}", DB_STEEL),
    ]
    for ic1, t1, c1, ic2, t2, c2 in stat_rows:
        canvas.paste(ic1, (px, y), ic1)
        draw_text_shadow(draw, (px + 22, y + 1), t1, F_SMALL, c1, off=(1,1))
        canvas.paste(ic2, (px + 210, y), ic2)
        draw_text_shadow(draw, (px + 232, y + 1), t2, F_SMALL, c2, off=(1,1))
        y += 24
    y += 8
    draw.line([(px, y), (px + pw, y)], fill=DB_STONE_DK, width=2)
    y += 14

    # Mastery Section (DB_GOLD + DawnLike Beveled Gold Bar)
    draw_text_shadow(draw, (px, y), "MASTERY RATING", F_HEAD, DB_GOLD)
    draw_text_shadow(draw, (px + 270, y + 2), f"BALROG {fr['balrog']:.3f}", F_SMALL, DB_AQUA, off=(1,1))
    y += 26
    draw_text_shadow(draw, (px, y), f"{fr['mastery']:5.2f} / 100", F_BIGVAL, DB_IVORY)
    y += 38
    draw_dl_bar(canvas, px, y, pw, 20, fr['mastery'] / 100.0, 4)
    y += 30

    req_xl = min(12, 1 + (max(1, fr['depth']) - 1) // 2)
    is_rdy = fr['xl'] >= req_xl
    rdy_txt = f"READY GATE: PASS (XL {fr['xl']} >= {req_xl})" if is_rdy else f"UNDERLEVELED (XL {fr['xl']} < {req_xl})"
    draw_pill(canvas, px, y, pw, 30, rdy_txt, 1, 13 if is_rdy else 7, DB_MOSS if is_rdy else DB_CRIMSON, F_SMALL)
    y += 40

    comps = [
        ("EXPLORE",   fr['c_exp'],  5.0, 2),
        ("READINESS", fr['c_rdy'], 35.0, 3),
        ("DEPTH*XL",  fr['c_dx'],  15.0, 5),
        ("ARMOR",     fr['c_arm'], 10.0, 4),
        ("BRANCHES",  fr['c_br'],  15.0, 4),
        ("GEHENNOM",  fr['c_dp'],  10.0, 1),
    ]
    for cname, val, mx, brow in comps:
        draw_text_shadow(draw, (px, y), f"{cname:<10s}", F_SMALL, DB_PARCHMENT, off=(1,1))
        draw_text_shadow(draw, (px + pw - 96, y), f"{val:5.1f}/{mx:4.1f}", F_SMALL, DB_STEEL, off=(1,1))
        y += 18
        draw_dl_bar(canvas, px, y, pw, 12, val / mx, brow)
        y += 18

    y += 8
    draw.line([(px, y), (px + pw, y)], fill=DB_STONE_DK, width=2)
    y += 14

    # Dungeon Milestone Plaques with REAL DawnLike 16x16 Item/Boss Sprites!
    draw_text_shadow(draw, (px, y), "DUNGEON MILESTONES", F_HEAD, DB_PARCHMENT)
    y += 28
    milestones = [
        ("MINES",     (fr['special'] & 8) != 0,   tile16(ITEMS["ShortWep"], 2, 3, 1)),
        ("MINETOWN",  (fr['special'] & 64) != 0,  tile16(ITEMS["Chest0"], 0, 0, 1)),
        ("SOKOBAN",   (fr['special'] & 4) != 0,   tile16(ITEMS["Rock"], 2, 1, 1)),
        ("SOKO 4/4",  fr['soko'] >= 4,            tile16(ITEMS["Money"], 1, 2, 1)),
        ("MEDUSA",    (fr['special'] & 1) != 0,   tile16(HUM0, 0, 26, 1)),
        ("CASTLE",    (fr['special'] & 2) != 0,   tile16(ITEMS["Hat"], 2, 3, 1)),
        ("GEHENNOM",  (fr['special'] & 48) != 0,  tile16(PIT0, 1, 27, 1)),
        ("ASCENSION", False,                      tile16(ITEMS["Amulet"], 1, 2, 1)),
    ]
    bw, bh = (pw - 12) // 2, 36
    for i, (mlbl, active, mic) in enumerate(milestones):
        col_i, row_i = i % 2, i // 2
        bx = px + col_i * (bw + 12)
        by = y + row_i * (bh + 8)
        if active:
            draw_pill(canvas, bx, by, bw, bh, mlbl, 1, 16, DB_GOLD, F_SMALL, icon=mic)
        else:
            dim_ic = tint_tile(mic, 100, 95, 110)
            draw_pill(canvas, bx, by, bw, bh, mlbl, 9, 16, DB_STONE_DK, F_SMALL, icon=dim_ic)

    y += 4 * (bh + 8) + 10
    draw_text_shadow(draw, (px, y), f"MAX DEPTH: D{fr['max_depth']}   PRAY: {'READY' if fr['pray']==0 else 'CD'}", F_SMALL, DB_TAUPE, off=(1,1))

    canvas.save(out_path)
    print(f"Saved cohesive DawnLike mockup -> {out_path}")

if __name__ == "__main__":
    # Frame 1: Rich early/mid action + Achievement Unlocked banner
    yd_id = ATLAS["mon_names"].index("yellow dragon") if "yellow dragon" in ATLAS["mon_names"] else -1
    fr1 = read_nhrec_frame("/tmp/t0_ep202_v2.nhrec", 897) # Right as Valkyrie turns into a yellow dragon!!
    render_mockup(
        fr1,
        os.path.join(OUT_DIR, "dawnlike_ui_mockup_1_poly.png"),
        toast=("POLYMORPH CHAOS!", "Valkyrie transformed into a Yellow Dragon on D8!"),
        poly_name="yellow dragon", poly_id=yd_id,
        log_lines=[
            (3213, "You start digging downward. You dig a hole through the ground.", DB_PARCHMENT),
            (3213, "You fall through...", DB_AMBER),
            (3356, "You feel like a new dwarf!", DB_AQUA),
            (3476, "You put on a ring of polymorph.", DB_GOLD),
            (3531, "You turn into a yellow dragon! You break out of your armor!", DB_GOLD),
            (3531, "* UNLOCKED: POLYMORPH CHAOS -- Yellow Dragon form on D8!", DB_MOSS),
        ],
        danger=False,
    )
    # Frame 2: Deep D23 Marble/Medusa danger climax with Red Dragon + Gravestone + Low HP!
    fr2 = read_nhrec_frame("/tmp/t0_ep202_v2.nhrec", 2734)
    render_mockup(
        fr2,
        os.path.join(OUT_DIR, "dawnlike_ui_mockup_2_danger.png"),
        toast=None,
        log_lines=[
            (7790, "The leocrotta turns into an arch-lich!", DB_CRIMSON),
            (7791, "The arch-lich casts a spell! A red dragon appears from nowhere!", DB_CRIMSON),
            (7791, "You continue digging downward. The red dragon turns to flee.", DB_PARCHMENT),
            (7791, "The brigand hits! You stop digging. The brigand hits!", DB_AMBER),
            (7793, "You write Elbereth in the dust.", DB_AQUA),
            (7793, "The brigand hits! The vagrant hits! [HP CRITICAL: 16/104]", DB_CRIMSON),
        ],
        danger=True,
    )
