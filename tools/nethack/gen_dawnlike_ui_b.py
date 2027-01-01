#!/usr/bin/env python3
"""Compile Option B (Carved Oak Wood & Aged Parchment Grimoire) binary UI pack
for nh_render.c:
  - Static 1920x1080 RGB backdrop (oak header, oak viewport bezel, aged parchment
    right character sheet & bottom chronicle with subtle paper grain, Jacquard24
    gothic headers, ruled ink dividers, DawnLike sword/scroll icons & credits)
  - 560x82 RGB achievement scroll toast card template
  - 1060x560 RGB final episode autopsy parchment card template
  - 6 proportional alpha-masked ASCII font atlases (32..126) from Jacquard24,
    Jersey10, and PixelifySans (exact PIL rendering quality at C memcpy speed!)
  - Milestone icons (8 active + 8 dim @ 32x32 RGBA), 7 toast emblems (32x32 RGBA),
    4 stat icons (16x16 RGBA), animated wall torch (2 x 48x48 RGBA),
    2 floor pebbles (48x48 RGBA), and pet heart badge (16x16 RGBA).
"""
import os
import struct
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

ROOT = "/home/felix/puffertank/puffer_nethack"
DL = os.path.join(ROOT, "resources/dawnlike")
FONTS = os.path.join(ROOT, "resources/fonts")
UI = os.path.join(ROOT, "resources/ui_packs")
OUT_PATH = os.path.join(DL, "dawnlike_ui_b.bin")

W, H = 1920, 1080
TOAST_W, TOAST_H = 560, 82
CARD_W, CARD_H = 1060, 560
UI_MAGIC = 0x42495544  # 'DUIB'
UI_VER = 1

OAK_TINT   = (165, 155, 145)
PARCH_TINT = (242, 238, 228)
INK        = (36, 26, 17)
INK_MUTE   = (78, 62, 46)
INK_LINE   = (146, 128, 100)
BONE       = (238, 229, 211)

K_BROWN = Image.open(os.path.join(UI, "pixel_ui_pack/9-Slice/Ancient/brown.png")).convert("RGBA")
K_TAN   = Image.open(os.path.join(UI, "pixel_ui_pack/9-Slice/Ancient/tan.png")).convert("RGBA")
PAPER   = Image.open(os.path.join(UI, "rpg_gui_v1/paper background.png")).convert("RGB")
GUI0    = Image.open(os.path.join(DL, "GUI/GUI0.png")).convert("RGBA")
DECOR0  = Image.open(os.path.join(DL, "Objects/Decor0.png")).convert("RGBA")
DECOR1  = Image.open(os.path.join(DL, "Objects/Decor1.png")).convert("RGBA")
GROUND0 = Image.open(os.path.join(DL, "Objects/Ground0.png")).convert("RGBA")
TILE0   = Image.open(os.path.join(DL, "Objects/Tile.png")).convert("RGBA")
HUM0    = Image.open(os.path.join(DL, "Characters/Humanoid0.png")).convert("RGBA")
PIT0    = Image.open(os.path.join(DL, "Objects/Pit0.png")).convert("RGBA")
ITEMS = {
    k: Image.open(os.path.join(DL, f"Items/{k}.png")).convert("RGBA")
    for k in ("LongWep", "ShortWep", "Shield", "Money", "Food", "Potion", "Scroll", "Hat", "Amulet", "Rock", "Chest0")
}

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

def desat_dim(im, factor=0.52):
    rgb = ImageEnhance.Brightness(ImageEnhance.Color(im.convert("RGB")).enhance(0.18)).enhance(factor)
    rgb.putalpha(im.getchannel("A"))
    return rgb

def draw_kenney_9slice(canvas, sheet48, x, y, w, h, border=12, tint=None, tex=None, tex_alpha=0.16):
    src = tint_tile(sheet48, *tint) if tint else sheet48.copy()
    b = border
    def crop_s(x0, y0, x1, y1, tw, th):
        return src.crop((x0, y0, x1, y1)).resize((max(1, tw), max(1, th)), Image.NEAREST)
    mid = crop_s(16, 16, 32, 32, max(1, w - 2*b), max(1, h - 2*b))
    if tex is not None:
        tile_tex = tex.resize(mid.size, Image.BILINEAR)
        mid = Image.blend(mid.convert("RGB"), tile_tex, tex_alpha).convert("RGBA")
    canvas.paste(mid, (x + b, y + b), mid)
    for box, pos, sz in [
        ((16, 0, 32, 16),  (x + b, y),           (w - 2*b, b)),
        ((16, 32, 32, 48), (x + b, y + h - b),   (w - 2*b, b)),
        ((0, 16, 16, 32),  (x, y + b),           (b, h - 2*b)),
        ((32, 16, 48, 32), (x + w - b, y + b),   (b, h - 2*b)),
        ((0, 0, 16, 16),   (x, y),               (b, b)),
        ((32, 0, 48, 16),  (x + w - b, y),       (b, b)),
        ((0, 32, 16, 48),  (x, y + h - b),       (b, b)),
        ((32, 32, 48, 48), (x + w - b, y + h - b),(b, b)),
    ]:
        p = crop_s(*box, *sz)
        canvas.paste(p, pos, p)

def build_backdrop():
    f_gothic_lg = ImageFont.truetype(os.path.join(FONTS, "Jacquard24-Regular.ttf"), 44)
    f_gothic_md = ImageFont.truetype(os.path.join(FONTS, "Jacquard24-Regular.ttf"), 32)
    f_tiny      = ImageFont.truetype(os.path.join(FONTS, "Jersey10-Regular.ttf"), 17)

    canvas = Image.new("RGB", (W, H), (34, 26, 19))
    draw = ImageDraw.Draw(canvas)

    # 1. Top Carved Dark Oak Header Bar (8, 6, 1904, 68)
    draw_kenney_9slice(canvas, K_BROWN, 8, 6, W - 16, 68, border=12, tint=OAK_TINT)
    sw = tile16(ITEMS["LongWep"], 2, 1, 2)
    canvas.paste(sw, (26, 24), sw)
    draw.text((70, 18), "NetHack", font=f_gothic_lg, fill=(28, 20, 14))
    draw.text((68, 16), "NetHack", font=f_gothic_lg, fill=BONE)

    # 2. Dungeon Viewport Frame (8, 80, 1424, 762)
    draw_kenney_9slice(canvas, K_BROWN, 8, 80, 1424, 762, border=12, tint=OAK_TINT)
    draw.rectangle([20, 92, 1419, 829], fill=(15, 14, 13))
    draw.rectangle([19, 91, 1420, 830], outline=(42, 31, 22), width=2)

    # 3. Bottom Adventure Chronicle (8, 848, 1424, 224)
    draw_kenney_9slice(canvas, K_BROWN, 8, 848, 1424, 224, border=10, tint=OAK_TINT)
    draw_kenney_9slice(canvas, K_TAN, 14, 854, 1412, 212, border=10, tint=PARCH_TINT, tex=PAPER, tex_alpha=0.16)
    sc = tile16(ITEMS["Scroll"], 1, 0, 2)
    canvas.paste(sc, (28, 864), sc)
    draw.text((68, 864), "Adventure Chronicle", font=f_gothic_md, fill=INK)
    draw.line([(28, 902), (1408, 902)], fill=INK_LINE, width=2)
    draw.text((30, 1044),
              "Tiles: DawnLike by DragonDePlatino & DawnBringer (CC-BY 4.0)   |   UI: Kenney Pixel UI (CC0)   |   CC0 RPG Audio",
              font=f_tiny, fill=(104, 88, 66))

    # 4. Right Character Sheet (1440, 80, 472, 992)
    sx, sy, sw_s, sh_s = 1440, 80, 472, 992
    draw_kenney_9slice(canvas, K_BROWN, sx, sy, sw_s, sh_s, border=10, tint=OAK_TINT)
    draw_kenney_9slice(canvas, K_TAN, sx + 7, sy + 7, sw_s - 14, sh_s - 14, border=10, tint=PARCH_TINT, tex=PAPER, tex_alpha=0.16)
    px, pw = sx + 26, sw_s - 52
    # Portrait oak well
    draw.rectangle([px, sy + 24, px + 72, sy + 96], fill=(42, 36, 31), outline=(96, 72, 48), width=3)
    # Static section dividers & gothic headers matching exact Option B coordinates
    draw.line([(px, 312), (px + pw, 312)], fill=INK_LINE, width=2)
    draw.text((px, 324), "Mastery", font=f_gothic_md, fill=INK)
    draw.line([(px, 594), (px + pw, 594)], fill=INK_LINE, width=2)
    draw.text((px, 606), "Milestones", font=f_gothic_md, fill=INK)
    draw.line([(px, 816), (px + pw, 816)], fill=INK_LINE, width=2)
    # Minimap oak border frame (y=852..1048)
    draw.rectangle([px, 852, px + pw - 1, 1048], fill=(30, 24, 18), outline=(104, 80, 54), width=2)
    return canvas

def build_toast_card():
    im = Image.new("RGB", (TOAST_W, TOAST_H), (34, 26, 19))
    draw = ImageDraw.Draw(im)
    draw_kenney_9slice(im, K_BROWN, 0, 0, TOAST_W, TOAST_H, border=10, tint=OAK_TINT)
    draw_kenney_9slice(im, K_TAN, 6, 6, TOAST_W - 12, TOAST_H - 12, border=8, tint=PARCH_TINT, tex=PAPER, tex_alpha=0.18)
    draw.rectangle([16, 16, 66, 66], fill=(166, 148, 114), outline=(104, 82, 56), width=2)
    return im

def build_autopsy_card():
    im = Image.new("RGB", (CARD_W, CARD_H), (34, 26, 19))
    draw = ImageDraw.Draw(im)
    draw_kenney_9slice(im, K_BROWN, 0, 0, CARD_W, CARD_H, border=14, tint=OAK_TINT)
    draw_kenney_9slice(im, K_TAN, 10, 10, CARD_W - 20, CARD_H - 20, border=12, tint=PARCH_TINT, tex=PAPER, tex_alpha=0.18)
    f_gothic_lg = ImageFont.truetype(os.path.join(FONTS, "Jacquard24-Regular.ttf"), 52)
    draw.text((44, 28), "Episode Mastery Chronicle", font=f_gothic_lg, fill=INK)
    draw.line([(44, 96), (CARD_W - 44, 96)], fill=INK_LINE, width=3)
    return im

def bake_font(ttf_path, size):
    """Bake ASCII 32..126 into a proportional alpha-mask glyph table."""
    f = ImageFont.truetype(ttf_path, size)
    ascent, descent = f.getmetrics()
    cell_h = ascent + descent + 6
    glyphs = []
    max_w = 0
    for code in range(32, 127):
        ch = chr(code)
        adv = int(round(f.getlength(ch)))
        bb = f.getbbox(ch)
        if bb is None:
            glyphs.append((adv, 0, 0, 0, 0, b""))
            continue
        x0, y0, x1, y1 = bb
        gw, gh = max(1, x1 - x0), max(1, y1 - y0)
        # Render onto small L buffer with padding so nothing clips
        im = Image.new("L", (gw + 4, gh + 4), 0)
        ImageDraw.Draw(im).text((2 - x0, 2 - y0), ch, font=f, fill=255)
        crop = im.crop((2, 2, 2 + gw, 2 + gh))
        glyphs.append((adv, x0, y0, gw, gh, crop.tobytes()))
        if gw > max_w: max_w = gw
    return cell_h, glyphs

def main():
    backdrop = build_backdrop()
    toast = build_toast_card()
    card = build_autopsy_card()

    font_specs = [
        (os.path.join(FONTS, "Jacquard24-Regular.ttf"), 32), # 0: F_GOTHIC_MD
        (os.path.join(FONTS, "Jersey10-Regular.ttf"),   28), # 1: F_HEAD_PX
        (os.path.join(FONTS, "Jersey10-Regular.ttf"),   42), # 2: F_BIG_PX
        (os.path.join(FONTS, "Jersey10-Regular.ttf"),   22), # 3: F_SUB_PX
        (os.path.join(FONTS, "Jersey10-Regular.ttf"),   17), # 4: F_TINY_PX
        (os.path.join(FONTS, "PixelifySans.ttf"),       19), # 5: F_LOG_PX
    ]
    baked_fonts = [bake_font(p, s) for p, s in font_specs]

    # 8 Milestone icons (active 32x32 RGBA + dim 32x32 RGBA)
    ms_active = [
        tile16(ITEMS["ShortWep"], 2, 3, 2), # 0 MINES (pickaxe)
        tile16(ITEMS["Chest0"],   0, 0, 2), # 1 TOWN (chest)
        tile16(ITEMS["Rock"],     2, 1, 2), # 2 SOKOBAN (boulder)
        tile16(ITEMS["Money"],    1, 2, 2), # 3 SOKO 4/4 (gems)
        tile16(HUM0,              0, 26, 2),# 4 MEDUSA
        tile16(ITEMS["Hat"],      2, 3, 2), # 5 CASTLE (crown)
        tile16(PIT0,              1, 27, 2),# 6 GEHENNOM
        tile16(ITEMS["Amulet"],   1, 2, 2), # 7 AMULET
    ]
    ms_dim = [desat_dim(im, 0.52) for im in ms_active]

    # 7 Toast emblems (32x32 RGBA: TROPHY, CROWN, SHIELD, SWORD, HEART, STAIRS, STAR)
    emblems = [
        tile16(ITEMS["Chest0"],   0, 0, 2), # 0 TROPHY
        tile16(ITEMS["Hat"],      2, 3, 2), # 1 CROWN
        tile16(ITEMS["Shield"],   1, 0, 2), # 2 SHIELD
        tile16(ITEMS["LongWep"],  2, 1, 2), # 3 SWORD
        tile16(ITEMS["Potion"],   0, 0, 2), # 4 HEART/HEAL
        tile16(TILE0,             3, 3, 2), # 5 STAIRS
        tile16(ITEMS["Scroll"],   2, 0, 2), # 6 STAR/DISC
    ]

    # 4 Small stat icons (16x16 RGBA: Food, Potion, Scroll, Shield)
    stat_icons = [
        tile16(ITEMS["Food"],   0, 4, 1),
        tile16(ITEMS["Potion"], 0, 0, 1),
        tile16(ITEMS["Scroll"], 2, 0, 1),
        tile16(ITEMS["Shield"], 1, 0, 1),
    ]

    # Dungeon decor sprites: 2 animated wall torches (48x48), 2 pebbles (48x48), 1 pet heart (16x16)
    torch0 = tile16(DECOR0, 0, 8, 3)
    torch1 = tile16(DECOR1, 0, 8, 3)
    pebble1 = tile16(GROUND0, 3, 0, 3)
    pebble2 = tile16(GROUND0, 5, 0, 3)
    pet_heart = tile16(GUI0, 0, 5, 1)

    with open(OUT_PATH, "wb") as f:
        f.write(struct.pack("<IIIIII", UI_MAGIC, UI_VER, W, H, TOAST_W, TOAST_H))
        f.write(struct.pack("<III", CARD_W, CARD_H, len(baked_fonts)))
        f.write(backdrop.tobytes())
        f.write(toast.tobytes())
        f.write(card.tobytes())
        for im in ms_active + ms_dim + emblems:
            f.write(im.tobytes())  # 23 * 32*32*4
        for im in stat_icons:
            f.write(im.tobytes())  # 4 * 16*16*4
        for im in (torch0, torch1, pebble1, pebble2):
            f.write(im.tobytes())  # 4 * 48*48*4
        f.write(pet_heart.tobytes())  # 16*16*4
        for cell_h, glyphs in baked_fonts:
            blob = bytearray()
            meta = []
            for adv, ox, oy, gw, gh, raw in glyphs:
                off = len(blob)
                blob.extend(raw)
                meta.append((adv, ox, oy, gw, gh, off))
            f.write(struct.pack("<II", cell_h, len(blob)))
            for m in meta:
                f.write(struct.pack("<hhhHHI", *m))
            f.write(blob)

    sz_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"Wrote {OUT_PATH} ({sz_mb:.2f} MB) with {len(baked_fonts)} baked fonts + backdrop + sprites!")

if __name__ == "__main__":
    main()
