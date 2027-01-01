#!/usr/bin/env python3
"""Compile DawnLike 16x16 tileset (by DragonDePlatino & DawnBringer, CC-BY 4.0)
into a fast binary atlas (resources/dawnlike/dawnlike_nh.bin) indexed directly
by NetHack 3.6.6 monster IDs (0..380), object IDs (0..452), cmap IDs (0..95),
hero roles (0..12), corpses, explosions, and 6 branch wall/floor auto-tile themes.
"""
import os
import re
import struct
import subprocess
import sys
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DL_DIR = os.path.join(ROOT, "resources/dawnlike")
PH_DIR = os.path.join(ROOT, "vendor/pufferhack")
OUT_BIN = os.path.join(DL_DIR, "dawnlike_nh.bin")

MAGIC = 0x4B4E4C44  # "DLNK"
VERSION = 1

# NetHack color indices (include/color.h)
CLR_BLACK, CLR_RED, CLR_GREEN, CLR_BROWN = 0, 1, 2, 3
CLR_BLUE, CLR_MAGENTA, CLR_CYAN, CLR_GRAY = 4, 5, 6, 7
NO_COLOR, CLR_ORANGE, CLR_BRIGHT_GREEN, CLR_YELLOW = 8, 9, 10, 11
CLR_BRIGHT_BLUE, CLR_BRIGHT_MAGENTA, CLR_BRIGHT_CYAN, CLR_WHITE = 12, 13, 14, 15


class TilePool:
    def __init__(self):
        self.sheets = {}
        self.tiles = []  # list of bytes (16*16*4 = 1024 B)
        self.cache = {}

    def _load(self, rel):
        if rel not in self.sheets:
            p = os.path.join(DL_DIR, rel)
            self.sheets[rel] = Image.open(p).convert("RGBA")
        return self.sheets[rel]

    def get(self, rel, col, row):
        key = (rel, col, row)
        if key in self.cache:
            return self.cache[key]
        im = self._load(rel)
        w, h = im.size
        c = max(0, min(col, w // 16 - 1))
        r = max(0, min(row, h // 16 - 1))
        crop = im.crop((c * 16, r * 16, (c + 1) * 16, (r + 1) * 16))
        raw = crop.tobytes("raw", "RGBA")
        # Deduplicate identical pixel tiles
        idx = self.cache.get(("RAW", raw))
        if idx is None:
            idx = len(self.tiles)
            self.tiles.append(raw)
            self.cache[("RAW", raw)] = idx
        self.cache[key] = idx
        return idx

    def anim(self, rel0, col, row):
        """Return (frame0_idx, frame1_idx) using *0.png and matching *1.png if present."""
        t0 = self.get(rel0, col, row)
        rel1 = rel0.replace("0.png", "1.png")
        if rel1 != rel0 and os.path.exists(os.path.join(DL_DIR, rel1)):
            t1 = self.get(rel1, col, row)
        else:
            t1 = t0
        return (t0, t1)


def parse_nethack_monsters():
    """Return list of 381 (name, sym, color_int) aligned 1:1 with pm.h (0..380)."""
    pm_txt = open(os.path.join(PH_DIR, "build/include/pm.h")).read()
    pms = sorted([(int(v), k) for k, v in re.findall(r"#define\s+(PM_[A-Z0-9_]+)\s+(\d+)", pm_txt)])
    assert len(pms) == 381, f"Expected 381 PM entries, got {len(pms)}"

    # Preprocess monst.c with exact pufferhack build defs
    defs = [
        "-D_GNU_SOURCE", '-DDEFAULT_WINDOW_SYS="rl"', "-DDLB", "-DNOCLIPPING",
        "-DNOCWD_ASSUMPTIONS", "-DNOTPARMDECL",
        f"-I{PH_DIR}/include", f"-I{PH_DIR}/build/include",
    ]
    pre = subprocess.check_output(
        ["clang", "-E", "-P"] + defs + [os.path.join(PH_DIR, "src/monst.c")]
    ).decode("latin1")
    m = re.search(r"mons\[\]\s*=\s*\{(.*?)\n\};", pre, re.S)
    rows = [l.strip() for l in m.group(1).splitlines()
            if l.strip().startswith('{ "') and not l.strip().startswith('{ ""')]

    # Build lookup by normalized name from monst.c, preserving exact order
    parsed = []
    for r in rows:
        mm = re.match(r'\{\s*"([^"]+)"\s*,\s*(S_[A-Z0-9_]+)\s*,.*?,\s*(\d+)\s*\}\s*,?$', r)
        if mm:
            parsed.append((mm.group(1), mm.group(2), int(mm.group(3))))

    # Align strictly to pm.h indices (381)
    by_norm = {}
    for name, sym, col in parsed:
        k = re.sub(r"[^a-z0-9]", "", name.lower())
        by_norm.setdefault(k, (name, sym, col))

    out = []
    # Also scan sequentially where possible
    seq_ok = (len(parsed) == 381)
    for idx, pm_name in pms:
        if seq_ok:
            out.append(parsed[idx])
            continue
        # Match pm_name (strip PM_) against parsed
        raw = pm_name[3:].lower()
        k = re.sub(r"[^a-z0-9]", "", raw)
        if k in by_norm:
            out.append(by_norm[k])
        else:
            # Handle special pm.h aliases (PM_HUMAN_WERERAT -> wererat, PM_KILLER_BEE -> killer bee, etc.)
            best = None
            for cand_k, val in by_norm.items():
                if cand_k in k or k in cand_k:
                    best = val
                    break
            if best is None:
                best = (raw.replace("_", " "), "S_HUMAN", CLR_GRAY)
            out.append(best)
    assert len(out) == 381
    return out


def parse_nethack_objects():
    """Return list of 453 (name, oclass_str, color_int) aligned 1:1 with onames.h (0..452)."""
    on_txt = open(os.path.join(PH_DIR, "build/include/onames.h")).read()
    m_num = re.search(r"#define\s+NUM_OBJECTS\s+(\d+)", on_txt)
    num_obj = int(m_num.group(1))
    assert num_obj == 453, f"Expected 453 NUM_OBJECTS, got {num_obj}"

    # Map id -> macro name from onames.h (stop before NUM_OBJECTS)
    before = on_txt[:m_num.start()]
    id_to_macro = {}
    for k, v in re.findall(r"#define\s+([A-Z0-9_]+)\s+(\d+)", before):
        iv = int(v)
        if 0 <= iv < num_obj and iv not in id_to_macro:
            id_to_macro[iv] = k

    # Preprocess objects.c to get exact oclass & color per index
    defs = [
        "-D_GNU_SOURCE", '-DDEFAULT_WINDOW_SYS="rl"', "-DDLB", "-DNOCLIPPING",
        "-DNOCWD_ASSUMPTIONS", "-DNOTPARMDECL",
        f"-I{PH_DIR}/include", f"-I{PH_DIR}/build/include",
    ]
    pre = subprocess.check_output(
        ["clang", "-E", "-P"] + defs + [os.path.join(PH_DIR, "src/objects.c")]
    ).decode("latin1")

    # Find second struct objclass objects_baseline[] = { ... };
    m2 = re.search(r"struct\s+objclass\s+objects_baseline\[\]\s*=\s*\{(.*?)\n\};", pre, re.S)
    assert m2, "Could not locate objects_baseline[] in preprocessed objects.c"
    oc_rows = [l.strip() for l in m2.group(1).splitlines() if l.strip().startswith("{")]
    # Filter out trailing sentinel if > 453
    assert len(oc_rows) >= num_obj, f"Got {len(oc_rows)} objclass rows < {num_obj}"

    # In struct objclass, oc_class is field index 7 (1..17) and oc_color is the last integer field!
    # Let's extract cleanly by stripping braces and splitting top-level commas.
    out = []
    for i in range(num_obj):
        r = oc_rows[i].strip().rstrip(",").strip()
        if r.startswith("{"): r = r[1:]
        if r.endswith("}"): r = r[:-1]
        parts = [p.strip() for p in r.split(",")]
        # Extract integers from parts
        # Check color (last numeric field) and oclass (around field 6-8)
        color = CLR_GRAY
        for p in reversed(parts):
            mm = re.search(r"(\d+)$", p)
            if mm:
                color = int(mm.group(1)) & 15
                break
        macro = id_to_macro.get(i, f"OBJ_{i}").lower()
        out.append((macro, parts, color))
    return out


def map_monster(tp, mnum, name, sym, col):
    n = name.lower()
    A = tp.anim

    # Unique / iconic named monsters first!
    if "medusa" in n:             return A("Characters/Humanoid0.png", 0, 26)
    if "wizard of yendor" in n:   return A("Characters/Undead0.png", 2, 6)
    if "vlad" in n:               return A("Characters/Undead0.png", 3, 3)
    if "arch-lich" in n:          return A("Characters/Undead0.png", 2, 6)
    if "master lich" in n:        return A("Characters/Undead0.png", 2, 5)
    if "demilich" in n:           return A("Characters/Undead0.png", 1, 5)
    if "lich" in n:               return A("Characters/Undead0.png", 0, 5)
    if "nazgul" in n:             return A("Characters/Undead0.png", 1, 8)
    if "wraith" in n:             return A("Characters/Undead0.png", 1, 7)
    if "wight" in n:              return A("Characters/Undead0.png", 0, 7)
    if "balrog" in n:             return A("Characters/Demon0.png", 1, 1)
    if "demogorgon" in n:         return A("Characters/Demon0.png", 7, 1)
    if "asmodeus" in n or "orcus" in n or "dispater" in n or "baalzebub" in n:
        return A("Characters/Demon0.png", 4 + (mnum % 3), 1)
    if "juiblex" in n:            return A("Characters/Slime0.png", 3, 0)
    if "yeenoghu" in n:           return A("Characters/Demon0.png", 5, 1)
    if "shopkeeper" in n:         return A("Characters/Humanoid0.png", 0, 14)
    if "oracle" in n:             return A("Characters/Humanoid0.png", 1, 16)
    if "priest" in n:             return A("Characters/Humanoid0.png", 0, 16)
    if "mind flayer" in n:        return A("Characters/Humanoid0.png", 1 if "master" in n else 0, 20)
    if "minotaur" in n:           return A("Characters/Misc0.png", 2, 3)
    if "titanothere" in n:        return A("Characters/Quadraped0.png", 0, 10)
    if "titan" in n:              return A("Characters/Humanoid0.png", 2, 1)
    if "floating eye" in n:       return A("Characters/Elemental0.png", 0, 5)
    if "gelatinous cube" in n:    return A("Characters/Slime0.png", 0, 3)
    if "grid bug" in n:           return A("Characters/Pest0.png", 0, 6)
    if "rust monster" in n:       return A("Characters/Misc0.png", 0, 4)
    if "disenchanter" in n:       return A("Characters/Misc0.png", 1, 4)
    if "umber hulk" in n:         return A("Characters/Misc0.png", 0, 5)
    if "cockatrice" in n:         return A("Characters/Avian0.png", 4, 8)
    if "chickatrice" in n:        return A("Characters/Avian0.png", 3, 8)
    if "pyrolisk" in n:           return A("Characters/Avian0.png", 5, 8)
    if "owlbear" in n:            return A("Characters/Quadraped0.png", 0, 10)
    if "mumak" in n or "mastodon" in n: return A("Characters/Quadraped0.png", 0, 9)
    if "leocrotta" in n:          return A("Characters/Quadraped0.png", 0, 8)
    if "wumpus" in n:             return A("Characters/Quadraped0.png", 1, 8)
    if "yeti" in n:               return A("Characters/Humanoid0.png", 1, 21)
    if "elvenking" in n:          return A("Characters/Humanoid0.png", 5, 5)
    if "elf-lord" in n:           return A("Characters/Humanoid0.png", 4, 5)
    if "grey-elf" in n:           return A("Characters/Humanoid0.png", 3, 5)
    if "green-elf" in n:          return A("Characters/Humanoid0.png", 2, 5)
    if "woodland-elf" in n:       return A("Characters/Humanoid0.png", 1, 5)
    if "elf" in n:                return A("Characters/Humanoid0.png", 0, 5)
    if "gnome king" in n:         return A("Characters/Humanoid0.png", 3, 8)
    if "gnomish wizard" in n:     return A("Characters/Humanoid0.png", 2, 8)
    if "gnome lord" in n:         return A("Characters/Humanoid0.png", 1, 8)
    if "gnome" in n:              return A("Characters/Humanoid0.png", 0, 8)
    if "dwarf king" in n:         return A("Characters/Humanoid0.png", 3, 0)
    if "dwarf lord" in n:         return A("Characters/Humanoid0.png", 2, 0)
    if "dwarf" in n:              return A("Characters/Humanoid0.png", 0, 0)
    if "captain" in n or "lieutenant" in n: return A("Characters/Humanoid0.png", 3, 11)
    if "sergeant" in n or "guard" in n:     return A("Characters/Humanoid0.png", 2, 11)
    if "soldier" in n or "watchman" in n:   return A("Characters/Humanoid0.png", 0, 11)
    if "werewolf" in n:           return A("Characters/Dog0.png", 5, 0)
    if "wererat" in n:            return A("Characters/Rodent0.png", 3, 1)
    if "werejackal" in n:         return A("Characters/Dog0.png", 5, 1)
    if "chameleon" in n:          return A("Characters/Reptile0.png", 2, 8)
    if "newt" in n:               return A("Characters/Reptile0.png", 0, 10)
    if "gecko" in n:              return A("Characters/Reptile0.png", 1, 10)
    if "iguana" in n:             return A("Characters/Reptile0.png", 0, 8)
    if "crocodile" in n:          return A("Characters/Reptile0.png", 1, 9)
    if "salamander" in n:         return A("Characters/Reptile0.png", 2, 11)
    if "shark" in n:              return A("Characters/Aquatic0.png", 3, 1)
    if "eel" in n:                return A("Characters/Aquatic0.png", 1 if "electric" in n else 0, 2)
    if "kraken" in n:             return A("Characters/Aquatic0.png", 0, 4)
    if "piranha" in n:            return A("Characters/Aquatic0.png", 0, 1)
    if "jellyfish" in n:          return A("Characters/Aquatic0.png", 6, 0)

    # DragonDePlatino's CC-BY request: hide Platino well! (e.g., on the rare silver/long-forgotten woodchuck!)
    if "woodchuck" in n:          return A("Characters/Reptile0.png", 3, 12)

    # By NetHack monster class (S_*)
    if sym == "S_DRAGON":
        baby = "baby" in n
        if "red" in n:    return A("Characters/Reptile0.png", 1 if baby else 0, 0 if baby else 3)
        if "white" in n:  return A("Characters/Reptile0.png", 5 if baby else 4, 1 if baby else 3)
        if "orange" in n: return A("Characters/Reptile0.png", 0 if baby else 2, 0 if baby else 3)
        if "black" in n:  return A("Characters/Reptile0.png", 0, 2)
        if "blue" in n:   return A("Characters/Reptile0.png", 7 if baby else 5, 1 if baby else 3)
        if "green" in n:  return A("Characters/Reptile0.png", 6 if baby else 5, 0 if baby else 2)
        if "yellow" in n: return A("Characters/Reptile0.png", 4, 1)
        if "silver" in n: return A("Characters/Reptile0.png", 4 if baby else 3, 0 if baby else 2)
        return A("Characters/Reptile0.png", 5 if baby else 4, 0 if baby else 2)  # gray/default

    if sym == "S_ANT":
        if "bee" in n:    return A("Characters/Pest0.png", 1 if "queen" in n else 0, 8)
        if "beetle" in n: return A("Characters/Pest0.png", 0, 10)
        if "fire" in n:   return A("Characters/Pest0.png", 2, 4)
        if "soldier" in n:return A("Characters/Pest0.png", 1, 4)
        return A("Characters/Pest0.png", 0, 4)

    if sym in ("S_BLOB", "S_JELLY", "S_PUDDING"):
        if "black" in n or "brown" in n: return A("Characters/Slime0.png", 2, 1)
        if "gray" in n:   return A("Characters/Slime0.png", 1, 1)
        if "green" in n or "acid" in n: return A("Characters/Slime0.png", 3, 0)
        if "ochre" in n or "spotted" in n: return A("Characters/Slime0.png", 1, 0)
        return A("Characters/Slime0.png", 0, 0)

    if sym == "S_DOG":
        if "hell" in n:   return A("Characters/Dog0.png", 0, 5)
        if "winter" in n: return A("Characters/Dog0.png", 2, 1)
        if "wolf" in n or "warg" in n: return A("Characters/Dog0.png", 0, 3)
        if "fox" in n or "jackal" in n or "coyote" in n: return A("Characters/Dog0.png", 2, 0)
        return A("Characters/Dog0.png", 0 if "little" in n else 1, 0)

    if sym == "S_FELINE":
        if "tiger" in n:   return A("Characters/Cat0.png", 4, 0)
        if "panther" in n or "jaguar" in n: return A("Characters/Cat0.png", 2, 0)
        if "kitten" in n:  return A("Characters/Cat0.png", 0, 0)
        return A("Characters/Cat0.png", 1, 0)

    if sym == "S_EYE":
        if "flaming" in n:  return A("Characters/Elemental0.png", 2, 4)
        if "freezing" in n: return A("Characters/Elemental0.png", 1, 4)
        if "shocking" in n: return A("Characters/Elemental0.png", 3, 4)
        return A("Characters/Elemental0.png", 0, 5)

    if sym == "S_GREMLIN":
        return A("Characters/Misc0.png", 2 if "winged" in n else (1 if "gargoyle" in n else 0), 1)
    if sym == "S_KOBOLD":
        return A("Characters/Player0.png", mnum % 6, 14)
    if sym == "S_IMP":
        return A("Characters/Demon0.png", mnum % 3, 4)
    if sym == "S_LEPRECHAUN":
        return A("Characters/Humanoid0.png", 4, 8)
    if sym == "S_MIMIC":
        return A("Characters/Elemental0.png", 0, 8)
    if sym == "S_NYMPH":
        return A("Characters/Humanoid0.png", mnum % 3, 18)
    if sym == "S_ORC":
        if "goblin" in n: return A("Characters/Humanoid0.png", 0 if "hob" not in n else 1, 4)
        if "shaman" in n: return A("Characters/Humanoid0.png", 6, 4)
        if "captain" in n or "uruk" in n: return A("Characters/Humanoid0.png", 5, 4)
        return A("Characters/Humanoid0.png", 2 + (mnum % 3), 4)
    if sym == "S_PIERCER":
        return A("Characters/Elemental0.png", mnum % 3, 6)
    if sym == "S_QUADRUPED":
        return A("Characters/Quadraped0.png", mnum % 6, 0)
    if sym == "S_RODENT":
        if "mole" in n: return A("Characters/Rodent0.png", 2, 2)
        return A("Characters/Rodent0.png", mnum % 4, 1)
    if sym == "S_SPIDER":
        if "scorpion" in n:  return A("Characters/Pest0.png", 3, 2)
        if "centipede" in n: return A("Characters/Pest0.png", 1, 2)
        return A("Characters/Pest0.png", 1 if "giant" in n else 0, 9)
    if sym == "S_TRAPPER":
        return A("Characters/Misc0.png", 0, 6)
    if sym == "S_UNICORN":
        if "white" in n: return A("Characters/Quadraped0.png", 1, 4)
        if "black" in n: return A("Characters/Quadraped0.png", 3, 4)
        if "gray" in n:  return A("Characters/Quadraped0.png", 2, 4)
        return A("Characters/Quadraped0.png", mnum % 4, 5)
    if sym == "S_VORTEX":
        if "fire" in n:  return A("Characters/Elemental0.png", 5, 2)
        if "ice" in n:   return A("Characters/Elemental0.png", 4, 2)
        if "dust" in n:  return A("Characters/Elemental0.png", 1, 2)
        if "energy" in n:return A("Characters/Elemental0.png", 2, 2)
        return A("Characters/Elemental0.png", 0, 2)
    if sym == "S_WORM":
        if "purple" in n: return A("Characters/Pest0.png", 4, 3)
        return A("Characters/Pest0.png", 1, 3)
    if sym == "S_XAN":
        return A("Characters/Pest0.png", 1, 5)
    if sym == "S_LIGHT":
        return A("Characters/Elemental0.png", 1 if "black" in n else 0, 10)
    if sym == "S_ZRUTY":
        return A("Characters/Misc0.png", 1, 3)
    if sym == "S_ANGEL":
        if "archon" in n: return A("Characters/Humanoid0.png", 6, 3)
        if "aleax" in n:  return A("Characters/Humanoid0.png", 3, 3)
        return A("Characters/Humanoid0.png", 4, 3)
    if sym == "S_BAT":
        if "raven" in n: return A("Characters/Avian0.png", 6, 4)
        return A("Characters/Avian0.png", 2 if "vampire" in n else (1 if "giant" in n else 0), 11)
    if sym == "S_CENTAUR":
        return A("Characters/Humanoid0.png", 1 + (mnum % 3), 13)
    if sym == "S_ELEMENTAL":
        if "fire" in n:  return A("Characters/Elemental0.png", 2, 3)
        if "earth" in n: return A("Characters/Elemental0.png", 3, 3)
        if "water" in n: return A("Characters/Elemental0.png", 4, 3)
        if "air" in n:   return A("Characters/Elemental0.png", 1, 3)
        return A("Characters/Elemental0.png", 0, 3)
    if sym == "S_FUNGUS":
        if "violet" in n: return A("Characters/Plant0.png", 4, 1)
        if "shrieker" in n: return A("Characters/Plant0.png", 0, 1)
        return A("Characters/Plant0.png", mnum % 5, 0)
    if sym == "S_GNOME":
        return A("Characters/Humanoid0.png", mnum % 4, 8)
    if sym == "S_GIANT":
        if "fire" in n:  return A("Characters/Humanoid0.png", 7, 0)
        if "frost" in n: return A("Characters/Humanoid0.png", 5, 0)
        if "stone" in n: return A("Characters/Humanoid0.png", 6, 0)
        if "storm" in n: return A("Characters/Humanoid0.png", 2, 1)
        if "ettin" in n: return A("Characters/Humanoid0.png", 0, 1)
        return A("Characters/Humanoid0.png", 1, 0)
    if sym == "S_JABBERWOCK":
        return A("Characters/Reptile0.png", 6, 2)
    if sym == "S_KOP":
        return A("Characters/Humanoid0.png", 4 + (mnum % 3), 2)
    if sym == "S_LICH":
        return A("Characters/Undead0.png", mnum % 3, 5)
    if sym == "S_MUMMY":
        return A("Characters/Undead0.png", mnum % 8, 1)
    if sym == "S_NAGA":
        return A("Characters/Reptile0.png", mnum % 8, 5)
    if sym == "S_OGRE":
        return A("Characters/Humanoid0.png", mnum % 3, 1)
    if sym == "S_SNAKE":
        return A("Characters/Reptile0.png", mnum % 6, 4)
    if sym == "S_TROLL":
        if "ice" in n or "water" in n: return A("Characters/Humanoid0.png", 1, 17)
        if "rock" in n or "olog" in n: return A("Characters/Humanoid0.png", 2, 17)
        return A("Characters/Humanoid0.png", 0, 17)
    if sym == "S_VAMPIRE":
        return A("Characters/Undead0.png", mnum % 3, 3)
    if sym == "S_WRAITH":
        return A("Characters/Undead0.png", 1, 7)
    if sym == "S_XORN":
        return A("Characters/Elemental0.png", 0, 1)
    if sym == "S_YETI":
        return A("Characters/Humanoid0.png", 0, 21)
    if sym == "S_ZOMBIE":
        if "skeleton" in n: return A("Characters/Undead0.png", 0, 2)
        if "ghoul" in n:    return A("Characters/Undead0.png", 4, 2)
        return A("Characters/Undead0.png", mnum % 8, 0)
    if sym == "S_GOLEM":
        if "iron" in n or "stone" in n or "glass" in n: return A("Characters/Elemental0.png", 1 + (mnum % 4), 1)
        return A("Characters/Elemental0.png", mnum % 8, 0)
    if sym == "S_GHOST":
        return A("Characters/Undead0.png", 3 if "shade" in n else 0, 4)
    if sym == "S_DEMON":
        if "succubus" in n or "incubus" in n: return A("Characters/Demon0.png", 0, 6)
        return A("Characters/Demon0.png", mnum % 8, 0)
    if sym == "S_EEL":
        return A("Characters/Aquatic0.png", mnum % 5, 1)
    if sym == "S_LIZARD":
        return A("Characters/Reptile0.png", mnum % 3, 8)
    if sym == "S_HUMANOID":
        return A("Characters/Humanoid0.png", mnum % 6, 6)
    # S_HUMAN and misc roles/quest leaders/nemeses
    return A("Characters/Humanoid0.png", mnum % 6, 6)


def color_col(col):
    """Map NetHack 16-color index to an 8-column DawnLike item color column."""
    tbl = {
        CLR_RED: 0, CLR_ORANGE: 1, CLR_BROWN: 1, CLR_YELLOW: 2,
        CLR_GREEN: 3, CLR_BRIGHT_GREEN: 4, CLR_CYAN: 5, CLR_BRIGHT_CYAN: 5,
        CLR_BLUE: 6, CLR_BRIGHT_BLUE: 6, CLR_MAGENTA: 7, CLR_BRIGHT_MAGENTA: 7,
        CLR_WHITE: 2, CLR_GRAY: 6, CLR_BLACK: 7, NO_COLOR: 1,
    }
    return tbl.get(col, 0)


def map_object(tp, otyp, macro, col):
    n = macro.lower()
    G = lambda rel, c, r: (tp.get(rel, c, r), tp.get(rel, c, r))
    A = tp.anim
    cc = color_col(col)

    # Iconic items first
    if otyp == 447 or "boulder" in n:    return G("Items/Rock.png", 2, 1)
    if otyp == 448 or "statue" in n:     return A("Objects/Decor0.png", 3, 20)
    if "amulet_of_yendor" in n:          return G("Items/Amulet.png", 1, 2)
    if "gold_piece" in n:                return G("Items/Money.png", 0, 0)
    if "corpse" in n:                    return G("Items/Flesh.png", 0, 0)
    if "pick_axe" in n or "dwarvish_mattock" in n: return G("Items/ShortWep.png", 2, 3)
    if "chest" in n or "large_box" in n or "ice_box" in n: return A("Items/Chest0.png", 0, 0)
    if "key" in n or "lock_pick" in n or "credit_card" in n: return G("Items/Key.png", 0, 0)
    if "lamp" in n or "lantern" in n:    return G("Items/Light.png", 3, 0)
    if "candle" in n:                    return G("Items/Light.png", 0, 0)
    if "mirror" in n or "bell" in n or "candelabrum" in n: return G("Items/Tool.png", 1, 0)
    if "horn" in n or "flute" in n or "whistle" in n or "bugle" in n or "harp" in n or "drum" in n:
        return G("Items/Music.png", otyp % 4, 0)
    if "bag" in n or "sack" in n:        return G("Items/Tool.png", 5, 1)
    if "blindfold" in n or "towel" in n or "lenses" in n: return G("Items/Tool.png", 2, 0)
    if "stethoscope" in n or "tinning" in n or "can_of" in n or "leash" in n or "tallow" in n or "wax" in n or "crystal_ball" in n or "figurin" in n or "camera" in n:
        return G("Items/Tool.png", otyp % 8, 0)

    # Potions
    if n.startswith("pot_") or "potion" in n:
        return G("Items/Potion.png", cc, otyp % 4)
    # Scrolls
    if n.startswith("scr_") or "scroll" in n:
        return G("Items/Scroll.png", cc, otyp % 4)
    # Wands
    if n.startswith("wan_") or "wand" in n:
        return G("Items/Wand.png", cc, otyp % 5)
    # Rings
    if n.startswith("rin_") or "ring" in n:
        return G("Items/Ring.png", cc, otyp % 5)
    # Amulets
    if n.startswith("amulet"):
        return G("Items/Amulet.png", cc, otyp % 2)
    # Spellbooks
    if n.startswith("spe_") or "spellbook" in n:
        return G("Items/Book.png", cc, otyp % 5)
    # Armor / Clothing
    if "shield" in n:
        return G("Items/Shield.png", otyp % 7, 0)
    if "helm" in n or "hat" in n or "cap" in n or "hood" in n or "crown" in n or "fedora" in n or "kabuto" in n or "mitre" in n:
        return G("Items/Hat.png", otyp % 6, 2 if "crown" in n else 0)
    if "boot" in n or "shoe" in n or "tabi" in n:
        return G("Items/Boot.png", otyp % 8, 0)
    if "glove" in n or "gauntlet" in n:
        return G("Items/Glove.png", otyp % 4, 0)
    if "cloak" in n or "robe" in n or "apron" in n or "toga" in n or "mummy_wrapping" in n or "opera" in n:
        return G("Items/Armor.png", otyp % 8, 4)
    if "dragon_scale" in n or "dragon_scales" in n:
        return G("Items/Armor.png", cc, 0)
    if "mail" in n or "plate" in n or "armor" in n or "shirt" in n or "jacket" in n or "cuirass" in n or "hauberk" in n or "corselet" in n:
        return G("Items/Armor.png", otyp % 8, 6)
    # Weapons & Ammo
    if "arrow" in n or "bolt" in n or "dart" in n or "shuriken" in n or "ya" == n:
        return G("Items/Ammo.png", otyp % 6, 2)
    if "bow" in n or "sling" in n:
        return G("Items/Ammo.png", otyp % 6, 1)
    if "boomerang" in n:
        return G("Items/Ammo.png", 2, 3)
    if "dagger" in n or "knife" in n or "athame" in n or "scalpel" in n or "crysknife" in n or "worm_tooth" in n:
        return G("Items/ShortWep.png", otyp % 7, 0)
    if "axe" in n or "hammer" in n or "mace" in n or "flail" in n or "morning_star" in n or "club" in n or "aklys" in n:
        return G("Items/MedWep.png", otyp % 6, 0)
    if "spear" in n or "lance" in n or "trident" in n or "javelin" in n or "halberd" in n or "glaive" in n or "bardiche" in n or "pole" in n or "ranseur" in n or "partisan" in n or "spetum" in n or "fauchard" in n or "guisarme" in n or "voulge" in n or "bill" in n or "lucern" in n or "bec_de" in n or "quarterstaff" in n:
        return G("Items/LongWep.png", otyp % 6, 2)
    if "sword" in n or "katana" in n or "tsurugi" in n or "scimitar" in n or "saber" in n or "sabre" in n or "wakizashi" in n or "blade" in n:
        return G("Items/LongWep.png", otyp % 6, 1)
    if "whip" in n:
        return G("Items/LongWep.png", 1, 5)
    # Food
    if any(k in n for k in ["food", "ration", "lembas", "apple", "orange", "pear", "melon", "banana", "carrot", "clove", "sprig", "slime_mold", "cream_pie", "candy", "fortune", "pancake", "tripe", "egg", "tin", "lump", "meat", "glob", "jelly", "eucalyptus", "kelp", "cram", "k_ration", "c_ration"]):
        if "apple" in n:   return G("Items/Food.png", 0, 2)
        if "orange" in n:  return G("Items/Food.png", 1, 2)
        if "carrot" in n:  return G("Items/Food.png", 0, 3)
        if "banana" in n:  return G("Items/Food.png", 4, 2)
        if "melon" in n:   return G("Items/Food.png", 3, 2)
        if "tin" in n:     return G("Items/Food.png", 4, 4)
        if "meat" in n or "tripe" in n or "glob" in n: return G("Items/Flesh.png", otyp % 6, 0)
        return G("Items/Food.png", otyp % 6, 4)
    # Gems / Rocks
    if any(k in n for k in ["gem", "diamond", "ruby", "jacinth", "sapphire", "opal", "emerald", "turquoise", "citrine", "aquamarine", "amber", "topaz", "jet", "obsidian", "agate", "amethyst", "jasper", "fluorite", "jade", "garnet", "chrysoberyl", "glass", "stone", "rock", "flint", "dilithium"]):
        if "rock" in n or "flint" in n or "loadstone" in n or "luckstone" in n or "touchstone" in n:
            return G("Items/Rock.png", otyp % 4, 0)
        return G("Items/Money.png", cc, 2 + (otyp % 2))
    # Iron ball / chain / venom / fallback
    if "ball" in n or "chain" in n:
        return G("Items/Rock.png", 0, 1)
    return G("Items/Tool.png", otyp % 8, 1)


def build_wall_theme(tp, bx, by):
    """Map 4-bit cardinal wall bitmask (N=1, E=2, S=4, W=8) to DawnLike Wall.png (7x3 block at bx,by)."""
    W = lambda dx, dy: tp.get("Objects/Wall.png", bx + dx, by + dy)
    # DawnLike 7x3 wall layout (verified visually in Wall.png rows 0-2):
    # (0,0)=SE  (1,0)=EW  (2,0)=SW  (3,0)=pillar  (4,0)=ESW  (5,0)=cap
    # (0,1)=NS  (1,1)=iso (2,1)=NS  (3,1)=NES     (4,1)=NESW (5,1)=NSW
    # (0,2)=NE  (1,2)=EW  (2,2)=NW  (3,2)=cap     (4,2)=NEW  (5,2)=cap
    out = [0] * 16
    for m in range(16):
        N, E, S, Wb = (m & 1), (m & 2), (m & 4), (m & 8)
        if N and E and S and Wb:   t = W(4, 1)
        elif N and E and S:        t = W(3, 1)
        elif N and Wb and S:       t = W(5, 1)
        elif E and S and Wb:       t = W(4, 0)
        elif N and E and Wb:       t = W(4, 2)
        elif S and E:              t = W(0, 0)
        elif S and Wb:             t = W(2, 0)
        elif N and E:              t = W(0, 2)
        elif N and Wb:             t = W(2, 2)
        elif E or Wb:              t = W(1, 0)
        elif N or S:               t = W(0, 1)
        else:                      t = W(1, 1)
        out[m] = t
    return out


def build_floor_theme(tp, bx, by):
    """Return [room_floor, room_shadow_top, corridor_floor, unexplored_dark] from Floor.png."""
    F = lambda dx, dy: tp.get("Objects/Floor.png", bx + dx, by + dy)
    # In DawnLike Floor.png, each 7x3 block has (1,1)=center floor, (1,0)=top-edge shadowed floor, (5,1)=narrow corridor!
    return [F(1, 1), F(1, 0), F(5, 1), tp.get("Objects/Wall.png", 9, 0)]


def main():
    tp = TilePool()

    # 1. 13 NetHack hero roles (Arc, Bar, Cav, Hea, Kni, Mon, Pri, Ran, Rog, Sam, Tou, Val, Wiz)
    role_coords = [
        (6, 1),  # 0 Arc  (fedora explorer)
        (3, 3),  # 1 Bar  (horned axe barbarian)
        (4, 4),  # 2 Cav  (caveman)
        (1, 4),  # 3 Hea  (white-robed healer)
        (1, 3),  # 4 Kni  (silver knight)
        (7, 7),  # 5 Mon  (robed monk)
        (0, 4),  # 6 Pri  (priest)
        (2, 3),  # 7 Ran  (green archer ranger)
        (2, 4),  # 8 Rog  (hooded rogue)
        (4, 3),  # 9 Sam  (armored samurai)
        (7, 1),  # 10 Tou (tourist)
        (5, 3),  # 11 Val (winged-helm valkyrie)
        (6, 3),  # 12 Wiz (blue pointy-hat wizard)
    ]
    hero_roles = [tp.anim("Characters/Player0.png", c, r) for c, r in role_coords]

    # 2. All 381 monsters
    mons_meta = parse_nethack_monsters()
    mon_tiles = [map_monster(tp, i, nm, sym, col) for i, (nm, sym, col) in enumerate(mons_meta)]

    # 3. All 453 objects
    objs_meta = parse_nethack_objects()
    obj_tiles = [map_object(tp, i, macro, col) for i, (macro, _, col) in enumerate(objs_meta)]

    # 4. 16 varied corpse sprites from Items/Flesh.png
    corpse_tiles = [(tp.get("Items/Flesh.png", i % 8, i // 8), tp.get("Items/Flesh.png", i % 8, i // 8))
                    for i in range(16)]

    # 5. All 96 cmap terrain tiles (S_stone=0 .. 95)
    cmap_tiles = [(tp.get("Objects/Floor.png", 1, 7), tp.get("Objects/Floor.png", 1, 7))] * 96
    A = tp.anim
    G = lambda rel, c, r: (tp.get(rel, c, r), tp.get(rel, c, r))
    # Doors
    cmap_tiles[12] = G("Objects/Floor.png", 5, 7)             # S_ndoor (open doorway)
    cmap_tiles[13] = A("Objects/Door0.png", 1, 0)             # S_vodoor (open door)
    cmap_tiles[14] = A("Objects/Door0.png", 1, 0)             # S_hodoor
    cmap_tiles[15] = A("Objects/Door0.png", 0, 0)             # S_vcdoor (closed wood door)
    cmap_tiles[16] = A("Objects/Door0.png", 0, 0)             # S_hcdoor
    cmap_tiles[17] = G("Objects/Fence.png", 4, 4)             # S_bars (iron bars)
    cmap_tiles[18] = A("Objects/Tree0.png", 1, 3)             # S_tree
    # Stairs & Ladders
    cmap_tiles[23] = G("Objects/Tile.png", 5, 3)              # S_upstair
    cmap_tiles[24] = G("Objects/Tile.png", 4, 3)              # S_dnstair
    cmap_tiles[25] = G("Objects/Tile.png", 0, 3)              # S_upladder
    cmap_tiles[26] = G("Objects/Tile.png", 1, 3)              # S_dnladder
    # Dungeon furniture
    cmap_tiles[27] = A("Objects/Decor0.png", 5, 7)            # S_altar
    cmap_tiles[28] = A("Objects/Decor0.png", 0, 17)           # S_grave (RIP)
    cmap_tiles[29] = A("Objects/Decor0.png", 7, 7)            # S_throne (golden throne!)
    cmap_tiles[30] = A("Objects/Decor0.png", 2, 20)           # S_sink
    cmap_tiles[31] = A("Objects/Decor0.png", 0, 20)           # S_fountain
    cmap_tiles[32] = A("Objects/Pit0.png", 1, 9)              # S_pool (water!)
    cmap_tiles[33] = G("Objects/Tile.png", 3, 0)              # S_ice
    cmap_tiles[34] = A("Objects/Pit0.png", 1, 27)             # S_lava (animated magma!)
    cmap_tiles[35] = cmap_tiles[36] = G("Objects/Floor.png", 8, 19)  # drawbridge open
    cmap_tiles[37] = cmap_tiles[38] = G("Objects/Door0.png", 0, 1)   # drawbridge closed
    cmap_tiles[39] = G("Objects/Tile.png", 7, 0)              # S_air
    cmap_tiles[40] = G("Objects/Tile.png", 2, 0)              # S_cloud
    cmap_tiles[41] = A("Objects/Pit0.png", 1, 9)              # S_water
    # Traps (42..64)
    cmap_tiles[42] = A("Objects/Trap0.png", 0, 0)             # arrow
    cmap_tiles[43] = A("Objects/Trap0.png", 1, 0)             # dart
    cmap_tiles[44] = A("Objects/Trap0.png", 3, 0)             # falling rock
    cmap_tiles[45] = A("Objects/Trap0.png", 7, 0)             # squeaky board
    cmap_tiles[46] = A("Objects/Trap0.png", 2, 0)             # bear trap
    cmap_tiles[47] = A("Objects/Trap0.png", 4, 0)             # land mine
    cmap_tiles[48] = A("Objects/Trap0.png", 5, 0)             # rolling boulder
    cmap_tiles[49] = A("Objects/Trap0.png", 6, 0)             # sleeping gas
    cmap_tiles[50] = A("Objects/Trap0.png", 0, 1)             # rust trap
    cmap_tiles[51] = A("Objects/Trap0.png", 7, 1)             # fire trap
    cmap_tiles[52] = A("Objects/Trap0.png", 4, 2)             # pit
    cmap_tiles[53] = A("Objects/Trap0.png", 0, 2)             # spiked pit
    cmap_tiles[54] = A("Objects/Trap0.png", 4, 2)             # hole
    cmap_tiles[55] = A("Objects/Trap0.png", 2, 2)             # trapdoor
    cmap_tiles[56] = A("Objects/Trap0.png", 4, 1)             # teleport trap
    cmap_tiles[57] = A("Objects/Trap0.png", 3, 1)             # level teleporter
    cmap_tiles[58] = A("Objects/Door0.png", 4, 5)             # magic portal (swirling!)
    cmap_tiles[59] = A("Objects/Decor0.png", 0, 19)           # spider web
    cmap_tiles[60] = A("Objects/Decor0.png", 4, 20)           # statue trap
    cmap_tiles[61] = A("Objects/Trap0.png", 6, 1)             # magic trap
    cmap_tiles[62] = A("Objects/Trap0.png", 5, 1)             # anti-magic
    cmap_tiles[63] = A("Objects/Trap0.png", 2, 1)             # polymorph trap
    cmap_tiles[64] = A("Objects/Trap0.png", 7, 1)             # vibrating square
    # Beams (65..69)
    for b in range(65, 70):
        cmap_tiles[b] = A("Objects/Effect0.png", 1, 7)

    # 6. 7 Explosion types (dark, noxious, muddy, wet, magical, fiery, frosty)
    explode_tiles = [
        A("Objects/Effect0.png", 1, 4),  # dark
        A("Objects/Effect0.png", 4, 4),  # noxious green
        A("Objects/Effect0.png", 1, 4),  # muddy
        A("Objects/Effect0.png", 1, 7),  # wet blue
        A("Objects/Effect0.png", 1, 10), # magical
        A("Objects/Effect0.png", 1, 1),  # fiery orange-red
        A("Objects/Effect0.png", 4, 7),  # frosty ice
    ]

    # 7. 6 Branch wall + floor themes!
    # 0=Main Dungeon (cool stone), 1=Deep Main D12+ (dark slate),
    # 2=Gnomish Mines (warm rocky cavern), 3=Minetown/Quest (warm timber/brick),
    # 4=Sokoban/Medusa (bright marble), 5=Gehennom/Hell (fiery crimson-black)
    wall_themes = [
        build_wall_theme(tp, 0, 6),   # 0 Main cool stone brick
        build_wall_theme(tp, 0, 9),   # 1 Deep Main dark slate brick
        build_wall_theme(tp, 0, 15),  # 2 Mines sandy/brown rock cavern
        build_wall_theme(tp, 7, 3),   # 3 Minetown / Quest timber-brick
        build_wall_theme(tp, 7, 15),  # 4 Sokoban / Medusa pale marble rock
        build_wall_theme(tp, 14, 18), # 5 Gehennom fiery obsidian rock
    ]
    floor_themes = [
        build_floor_theme(tp, 0, 6),   # 0 Main gray stone tiles
        build_floor_theme(tp, 0, 9),   # 1 Deep Main dark stone tiles
        build_floor_theme(tp, 14, 9),  # 2 Mines brown cavern earth
        build_floor_theme(tp, 7, 18),  # 3 Minetown / Quest warm brick/wood
        build_floor_theme(tp, 0, 3),   # 4 Sokoban / Medusa bright cyan-marble
        build_floor_theme(tp, 0, 12),  # 5 Gehennom dark underworld floor
    ]
    water_tile = A("Objects/Pit0.png", 1, 9)
    lava_tile = A("Objects/Pit0.png", 1, 27)
    invis_tile = A("Objects/Effect0.png", 4, 7)

    # Write binary atlas
    with open(OUT_BIN, "wb") as f:
        f.write(struct.pack("<III", MAGIC, VERSION, len(tp.tiles)))
        for pair in hero_roles:
            f.write(struct.pack("<HH", *pair))
        for pair in mon_tiles:
            f.write(struct.pack("<HH", *pair))
        for pair in obj_tiles:
            f.write(struct.pack("<HH", *pair))
        for pair in corpse_tiles:
            f.write(struct.pack("<HH", *pair))
        for pair in cmap_tiles:
            f.write(struct.pack("<HH", *pair))
        for pair in explode_tiles:
            f.write(struct.pack("<HH", *pair))
        for wt in wall_themes:
            f.write(struct.pack("<16H", *wt))
        for ft in floor_themes:
            f.write(struct.pack("<4H", *ft))
        f.write(struct.pack("<HHHHHH", *water_tile, *lava_tile, *invis_tile))
        for nm, _, _ in mons_meta:
            b = nm.lower().encode("ascii", "replace")[:31]
            f.write(b + b"\x00" * (32 - len(b)))
        for raw in tp.tiles:
            f.write(raw)

    sz_kb = os.path.getsize(OUT_BIN) / 1024.0
    print(f"Built {OUT_BIN}: {len(tp.tiles)} unique 16x16 RGBA tiles ({sz_kb:.1f} KB)")
    print(f"  Mapped: 13 roles, {len(mon_tiles)} monsters, {len(obj_tiles)} objects, 96 cmap, 6 branch themes")


if __name__ == "__main__":
    main()
