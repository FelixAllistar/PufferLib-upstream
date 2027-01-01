#!/usr/bin/env python3
"""Mix CC0 dark dungeon ambience + frame-exact CC0 RPG SFX onto an nh_render MP4.
Reads the TSV event file emitted by `nh_render --events-out` (video_frame\tevent)
and mixes stereo 48kHz PCM in numpy (fast, zero ffmpeg filter-graph limits!)
before muxing AAC audio cleanly into the H.264 MP4 via ffmpeg.
All audio assets are 100% CC0 (Kenney RPG Audio, ArtisticDude RPG Sound Pack,
Rubberduck 80 CC0 RPG SFX, OpenGameArt CC0 Dungeon Ambience).
"""
import argparse
import os
import subprocess
import sys
import wave
import numpy as np

ROOT = "/home/felix/puffertank/puffer_nethack"
AUD = os.path.join(ROOT, "resources/audio")
FFMPEG = "/home/felix/.local/bin/ffmpeg"
SR = 48000

SFX_MAP = {
    "HIT": [
        "artisticdude_rpg/RPG Sound Pack/battle/swing.wav",
        "artisticdude_rpg/RPG Sound Pack/battle/swing2.wav",
        "artisticdude_rpg/RPG Sound Pack/battle/swing3.wav",
    ],
    "KILL": [
        "artisticdude_rpg/RPG Sound Pack/battle/sword-unsheathe.wav",
        "artisticdude_rpg/RPG Sound Pack/battle/sword-unsheathe2.wav",
        "rubberduck_rpg/metal_01.ogg",
    ],
    "HURT": [
        "rubberduck_rpg/wood_02.ogg",
        "rubberduck_rpg/stones_02.ogg",
        "kenney_rpg/OGG/chop.ogg",
    ],
    "DOOR": [
        "kenney_rpg/OGG/doorOpen_1.ogg",
        "kenney_rpg/OGG/doorOpen_2.ogg",
        "artisticdude_rpg/RPG Sound Pack/world/door.wav",
    ],
    "GOLD": [
        "artisticdude_rpg/RPG Sound Pack/inventory/coin.wav",
        "artisticdude_rpg/RPG Sound Pack/inventory/coin2.wav",
        "rubberduck_rpg/item_coins_01.ogg",
    ],
    "POTION": [
        "artisticdude_rpg/RPG Sound Pack/inventory/bubble.wav",
        "artisticdude_rpg/RPG Sound Pack/inventory/bubble2.wav",
        "artisticdude_rpg/RPG Sound Pack/inventory/bottle.wav",
    ],
    "EAT": [
        "artisticdude_rpg/RPG Sound Pack/inventory/cloth.wav",
        "kenney_rpg/OGG/cloth2.ogg",
    ],
    "PRAY": [
        "artisticdude_rpg/RPG Sound Pack/battle/magic1.wav",
        "rubberduck_rpg/spell_01.ogg",
    ],
    "SPELL": [
        "rubberduck_rpg/spell_fire_01.ogg",
        "rubberduck_rpg/spell_fire_03.ogg",
        "artisticdude_rpg/RPG Sound Pack/battle/spell.wav",
    ],
    "STAIRS": [
        "rubberduck_rpg/stones_01.ogg",
        "rubberduck_rpg/stones_03.ogg",
        "rubberduck_rpg/item_stone_01.ogg",
    ],
    "LEVEL": [
        "rubberduck_rpg/item_gem_01.ogg",
        "artisticdude_rpg/RPG Sound Pack/interface/interface1.wav",
    ],
    "ACH_MIN": [
        "rubberduck_rpg/item_gem_02.ogg",
        "artisticdude_rpg/RPG Sound Pack/interface/interface2.wav",
    ],
    "ACH_MAJ": [
        "rubberduck_rpg/item_gem_03.ogg",
        "artisticdude_rpg/RPG Sound Pack/battle/magic1.wav",
    ],
    "STEP": [
        "kenney_rpg/OGG/footstep00.ogg",
        "kenney_rpg/OGG/footstep01.ogg",
        "kenney_rpg/OGG/footstep02.ogg",
        "kenney_rpg/OGG/footstep03.ogg",
    ],
    "DEATH": [
        "rubberduck_rpg/creature_roar_01.ogg",
        "artisticdude_rpg/RPG Sound Pack/inventory/metal-ringing.wav",
    ],
    "ASCEND": [
        "rubberduck_rpg/spell_02.ogg",
        "rubberduck_rpg/item_gem_04.ogg",
    ],
}

# Per-event volume (0..1) and minimum spacing in video frames (@ 30fps) to avoid audio spam
SFX_CFG = {
    "STEP":    (0.11, 7),
    "HIT":     (0.32, 4),
    "KILL":    (0.45, 5),
    "HURT":    (0.36, 5),
    "DOOR":    (0.38, 10),
    "GOLD":    (0.34, 8),
    "POTION":  (0.42, 12),
    "EAT":     (0.28, 12),
    "PRAY":    (0.55, 18),
    "SPELL":   (0.48, 8),
    "STAIRS":  (0.52, 15),
    "LEVEL":   (0.58, 15),
    "ACH_MIN": (0.58, 18),
    "ACH_MAJ": (0.72, 24),
    "DEATH":   (0.80, 30),
    "ASCEND":  (0.85, 30),
}

def decode_stereo_f32(path, max_sec=None):
    cmd = [FFMPEG, "-loglevel", "error", "-i", path]
    if max_sec is not None:
        cmd += ["-t", f"{max_sec:.3f}"]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(SR), "-"]
    out = subprocess.check_output(cmd)
    arr = np.frombuffer(out, dtype=np.float32).reshape(-1, 2).copy()
    # Normalize peak softly so every pack matches cleanly
    pk = float(np.max(np.abs(arr))) if arr.size else 1.0
    if pk > 1e-4:
        arr *= min(1.0, 0.92 / pk)
    return arr

def probe_duration(mp4_path):
    cmd = [FFMPEG, "-i", mp4_path]
    p = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    for line in p.stderr.splitlines():
        if "Duration:" in line:
            ts = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = ts.split(":")
            return int(h) * 3600.0 + int(m) * 60.0 + float(s)
    return 60.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_in")
    ap.add_argument("events_tsv")
    ap.add_argument("video_out")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--music", default=os.path.join(AUD, "music/dungeon_ambient_1.ogg"))
    ap.add_argument("--theme", default=os.path.join(AUD, "music/dungeon-theme-0_dungeon_0.ogg"))
    args = ap.parse_args()

    dur = probe_duration(args.video_in)
    n_samples = int(round((dur + 0.15) * SR))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    # 1. Atmospheric CC0 dark dungeon bed (looped smoothly with crossfade!)
    def add_loop(path, gain):
        if not os.path.exists(path):
            return
        bed = decode_stereo_f32(path)
        if len(bed) < SR:
            return
        pos = 0
        xf = min(SR, len(bed) // 6)
        while pos < n_samples:
            chunk = bed
            end = min(n_samples, pos + len(chunk))
            ln = end - pos
            if pos > 0 and xf > 0 and ln > xf:
                ramp = np.linspace(0.0, 1.0, xf, dtype=np.float32)[:, None]
                mix[pos:pos + xf] += chunk[:xf] * (gain * ramp)
                mix[pos + xf:end] += chunk[xf:ln] * gain
            else:
                mix[pos:end] += chunk[:ln] * gain
            if end >= n_samples:
                break
            # Fade tail into next loop
            tail_s = max(pos, end - xf)
            if tail_s < end:
                tlen = end - tail_s
                mix[tail_s:end] *= np.linspace(1.0, 0.35, tlen, dtype=np.float32)[:, None]
            pos = end - xf

    add_loop(args.music, 0.24)
    add_loop(args.theme, 0.16)

    # 2. Load only needed CC0 SFX clips
    cache = {}
    def get_clip(ev, variant):
        paths = SFX_MAP.get(ev, [])
        if not paths:
            return None
        rel = paths[variant % len(paths)]
        full = os.path.join(AUD, rel)
        if not os.path.exists(full):
            return None
        if full not in cache:
            cache[full] = decode_stereo_f32(full, max_sec=2.2)
        return cache[full]

    # 3. Place frame-exact SFX with subtle stereo width + rate limiting
    last_frame = {}
    counts = {}
    placed = 0
    if os.path.exists(args.events_tsv):
        with open(args.events_tsv, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                fi = int(parts[0])
                ev = parts[1]
                if ev not in SFX_CFG:
                    continue
                gain, min_gap = SFX_CFG[ev]
                if fi - last_frame.get(ev, -9999) < min_gap:
                    continue
                last_frame[ev] = fi
                c = counts.get(ev, 0)
                counts[ev] = c + 1
                clip = get_clip(ev, c)
                if clip is None or len(clip) == 0:
                    continue
                s0 = int(round((fi / args.fps) * SR))
                if s0 >= n_samples:
                    continue
                s1 = min(n_samples, s0 + len(clip))
                ln = s1 - s0
                # Gentle alternating stereo pan for steps/hits so dungeon feels alive
                pan = 0.0 if ev in ("ACH_MAJ", "ACH_MIN", "DEATH", "ASCEND", "LEVEL", "PRAY") else (((c * 37) % 11 - 5) / 22.0)
                gl = gain * (1.0 - max(0.0, pan))
                gr = gain * (1.0 + min(0.0, pan))
                mix[s0:s1, 0] += clip[:ln, 0] * gl
                mix[s0:s1, 1] += clip[:ln, 1] * gr
                placed += 1

    # Soft fade-in (0.5s) and fade-out (1.5s) + gentle soft limiter
    fi_n = min(n_samples, int(0.5 * SR))
    fo_n = min(n_samples, int(1.5 * SR))
    mix[:fi_n] *= np.linspace(0.0, 1.0, fi_n, dtype=np.float32)[:, None]
    mix[-fo_n:] *= np.linspace(1.0, 0.0, fo_n, dtype=np.float32)[:, None]
    mix = np.tanh(mix * 1.15) * 0.88

    wav_tmp = args.video_out + ".tmp.wav"
    pcm16 = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(wav_tmp, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    # Mux untouched H.264 video stream + crisp 192kbps AAC audio
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-i", args.video_in, "-i", wav_tmp,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", args.video_out
    ]
    subprocess.check_call(cmd)
    os.remove(wav_tmp)
    print(f"[nh_mix_audio] {args.video_out} | dur={dur:.1f}s | placed={placed} SFX | counts={counts}")

if __name__ == "__main__":
    main()
