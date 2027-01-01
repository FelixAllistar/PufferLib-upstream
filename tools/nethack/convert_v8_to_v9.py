#!/usr/bin/env python3
"""Function-preserving V8.1 (f6a934a39) -> V9 (bafc081e7) NetHack checkpoint converter.

Pure stdlib (no numpy). Zero-pads ONLY the 3 widened encoder matrices so step-0
forward pass is bit-exact:
  - bl_w:   (64, 172)   -> (64, 174)   [+2 pray_dt/pray_ready cols zeroed]
  - proj_w: (512, 1984) -> (512, 2000) [+2 pray cols zeroed, +12/+12 trap0/trap1 dir8 cols zeroed, shifts preserved]
  - tr_w:   (32, 18)    -> (32, 30)    [+12 dir8/local/adj/on_axis cols zeroed]
"""
import argparse
import array
import hashlib
import os
import sys

V8_ELEMS = 4_338_048
V9_ELEMS = 4_346_752

OFF_BL_W = 664_064
BL_ROWS, BL_C_V8, BL_C_V9 = 64, 172, 174

OFF_PROJ_V8 = OFF_BL_W + BL_ROWS * BL_C_V8          # 675_072
OFF_PROJ_V9 = OFF_BL_W + BL_ROWS * BL_C_V9          # 675_200
PROJ_ROWS, PROJ_C_V8, PROJ_C_V9 = 512, 1984, 2000

OFF_MID_V8 = OFF_PROJ_V8 + PROJ_ROWS * PROJ_C_V8    # 1_690_880
OFF_MID_V9 = OFF_PROJ_V9 + PROJ_ROWS * PROJ_C_V9    # 1_699_200

OFF_TR_V8 = 1_828_640
MID_LEN = OFF_TR_V8 - OFF_MID_V8                    # 137_760
OFF_TR_V9 = OFF_MID_V9 + MID_LEN                    # 1_836_960
TR_ROWS, TR_C_V8, TR_C_V9 = 32, 18, 30

OFF_TAIL_V8 = OFF_TR_V8 + TR_ROWS * TR_C_V8         # 1_829_216
OFF_TAIL_V9 = OFF_TR_V9 + TR_ROWS * TR_C_V9         # 1_837_920
TAIL_LEN = V8_ELEMS - OFF_TAIL_V8                   # 2_508_832
assert OFF_TAIL_V9 + TAIL_LEN == V9_ELEMS


def convert(src_path: str, dst_path: str) -> None:
    with open(src_path, "rb") as f:
        raw = f.read()
    if len(raw) != V8_ELEMS * 4:
        raise SystemExit(
            f"Expected V8.1 checkpoint with {V8_ELEMS*4} B, got {len(raw)} B in {src_path}"
        )
    src = array.array("f")
    src.frombytes(raw)
    if sys.byteorder != "little":
        src.byteswap()

    dst = array.array("f", [0.0]) * V9_ELEMS

    # 1. Prefix before bl_w
    dst[0:OFF_BL_W] = src[0:OFF_BL_W]

    # 2. bl_w: (64, 172) -> (64, 174)
    for r in range(BL_ROWS):
        s0 = OFF_BL_W + r * BL_C_V8
        d0 = OFF_BL_W + r * BL_C_V9
        dst[d0:d0 + BL_C_V8] = src[s0:s0 + BL_C_V8]

    # 3. proj_w: (512, 1984) -> (512, 2000)
    c1971 = 0.0
    cpad = 0.0
    for r in range(PROJ_ROWS):
        s0 = OFF_PROJ_V8 + r * PROJ_C_V8
        d0 = OFF_PROJ_V9 + r * PROJ_C_V9
        v1971 = abs(src[s0 + 1971])
        if v1971 > c1971:
            c1971 = v1971
        for c in range(1972, PROJ_C_V8):
            vp = abs(src[s0 + c])
            if vp > cpad:
                cpad = vp
        dst[d0 + 0:d0 + 620] = src[s0 + 0:s0 + 620]
        dst[d0 + 622:d0 + 1874] = src[s0 + 620:s0 + 1872]
        dst[d0 + 1874:d0 + 1892] = src[s0 + 1872:s0 + 1890]
        dst[d0 + 1904:d0 + 1922] = src[s0 + 1890:s0 + 1908]
        dst[d0 + 1934:d0 + 1998] = src[s0 + 1908:s0 + 1972]

    print(f"[check] proj_w col 1971 max|w|={c1971:.5f}, pad 1972..1983 max|w|={cpad:.5f}")
    if c1971 < 0.05 or cpad > 0.05:
        print("[warn] unexpected proj_w alignment sentinel magnitudes; verify offsets!", file=sys.stderr)

    # 4. Middle weights between proj_w and tr_w
    dst[OFF_MID_V9:OFF_TR_V9] = src[OFF_MID_V8:OFF_TR_V8]

    # 5. tr_w: (32, 18) -> (32, 30)
    for r in range(TR_ROWS):
        s0 = OFF_TR_V8 + r * TR_C_V8
        d0 = OFF_TR_V9 + r * TR_C_V9
        dst[d0:d0 + TR_C_V8] = src[s0:s0 + TR_C_V8]

    # 6. Tail (biases, RNN, decoder, value head)
    dst[OFF_TAIL_V9:V9_ELEMS] = src[OFF_TAIL_V8:V8_ELEMS]

    # Exact active-weight L2 conservation (excluding V8 unused proj_w pad 1972..1983)
    v8_active_l2 = 0.0
    for v in src[0:OFF_PROJ_V8]:
        v8_active_l2 += v * v
    for r in range(PROJ_ROWS):
        s0 = OFF_PROJ_V8 + r * PROJ_C_V8
        for v in src[s0:s0 + 1972]:
            v8_active_l2 += v * v
    for v in src[OFF_MID_V8:V8_ELEMS]:
        v8_active_l2 += v * v

    v9_l2 = 0.0
    for v in dst:
        v9_l2 += v * v

    rel_err = abs(v8_active_l2 - v9_l2) / max(v8_active_l2, 1e-12)
    print(f"[check] active L2 conservation: v8={v8_active_l2:.6f} v9={v9_l2:.6f} rel_err={rel_err:.2e}")
    assert rel_err < 1e-6, f"L2 mismatch: {rel_err}"

    if sys.byteorder != "little":
        dst.byteswap()
    out_bytes = dst.tobytes()
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "wb") as f:
        f.write(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    print(f"[ok] wrote {dst_path} ({len(out_bytes)} B, sha256={sha})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="V8.1 checkpoint (.bin)")
    ap.add_argument("dst", help="Output V9 zero-padded checkpoint (.bin)")
    args = ap.parse_args()
    convert(args.src, args.dst)
