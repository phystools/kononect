"""Kinect firmware v5 on real hardware: streams, time stamps, exact pace, mixed exposures. A second Kinect runs along for comparison.

    python scripts/test_v5_live.py [--seconds 7]
"""
import argparse, json, struct, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "firmware")]
import kononect_v5 as v5
from kononect.camera import HARDWARE_PROFILES
from kinect_turbo_capture import KinectTurboCapture

def open_one(i):
    hp = HARDWARE_PROFILES["hub3_30hz"]; keys = ("pll_mhz", "cpu_div", "ir_div", "rgb_div", "hblank", "vblank", "rgb_frame_lines", "rgb_width", "rgb_height", "rgb_compressed", "depth_compressed", "depth_height")
    c = KinectTurboCapture(device_index=i, enable_microphone=False, **{k: getattr(hp, k) for k in keys}); c.ir_exposure_mode = "max_signal"; c.depth_in_step = False      # the program would overrule the settings tried here
    c.log = {0x70: [], 0x80: []}
    stamp, submit = c._stamp, c._submit_frame_buf
    def s(raw, now, st): c.log.setdefault(st["magic_hi"], []).append((now, bytes(raw))); return stamp(raw, now, st)
    c._stamp = s; c.ends = {0x81: [], 0x82: []}
    def e(ep, st, now): c.ends[ep].append(now); return submit(ep, st, now)
    c._submit_frame_buf = e; c.start(); return c

def pace(c, **k):
    with c._cmd_lock: err, body = c._b.send_cmd(v5.OP_SET_PACE, v5.pace_request(**k))
    return v5.parse_pace(body) if not err else err
def status(c):
    with c._cmd_lock: err, body = c._b.send_cmd(v5.OP_GET_PACE, b"")
    return v5.parse_pace(body) if not err else {"refused": err}
def shutter(c):
    from overclock_ir_bench import read_mt9m001
    with c._cmd_lock: return read_mt9m001(c._b, 0x09)

def measure(cs, seconds, what):
    time.sleep(1.2); p0 = [c.get_latest() for c in cs]
    for c in cs: c.log = {0x70: [], 0x80: []}; c.ends = {0x81: [], 0x82: []}
    valid = [[] for _ in cs]; t = time.time()
    while time.time() - t < seconds:
        time.sleep(.2)
        for v, c in zip(valid, cs):
            d = c.get_latest().depth_m
            if d is not None: v.append(float((d > 0).mean()))
    print(f"== {what}", flush=True); out = []
    for i, (c, a) in enumerate(zip(cs, p0)):
        b = c.get_latest(); r = {}
        for nm, ep in (("depth", 0x82), ("color", 0x81)):
            e = np.array(c.ends[ep]); n = np.r_[0, np.cumsum(np.maximum(1, np.rint(np.diff(e)/np.median(np.diff(e)))))] if len(e) > 3 else None
            r[nm] = 1e3*np.polyfit(n, e, 1)[0] if n is not None else float("nan")
        print(f"   Kinect {i} (v{c.fw_multisync_version}): depth {r['depth']:.4f} ms = {1e3/r['depth']:.3f}/s, color {r['color']:.4f} ms; lost depth {b.depth_lost - a.depth_lost}, color {b.rgb_lost - a.rgb_lost}; valid depth {np.mean(valid[i]):.0%}; exposure {shutter(c)} lines", flush=True)
        out.append(r)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seconds", type=float, default=7); ap.add_argument("--only", type=int); A = ap.parse_args()
    cs = [open_one(i) for i in ((0, 1) if A.only is None else (A.only,))]
    try:
        time.sleep(3); a = cs[0]; print("v5 settings", status(a))
        base = measure(cs, A.seconds, "everything off"); print("   depth time stamps now:", {x[1].hex() for x in a.log[0x70][:20]})
        pace(a, stamp=True); measure(cs, A.seconds, "time stamps on")
        L = a.log[0x70]; h = np.array([t for t, _ in L]); k = np.array([struct.unpack("<HH", r) for _, r in L])
        u = np.unwrap(k[:, 0].astype(float), period=16384); f = np.polyfit(u, h, 1); d = np.diff(k[:, 1]) % 65536
        print(f"   {len(k)} stamps; tick {1e6*f[0]:.3f} us (expected 125); scatter against the PC clock {1e3*np.std(h - np.polyval(f, u)):.2f} ms; picture number steps {dict(zip(*map(list, np.unique(d, return_counts=True))))}")
        line = 1524/84e3      # ms per line of the infrared sensor
        for want in (1809.73, 1700.5):
            pace(a, stamp=True, lines=want); measure(cs, A.seconds, f"pace {want} lines"); s = status(a)
            u = np.unwrap(np.array([struct.unpack("<H", r[:2])[0] for _, r in a.log[0x70]], float), period=16384)*.125
            print(f"   by the stamps {np.polyfit(np.arange(len(u)), u, 1)[0]/line:.2f} lines per picture, {want + 1} expected; writes {s['writes']}, errors {s['errors']}")
        pace(a, stamp=True, lines=1809.73, every=4, other_lines=900); measure(cs, A.seconds, "every 4th exposure 900 lines")
        L = a.log[0x70]; q = np.diff(np.unwrap(np.array([struct.unpack("<H", r[:2])[0] for _, r in L], float), period=16384))*.125
        print("   order of the pictures:", "".join("S" if x < 25 else "L" for x in q)[:48], "|", status(a)["errors"], "errors")
        pace(a, lines=shutter(cs[-1]) if len(cs) > 1 else 1664, once=True); measure(cs, A.seconds, "normal exposure once, then off"); print("v5 settings", status(a))
    finally:
        for c in cs: c.stop()
