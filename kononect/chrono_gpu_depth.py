"""Cleaner Kinect depth pictures on the Chrono runtime (RDNA machine code / PTX): less noise, outlines where color has them.

Everything happens in the sensor's own unit, disparity steps of 1/8 pixel, in which the noise is the same at every distance.

1. Averaging over time that follows motion. The difference between a new picture and the running one has a smooth part,
   which is real motion and is followed at once, and a rough part, which is noise and is averaged away (a Kalman filter
   per pixel). Steps too large to be noise replace the running value.
2. The unit's own registration (`depth_registration`) moves the picture onto the color picture.
3. Near every step in depth, color decides which side a pixel belongs to. Where both sides look alike, depth stays as it is.
"""
from __future__ import annotations

from ctypes import c_float, c_int, c_uint64
import math
import threading
from typing import Any

import cv2
import numpy as np

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB

from .chrono_gpu_pose import ChronoGpuPoseContext, PinnedHostBuffer, ZeroCopyGpuArena, compile_chrono_kernels
from .cuda_rtc import load_kernels

H, W = 480, 640

_SRC = r"""
#define ID() int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= W * H) return; int y = i / W, x = i - y * W
#define NONE 4000.0f
#define EVERY 4
__device__ __forceinline__ float to_q(float z) { return z > 0.25f ? (3.3309495161f - 1.0f / z) * (1.0f / 0.0030711016f) : 0.0f; }
__device__ __forceinline__ float to_z(float q) { return 1.0f / (3.3309495161f - 0.0030711016f * fminf(q, 1080.0f)); }

// Difference to the running picture m: e[i] = (difference, 1 if usable)
extern "C" __global__ void k_dr_diff(const float* __restrict__ z, const float* __restrict__ m, float* __restrict__ q, float* __restrict__ e,
                                     int W, int H, float T) {
    ID();
    float d = to_q(z[i]), r = d - m[i];
    int ok = d > 0.0f && m[i] > 0.0f && fabsf(r) <= T;
    q[i] = d;
    e[2 * i] = ok ? r : 0.0f;
    e[2 * i + 1] = ok ? 1.0f : 0.0f;
}
// Sum of C channels over 2 * R + 1 pixels along one axis
extern "C" __global__ void k_dr_sum(const float* __restrict__ a, float* __restrict__ b, int W, int H, int C, int R, int vertical) {
    ID();
    int p = vertical ? y : x, n = vertical ? H : W, st = vertical ? W : 1;
    int lo = max(-R, -p), hi = min(R, n - 1 - p);
    for (int c = 0; c < C; ++c) {
        float s = 0.0f;
        for (int k = lo; k <= hi; ++k) s += a[(i + k * st) * C + c];
        b[i * C + c] = s;
    }
}
extern "C" __global__ void k_dr_fuse(const float* __restrict__ q, const float* __restrict__ e, const float* __restrict__ s, float* __restrict__ m,
                                     float* __restrict__ P, int W, int H, float R, float se2, float drift, float spread, int win) {
    ID();
    float d = q[i];
    if (e[2 * i + 1] > 0.0f) {
        float n = s[2 * i + 1], mean = s[2 * i] / n, e2 = mean * mean, sv = se2 * win / n;
        float move = e2 > sv ? (1.0f - sv / e2) * mean : 0.0f;
        float r = e[2 * i] - move;
        float p = P[i] + drift + spread * spread * move * move;
        float ex = r * r - 6.0f * (p + R);
        if (ex > 0.0f) p += ex;
        float K = p / (p + R);
        m[i] += move + K * r;
        P[i] = (1.0f - K) * p;
    } else {
        m[i] = d;
        P[i] = R;
    }
}
// Nearest reading at the place the registration takes it from; g[i] = (nearest, farthest) candidates for the next step
extern "C" __global__ void k_dr_warp(const float* __restrict__ m, float* __restrict__ q, float* __restrict__ g, int W, int H,
                                     float a, float b, float tx, float c, float d, float ty) {
    ID();
    int u = (int)floorf(a * x + b * y + tx + 0.5f), v = (int)floorf(c * x + d * y + ty + 0.5f);
    float r = (u >= 0 && u < W && v >= 0 && v < H) ? m[v * W + u] : 0.0f;
    q[i] = r;
    g[2 * i] = r > 0.0f ? r : NONE;
    g[2 * i + 1] = r;
}
extern "C" __global__ void k_dr_range(const float* __restrict__ a, float* __restrict__ b, int W, int H, int R, int vertical) {
    ID();
    int p = vertical ? y : x, n = vertical ? H : W, st = vertical ? W : 1;
    int lo = max(-R, -p), hi = min(R, n - 1 - p);
    float mn = NONE, mx = 0.0f;
    for (int k = lo; k <= hi; ++k) { mn = fminf(mn, a[2 * (i + k * st)]); mx = fmaxf(mx, a[2 * (i + k * st) + 1]); }
    b[2 * i] = mn;
    b[2 * i + 1] = mx;
}
__device__ __forceinline__ float middle(const float* g, int i, float step) {       // of a depth step within reach; 0 = none
    float lo = g[2 * i], hi = g[2 * i + 1];
    return lo < NONE && hi - lo > step ? 0.5f * (lo + hi) : 0.0f;
}
// Color at a depth pixel, seen at the near side's distance
__device__ __forceinline__ void color_at(const unsigned char* rgb, const float* g, int x, int y, int W, int H, float fxi, float fyi, float cxi, float cyi,
                                         float fxr, float fyr, float cxr, float cyr, float bx, float by, float bz, int fine, float* w) {
    float lo = g[2 * (y * W + x)], z = to_z(lo < NONE ? lo : 970.0f), q = 1.0f / (z + bz);
    float u = ((x - cxi) * z / fxi + bx) * fxr * q + cxr, v = ((y - cyi) * z / fyi + by) * fyr * q + cyr;
    u = fminf(fmaxf(u, 0.0f), W - 1.001f);
    v = fminf(fmaxf(v, 0.0f), H - 1.001f);
    if (!fine) {
        const unsigned char* p = rgb + ((int)(v + 0.5f) * W + (int)(u + 0.5f)) * 3;
        for (int c = 0; c < 3; ++c) w[c] = p[c];
        return;
    }
    int ui = (int)u, vi = (int)v;
    float a = u - ui, b = v - vi;
    const unsigned char* p = rgb + (vi * W + ui) * 3;
    for (int c = 0; c < 3; ++c) w[c] = (1.0f - b) * ((1.0f - a) * p[c] + a * p[c + 3]) + b * ((1.0f - a) * p[c + 3 * W] + a * p[c + 3 * W + 3]);
}
// List of the pixels at depth steps, so that the next kernel is busy in every thread; list[0] is their number
extern "C" __global__ void k_dr_list(const float* __restrict__ g, int* __restrict__ list, float* __restrict__ l, int W, int H, float step) {
    ID();
    l[2 * i] = l[2 * i + 1] = 0.0f;
    if (middle(g, i, step) > 0.0f) list[1 + atomicAdd(&list[0], 1)] = i;
}
extern "C" __global__ void k_dr_clear(int* __restrict__ list, int W, int H) { if (blockIdx.x == 0 && threadIdx.x == 0) list[0] = 0; }
// For pixels at a depth step: l[i] = (vote: + near side / - far side, 1 if color can tell), m[i] = mean disparity of both sides.
// A coarse grid within the window is enough to learn what the two sides look like.
extern "C" __global__ void k_dr_vote(const int* __restrict__ list, const float* __restrict__ q, const float* __restrict__ g, const unsigned char* __restrict__ rgb,
                                     float* __restrict__ l, float* __restrict__ m, int W, int H, float step, int R, float prior, float least,
                                     float fxi, float fyi, float cxi, float cyi, float fxr, float fyr, float cxr, float cyr, float bx, float by, float bz) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= list[0]) return;
    int i = list[1 + o], y = i / W, x = i - y * W;
    float mid = middle(g, i, step);
    int y0 = y - R, y1 = min(y + R, H - 1), x0 = x - R, x1 = min(x + R, W - 1);
    while (y0 < 0) y0 += EVERY;
    while (x0 < 0) x0 += EVERY;
    float md = 0.0f, n = 0.0f;
    for (int b = y0; b <= y1; b += EVERY)
        for (int a = x0; a <= x1; a += EVERY) { float t = middle(g, b * W + a, step); if (t > 0.0f) { md += t; n += 1.0f; } }
    md /= n;
    float wn = 0.0f, wf = 0.0f, dn = 0.0f, df = 0.0f, cn[3] = {0.0f, 0.0f, 0.0f}, cf[3] = {0.0f, 0.0f, 0.0f}, w[3];
    for (int b = y0; b <= y1; b += EVERY)
        for (int a = x0; a <= x1; a += EVERY) {
            int k = b * W + a;
            if (q[k] <= 0.0f || middle(g, k, step) > 0.0f) continue;                // only pixels whose side is certain
            color_at(rgb, g, a, b, W, H, fxi, fyi, cxi, cyi, fxr, fyr, cxr, cyr, bx, by, bz, 0, w);
            if (q[k] < md) { wn += 1.0f; dn += q[k]; for (int c = 0; c < 3; ++c) cn[c] += w[c]; }
            else { wf += 1.0f; df += q[k]; for (int c = 0; c < 3; ++c) cf[c] += w[c]; }
        }
    float total = (float)((2 * R / EVERY + 1) * (2 * R / EVERY + 1));
    if (wn <= least * total || wf <= least * total) return;
    color_at(rgb, g, x, y, W, H, fxi, fyi, cxi, cyi, fxr, fyr, cxr, cyr, bx, by, bz, 1, w);
    float en = 0.0f, ef = 0.0f, sep = 0.0f;
    for (int c = 0; c < 3; ++c) {
        float a = cn[c] / wn, b = cf[c] / wf;
        en += (w[c] - a) * (w[c] - a);
        ef += (w[c] - b) * (w[c] - b);
        sep += (a - b) * (a - b);
    }
    float v = (ef - en) / (sep + 150.0f);
    if (q[i] > 0.0f) v += q[i] < mid ? prior : -prior;
    l[2 * i] = v;
    l[2 * i + 1] = sep > 150.0f ? 1.0f : 0.0f;
    m[2 * i] = dn / wn;
    m[2 * i + 1] = df / wf;
}
extern "C" __global__ void k_dr_finish(const float* __restrict__ q, const float* __restrict__ g, const float* __restrict__ m, const float* __restrict__ l,
                                       float* __restrict__ z, int W, int H, int snap) {
    ID();
    float r = q[i];
    if (snap && l[2 * i + 1] > 0.0f) {
        float v = 0.0f;
        for (int b = max(0, y - 1); b <= min(H - 1, y + 1); ++b)
            for (int a = max(0, x - 1); a <= min(W - 1, x + 1); ++a) v += l[2 * (b * W + a)];
        int near = r > 0.0f && r < 0.5f * (g[2 * i] + g[2 * i + 1]);
        if (v > 0.0f && !near) r = m[2 * i];
        else if (v <= 0.0f && near) r = m[2 * i + 1];
    }
    z[i] = r > 0.0f ? to_z(r) : 0.0f;
}
"""
_KERNELS = ("k_dr_diff", "k_dr_sum", "k_dr_fuse", "k_dr_warp", "k_dr_range", "k_dr_clear", "k_dr_list", "k_dr_vote", "k_dr_finish")


class ChronoDepthRefiner:
    """Smoothing, registration and outlines for the depth pictures of any number of Kinects. Thread-safe."""

    # Averaging (disparity steps)
    NOISE_VAR = 0.42             # of one reading
    AREA_NOISE_VAR = 0.2         # of the mean over 9x9 pixels
    JUMP = 8.0
    DRIFT = 0.004
    SPREAD = 0.25                # how uneven motion may be within 9x9 pixels
    # Outlines
    REACH = 6                    # pixels around a step that may change sides
    STEP = 14.0
    WINDOW = 10                  # radius within which the colors of both sides are learned
    PRIOR = 0.35                 # weight of the depth reading against color

    def __init__(self, device_id: int = 0) -> None:
        self.ctx = c = ChronoGpuPoseContext.get(device_id)
        self.smooth = True
        self.snap = True
        self._lock = threading.Lock()
        sh = c.shim
        with c.lock:
            c.ensure_device_current()
            mod = int(load_kernels(compile_chrono_kernels(_SRC, "chrono_depth", c.backend, c.arch_name), sh.cu_module_load_data))
            self._fn = {k: int(sh.cu_module_get_function(mod, k)) for k in _KERNELS}
            n = H * W
            self._arena = ZeroCopyGpuArena(sh, 4 * n * (1 + 1 + 2 + 2 + 2 + 1 + 2 + 2 + 2 + 1 + 1 + 1) + (1 << 20))
            new = lambda ch, dt=np.float32: self._arena.alloc((n, ch), dt)  # noqa: E731
            self.z, self.q, self.e, self.s0, self.s1, self.w = new(1), new(1), new(2), new(2), new(2), new(1)
            self.g0, self.g1, self.l = new(2), new(2), new(2)
            self.rgb = new(3, np.uint8)
            self.list = self._arena.alloc((n + 1,), np.int32)
            self.out = new(1)
            try:
                self.stream = int(sh.cu_stream_create(1))
            except Exception:
                self.stream = c.stream
        self._state: dict[str, dict[str, Any]] = {}

    def _k(self, name: str, *args: Any, groups: int = (H * W + 255) // 256) -> None:
        a = [c_uint64(v.ptr) if hasattr(v, "ptr") else c_float(v) if isinstance(v, float) else c_int(int(v)) for v in args]
        self.ctx.shim.cu_launch_kernel(self._fn[name], (groups, 1, 1), (256, 1, 1), a, 0, self.stream)

    def _sum(self, a: Any, mid: Any, out: Any, ch: int, r: int) -> None:
        self._k("k_dr_sum", a, mid, W, H, ch, r, 0)
        self._k("k_dr_sum", mid, out, W, H, ch, r, 1)

    def reset(self, cam_id: str | None = None) -> None:
        with self._lock:
            for s in self._state.values() if cam_id is None else filter(None, [self._state.get(cam_id)]):
                s["fresh"] = True
                s["look"] = None

    def process(self, cam_id: str, depth_m: np.ndarray, rgb_bgr: np.ndarray | None, warp: tuple[float, float, float, float], dcol: int = 0) -> np.ndarray:
        """Depth in meters, as it comes from the sensor, to depth in meters that matches the color picture."""
        self.begin(cam_id, depth_m, rgb_bgr, warp, dcol)
        return self.finish(cam_id)

    def begin(self, cam_id: str, depth_m: np.ndarray, rgb_bgr: np.ndarray | None, warp: tuple[float, float, float, float], dcol: int = 0) -> None:
        """Hand a picture to the GPU and return at once. `finish` must follow before the camera's next picture."""
        snap = self.snap and rgb_bgr is not None and rgb_bgr.size > 0
        with self._lock:
            sh, c = self.ctx.shim, self.ctx
            st = self._state.get(cam_id)
            if st is None:
                with c.lock:
                    c.ensure_device_current()
                    arena = ZeroCopyGpuArena(sh, 2 * 4 * H * W + 4096)
                    st = self._state[cam_id] = {
                        "arena": arena, "m": arena.alloc((H * W,), np.float32), "P": arena.alloc((H * W,), np.float32), "fresh": True, "look": None, "busy": False, "graph": None, "graph_key": None, "seen_key": None,
                        "h_z": PinnedHostBuffer(sh, (H, W), np.float32), "h_rgb": PinnedHostBuffer(sh, (H, W, 3), np.uint8), "h_out": PinnedHostBuffer(sh, (H, W), np.float32),
                    }
            if st["busy"]:
                self._collect(st)
            look = depth_m[3::8, 3::8]
            key = (tuple(warp), snap, self.smooth)
            if st["look"] is not None and st["key"] == key and np.array_equal(look, st["look"]):
                return                                            # the same picture again: averaging it twice would feign certainty
            np.copyto(st["h_z"].arr, depth_m, casting="same_kind")
            if snap:
                np.copyto(st["h_rgb"].arr, rgb_bgr if rgb_bgr.shape[:2] == (H, W) else cv2.resize(rgb_bgr, (W, H), interpolation=cv2.INTER_AREA))
            with c.lock:
                c.ensure_device_current()
                sh.cu_memcpy_htod_async(self.z.ptr, st["h_z"].ptr, self.z.nbytes, self.stream)
                if snap:
                    sh.cu_memcpy_htod_async(self.rgb.ptr, st["h_rgb"].ptr, self.rgb.nbytes, self.stream)
                m, P = st["m"], st["P"]
                # The same kernels with the same numbers again and again: recorded once, they go to the GPU in one call
                graph_key = (*key, dcol) if not st["fresh"] else None
                if graph_key is not None and st["graph_key"] == graph_key:
                    sh.cu_graph_launch(st["graph"], self.stream)
                    sh.cu_memcpy_dtoh_async(st["h_out"].ptr, self.out.ptr, self.out.nbytes, self.stream)
                    st.update(look=look.copy(), busy=True)
                    return
                record = graph_key is not None and st["seen_key"] == graph_key       # not worth it for a single picture
                st["seen_key"] = graph_key
                if record:
                    sh.cu_stream_begin_capture(self.stream, 0)
                jump = -1.0 if st["fresh"] or not self.smooth else self.JUMP          # a negative limit takes every reading as it is
                self._k("k_dr_diff", self.z, m, self.q, self.e, W, H, jump)
                self._sum(self.e, self.s0, self.s1, 2, 4)
                self._k("k_dr_fuse", self.q, self.e, self.s1, m, P, W, H, self.NOISE_VAR, self.AREA_NOISE_VAR, self.DRIFT, self.SPREAD, 81)
                self._k("k_dr_warp", m, self.w, self.g0, W, H, *self._inverse(warp))
                if snap:
                    self._k("k_dr_range", self.g0, self.g1, W, H, self.REACH, 0)
                    self._k("k_dr_range", self.g1, self.g0, W, H, self.REACH, 1)
                    self._k("k_dr_clear", self.list, W, H, groups=1)
                    self._k("k_dr_list", self.g0, self.list, self.l, W, H, self.STEP)
                    self._k("k_dr_vote", self.list, self.w, self.g0, self.rgb, self.l, self.s0, W, H, self.STEP, self.WINDOW, self.PRIOR, 0.03,
                            float(FX_IR), float(FY_IR), float(CX_IR) - 0.5 * dcol, float(CY_IR), float(FX_RGB), float(FY_RGB), float(CX_RGB), float(CY_RGB),
                            *(float(v) for v in T_IR_TO_RGB))
                self._k("k_dr_finish", self.w, self.g0, self.s0, self.l, self.out, W, H, snap)
                if record:
                    g = sh.cu_stream_end_capture(self.stream)
                    if st["graph"] is not None:
                        sh.cu_stream_synchronize(self.stream)
                        sh.cu_graph_exec_destroy(st["graph"])
                    st["graph"], st["graph_key"] = sh.cu_graph_instantiate(g), graph_key
                    sh.cu_graph_destroy(g)
                    sh.cu_graph_launch(st["graph"], self.stream)
                sh.cu_memcpy_dtoh_async(st["h_out"].ptr, self.out.ptr, self.out.nbytes, self.stream)
            st.update(fresh=False, look=look.copy(), key=key, busy=True)

    def finish(self, cam_id: str) -> np.ndarray:
        """Wait for the picture given to `begin`."""
        with self._lock:
            st = self._state[cam_id]
            if st["busy"]:
                self._collect(st)
            return st["result"]

    def _collect(self, st: dict[str, Any]) -> None:
        self.ctx.shim.cu_stream_synchronize(self.stream)          # covers all cameras handed over so far
        st.update(busy=False, result=st["h_out"].arr.copy())

    @staticmethod
    def _inverse(warp: tuple[float, float, float, float]) -> tuple[float, ...]:
        dx, dy, e, r = warp
        c, s = (1.0 + e) * math.cos(r), (1.0 + e) * math.sin(r)
        cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
        k = c * c + s * s
        a, b, d, f = c / k, s / k, -s / k, c / k
        return a, b, cx - a * (cx + dx) - b * (cy + dy), d, f, cy - d * (cx + dx) - f * (cy + dy)


__all__ = ["ChronoDepthRefiner"]
