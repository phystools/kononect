"""YOLO11-seg person detector on the Chrono runtime (RDNA machine code / PTX), without DirectML.

Reads the network from its ONNX file and runs it in NHWC layout: every convolution is one `ChronoBLAS` matrix product with
bias and activation fused in (3x3 ones after an image-to-column step), the rest are the small kernels below. The whole
network is recorded into a single GPU graph on a stream of its own, so that it does not hold up pose estimation.

`ChronoYoloSession` offers the part of `onnxruntime.InferenceSession` that `DirectMLPoseEngine` uses.
"""
from __future__ import annotations

from collections import Counter
from ctypes import c_float, c_int, c_uint64
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from .chrono_gpu_pose import ChronoArenaSlice, ChronoGpuPoseContext, PinnedHostBuffer, ZeroCopyGpuArena, compile_chrono_kernels
from .cuda_rtc import load_kernels
from .gpu_nap import GpuNap

_SRC = r"""
__device__ __forceinline__ float det_silu(float x) { return x / (1.0f + expf(-x)); }

// NCHW picture -> NHWC
extern "C" __global__ void k_det_from_nchw(const float* __restrict__ x, float* __restrict__ y, int n, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int c = 0; c < C; ++c) y[i * C + c] = x[c * n + i];
}
// 8-bit BGR rows -> RGB in 0..1
extern "C" __global__ void k_det_from_bgr8(const unsigned char* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int c = 0; c < 3; ++c) y[i * 3 + c] = (float)x[i * 3 + 2 - c] * (1.0f / 255.0f);
}
extern "C" __global__ void k_det_to_nchw(const float* __restrict__ x, float* __restrict__ y, int n, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int c = 0; c < C; ++c) y[c * n + i] = x[i * C + c];
}
// Copy `count` channels; joins and splits tensors
extern "C" __global__ void k_det_copy(const float* __restrict__ x, float* __restrict__ y, int n, int Cx, int x0, int Cy, int y0, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * count) return;
    int p = i / count, c = i - p * count;
    y[p * Cy + y0 + c] = x[p * Cx + x0 + c];
}
// The same, doubling height and width
extern "C" __global__ void k_det_up2(const float* __restrict__ x, float* __restrict__ y, int W, int Hout, int Wout, int C, int Cy, int y0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Hout * Wout * C) return;
    int p = i / C, c = i - p * C;
    int oy = p / Wout, ox = p - oy * Wout;
    y[p * Cy + y0 + c] = x[((oy >> 1) * W + (ox >> 1)) * C + c];
}
extern "C" __global__ void k_det_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
// Depthwise 3x3, weights [C][9]
extern "C" __global__ void k_det_dw3(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                     float* __restrict__ y, int H, int W, int C, int silu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * C) return;
    int p = i / C, c = i - p * C;
    int oy = p / W, ox = p - oy * W;
    float s = b[c];
    for (int ky = 0; ky < 3; ++ky) {
        int iy = oy + ky - 1;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int ix = ox + kx - 1;
            if (ix < 0 || ix >= W) continue;
            s += w[c * 9 + ky * 3 + kx] * x[(iy * W + ix) * C + c];
        }
    }
    y[i] = silu ? det_silu(s) : s;
}
extern "C" __global__ void k_det_maxpool5(const float* __restrict__ x, float* __restrict__ y, int H, int W, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * C) return;
    int p = i / C, c = i - p * C;
    int oy = p / W, ox = p - oy * W;
    float m = -3.0e38f;
    for (int iy = max(0, oy - 2); iy <= min(H - 1, oy + 2); ++iy)
        for (int ix = max(0, ox - 2); ix <= min(W - 1, ox + 2); ++ix) m = fmaxf(m, x[(iy * W + ix) * C + c]);
    y[i] = m;
}
// [H*W][4*C] with the four children of each pixel behind one another -> [2H*2W][C]
extern "C" __global__ void k_det_shuffle2(const float* __restrict__ x, float* __restrict__ y, int H, int W, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * H * W * C) return;
    int p = i / C, c = i - p * C;
    int oy = p / (2 * W), ox = p - oy * 2 * W;
    y[i] = x[((oy >> 1) * W + (ox >> 1)) * 4 * C + ((oy & 1) * 2 + (ox & 1)) * C + c];
}
// Self-attention. qkv is [N][heads * (2 * kd + vd)]; one block per head and position, blockDim.x threads
extern "C" __global__ void k_det_attention(const float* __restrict__ qkv, float* __restrict__ y, int N, int heads, int kd, int vd, float scale) {
    __shared__ float a[1024];
    __shared__ float red[256];
    int h = blockIdx.x, i = blockIdx.y, t = threadIdx.x, T = blockDim.x;
    int hc = 2 * kd + vd, C = heads * hc;
    const float* q = qkv + i * C + h * hc;
    float m = -3.0e38f;
    for (int j = t; j < N; j += T) {
        const float* k = qkv + j * C + h * hc + kd;
        float s = 0.0f;
        for (int c = 0; c < kd; ++c) s += q[c] * k[c];
        s *= scale;
        a[j] = s;
        m = fmaxf(m, s);
    }
    red[t] = m;
    __syncthreads();
    for (int s = T >> 1; s > 0; s >>= 1) { if (t < s) red[t] = fmaxf(red[t], red[t + s]); __syncthreads(); }
    float mx = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = t; j < N; j += T) { a[j] = expf(a[j] - mx); sum += a[j]; }
    red[t] = sum;
    __syncthreads();
    for (int s = T >> 1; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    float inv = 1.0f / red[0];
    __syncthreads();
    for (int c = t; c < vd; c += T) {
        float s = 0.0f;
        for (int j = 0; j < N; ++j) s += a[j] * qkv[j * C + h * hc + 2 * kd + c];
        y[i * heads * vd + h * vd + c] = s * inv;
    }
}
// One detection scale -> its columns of the [4 + classes + coefficients][anchors] result
extern "C" __global__ void k_det_decode(const float* __restrict__ box, const float* __restrict__ cls, const float* __restrict__ coef,
                                        float* __restrict__ out, int H, int W, int nc, int nm, int A, int a0, float stride) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= H * W) return;
    float d[4];
    for (int s = 0; s < 4; ++s) {
        const float* v = box + p * 64 + s * 16;
        float m = v[0];
        for (int k = 1; k < 16; ++k) m = fmaxf(m, v[k]);
        float z = 0.0f, e = 0.0f;
        for (int k = 0; k < 16; ++k) { float w = expf(v[k] - m); z += w; e += w * (float)k; }
        d[s] = e / z;
    }
    int oy = p / W, ox = p - oy * W;
    float ax = (float)ox + 0.5f, ay = (float)oy + 0.5f;
    int a = a0 + p;
    out[a] = (ax + 0.5f * (d[2] - d[0])) * stride;
    out[A + a] = (ay + 0.5f * (d[3] - d[1])) * stride;
    out[2 * A + a] = (d[0] + d[2]) * stride;
    out[3 * A + a] = (d[1] + d[3]) * stride;
    for (int c = 0; c < nc; ++c) out[(4 + c) * A + a] = 1.0f / (1.0f + expf(-cls[p * nc + c]));
    for (int c = 0; c < nm; ++c) out[(4 + nc + c) * A + a] = coef[p * nm + c];
}
"""
_KERNELS = ("k_det_from_nchw", "k_det_from_bgr8", "k_det_to_nchw", "k_det_copy", "k_det_up2", "k_det_add", "k_det_dw3",
            "k_det_maxpool5", "k_det_shuffle2", "k_det_attention", "k_det_decode")


class _IO:
    def __init__(self, name: str, shape: list[int]) -> None:
        self.name, self.shape, self.type = name, shape, "tensor(float)"


class ChronoYoloSession:
    """YOLO11-seg with fixed input size, batch 1. Thread-safe."""

    def __init__(self, onnx_path: str | Path, device_id: int = 0) -> None:
        import onnx
        from onnx import numpy_helper

        self.ctx = c = ChronoGpuPoseContext.get(device_id)
        self._lock = threading.Lock()
        model = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_path)))
        g = model.graph
        self._init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        vi = list(g.value_info) + list(g.input) + list(g.output)
        self._shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in vi}
        self._nodes = list(g.node)
        self._uses = Counter(i for n in g.node for i in n.input)
        self._user = {}
        for n in g.node:
            for i in n.input:
                self._user.setdefault(i, []).append(n)
        self.input_name = g.input[0].name
        _, _, self.H, self.W = self._shape[self.input_name]
        self.out_names = [o.name for o in g.output]
        self.A = self._shape[self.out_names[0]][2]
        self.rows = self._shape[self.out_names[0]][1]
        self.nm, self.ph, self.pw = self._shape[self.out_names[1]][1:]
        self.nc = self.rows - 4 - self.nm

        with c.lock:
            c.ensure_device_current()
            mod = int(load_kernels(compile_chrono_kernels(_SRC, "chrono_detector", c.backend, c.arch_name), c.shim.cu_module_load_data))
            self._fn = {k: int(c.shim.cu_module_get_function(mod, k)) for k in _KERNELS}
            self.arena = ZeroCopyGpuArena(c.shim, self._bytes_needed())
            self.t: dict[str, Any] = {}
            self._nap = GpuNap()
            self._w: dict[str, tuple[Any, Any]] = {}
            self.d_in = self.arena.alloc((3, self.H, self.W), np.float32)
            self.d_in8 = self.arena.alloc((self.H, self.W, 3), np.uint8)
            self.d_x = self.arena.alloc((self.H * self.W, 3), np.float32)
            self.d_col = self.arena.alloc((self._col_floats,), np.float32)
            self.d_out = self.arena.alloc((self.rows, self.A), np.float32)
            self.d_proto = self.arena.alloc((self.nm, self.ph, self.pw), np.float32)
            self.h_in = PinnedHostBuffer(c.shim, (3, self.H, self.W), np.float32)
            self.h_in8 = PinnedHostBuffer(c.shim, (self.H, self.W, 3), np.uint8)
            self.h_out = PinnedHostBuffer(c.shim, (self.rows, self.A), np.float32)
            self.h_proto = PinnedHostBuffer(c.shim, (self.nm, self.ph, self.pw), np.float32)
            try:
                self.stream = int(c.shim.cu_stream_create(1))
            except Exception:
                self.stream = c.stream
            self._record()                                        # lets ChronoBLAS pick its kernels before the recording
            c.shim.cu_stream_synchronize(c.stream)
            self._graph = self._capture()
        self.provider = f"Chrono{c.backend.upper()}({c.arch_name.split(':')[0]})"

    # ------------------------------------------------------------ the parts of the onnxruntime interface that are used
    def get_inputs(self) -> list[_IO]:
        return [_IO(self.input_name, [1, 3, self.H, self.W])]

    def get_providers(self) -> list[str]:
        return [self.provider]

    def run(self, _names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feed[self.input_name]
        with self._lock:
            np.copyto(self.h_in.arr, x.reshape(3, self.H, self.W), casting="same_kind")
            return self._launch(False)

    def run_bgr(self, bgr: np.ndarray) -> list[np.ndarray]:
        """From an 8-bit BGR picture of the network's input size, without building a float tensor on the CPU."""
        with self._lock:
            np.copyto(self.h_in8.arr, bgr)
            return self._launch(True)

    def _launch(self, from8: bool) -> list[np.ndarray]:
        c, sh = self.ctx, self.ctx.shim
        n = self.H * self.W
        with c.lock:
            c.ensure_device_current()
            src, dst = (self.h_in8, self.d_in8) if from8 else (self.h_in, self.d_in)
            sh.cu_memcpy_htod_async(dst.ptr, src.ptr, dst.nbytes, self.stream)
            name, tail = ("k_det_from_bgr8", []) if from8 else ("k_det_from_nchw", [c_int(3)])
            sh.cu_launch_kernel(self._fn[name], ((n + 255) // 256, 1, 1), (256, 1, 1),
                                [c_uint64(dst.ptr), c_uint64(self.d_x.ptr), c_int(n), *tail], 0, self.stream)
            sh.cu_graph_launch(self._graph, self.stream)
            sh.cu_memcpy_dtoh_async(self.h_out.ptr, self.d_out.ptr, self.d_out.nbytes, self.stream)
            sh.cu_memcpy_dtoh_async(self.h_proto.ptr, self.d_proto.ptr, self.d_proto.nbytes, self.stream)
            launched = time.perf_counter()
        before = self._nap.sleep("", launched)                    # outside the lock: pose estimation goes on meanwhile
        sh.cu_stream_synchronize(self.stream)
        self._nap.woke_up("", launched, before)
        return [self.h_out.arr[None].copy(), self.h_proto.arr[None].copy()]

    # ------------------------------------------------------------ building
    def _bytes_needed(self) -> int:
        tot = 0
        col = 0
        for n in self._nodes:
            for o in n.output:
                tot += 4 * int(np.prod(self._shape.get(o, [0]))) + 256
            if n.op_type == "Conv":
                w = self._init[n.input[1]].shape
                o = self._shape[n.output[0]]
                if w[2] == 3 and w[1] > 1:
                    col = max(col, 9 * w[1] * o[2] * o[3])
        self._col_floats = col
        return tot + 4 * col + sum(a.nbytes + 512 for a in self._init.values()) + 32 * 1024 * 1024

    def _capture(self) -> int:
        c = self.ctx
        c.shim.cu_stream_begin_capture(c.stream, 0)
        self._record()
        g = c.shim.cu_stream_end_capture(c.stream)
        ex = c.shim.cu_graph_instantiate(g)
        c.shim.cu_graph_destroy(g)
        return ex

    def _k(self, name: str, n: int, args: list[Any], block: int = 256) -> None:
        self.ctx.shim.cu_launch_kernel(self._fn[name], ((n + block - 1) // block, 1, 1), (block, 1, 1), args, 0, self.ctx.stream)

    def _new(self, name: str) -> Any:
        """Room for a tensor, `[H * W, C]`; the same one on every recording."""
        if name not in self.t:
            _, C, H, W = self._shape[name]
            self.t[name] = self.arena.alloc((H * W, C), np.float32)
        return self.t[name]

    def _weights(self, n: Any, w2d: np.ndarray, bias: np.ndarray) -> tuple[Any, Any]:
        k = n.output[0]
        if k not in self._w:
            self._w[k] = (self.arena.upload_array(np.ascontiguousarray(w2d, dtype=np.float32)), self.arena.upload_array(np.ascontiguousarray(bias, dtype=np.float32)))
        return self._w[k]

    def _conv(self, n: Any) -> None:
        a = {x.name: list(x.ints) or x.i for x in n.attribute}
        w = self._init[n.input[1]]
        co, ci, kh, _ = w.shape
        b = self._init[n.input[2]] if len(n.input) > 2 else np.zeros(co, np.float32)
        x = self.t[n.input[0]]
        _, _, H, W = self._shape[n.output[0]]
        users = self._user[n.output[0]] if n.output[0] in self._user else []
        silu = {u.op_type for u in users} == {"Sigmoid", "Mul"}
        out_name = next(u.output[0] for u in users if u.op_type == "Mul") if silu else n.output[0]
        y = self._new(out_name)
        if a.get("group", 1) > 1:
            assert ci == 1 and kh == 3 and a["strides"] == [1, 1]
            ws, bs = self._weights(n, w.reshape(co, 9), b)
            self._k("k_det_dw3", H * W * co, [c_uint64(x.ptr), c_uint64(ws.ptr), c_uint64(bs.ptr), c_uint64(y.ptr), c_int(H), c_int(W), c_int(co), c_int(int(silu))])
            return
        ws, bs = self._weights(n, w.transpose(0, 2, 3, 1).reshape(co, -1), b)
        if kh == 3:
            _, _, Hi, Wi = self._shape[n.input[0]]
            blk = 128 if (ci % 4 == 0 and 9 * (ci // 4) <= 128) else 256
            self.ctx.shim.cu_launch_kernel(
                self.ctx.fns["k_im2col_nhwc_3x3_f32"], (W, H, 1), (blk, 1, 1),
                [c_uint64(x.ptr), c_uint64(self.d_col.ptr), c_int(1), c_int(Hi), c_int(Wi), c_int(ci), c_int(H), c_int(W), c_int(a["strides"][0])],
                0, self.ctx.stream,
            )
            x = ChronoArenaSlice(ptr=self.d_col.ptr, shape=(H * W, 9 * ci), dtype=np.dtype(np.float32), nbytes=H * W * 9 * ci * 4)
        else:
            assert kh == 1 and a["strides"] == [1, 1]
        self.ctx.blas.gemm_f32(x, ws, bias=bs, out=y, act="silu" if silu else "linear", trans_b=True, sync=False)

    def _record(self) -> None:
        """Launch the network once, in order."""
        self.t[self.input_name] = self.d_x
        P = c_uint64
        heads: dict[str, dict[int, str]] = {"box": {}, "cls": {}, "coef": {}}
        flat_from = self._head_inputs()
        done: set[str] = set(flat_from["skip"])
        for n in self._nodes:
            o = n.output[0]
            if o in done:
                continue
            if n.op_type == "Conv":
                self._conv(n)
            elif n.op_type in ("Sigmoid", "Mul"):
                pass                                              # part of the convolution before it
            elif n.op_type == "Split":
                x, C0, at = self.t[n.input[0]], self._shape[n.input[0]][1], 0
                for q in n.output:
                    C = self._shape[q][1]
                    y = self._new(q)
                    self._k("k_det_copy", x.shape[0] * C, [P(x.ptr), P(y.ptr), c_int(x.shape[0]), c_int(C0), c_int(at), c_int(C), c_int(0), c_int(C)])
                    at += C
            elif n.op_type == "Concat":
                y, C0, at = self._new(o), self._shape[o][1], 0
                for q in n.input:
                    x = self.t[q]
                    C = self._shape[q][1]
                    self._k("k_det_copy", x.shape[0] * C, [P(x.ptr), P(y.ptr), c_int(x.shape[0]), c_int(C), c_int(0), c_int(C0), c_int(at), c_int(C)])
                    at += C
            elif n.op_type == "Add":
                a, b, y = self.t[n.input[0]], self.t[n.input[1]], self._new(o)
                m = int(np.prod(y.shape))
                self._k("k_det_add", m, [P(a.ptr), P(b.ptr), P(y.ptr), c_int(m)])
            elif n.op_type == "MaxPool":
                _, C, H, W = self._shape[o]
                self._k("k_det_maxpool5", H * W * C, [P(self.t[n.input[0]].ptr), P(self._new(o).ptr), c_int(H), c_int(W), c_int(C)])
            elif n.op_type == "Resize":
                _, C, H, W = self._shape[o]
                self._k("k_det_up2", H * W * C, [P(self.t[n.input[0]].ptr), P(self._new(o).ptr), c_int(W // 2), c_int(H), c_int(W), c_int(C), c_int(C), c_int(0)])
            elif n.op_type == "ConvTranspose":
                w, b = self._init[n.input[1]], self._init[n.input[2]]          # [in, out, 2, 2]
                ci, co = w.shape[:2]
                _, _, H, W = self._shape[n.input[0]]
                ws, bs = self._weights(n, w.transpose(2, 3, 1, 0).reshape(4 * co, ci), np.tile(b, 4))
                if "shuffle" not in self.t:
                    self.t["shuffle"] = self.arena.alloc((H * W, 4 * co), np.float32)
                self.ctx.blas.gemm_f32(self.t[n.input[0]], ws, bias=bs, out=self.t["shuffle"], act="linear", trans_b=True, sync=False)
                self._k("k_det_shuffle2", 4 * H * W * co, [P(self.t["shuffle"].ptr), P(self._new(o).ptr), c_int(H), c_int(W), c_int(co)])
            elif n.op_type == "Reshape" and n.input[0] in self.t and len(self._shape[o]) == 4:
                done |= self._attention(n)
            else:
                raise NotImplementedError(f"{n.op_type} ({o})")
        at = 0
        for H, W, box, cls, coef in flat_from["scales"]:
            self._k("k_det_decode", H * W, [P(self.t[box].ptr), P(self.t[cls].ptr), P(self.t[coef].ptr), P(self.d_out.ptr), c_int(H), c_int(W),
                                             c_int(self.nc), c_int(self.nm), c_int(self.A), c_int(at), c_float(self.H / H)], block=64)
            at += H * W
        self._k("k_det_to_nchw", self.ph * self.pw, [P(self.t[self.out_names[1]].ptr), P(self.d_proto.ptr), c_int(self.ph * self.pw), c_int(self.nm)])

    def _head_inputs(self) -> dict[str, Any]:
        """The convolution outputs that feed the detection head, and the head's nodes, which `k_det_decode` replaces."""
        prod = {q: n for n in self._nodes for q in n.output}
        skip: set[str] = set()
        found: list[str] = []
        stack = [self.out_names[0]]
        while stack:
            o = stack.pop()
            if o in skip or o not in prod:
                continue
            n = prod[o]
            if n.op_type == "Conv" and self._shape[o][2] > 4:
                found.append(o)
                continue
            skip |= set(n.output)
            stack += list(n.input)
        by: dict[tuple[int, int], dict[int, str]] = {}
        for f in found:
            _, C, H, W = self._shape[f]
            by.setdefault((H, W), {})[C] = f
        scales = [(H, W, d[64], d[self.nc], d[self.nm]) for (H, W), d in sorted(by.items(), key=lambda kv: -kv[0][0])]
        return {"skip": skip, "scales": scales}

    def _attention(self, n: Any) -> set[str]:
        """The block Reshape(qkv) ... Add(value, position): returns the outputs it covers."""
        qkv = n.input[0]
        _, heads, hc, N = self._shape[n.output[0]]
        split = next(u for u in self._user[n.output[0]] if u.op_type == "Split")
        kd, _, vd = (self._shape[q][2] for q in split.output)
        mul = next(u for u in self._user[split.output[0]] if u.op_type == "Mul")
        scale = float(next(self._init[i] for i in mul.input if i in self._init))
        covered = {n.output[0], *split.output}
        # Follow the chain to the Reshape that returns to a picture
        o = mul.output[0]
        while True:
            covered.add(o)
            u = next(u for u in self._user[o] if u.op_type in ("Transpose", "MatMul", "Softmax", "Reshape"))
            o = u.output[0]
            if u.op_type == "Reshape":
                break
        covered.add(o)
        y = self._new(o)
        self.ctx.shim.cu_launch_kernel(
            self._fn["k_det_attention"], (heads, N, 1), (128, 1, 1),
            [c_uint64(self.t[qkv].ptr), c_uint64(y.ptr), c_int(N), c_int(heads), c_int(kd), c_int(vd), c_float(scale)], 0, self.ctx.stream,
        )
        v = next(u for u in self._user[split.output[2]] if u.op_type == "Reshape").output[0]       # value as a picture
        covered.add(v)
        yv = self._new(v)
        for h in range(heads):
            self._k("k_det_copy", N * vd, [c_uint64(self.t[qkv].ptr), c_uint64(yv.ptr), c_int(N), c_int(heads * hc), c_int(h * hc + 2 * kd), c_int(heads * vd), c_int(h * vd), c_int(vd)])
        return covered


__all__ = ["ChronoYoloSession"]
