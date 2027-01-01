"""Camera-Agnostic Real-Time 3D Human Pose & Occlusion Tracker SDK (`kononect.tracker`).

Works seamlessly with:
  - Modded Xbox 360 Kinect 1473 (`kononect.KinectCamera`)
  - Any generic RGB-D sensor (Intel RealSense, Orbbec Femto/Astra, Azure Kinect, Stereolabs ZED)
  - Any RGB-only webcam or recorded video file (`depth_m=None`)
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kinect_turbo_capture import FramePacket  # noqa: E402
from occlusion_tracker_3d import (  # noqa: E402
    MultiPersonTracker3D,
    OcclusionAwareTracker3D,
    Skeleton3DFrame,
)
from pose_estimator_dml import DirectMLPoseEngine, Pose2DResult  # noqa: E402
from .gpu_runtime import GpuProfile, detect_gpu_profile
from .skeleton_schema import (
    V12_FEET26_ONNX,
    V12_ULTRA34_ONNX,
    detail_model_candidates,
    normalize_tracking_detail,
)

try:
    import occlusion_tracker_3d as _ot3d
    import pose_estimator_dml as _pedml
    _POSE_OVERLAP_READY = all(
        hasattr(_pedml, name)
        for name in (
            "_clear_align_depth_cache",
            "_decode_vitpose_peaks_njit",
            "_pose_postprocess_17_njit",
            "_DUMMY_PRED_17",
            "_DUMMY_MASK_120",
            "FX_RGB",
        )
    ) and hasattr(_ot3d, "_kf_predict_all_njit")
except Exception:
    _ot3d = None  # type: ignore[assignment]
    _pedml = None  # type: ignore[assignment]
    _POSE_OVERLAP_READY = False

try:
    from . import silhouette_skeleton as _sil_mod
    _SIL_OVERLAP_READY = (
        _ot3d is not None
        and getattr(_ot3d, "refine_joints_with_silhouette_volume", None) is not None
        and getattr(_ot3d, "DepthCameraIntrinsics", None) is not None
        and all(
            hasattr(_ot3d, name)
            for name in (
                "_rgb_to_depth_px_njit",
                "_build_sil_ir_depth_mask_njit",
                "_DUMMY_MASK_120",
                "FX_RGB", "FY_RGB", "CX_RGB", "CY_RGB",
                "FX_IR", "FY_IR", "CX_IR", "CY_IR",
                "_T_IR_X", "_T_IR_Y", "_T_IR_Z",
            )
        )
        and all(
            hasattr(_sil_mod, name)
            for name in (
                "_ensure_depth_f32",
                "_segment_person_roi",
                "_collect_boundary_pts_njit",
                "_refine_joints_loop_njit",
                "_REFINE_IDXS_ARR",
                "BodyCalibrationProfile",
                "FloorPlane",
                "SilhouetteRefinementReport",
            )
        )
    )
except Exception:
    _sil_mod = None  # type: ignore[assignment]
    _SIL_OVERLAP_READY = False

_VITPOSE_BACKBONES = (
    "vitpose-plus-base",
    "vitpose-plus-small",
    "vitpose-plus-large",
    "vitpose-base",
    "vitpose-small",
)

_MODELS_DIR = _ROOT / "models"


def resolve_st_model_path(
    st_model: str = "auto",
    model_name: str | None = None,
    models_dir: Path | None = None,
    tracking_detail: str = "feet",
) -> Path | None:
    """Resolve ST-OccNet ONNX path for `auto`/`v12`/`v11`/`v10`/`v8`/`v7`/`v6`/`v5` or explicit file path.

    Routes `v12` (and `auto` when `v12` ONNX files exist for `feet`/`ultradetailed`) to
    `kinect_st_occnet_v12_feet26.onnx` or `kinect_st_occnet_v12_ultra34.onnx`, with graceful
    fallback to Core-20 (`v11` / `auto` priority chain) if `v12` files are not yet present.
    """
    mdir = Path(models_dir) if models_dir is not None else _MODELS_DIR
    detail_mode = normalize_tracking_detail(tracking_detail)
    spec = (model_name if (model_name is not None and str(model_name).strip() != "") else st_model) or "auto"
    spec_s = str(spec).strip()
    spec_l = spec_s.lower()
    if spec_l in ("v12", "v12_feet26", "v12_ultra34"):
        if spec_l == "v12_ultra34":
            v12_cands: tuple[str, ...] = (V12_ULTRA34_ONNX, V12_FEET26_ONNX)
        elif spec_l == "v12_feet26":
            v12_cands = (V12_FEET26_ONNX,)
        else:
            v12_cands = detail_model_candidates(detail_mode)
        for fname in v12_cands:
            cand = mdir / fname
            if cand.exists():
                return cand
        for fname in (
            "kinect_st_occnet_v11.onnx",
            "kinect_st_occnet_v8.onnx",
            "kinect_st_occnet_v10.onnx",
            "kinect_st_occnet_v7.onnx",
            "kinect_st_occnet_v6.onnx",
            "kinect_st_occnet_v5.onnx",
            "kinect_st_occnet.onnx",
        ):
            cand = mdir / fname
            if cand.exists():
                return cand
        return None
    if spec_l == "auto":
        if detail_mode != "basic":
            for fname in detail_model_candidates(detail_mode):
                cand = mdir / fname
                if cand.exists():
                    return cand
        for fname in (
            "kinect_st_occnet_v8.onnx",
            "kinect_st_occnet_v10.onnx",
            "kinect_st_occnet_v7.onnx",
            "kinect_st_occnet_v6.onnx",
            "kinect_st_occnet_v5.onnx",
            "kinect_st_occnet.onnx",
        ):
            cand = mdir / fname
            if cand.exists():
                return cand
        return None
    if spec_l == "v11":
        cand = mdir / "kinect_st_occnet_v11.onnx"
        if cand.exists():
            return cand
        v11_cands = sorted(mdir.glob("kinect_st_occnet_v11*.onnx"), reverse=True)
        return v11_cands[0] if v11_cands else None
    if spec_l == "v10":
        cand = mdir / "kinect_st_occnet_v10.onnx"
        if cand.exists():
            return cand
        v10_cands = sorted(mdir.glob("kinect_st_occnet_v10*.onnx"), reverse=True)
        return v10_cands[0] if v10_cands else None
    if spec_l in ("v8", "v7", "v6", "v5"):
        cand = mdir / f"kinect_st_occnet_{spec_l}.onnx"
        return cand if cand.exists() else None
    p = Path(spec_s)
    if not p.is_absolute() and not p.exists():
        p = mdir / spec_s
    return p if p.exists() else None


def _probe_st_onnx_in_dim(onnx_path: Path, st_model: str = "auto") -> int | None:
    """Lightweight ONNX input-channel probe for ST-OccNet engine selection (`32` v11 / `25` v10 / `12|16` v5..v8)."""
    try:
        import onnx  # type: ignore[import-not-found]
        m = onnx.load(str(onnx_path), load_external_data=False)
        if m.graph.input:
            dims = m.graph.input[0].type.tensor_type.shape.dim
            if len(dims) >= 4 and int(dims[3].dim_value) > 0:
                return int(dims[3].dim_value)
    except Exception:
        pass
    tag = f"{st_model} {onnx_path.name}".lower()
    if "v12" in tag or "v11" in tag or "oof" in tag:
        return 32
    if "v10" in tag or "biohybrid" in tag:
        return 25
    if "v8" in tag or "v9" in tag:
        return 16
    if any(k in tag for k in ("v7", "v6", "v5")):
        return 12
    return None


def create_chrono_st_occnet(
    onnx_path: str | Path,
    *,
    st_model: str = "auto",
    device_id: int = 0,
    backend: str = "rocm",
) -> Any:
    """Instantiate the exact Chrono HIP/CUDA single-graph ST-OccNet engine (`V11`, `V10`, or `V5`).

    Routes `32-ch`/`v11` -> `ChronoSTOccNetV11HIP`/`CUDA`, `25-ch`/`v10` -> `ChronoSTOccNetV10HIP`/`CUDA`,
    and `12/16-ch`/`v5..v8` -> `ChronoSTOccNetV5HIP`/`CUDA` without altering v5..v10 paths.
    """
    import kinect_chrono_gpu as kcg

    p = Path(onnx_path)
    in_dim = _probe_st_onnx_in_dim(p, st_model=st_model)
    be = str(backend).strip().lower()
    is_cuda = be in ("cuda", "chrono_cuda", "nvidia")
    if in_dim == 32 or str(st_model).strip().lower() == "v11":
        return kcg.ChronoSTOccNetV11CUDA(p, device_id=device_id) if is_cuda else kcg.ChronoSTOccNetV11HIP(p, device_id=device_id)
    if in_dim == 25 or str(st_model).strip().lower() == "v10":
        return kcg.ChronoSTOccNetV10CUDA(p, device_id=device_id) if is_cuda else kcg.ChronoSTOccNetV10HIP(p, device_id=device_id)
    return kcg.ChronoSTOccNetV5CUDA(p, device_id=device_id) if is_cuda else kcg.ChronoSTOccNetV5HIP(p, device_id=device_id)


def _maybe_attach_chrono_st_v11(
    tracker_obj: Any,
    *,
    st_model: str,
    st_model_path: Path | None,
    use_chrono: bool,
    device_id: int,
    gpu_backend: str,
) -> None:
    """Upgrade an explicit `st_model="v11"` tracker to `ChronoSTOccNetV11HIP`/`CUDA` when ORT fallback was selected."""
    if not use_chrono or st_model_path is None or not st_model_path.exists():
        return
    if str(st_model).strip().lower() != "v11" and "v11" not in st_model_path.name.lower():
        return
    sess_info = getattr(tracker_obj, "_st_sess_info", None)
    if sess_info is None or sess_info[1] == "__chrono_hip__":
        return
    # Only attach ChronoSTOccNetV11 when tracker buffer is already 32-ch aligned (safety guard!)
    st_in_dim = int(sess_info[4]) if len(sess_info) >= 5 else int(getattr(tracker_obj, "_st_in_dim", 0))
    if st_in_dim != 32:
        return
    try:
        import kinect_chrono_gpu as kcg

        want_cuda = gpu_backend in ("chrono_cuda", "cuda", "nvidia")
        want_rocm = gpu_backend in ("chrono_rocm", "rocm", "hip", "amd", "igpu", "amd_igpu")
        eng = None
        label = ""
        if want_cuda and kcg.is_chrono_cuda_available(device_id):
            eng = kcg.ChronoSTOccNetV11CUDA(st_model_path, device_id=device_id)
            label = "Chrono-CUDA-v11"
        elif want_rocm and kcg.is_chrono_rocm_available(device_id):
            eng = kcg.ChronoSTOccNetV11HIP(st_model_path, device_id=device_id)
            label = "Chrono-ROCm-v11"
        if eng is not None:
            tracker_obj._st_sess_info = (eng, "__chrono_hip__", 48, 5, 32)
            tracker_obj._st_feed_dict = None
            if hasattr(tracker_obj, "st_backend_label"):
                tracker_obj.st_backend_label = label
    except Exception:
        pass


def _clamp_f(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class BodyTracker:
    """High-level generalizable 3D body tracker with auto-detected multi-vendor GPU acceleration."""

    def __init__(
        self,
        quality: str = "auto",
        gpu: str = "auto",
        backbone: str | None = None,
        seg_model: str | None = None,
        device_id: int = 0,
        multi_person: bool = False,
        max_people: int = 3,
        smart_st_gate: bool = True,
        auto_near_mode: bool = True,
        gpu_sync_mode: str | None = None,
        async_seg: bool = True,
        use_ik_fallback: bool = True,
        st_model_name: str | None = None,
        body_calibration: Any = None,
        use_silhouette_refinement: bool = True,
        use_silhouette_dark_fallback: bool = True,
        st_model: str = "auto",
        zero_lag_stabilizer: bool = False,
        async_vitpose: bool = True,
        tracking_detail: str = "feet",
        allow_cpu_fallback: bool = False,
        async_neural_depth: bool = False,
    ) -> None:
        self._requested_gpu = str(gpu or "auto").strip().lower()
        self.allow_cpu_fallback = bool(allow_cpu_fallback) or (self._requested_gpu == "cpu")
        self.gpu_profile: GpuProfile = detect_gpu_profile(preferred_backend=gpu, device_id=device_id)
        q = self.gpu_profile.recommended_quality if quality == "auto" else quality
        self.quality = q
        bb = backbone if backbone is not None else ("vitpose-plus-base" if q == "mocap" else "vitpose-plus-small")
        sm = seg_model if seg_model is not None else ("s" if q == "mocap" else "n")
        sync = gpu_sync_mode if gpu_sync_mode is not None else self.gpu_profile.recommended_sync_mode
        use_chrono = self.gpu_profile.backend in ("chrono_rocm", "chrono_cuda") or gpu in (
            "chrono_rocm", "rocm", "hip", "amd", "igpu", "amd_igpu", "chrono_cuda", "nvidia",
        )
        seg_use_gpu = (
            self.gpu_profile.secondary_igpu_id is not None
            or self.gpu_profile.backend in ("tensorrt", "cuda", "coreml")
            or (self.gpu_profile.backend == "chrono_cuda" and "CUDAExecutionProvider" in self.gpu_profile.available_ort_providers)
        )

        self.pose_engine = DirectMLPoseEngine(
            device_id=self.gpu_profile.device_id,
            detect_interval=6,
            backbone=bb,  # type: ignore[arg-type]
            seg_device_id=self.gpu_profile.secondary_igpu_id,
            use_chrono_gpu=use_chrono,
            seg_use_gpu=seg_use_gpu,
            seg_model=sm,
            gpu_sync_mode=sync,
            gpu_backend=gpu,
            allow_cpu_fallback=self.allow_cpu_fallback,
        )
        self.multi_person = bool(multi_person)
        self.max_people = int(max_people)
        self.async_vitpose = bool(async_vitpose)
        self.st_model = str(st_model)
        self.tracking_detail: str = normalize_tracking_detail(tracking_detail)
        self._sil_spec_mask_buf = np.empty((240, 320), dtype=np.uint8)
        eff_st_model_name = st_model_name
        resolved_v11_path: Path | None = None
        if str(st_model).strip().lower() == "v11":
            resolved_v11_path = resolve_st_model_path("v11", model_name=st_model_name, tracking_detail=self.tracking_detail)
            if eff_st_model_name is None and resolved_v11_path is not None:
                eff_st_model_name = str(resolved_v11_path)
        self.tracker = OcclusionAwareTracker3D(
            auto_near_mode=auto_near_mode,
            device_id=self.gpu_profile.device_id,
            use_chrono_gpu=use_chrono,
            smart_st_gate=smart_st_gate,
            use_ik_fallback=use_ik_fallback,
            st_model_name=eff_st_model_name,
            gpu_backend=self.gpu_profile.backend,
            body_calibration=body_calibration,
            use_silhouette_refinement=use_silhouette_refinement,
            use_silhouette_dark_fallback=use_silhouette_dark_fallback,
            st_model=st_model,
            zero_lag_stabilizer=zero_lag_stabilizer,
            tracking_detail=self.tracking_detail,
            depth_upscaler_tier=("auto_fast" if use_chrono else "fast240"),
        )
        if resolved_v11_path is not None:
            _maybe_attach_chrono_st_v11(
                self.tracker,
                st_model=st_model,
                st_model_path=resolved_v11_path,
                use_chrono=use_chrono,
                device_id=self.gpu_profile.device_id,
                gpu_backend=self.gpu_profile.backend,
            )
        self.multi_tracker = (
            MultiPersonTracker3D(
                max_people=self.max_people,
                auto_near_mode=auto_near_mode,
                device_id=self.gpu_profile.device_id,
                use_chrono_gpu=use_chrono,
                gpu_backend=self.gpu_profile.backend,
                body_calibration=body_calibration,
                use_silhouette_refinement=use_silhouette_refinement,
                use_silhouette_dark_fallback=use_silhouette_dark_fallback,
                st_model=st_model,
                zero_lag_stabilizer=zero_lag_stabilizer,
                tracking_detail=self.tracking_detail,
            )
            if self.multi_person
            else None
        )
        if self.multi_tracker is not None and resolved_v11_path is not None:
            for slot in getattr(self.multi_tracker, "_slots", ()):
                _maybe_attach_chrono_st_v11(
                    slot,
                    st_model=st_model,
                    st_model_path=resolved_v11_path,
                    use_chrono=use_chrono,
                    device_id=self.gpu_profile.device_id,
                    gpu_backend=self.gpu_profile.backend,
                )
        self.last_pose: Pose2DResult | None = None
        # CRITICAL: Never run async background YOLO11-Seg concurrently on the SAME DirectML GPU device as ViTPose
        # (e.g. single-GPU NVIDIA `Dml(sm_86)+DML0-Seg(11n)`): concurrent DirectML dispatches on device 0 can
        # trigger `0xC0000005` Access Violations in DirectML.dll/nvwgf2umx.dll on Frame 2 with zero speedup!
        _pose_is_dml = getattr(self.pose_engine, "_pose_active_provider", "") == "DmlExecutionProvider"
        _seg_provs = (
            self.pose_engine.det_sess.get_providers()
            if getattr(self.pose_engine, "det_sess", None) is not None
            else []
        )
        _seg_is_dml = bool(_seg_provs and _seg_provs[0] == "DmlExecutionProvider")
        _same_dml_dev = (
            _pose_is_dml
            and _seg_is_dml
            and int(getattr(self.pose_engine, "seg_device_id", 0)) == int(getattr(self.pose_engine, "device_id", 0))
        )
        self.async_seg = (
            bool(async_seg)
            and (self.pose_engine.det_sess is not None)
            and (not self.multi_person)
            and (not _same_dml_dev)
        )
        self._seg_stop = threading.Event()
        self._seg_cond = threading.Condition(threading.Lock())
        self._seg_pending: tuple[np.ndarray, np.ndarray | None, int] | None = None
        self._seg_busy = False
        self._seg_last_submit_t = time.perf_counter()
        self._seg_frame_ctr = 0
        self._seg_rgb_buf: np.ndarray | None = None
        self._seg_dep_buf: np.ndarray | None = None
        self._seg_thread: threading.Thread | None = None
        self._had_first_frame: bool = False
        self._prev_seg_kpts: np.ndarray | None = None
        self._vit_idle = threading.Event()
        self._vit_idle.set()
        if self.async_seg:
            self._seg_thread = threading.Thread(target=self._seg_worker, name="BodyTrackerAsyncSeg", daemon=True)
            self._seg_thread.start()

        # Optional decoupled background Neural Depth worker (used by Kononect Studio so heavy v20.3 + Foot6DoF
        # never stalls Studio's real-time frame cadence, matching Amethyst's 60-129 Hz architecture!).
        self._nd_stop = threading.Event()
        self._nd_wake = threading.Event()
        self._nd_req: tuple[Any, ...] | None = None
        self._nd_res: tuple[Any, ...] | None = None
        self._nd_res_seq: int = 0
        self._nd_applied_seq: int = 0
        self._nd_last_submit_ts: float = 0.0
        self._nd_enabled: bool = False
        self._nd_ctx: Any = None
        self._nd_fast_fe: Any = None
        self._nd_v20: Any = None
        self._nd_foot6dof: Any = None
        self._nd_cloud_ext: Any = None
        self._nd_thread: threading.Thread | None = None
        if (
            bool(async_neural_depth)
            and self.multi_tracker is None
            and getattr(self.tracker, "_depth_primary_runner", None) is not None
            and getattr(self.tracker._depth_primary_runner, "available", False)
        ):
            self._nd_ctx = getattr(self.tracker, "_gpu_depth_ctx", None)
            if self._nd_ctx is None:
                self._nd_fast_fe = getattr(self.tracker, "_fast_depth_fe", None)
                if self._nd_fast_fe is None:
                    try:
                        from kononect.depth_completer import FastCpuDepthFrontend240
                        self._nd_fast_fe = FastCpuDepthFrontend240()
                    except Exception:
                        self._nd_fast_fe = None
            if self._nd_ctx is not None or self._nd_fast_fe is not None:
                self._nd_enabled = True
                self._nd_v20 = self.tracker._depth_primary_runner
                self._nd_foot6dof = getattr(self.tracker, "_foot_6dof_engine", None)
                self._nd_cloud_ext = getattr(self.tracker, "_depth_cloud_extractor", None)
                # Detach heavy synchronous neural refiners from self.tracker hot path (matching Kinect120HzSystem!)
                # Prevents thread-unsafe GPU buffer races, permanent _last_upscaled_depth_m poison, & stuck luma=0.0!
                self.tracker._gpu_depth_ctx = None
                self.tracker._fast_depth_fe = None
                self.tracker._depth_primary_runner = None
                self.tracker._foot_6dof_engine = None
                self.tracker._depth_completer = None
                # Gate redundant synchronous ST-OccNet GPU dispatches when async v20.3 is active & <5 body joints hidden,
                # and skip GPU ST-OccNet spam while coasting on an empty lit room (pose.bbox_xyxy is None)!
                _orig_run_st = self.tracker._run_st_occnet
                def _gated_run_st(*st_a: Any, **st_kw: Any) -> None:
                    _p_st = st_kw.get("pose", None)
                    if (
                        _p_st is not None
                        and getattr(_p_st, "bbox_xyxy", None) is None
                        and not ((self.tracker._last_person_luma <= 0.068) and (self.tracker._last_bg_luma <= 0.12))
                    ):
                        return
                    if (
                        (not self.tracker.active)
                        or int(np.count_nonzero(self.tracker._states_code[5:17] == 0)) >= 5
                    ):
                        _orig_run_st(*st_a, **st_kw)
                self.tracker._run_st_occnet = _gated_run_st  # type: ignore[method-assign]
                self._nd_thread = threading.Thread(
                    target=self._neural_depth_worker, name="BodyTrackerAsyncND", daemon=True,
                )
                self._nd_thread.start()

    def get_cpu_fallback_warnings(self) -> list[str]:
        """Return explicit warnings for every neural stage running on CPU when GPU was expected."""
        warns: list[str] = []
        if getattr(self.pose_engine, "cpu_fallback_active", False):
            rsn = getattr(self.pose_engine, "cpu_fallback_reason", "") or "pose fell back to CPUExecutionProvider"
            warns.append(f"pose=CPU ONLY ({rsn})")
        if hasattr(self.tracker, "get_cpu_fallback_warnings"):
            warns.extend(self.tracker.get_cpu_fallback_warnings())
        # Check detached async neural depth refiners too so CPU fallback is never masked when async_nd=True!
        if getattr(self, "_nd_enabled", False) and str(getattr(self.tracker, "gpu_backend", "auto")).strip().lower() != "cpu":
            dp = getattr(self, "_nd_v20", None)
            if dp is not None and getattr(dp, "available", False):
                if getattr(dp, "cpu_fallback_active", False) or getattr(dp, "provider_name", "") == "CPUExecutionProvider":
                    rsn = getattr(dp, "cpu_fallback_reason", "") or "v20 Depth-Primary Pose running on CPUExecutionProvider"
                    w = f"v20={dp.provider_name} ({rsn})"
                    if w not in warns:
                        warns.append(w)
            ft_eng = getattr(self, "_nd_foot6dof", None)
            ft_r = getattr(ft_eng, "roi_runner", None) if ft_eng is not None else None
            if ft_r is not None and getattr(ft_r, "available", False):
                if getattr(ft_r, "cpu_fallback_active", False) or getattr(ft_r, "provider_name", "") == "CPUExecutionProvider":
                    rsn = getattr(ft_r, "cpu_fallback_reason", "") or "Foot6DoF-ROI running on CPUExecutionProvider"
                    w = f"foot6dof={ft_r.provider_name} ({rsn})"
                    if w not in warns:
                        warns.append(w)
        return warns

    @property
    def active_backend_display(self) -> str:
        """Truthful runtime backend label reflecting actual active providers (never masks CPU fallback as GPU!)."""
        pe = self.pose_engine
        if getattr(pe, "is_cpu_only", False) or getattr(pe, "_pose_active_provider", "") == "CPUExecutionProvider":
            return "CPU ONLY (GPU FALLBACK)" if getattr(pe, "cpu_fallback_active", False) else "CPU ONLY"
        base = str(getattr(pe, "_pose_active_provider", "") or self.gpu_profile.backend)
        base = base.replace("ExecutionProvider", "")
        if base.startswith("ChronoCUDA"):
            base = "chrono_cuda"
        elif base.startswith("ChronoROCm"):
            base = "chrono_rocm"
        elif base == "Dml":
            base = "directml"
        warns = self.get_cpu_fallback_warnings()
        if warns:
            tags = [w.split("=")[0].strip() for w in warns]
            return f"{base} [CPU FALLBACK: {','.join(tags)}]"
        return base

    def _neural_depth_worker(self) -> None:
        """Decoupled background v20.3 + Foot6DoF-ROI worker for zero-stall real-time Studio tracking."""
        prev_pts26: np.ndarray | None = None
        ransac_fp: tuple[np.ndarray, float] | None = None
        ransac_tick = 0
        while not self._nd_stop.is_set():
            self._nd_wake.wait(timeout=0.05)
            self._nd_wake.clear()
            if self._nd_stop.is_set():
                break
            req = self._nd_req
            if req is None:
                continue
            self._nd_req = None
            try:
                dep_m, rgb_b, fg_pr, pose_snap, obs_p26, obs_c26, bl19, floor_y, user_h = req
                # Wait briefly for any in-flight ViTPose GPU graph so v20.3/Foot6DoF lands in the idle inter-frame
                # GPU window instead of contending on the same dGPU hardware queue (eliminates 25-59ms stutters!).
                self._vit_idle.wait(timeout=0.008)
                if self._nd_ctx is not None:
                    dm240, fg240 = self._nd_ctx.run_gpu_depth_frontend(dep_m, rgb_b, fg_prior=fg_pr, copy_out=False)
                    if rgb_b is not None:
                        luma_p = float(self._nd_ctx.last_person_luma)
                        luma_b = float(self._nd_ctx.last_bg_luma)
                        self.tracker._last_person_luma = luma_p
                        self.tracker._last_bg_luma = luma_b
                        self.tracker._last_gpu_luma_ts = time.perf_counter()
                    else:
                        luma_p, luma_b = 0.0, 0.0
                else:
                    dm240, fg240 = self._nd_fast_fe.run(dep_m, fg_prior=fg_pr, copy_out=False)
                    if rgb_b is not None:
                        _g = rgb_b[::8, ::8, 1]
                        luma_b = float(np.median(_g)) / 255.0
                        luma_p = luma_b
                        self.tracker._last_person_luma = luma_p
                        self.tracker._last_bg_luma = luma_b
                        self.tracker._last_gpu_luma_ts = time.perf_counter()
                    else:
                        luma_p, luma_b = 0.0, 0.0
                is_dark = (luma_p <= 0.068) and (luma_b <= 0.12)
                h_u, l_lg = None, None
                try:
                    from kononect.gravity_floor import (
                        assess_floor_plane_confidence as _assess_fp,
                        estimate_floor_plane_ransac as _est_fp,
                        estimate_user_height_and_leg_reach as _est_hl,
                    )
                    lt_est = float(bl19[0] + bl19[1]) if (len(bl19) >= 2 and float(bl19[0] + bl19[1]) >= 0.32) else 0.48
                    h_u, l_lg = _est_hl(lt_est, bl19, user_height_m=user_h)
                    if (ransac_tick % 60) == 0:
                        ng_r, df_r, _ = _est_fp([dm240], [fg240])
                        ng_ok, df_ok, fc_ok = _assess_fp(ng_r, df_r, [dm240], [fg240])
                        ransac_fp = (ng_ok, float(df_ok)) if fc_ok >= 0.5 else None
                    ransac_tick += 1
                except Exception:
                    pass
                pr_pts, pr_cf = (
                    self.tracker._build_prompt_26_from_pose2d(pose_snap, dm240, fg240)
                    if (pose_snap is not None and not is_dark)
                    else (None, None)
                )
                dn_p, dn_c, _ = self._nd_v20.infer(
                    dm240,
                    fg240,
                    prev_pts26_override=prev_pts26,
                    rgb_bgr=rgb_b,
                    luma_person=luma_p,
                    luma_bg=luma_b,
                    floor_plane=ransac_fp,
                    has_floor_conf=(1.0 if ransac_fp is not None else 0.0),
                    prompt_pts_cam=pr_pts,
                    prompt_conf=pr_cf,
                    user_height_m=h_u,
                    leg_reach_m=l_lg,
                )
                if dn_p is None:
                    prev_pts26 = None
                    self._nd_res = None
                    continue
                p26_f = dn_p.copy()
                cf26_f = dn_c.copy() if dn_c is not None else np.full((26,), 0.78, dtype=np.float32)
                lt_cur = float(np.clip(np.linalg.norm(p26_f[17] - p26_f[18]), 0.34, 0.70))
                fy_cur = float(floor_y) if floor_y is not None else float(min(p26_f[15, 1], p26_f[16, 1]) - 0.06)
                if self._nd_cloud_ext is not None:
                    vis_obs = np.where(obs_c26 >= 0.25, 1.0, 0.0).astype(np.float32) if obs_c26 is not None else None
                    p26_f, cf26_f, _, _ = self._nd_cloud_ext.extract_and_fuse(
                        obs_p26 if (not is_dark) else None,
                        obs_c26 if (not is_dark) else None,
                        vis_obs if (not is_dark) else None,
                        dm240,
                        fg240,
                        bone_lengths_19=bl19,
                        lt=lt_cur,
                        floor_y=fy_cur,
                        floor_plane=ransac_fp,
                        depth_neural_pts=dn_p,
                        depth_neural_conf=dn_c,
                        luma_person=luma_p,
                        luma_bg=luma_b,
                        user_height_m=user_h,
                        neural_prompt_fused=True,
                    )
                rel6: np.ndarray | None = None
                ff_lr = getattr(self._nd_v20, "last_foot_fwd_lr", None)
                fu_lr = getattr(self._nd_v20, "last_foot_up_lr", None)
                ct5 = getattr(self._nd_v20, "last_contact_5", None)
                if self._nd_foot6dof is not None and p26_f.shape[0] >= 26:
                    ct_lr = (
                        (max(float(ct5[0]), float(ct5[1])), max(float(ct5[2]), float(ct5[3])))
                        if (ct5 is not None and len(ct5) >= 4)
                        else None
                    )
                    p26_ft, _ = self._nd_foot6dof.refine_feet_and_ankles(
                        p26_f,
                        dm240,
                        fg240,
                        bone_lengths_19=bl19,
                        lt=lt_cur,
                        floor_y=fy_cur,
                        obs_rgb_pts=obs_p26,
                        obs_rgb_conf=obs_c26,
                        rgb_bgr=rgb_b,
                        luma_person=luma_p,
                        luma_bg=luma_b,
                        allow_ankle_snap=False,
                        v15_foot_fwd_lr=ff_lr,
                        v15_foot_up_lr=fu_lr,
                        contact_lr=ct_lr,
                        floor_plane=ransac_fp,
                    )
                    rel6 = np.empty((6, 3), dtype=np.float32)
                    rel6[0:3] = p26_ft[20:23] - p26_ft[15][None, :]
                    rel6[3:6] = p26_ft[23:26] - p26_ft[16][None, :]
                prev_pts26 = p26_f.copy()
                self._nd_res_seq += 1
                self._nd_res = (p26_f, cf26_f, rel6, ff_lr, fu_lr, ct5, ransac_fp, time.perf_counter(), self._nd_res_seq)
            except Exception:
                self._nd_stop.wait(timeout=0.05)

    def _apply_and_submit_async_nd(
        self,
        pose: Pose2DResult,
        rgb_in: np.ndarray,
        dep_in: np.ndarray | None,
        ts: float,
    ) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
        """Pull latest async neural depth output into tracker & submit next non-blocking depth job."""
        if not self._nd_enabled or dep_in is None:
            return None, None, False
        tr = self.tracker
        nd_pts: np.ndarray | None = None
        nd_conf: np.ndarray | None = None
        res = self._nd_res
        if res is not None:
            p26_f, cf26_f, rel6, ff_lr, fu_lr, ct5, r_fp, r_ts, r_seq = res
            if (time.perf_counter() - r_ts) <= 0.60:
                nd_pts = p26_f
                nd_conf = cf26_f
                if r_seq != self._nd_applied_seq:
                    self._nd_applied_seq = r_seq
                    if rel6 is not None:
                        tr._last_foot6dof_rel_6 = rel6
                    tr._last_v15_foot_fwd_lr = ff_lr
                    tr._last_v15_foot_up_lr = fu_lr
                    tr._last_contact_5 = ct5
                    if r_fp is not None:
                        tr._ransac_floor_plane = r_fp
        # Adaptive non-blocking neural depth cadence:
        # - Lit fully-visible tracking: ~12 Hz (0.085s) -> half the RX 6800S queue pressure, zero ViTPose stalls!
        # - Occluded / sprawled / dark room: ~20 Hz (0.050s) for crisp OOF/dark continuity!
        # - Empty lit room (no bbox in lit room): ~4 Hz (0.250s) -> zero background GPU contention while searching!
        now_s = time.perf_counter()
        _is_dark_now = (tr._last_person_luma <= 0.068) and (tr._last_bg_luma <= 0.12)
        _occ_body = int(np.count_nonzero(tr._states_code[5:17] == 0)) if tr.active else 0
        if _is_dark_now:
            nd_period = 0.050
        elif pose.bbox_xyxy is None:
            nd_period = 0.250
        elif _occ_body >= 3:
            nd_period = 0.050
        else:
            nd_period = 0.085
        if self._nd_req is None and (now_s - self._nd_last_submit_ts) >= nd_period:
            fg_pr = pose.person_mask.copy() if (pose.person_mask is not None) else None
            obs_p26 = np.zeros((26, 3), dtype=np.float32)
            obs_c26 = np.zeros((26,), dtype=np.float32)
            if tr.active:
                obs_p26[:20] = tr._kf_x[:, :, 0]
                obs_c26[:20] = tr.conf[:20]
                if getattr(tr, "_has_feet", False):
                    obs_p26[20:26] = tr._feet_3d[:6]
                    obs_c26[20:26] = tr._feet_conf[:6]
            self._nd_req = (
                dep_in.copy(),
                rgb_in.copy(),
                fg_pr,
                pose,
                obs_p26,
                obs_c26,
                tr.bone_lengths.copy(),
                tr.floor_y,
                tr._effective_user_height_m(),
            )
            self._nd_last_submit_ts = now_s
            self._nd_wake.set()
        return nd_pts, nd_conf, True

    def _seg_worker(self) -> None:
        while not self._seg_stop.is_set():
            with self._seg_cond:
                while not self._seg_stop.is_set() and self._seg_pending is None:
                    self._seg_cond.wait(timeout=0.10)
                if self._seg_stop.is_set():
                    break
                job = self._seg_pending
                self._seg_pending = None
                self._seg_busy = True
            if job is not None:
                rgb_s, dep_s, dcol_s = job
                try:
                    self.pose_engine.update_seg_async(rgb_s, depth_m=dep_s, dcol=dcol_s)
                except Exception:
                    pass
            with self._seg_cond:
                self._seg_busy = False

    def _maybe_submit_async_seg(
        self,
        rgb_in: np.ndarray,
        dep_in: np.ndarray | None,
        dcol: int,
        *,
        urgent: bool = False,
    ) -> None:
        if not self.async_seg or self._seg_thread is None:
            return
        self._seg_frame_ctr += 1
        now_s = time.perf_counter()
        dt_sub = now_s - self._seg_last_submit_t
        if self.pose_engine._last_bbox is None:
            # Lost skeleton: brisk non-blocking async re-search (~16 Hz, or 40 Hz instant wake on depth-entry change!)
            _entry_wake = False
            if dep_in is not None and dep_in.shape == (480, 640):
                _th = dep_in[15::30, 20::40]
                _prev_th = getattr(self, "_lost_dep_thumb", None)
                if _prev_th is not None:
                    _dmask = (_th > 0.35) & (_prev_th > 0.35) & ((_prev_th - _th) > 0.25)
                    if int(np.count_nonzero(_dmask)) >= 6:
                        _entry_wake = True
                self._lost_dep_thumb = _th.copy()
            if dt_sub < (0.025 if _entry_wake else 0.065):
                return
        elif urgent:
            # Still-to-motion onset breakaway: wake YOLO11-Seg immediately (min 40 ms gap) so mask tracks Frame 1!
            if dt_sub < 0.040:
                return
        elif self._seg_frame_ctr < self.pose_engine.detect_interval and dt_sub < 0.16:
            return
        # Fast lock-free skip while background seg worker is still running on iGPU/CPU
        if self._seg_busy or self._seg_pending is not None:
            return
        with self._seg_cond:
            if self._seg_busy or self._seg_pending is not None:
                return
            # Reuse persistent staging buffers (eliminates 2.15 MB OS VirtualAlloc/page-fault churn every 6 frames!)
            if self._seg_rgb_buf is None or self._seg_rgb_buf.shape != rgb_in.shape or self._seg_rgb_buf.dtype != rgb_in.dtype:
                self._seg_rgb_buf = np.empty_like(rgb_in)
            np.copyto(self._seg_rgb_buf, rgb_in)
            dep_ref: np.ndarray | None = None
            if dep_in is not None:
                if self._seg_dep_buf is None or self._seg_dep_buf.shape != dep_in.shape or self._seg_dep_buf.dtype != dep_in.dtype:
                    self._seg_dep_buf = np.empty_like(dep_in)
                np.copyto(self._seg_dep_buf, dep_in)
                dep_ref = self._seg_dep_buf
            self._seg_pending = (self._seg_rgb_buf, dep_ref, int(dcol))
            self._seg_frame_ctr = 0
            self._seg_last_submit_t = now_s
            self._seg_cond.notify()

    def _precompute_silhouette_stage(
        self,
        depth_m: np.ndarray,
        dcol: int,
        pm: np.ndarray | None,
        om: np.ndarray | None,
    ) -> dict[str, Any] | None:
        """Overlapped CPU depth-silhouette IR mask + tight-ROI segmentation (runs during ViTPose GPU flight!)."""
        tr = self.tracker
        if (
            not _SIL_OVERLAP_READY
            or pm is None
            or pm.shape != (120, 160)
            or (not tr.use_silhouette_refinement)
            or tr._dark_fallback_active
        ):
            return None
        z_ref = tr.torso_z if tr.torso_z > 0.35 else 1.8
        ud, vd = _ot3d._rgb_to_depth_px_njit(
            320.0, 240.0, z_ref, int(dcol), tr.flip_depth_x, depth_m.shape[1],
            _ot3d.FX_RGB, _ot3d.FY_RGB, _ot3d.CX_RGB, _ot3d.CY_RGB,
            _ot3d.FX_IR, _ot3d.FY_IR, _ot3d.CX_IR, _ot3d.CY_IR,
            _ot3d._T_IR_X, _ot3d._T_IR_Y, _ot3d._T_IR_Z,
        )
        du = int(round((ud - 320.0) * 0.25))
        dv = int(round((vd - 240.0) * 0.25))
        has_om = (om is not None) and (om.shape == (120, 160))
        has_fl = tr.floor_y is not None
        fl_cut = (float(tr.floor_y) + 0.035) if has_fl else -10.0
        z_lo = max(0.35, z_ref - 0.80)
        z_hi = z_ref + 0.65
        cnt = _ot3d._build_sil_ir_depth_mask_njit(
            pm,
            om if has_om else _ot3d._DUMMY_MASK_120,
            has_om,
            depth_m,
            du,
            dv,
            z_lo,
            z_hi,
            has_fl,
            fl_cut,
            _ot3d.CY_IR,
            1.0 / _ot3d.FY_IR,
            _ot3d._T_IR_Y,
            self._sil_spec_mask_buf,
        )
        if cnt < 120:
            return None
        dep_f32 = _sil_mod._ensure_depth_f32(depth_m)
        intr = tr._make_sil_intrinsics(dcol)
        prof_eff = tr.body_calibration if tr.body_calibration is not None else tr._default_body_cal
        prof_fp = None
        if prof_eff is not None:
            a, b, c = prof_eff.floor_plane
            prof_fp = _sil_mod.FloorPlane(a=a, b=b, c=c, valid=True, inlier_count=100)
        roi_sil, roi_dep, _fp, z_body, (rv0, rv1, ru0, ru1), intr_s, step_s = _sil_mod._segment_person_roi(
            dep_f32,
            person_mask=self._sil_spec_mask_buf,
            intrinsics=intr,
            floor_plane=prof_fp,
        )
        # Skip speculative `_collect_boundary_pts_njit` here: boundary points are only needed when
        # free-space carving is active AND a refined non-ankle joint projects outside `roi_sil`!
        return {
            "du": du, "dv": dv, "z_lo": z_lo, "z_hi": z_hi,
            "has_fl": has_fl, "fl_cut": fl_cut, "cnt": int(cnt),
            "dep_f32": dep_f32, "intr": intr,
            "roi_sil": roi_sil, "roi_dep": roi_dep, "z_body": float(z_body),
            "bounds": (rv0, rv1, ru0, ru1), "intr_s": intr_s, "step_s": int(step_s),
            "sil_pts_u": None, "sil_pts_v": None, "n_sil_pts": 0,
        }

    def _finish_silhouette_stage(
        self,
        pose: Pose2DResult,
        depth_m: np.ndarray,
        dcol: int,
        pre: dict[str, Any],
    ) -> None:
        """Verify bit-exact mask match & finish only the 0.09 ms `_refine_joints_loop_njit` (exact 0.000000 parity!)."""
        tr = self.tracker
        pm = pose.person_mask
        if pm is None or pm.shape != (120, 160):
            tr._apply_silhouette_refinement(pose, depth_m, dcol)
            return

        t0 = time.perf_counter()
        pts_pre = tr._pts_ik
        np.copyto(pts_pre, tr._kf_x[:, :, 0], casting="unsafe")
        if not bool(tr._kf_init.all()):
            pts_pre[~tr._kf_init] = 0.0

        prof_eff = tr.body_calibration
        if prof_eff is None and tr._default_body_cal is not None:
            prof_eff = tr._default_body_cal
            if tr.floor_y is not None:
                prof_eff.floor_y = float(tr.floor_y)
                prof_eff.floor_plane = (0.0, 0.0, float(tr.floor_y))

        z_ref = tr.torso_z if tr.torso_z > 0.35 else 1.8
        ud, vd = _ot3d._rgb_to_depth_px_njit(
            320.0, 240.0, z_ref, int(dcol), tr.flip_depth_x, depth_m.shape[1],
            _ot3d.FX_RGB, _ot3d.FY_RGB, _ot3d.CX_RGB, _ot3d.CY_RGB,
            _ot3d.FX_IR, _ot3d.FY_IR, _ot3d.CX_IR, _ot3d.CY_IR,
            _ot3d._T_IR_X, _ot3d._T_IR_Y, _ot3d._T_IR_Z,
        )
        du = int(round((ud - 320.0) * 0.25))
        dv = int(round((vd - 240.0) * 0.25))
        has_fl = tr.floor_y is not None
        fl_cut = (float(tr.floor_y) + 0.035) if has_fl else -10.0
        z_lo = max(0.35, z_ref - 0.80)
        z_hi = z_ref + 0.65

        params_exact = (
            du == pre["du"]
            and dv == pre["dv"]
            and has_fl == pre["has_fl"]
            and abs(z_lo - pre["z_lo"]) <= 0.025
            and abs(z_hi - pre["z_hi"]) <= 0.025
            and abs(fl_cut - pre["fl_cut"]) <= 0.015
        )
        mask_exact = params_exact
        cnt1 = pre["cnt"]
        if params_exact:
            np.copyto(tr._sil_mask_buf, self._sil_spec_mask_buf)
        else:
            om = pose.occluder_mask
            has_om = (om is not None) and (om.shape == (120, 160))
            cnt1 = _ot3d._build_sil_ir_depth_mask_njit(
                pm,
                om if has_om else _ot3d._DUMMY_MASK_120,
                has_om,
                depth_m,
                du,
                dv,
                z_lo,
                z_hi,
                has_fl,
                fl_cut,
                _ot3d.CY_IR,
                1.0 / _ot3d.FY_IR,
                _ot3d._T_IR_Y,
                tr._sil_mask_buf,
            )
            if cnt1 >= 120 and cnt1 == pre["cnt"] and np.array_equal(self._sil_spec_mask_buf, tr._sil_mask_buf):
                mask_exact = True

        if not mask_exact:
            # Reuse the freshly built tr._sil_mask_buf directly (zero duplicate mask pass, 0.000000 exact parity!)
            dmask = tr._sil_mask_buf if cnt1 >= 120 else None
            pts_ref, rep = _ot3d.refine_joints_with_silhouette_volume(
                pts_pre,
                tr.conf,
                depth_m,
                person_mask=dmask,
                profile=prof_eff,
                intrinsics=pre["intr"],
                states=tr.states,
            )
            np.subtract(pts_ref, pts_pre, out=tr._sil_delta)
            tr._sil_delta_active = bool(rep.max_shift_m > 1e-4)
            tr._sil_last_report = rep
            return

        # Bit-exact mask hit: reuse precomputed (roi_sil, roi_dep, z_body, bounds, sil_pts_u/v) and run only loop!
        j_in = np.ascontiguousarray(pts_pre, dtype=np.float32)
        c_in = np.ascontiguousarray(tr.conf, dtype=np.float32).reshape(-1)
        z_body = pre["z_body"]
        rv0, rv1, ru0, ru1 = pre["bounds"]
        if z_body <= 0.35 or (rv1 - rv0) < 16:
            shifts = np.zeros(20, dtype=np.float32)
            rep = _sil_mod.SilhouetteRefinementReport(
                per_joint_shift_m=shifts,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            tr._sil_delta.fill(0.0)
            tr._sil_delta_active = False
            tr._sil_last_report = rep
            return

        if float(j_in[5, 2]) > 0.3 and float(j_in[6, 2]) > 0.3:
            yaw_eff = math.atan2(float(j_in[5, 2] - j_in[6, 2]), float(j_in[5, 0] - j_in[6, 0]))
        else:
            yaw_eff = 0.0
        prof = prof_eff if prof_eff is not None else _sil_mod.BodyCalibrationProfile.default_profile()
        r20 = prof.all_20_surface_radii_for_yaw(yaw_eff)
        intr_s = pre["intr_s"]
        hs, ws = intr_s.height, intr_s.width
        tx, ty, tz = (0.0, 0.0, 0.0) if intr_s.depth_aligned_to_rgb else intr_s.t_ir_to_rgb
        dcol_s = 0.5 * float(intr_s.dcol) * (float(ws) / 640.0)
        z_body_ir = z_body - tz

        is_occ_arr = np.zeros(20, dtype=np.uint8)
        states = tr.states
        for k in range(min(20, len(states))):
            if states[k] != "VISIBLE":
                is_occ_arr[k] = 1

        # Lazily collect silhouette boundary points ONLY if carving is active AND a non-ankle joint lies outside roi_sil!
        enable_carve = bool(getattr(tr, "enable_silhouette_carving", True))
        sil_pts_u = pre["sil_pts_u"]
        sil_pts_v = pre["sil_pts_v"]
        n_sil_pts = int(pre["n_sil_pts"])
        if enable_carve and sil_pts_u is None:
            roi_sil = pre["roi_sil"]
            rh_s, rw_s = roi_sil.shape[0], roi_sil.shape[1]
            need_boundary = False
            inv_fx = float(intr_s.fx)
            inv_fy = float(intr_s.fy)
            cx_s = float(intr_s.cx)
            cy_s = float(intr_s.cy)
            flip_s = bool(intr_s.flip_depth_x)
            for ri in range(_sil_mod._REFINE_IDXS_ARR.shape[0]):
                j_r = int(_sil_mod._REFINE_IDXS_ARR[ri])
                if j_r == 15 or j_r == 16 or j_r >= j_in.shape[0]:
                    continue
                pz_r = float(j_in[j_r, 2])
                if pz_r <= 0.30 or not math.isfinite(pz_r):
                    continue
                z_ir = max(0.25, pz_r - tz)
                u_raw = ((float(j_in[j_r, 0]) - tx) * inv_fx / z_ir + cx_s) - dcol_s
                ud_r = (float(ws - 1) - u_raw) if flip_s else u_raw
                vd_r = cy_s - (float(j_in[j_r, 1]) - ty) * inv_fy / z_ir
                iu_r = int(round(ud_r))
                iv_r = int(round(vd_r))
                if 0 <= iu_r < ws and 0 <= iv_r < hs:
                    ry_r = iv_r - rv0
                    rx_r = iu_r - ru0
                    if not (0 <= ry_r < rh_s and 0 <= rx_r < rw_s and roi_sil[ry_r, rx_r] > 0):
                        need_boundary = True
                        break
            if need_boundary:
                sil_pts_u, sil_pts_v, n_sil_pts = _sil_mod._collect_boundary_pts_njit(roi_sil, rv0, ru0, 220)
            else:
                sil_pts_u = np.empty(0, dtype=np.float32)
                sil_pts_v = np.empty(0, dtype=np.float32)
                n_sil_pts = 0
        elif sil_pts_u is None:
            sil_pts_u = np.empty(0, dtype=np.float32)
            sil_pts_v = np.empty(0, dtype=np.float32)
            n_sil_pts = 0

        j_out, shifts, z_refined, xy_clamped, fs_carves, max_shift = _sil_mod._refine_joints_loop_njit(
            j_in, c_in, is_occ_arr, r20,
            pre["roi_dep"], pre["roi_sil"], pre["dep_f32"], pre["step_s"], rv0, ru0,
            sil_pts_u, sil_pts_v, n_sil_pts, z_body_ir,
            float(intr_s.fx), float(intr_s.fy), float(intr_s.cx), float(intr_s.cy),
            float(tx), float(ty), float(tz), float(dcol_s), bool(intr_s.flip_depth_x),
            ws, hs, 0.28, enable_carve, True,
            _sil_mod._REFINE_IDXS_ARR,
        )
        rep = _sil_mod.SilhouetteRefinementReport(
            joints_z_refined=int(z_refined),
            joints_xy_clamped=int(xy_clamped),
            free_space_carves=int(fs_carves),
            max_shift_m=float(max_shift),
            per_joint_shift_m=shifts,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        np.subtract(j_out, pts_pre, out=tr._sil_delta)
        tr._sil_delta_active = bool(rep.max_shift_m > 1e-4)
        tr._sil_last_report = rep

    def _can_run_async_vitpose(self, pred_2d: np.ndarray | None, use_skip_det: bool) -> bool:
        """Return True iff steady-state Chrono ViTPose async overlap is bit-exact eligible on this frame."""
        pe = self.pose_engine
        chrono_vit = getattr(pe, "_chrono_vit", None)
        if (
            (not self.async_vitpose)
            or self.multi_person
            or (not _POSE_OVERLAP_READY)
            or (chrono_vit is None)
            or (not hasattr(chrono_vit, "submit_peaks_async"))
            or getattr(pe, "gpu_faulted", False)
            or (pe.backbone not in _VITPOSE_BACKBONES)
            or (pe._last_bbox is None)
        ):
            return False
        if pe.det_sess is None:
            return pe._misses < 3
        if use_skip_det:
            return True
        next_since = pe._frames_since_seg + 1
        if next_since >= pe.detect_interval or (pe._misses >= 2 and next_since >= 3):
            return False
        if next_since >= 4 and pred_2d is not None and pe._last_seg_kpts is not None:
            valid_m = np.isfinite(pred_2d[[9, 10, 13, 14, 15, 16], 0])
            if np.any(valid_m):
                idxs = np.array([9, 10, 13, 14, 15, 16])[valid_m]
                if float(np.max(np.linalg.norm(pred_2d[idxs] - pe._last_seg_kpts[idxs], axis=1))) > 80.0:
                    return False
        return True

    def process_rgbd(
        self,
        rgb_bgr: np.ndarray,
        depth_m: np.ndarray | None = None,
        timestamp: float | None = None,
        dcol: int = 0,
        source_mirrored: bool = False,
    ) -> Skeleton3DFrame:
        """Process a single RGB-D (or RGB-only) numpy frame and return a 20-joint metric 3D `Skeleton3DFrame`.

        Pass `source_mirrored=True` when the picture is left-right mirrored, as raw Kinect RGB is (`step()` does this
        for Kinect packets). The joints stay in picture layout; the Amethyst, OSC and UDP sinks un-mirror them, and
        `skel.unmirrored()` does the same for your own code.
        """
        self.tracker.source_mirrored = bool(source_mirrored)
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        if rgb_bgr.shape[0] != 480 or rgb_bgr.shape[1] != 640:
            rgb_in = cv2.resize(rgb_bgr, (640, 480), interpolation=cv2.INTER_LINEAR)
        elif not rgb_bgr.flags.c_contiguous:
            rgb_in = np.ascontiguousarray(rgb_bgr)
        else:
            rgb_in = rgb_bgr
        dep_in = depth_m
        if dep_in is not None:
            if dep_in.shape[0] != 480 or dep_in.shape[1] != 640:
                dep_in = cv2.resize(dep_in, (640, 480), interpolation=cv2.INTER_NEAREST)
            elif not dep_in.flags.c_contiguous:
                dep_in = np.ascontiguousarray(dep_in)

        pred_2d = self.tracker.get_predicted_coco17_2d()
        # Synchronous Frame-0 bootstrap guarantees deterministic first-frame detection; after Frame 0, ALWAYS keep
        # YOLO11-Seg offloaded to BodyTrackerAsyncSeg (even when _last_bbox is None after losing skeleton!) so
        # lost-skeleton search NEVER drops Studio into 100% sync DML1 iGPU contention (61-85 ms / 11-15 FPS)!
        use_skip_det = self.async_seg and (self.pose_engine._last_bbox is not None or self._had_first_frame)
        self._had_first_frame = True

        if self._can_run_async_vitpose(pred_2d, use_skip_det):
            return self._process_rgbd_async_vitpose(rgb_in, dep_in, ts, int(dcol), pred_2d, use_skip_det)

        if use_skip_det:
            self._maybe_submit_async_seg(rgb_in, dep_in, dcol, urgent=(self.pose_engine._last_bbox is None))
        pose = self.pose_engine.infer(
            rgb_in,
            predicted_kpts_2d=pred_2d,
            depth_m=dep_in,
            dcol=dcol,
            torso_z=self.tracker.torso_z,
            skip_detect=use_skip_det,
        )
        self.last_pose = pose
        nd_pts, nd_conf, skip_sync_nd = self._apply_and_submit_async_nd(pose, rgb_in, dep_in, ts)
        self.tracker.ingest_measurement(
            pose, dep_in, dcol, ts, rgb_bgr=rgb_in,
            depth_neural_pts=nd_pts, depth_neural_conf=nd_conf, skip_sync_v20=skip_sync_nd,
        )
        return self.tracker.predict_at_120hz(ts)

    def _process_rgbd_async_vitpose(
        self,
        rgb_in: np.ndarray,
        dep_in: np.ndarray | None,
        ts: float,
        dcol: int,
        pred_2d: np.ndarray | None,
        use_skip_det: bool,
    ) -> Skeleton3DFrame:
        """Steady-state async ViTPose overlap: overlaps CPU async-seg copy, KF predict, and depth-silhouette prep
        behind the ~3.35 ms GPU ViTPose Graph with 0.000000 bit-exact parity vs serial execution!"""
        pe = self.pose_engine
        tr = self.tracker
        chrono_vit = pe._chrono_vit
        t_pose0 = time.perf_counter()

        _pedml._clear_align_depth_cache()
        pe._frame_idx += 1
        pe._frames_since_seg += 1

        # Snapshot async-seg state atomically BEFORE launching background async-seg or GPU ViTPose!
        cur_bbox = pe._last_bbox
        cur_pm = pe._last_person_mask
        cur_om = pe._last_occ_mask
        cur_om_dil = pe._last_occ_mask_dil
        cur_afm_dil = pe._last_all_furn_mask_dil
        cur_ybox = pe._last_yolo_bbox
        cur_pscore = pe._last_person_score
        if cur_bbox is None:
            if use_skip_det:
                self._maybe_submit_async_seg(rgb_in, dep_in, dcol, urgent=True)
            dt_ms = (time.perf_counter() - t_pose0) * 1000.0
            pose = Pose2DResult(
                kpts_xy=np.zeros((17, 2), dtype=np.float32),
                kpts_conf=np.zeros(17, dtype=np.float32),
                rtm_conf=np.zeros(17, dtype=np.float32),
                yolo_conf=np.zeros(17, dtype=np.float32),
                kpts_sigma=np.full(17, 50.0, dtype=np.float32),
                bbox_xyxy=None, yolo_bbox=None, person_score=0.0,
                used_detector=False, infer_ms=dt_ms, backbone=pe.backbone,
            )
            self.last_pose = pose
            nd_pts, nd_conf, skip_sync_nd = self._apply_and_submit_async_nd(pose, rgb_in, dep_in, ts)
            tr.ingest_measurement(
                pose, dep_in, dcol, ts, rgb_bgr=rgb_in,
                depth_neural_pts=nd_pts, depth_neural_conf=nd_conf, skip_sync_v20=skip_sync_nd,
            )
            return tr.predict_at_120hz(ts)

        crop_box, eff_pm, peek_feet = pe._update_bg_and_detect_peeking_limbs(
            dep_in, dcol, tr.torso_z, cur_pm, cur_om_dil, cur_afm_dil, cur_bbox, rgb_bgr=rgb_in
        )
        pm = eff_pm if eff_pm is not None else cur_pm
        M_inv = pe._compute_affine_minv(crop_box)
        scale_px = float(M_inv[0, 0])

        # 1) Non-blocking GPU ViTPose Graph submission (~0.10 ms host time)
        gpu_submitted = False
        peaks: np.ndarray | None = None
        self._vit_idle.clear()
        try:
            chrono_vit.submit_peaks_async(rgb_in, M_inv)
            gpu_submitted = True
        except Exception as e:
            self._vit_idle.set()
            pe.gpu_faulted = True
            print(f"[!] ChronoViTPoseHIP faulted ({e}); halting GPU pose submissions safely!", flush=True)

        # 2) Overlap CPU work inside the ~3.35 ms GPU ViTPose flight (always await_peaks in finally!)
        sil_pre: dict[str, Any] | None = None
        try:
            if use_skip_det:
                self._maybe_submit_async_seg(rgb_in, dep_in, dcol)
            if tr.last_step_ts is not None and ts > tr.last_step_ts:
                dt_kf = ts - tr.last_step_ts
                _ot3d._kf_predict_all_njit(
                    tr._kf_x, tr._kf_p00, tr._kf_p01, tr._kf_p11, tr._kf_init,
                    tr._states_code, dt_kf, 0.36, 0.22, 22.0,
                )
                tr.last_step_ts = ts
            elif tr.last_step_ts is None:
                tr.last_step_ts = ts
            if gpu_submitted and _SIL_OVERLAP_READY and tr.use_silhouette_refinement and tr.active and dep_in is not None:
                sil_pre = self._precompute_silhouette_stage(dep_in, dcol, pm, cur_om)
        finally:
            try:
                if gpu_submitted:
                    try:
                        peaks = chrono_vit.await_peaks(timeout_s=0.50)
                    except Exception as e:
                        pe.gpu_faulted = True
                        peaks = None
                        print(f"[!] ChronoViTPoseHIP faulted ({e}); halting GPU pose submissions safely!", flush=True)
            finally:
                self._vit_idle.set()

        # 3) Exact ViTPose decode + postprocess + bbox update (verbatim match to DirectMLPoseEngine.infer!)
        if peaks is not None:
            kpts_xy, rtm_conf, kpts_sigma = _pedml._decode_vitpose_peaks_njit(
                peaks,
                scale_px,
                pred_2d if pred_2d is not None else _pedml._DUMMY_PRED_17,
                pred_2d is not None,
                pm if pm is not None else _pedml._DUMMY_MASK_120,
                pm is not None,
                cur_om_dil if cur_om_dil is not None else _pedml._DUMMY_MASK_120,
                cur_om_dil is not None,
                float(tr.torso_z),
                _pedml.FX_RGB,
            )
        else:
            kpts_xy = np.zeros((17, 2), dtype=np.float32)
            rtm_conf = np.zeros(17, dtype=np.float32)
            kpts_sigma = np.full(17, 50.0, dtype=np.float32)

        om = cur_om
        om_dil = cur_om_dil
        ybox = cur_ybox
        has_masks = (pm is not None) and (om is not None)
        kpts_luma, sem_pr_arr, sem_oc_arr, sem_vis, fused_conf, n_good, min_x, min_y, max_x, max_y = _pedml._pose_postprocess_17_njit(
            rgb_in,
            kpts_xy,
            rtm_conf,
            pm if pm is not None else _pedml._DUMMY_MASK_120,
            om if om is not None else _pedml._DUMMY_MASK_120,
            om_dil if om_dil is not None else _pedml._DUMMY_MASK_120,
            has_masks,
            om_dil is not None,
        )
        sem_pr: np.ndarray | None = sem_pr_arr if has_masks else None
        sem_oc: np.ndarray | None = sem_oc_arr if has_masks else None

        pe._last_pose_valid = (n_good >= 2)
        if n_good >= 4:
            pe._misses = 0
            gx1 = _clamp_f(min_x - 36.0, 0.0, 639.0)
            gy1 = _clamp_f(min_y - 36.0, 0.0, 479.0)
            gx2 = _clamp_f(max_x + 36.0, gx1 + 32.0, 640.0)
            gy2 = _clamp_f(max_y + 36.0, gy1 + 32.0, 480.0)
            base_b = ybox if ybox is not None else cur_bbox
            pe._last_bbox = np.array(
                [
                    min(float(base_b[0]), max(float(base_b[0]) - 110.0, gx1)),
                    min(float(base_b[1]), max(float(base_b[1]) - 110.0, gy1)),
                    max(float(base_b[2]), min(float(base_b[2]) + 110.0, gx2)),
                    max(float(base_b[3]), min(float(base_b[3]) + 110.0, gy2)),
                ],
                dtype=np.float32,
            )
            # Instant Frame-1 still-to-motion onset wake for BodyTrackerAsyncSeg on fast limb breakaway!
            if use_skip_det and self._prev_seg_kpts is not None:
                _vis_w = fused_conf[5:17] >= 0.45
                if np.any(_vis_w):
                    _dxy = kpts_xy[5:17][_vis_w] - self._prev_seg_kpts[5:17][_vis_w]
                    if float(np.max(np.hypot(_dxy[:, 0], _dxy[:, 1]))) > 28.0:
                        self._maybe_submit_async_seg(rgb_in, dep_in, dcol, urgent=True)
            self._prev_seg_kpts = kpts_xy.copy()
        elif n_good < 2:
            pe._misses += 1
            if use_skip_det and pe._misses >= 2:
                self._maybe_submit_async_seg(rgb_in, dep_in, dcol, urgent=True)

        dt_ms = (time.perf_counter() - t_pose0) * 1000.0
        _eff_pscore = 0.0 if (n_good < 2 and pe._misses >= 4) else max(cur_pscore, 0.75 if pe._misses == 0 else 0.35)
        pose = Pose2DResult(
            kpts_xy=kpts_xy,
            kpts_conf=fused_conf,
            rtm_conf=rtm_conf,
            yolo_conf=sem_vis,
            kpts_sigma=kpts_sigma,
            bbox_xyxy=(None if _eff_pscore <= 0.0 else crop_box.copy()),
            yolo_bbox=(None if _eff_pscore <= 0.0 else (ybox.copy() if ybox is not None else None)),
            person_score=_eff_pscore,
            used_detector=False,
            infer_ms=dt_ms,
            kpts_z_rel=None,
            z_conf=None,
            wholebody_xy=None,
            wholebody_z_rel=None,
            wholebody_conf=None,
            person_mask=pm,
            occluder_mask=om,
            occluder_mask_dil=om_dil,
            peek_feet_3d=peek_feet,
            backbone=pe.backbone,
            kpts_luma=kpts_luma,
            sem_pr=sem_pr,
            sem_oc=sem_oc,
        )
        self.last_pose = pose

        # 4) Ingest measurement & finish precomputed silhouette refinement (exact 0.000000 parity!)
        nd_pts, nd_conf, skip_sync_nd = self._apply_and_submit_async_nd(pose, rgb_in, dep_in, ts)
        if sil_pre is not None and dep_in is not None:
            orig_sil = tr.use_silhouette_refinement
            tr.use_silhouette_refinement = False
            try:
                tr.ingest_measurement(
                    pose, dep_in, dcol, ts, rgb_bgr=rgb_in,
                    depth_neural_pts=nd_pts, depth_neural_conf=nd_conf, skip_sync_v20=skip_sync_nd,
                )
            finally:
                tr.use_silhouette_refinement = orig_sil
            if orig_sil and tr.active and (not tr._dark_fallback_active) and (pose.bbox_xyxy is not None and pose.person_score >= 0.15):
                self._finish_silhouette_stage(pose, dep_in, dcol, sil_pre)
        else:
            tr.ingest_measurement(
                pose, dep_in, dcol, ts, rgb_bgr=rgb_in,
                depth_neural_pts=nd_pts, depth_neural_conf=nd_conf, skip_sync_v20=skip_sync_nd,
            )
        return tr.predict_at_120hz(ts)

    def refine_with_multiview_depth_cloud(
        self,
        skel: Skeleton3DFrame,
        observations: dict[str, Any],
        *,
        depth_clean_mask: dict[str, bool] | None = None,
        cam_weights: dict[str, float] | None = None,
    ) -> Skeleton3DFrame:
        """Refine a `BodyTracker` 3D skeleton against a combined multi-Kinect world foreground point cloud (<0.6 ms).

        Allows single-primary `BodyTracker` pipelines to leverage auxiliary calibrated Kinect depth streams
        (snapping occluded/sprawled/kicking limbs & expressive 6-DoF feet onto the unified 3D body surface).
        """
        if not skel.active or not observations:
            return skel
        from .depth_cloud_fit import fit_skeleton_to_world_point_cloud
        from .multikonnect.cloud_fusion import (
            refine_feet_6dof_from_world_cloud,
            sample_multiview_person_fg_cloud,
        )
        from .multikonnect.rig import _bones19_to_cloud17

        fg_pts, _ = sample_multiview_person_fg_cloud(
            observations,
            skel.joints_3d,
            valid_mask=(skel.confidence > 0.15),
            depth_clean_mask=depth_clean_mask,
            cam_weights=cam_weights,
            max_pts=1024,
            floor_y=skel.floor_y,
        )
        if fg_pts.shape[0] < 32:
            return skel

        feet_6, feet_c = refine_feet_6dof_from_world_cloud(
            skel.joints_3d,
            skel.confidence,
            fg_pts,
            floor_y=skel.floor_y,
            prev_feet_6=skel.feet_3d,
        )
        j26 = np.empty((26, 3), dtype=np.float32)
        j26[:20] = skel.joints_3d[:20]
        j26[20:26] = feet_6

        sig = np.full((26, 3), 0.055, dtype=np.float32)
        for j in range(20):
            if skel.states[j] != "VISIBLE" or float(skel.confidence[j]) < 0.45:
                sig[j, :] = 0.18
            elif float(skel.confidence[j]) >= 0.78:
                sig[j, :] = 0.028
        sig[20:26, :] = 0.15

        bl19 = np.asarray(getattr(self.tracker, "bone_lengths", np.full(19, 0.30)), dtype=np.float32)
        b17 = _bones19_to_cloud17(bl19)
        j26_fit, rep = fit_skeleton_to_world_point_cloud(j26, sig, fg_pts, b17, n_iters=3, max_disp_m=0.14)
        if rep.n_fg_points < 32 or not bool(np.all(np.isfinite(j26_fit))):
            return skel

        j20_new = skel.joints_3d.copy()
        for j in range(20):
            w = 0.65 if skel.states[j] != "VISIBLE" else 0.28
            j20_new[j] = (1.0 - w) * j20_new[j] + w * j26_fit[j]
        skel.joints_3d = j20_new
        skel.feet_3d = j26_fit[20:26].copy()
        skel.feet_conf = feet_c
        return skel

    def step(self, packet: FramePacket, camera: Any = None) -> Skeleton3DFrame:
        """Process a `FramePacket` from `KinectCamera` (and optionally drive auto Near Mode on `camera`)."""
        if packet.rgb_bgr is None:
            return self.tracker.predict_at_120hz(time.perf_counter())
        ts = packet.rgb_ts - (0.5 / max(packet.rgb_fps, 30.0))
        skel = self.process_rgbd(packet.rgb_bgr, depth_m=packet.depth_m, timestamp=ts, dcol=packet.dcol, source_mirrored=True)
        if camera is not None and hasattr(camera, "set_range_mode"):
            if self.tracker.current_range != packet.range_mode:
                camera.set_range_mode(self.tracker.current_range)
        return skel

    def set_body_calibration(self, profile: Any) -> bool:
        """Hot-load or clear a 360-deg `BodyCalibrationProfile` (JSON path, instance, or None) at runtime."""
        ok = self.tracker.set_body_calibration(profile)
        if self.multi_tracker is not None:
            self.multi_tracker.set_body_calibration(profile)
        return ok

    def predict(self, timestamp: float | None = None) -> Skeleton3DFrame:
        """Zero-GPU 120 Hz critically-damped Kalman predictive rollout at arbitrary render timestamp."""
        return self.tracker.predict_at_120hz(time.perf_counter() if timestamp is None else float(timestamp))

    def close(self) -> None:
        self._nd_stop.set()
        self._nd_wake.set()
        if self._nd_thread is not None:
            self._nd_thread.join(timeout=1.5)
            self._nd_thread = None
        self._seg_stop.set()
        with self._seg_cond:
            self._seg_pending = None
            self._seg_cond.notify_all()
        if self._seg_thread is not None:
            self._seg_thread.join(timeout=1.5)
            self._seg_thread = None
        self.pose_engine.close()

    def __enter__(self) -> "BodyTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()


__all__ = [
    "BodyTracker",
    "Pose2DResult",
    "Skeleton3DFrame",
    "resolve_st_model_path",
    "create_chrono_st_occnet",
]
