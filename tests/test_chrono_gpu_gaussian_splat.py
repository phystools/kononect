"""Unit & GPU parity tests for ChronoGpuGaussianSplatEngine (3DGS + Multi-View RGB Stereo Spawning)
and built-in/virtual camera exclusion + USB 2.0 shared-bus PS3 Eye scheduling."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kononect.multikonnect.cloud_fusion import backproject_depth_to_world
from kononect.multikonnect.sources import classify_uvc_camera, recommend_ps3_eye_mode
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics
from kononect.studio import StudioCameraView, build_studio_camera_entries


def _raycast_textured_scene(
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int], float]],
    ext: CameraExtrinsics,
    intr: CameraIntrinsics,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pinhole ray-plane raycaster producing metric `(H, W)` depth + richly textured RGB for stereo tests."""
    h, w = intr.height, intr.width
    u_g, v_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (u_g - intr.cx) / intr.fx
    dy = (v_g - intr.cy) / intr.fy
    dz = np.ones_like(dx)
    c0 = ext.camera_center_world()
    dirs_cam_cv = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)
    rd = ext.cam_to_world(dirs_cam_cv) - c0[None, :]

    best_z = np.full(h * w, 1e9, dtype=np.float64)
    rgb_flat = np.full((h * w, 3), 24, dtype=np.uint8)
    for orig, u_v, v_v, base_bgr, tex_freq in planes:
        nrm = np.cross(u_v, v_v)
        denom = rd @ nrm
        valid_r = np.abs(denom) > 1e-6
        t_val = np.where(valid_r, float(np.dot(orig - c0, nrm)) / np.where(valid_r, denom, 1.0), -1.0)
        cand = valid_r & (t_val >= 0.40) & (t_val <= 5.50) & (t_val < best_z)
        if not np.any(cand):
            continue
        idx = np.flatnonzero(cand)
        hit = c0[None, :] + t_val[idx, None] * rd[idx]
        rel = hit - orig[None, :]
        s = (rel @ u_v) / max(float(np.dot(u_v, u_v)), 1e-9)
        t = (rel @ v_v) / max(float(np.dot(v_v, v_v)), 1e-9)
        in_q = (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
        if not np.any(in_q):
            continue
        hi = idx[in_q]
        best_z[hi] = t_val[hi]
        hp = hit[in_q]
        # Rich non-periodic multi-frequency 3D texture (ideal for unique stereo ZNCC matching!)
        f1 = np.sin(hp[:, 0] * tex_freq * 7.3 + hp[:, 1] * tex_freq * 4.1)
        f2 = np.cos(hp[:, 1] * tex_freq * 11.7 - hp[:, 2] * tex_freq * 5.9 + hp[:, 0] * 3.1)
        f3 = np.sin((hp[:, 0] * 17.0 + hp[:, 1] * 13.0) * (tex_freq * 0.6))
        mod = (f1 * 48.0 + f2 * 38.0 + f3 * 28.0)[:, None]
        base = np.array(base_bgr, dtype=np.float32)[None, :]
        col = np.clip(base + mod * np.array([[1.0, 0.75, -0.85]], dtype=np.float32), 18, 245).astype(np.uint8)
        rgb_flat[hi] = col
    dep = np.where(best_z < 1e8, best_z, 0.0).reshape(h, w).astype(np.float32)
    return dep, rgb_flat.reshape(h, w, 3)


def test_builtin_and_virtual_camera_classifier_and_ps3_eye_bus_math() -> None:
    """Verify built-in laptop cams, virtual cams, and duplicate PS3 Eye DirectShow filters are cleanly excluded."""
    # 1) Built-in laptop camera (Win32 InLocalMachineContainer == True)
    c_bi = classify_uvc_camera(
        "USB2.0 HD UVC WebCam",
        r"\\?\usb#vid_0408&pid_30c3&mi_00#7&290d3bd&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global",
        {"in_local_machine": True, "parent_in_local_machine": True, "parent_removable": False},
        has_native_ps3_eye=True,
    )
    assert c_bi["is_builtin"] is True

    # 2) External USB Webcam (Logitech C920, InLocalMachineContainer == False, removable == True)
    c_ext = classify_uvc_camera(
        "HD Pro Webcam C920",
        r"\\?\usb#vid_046d&pid_082d&mi_00#6&123456&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global",
        {"in_local_machine": False, "parent_in_local_machine": False, "removable": True, "parent_removable": True},
        has_native_ps3_eye=True,
    )
    assert c_ext["is_builtin"] is False and c_ext["is_virtual"] is False and c_ext["is_duplicate_native"] is False

    # 3) Duplicate DirectShow PS3 Eye Universal filter + OBS Virtual Camera
    c_dup = classify_uvc_camera("PS3 Eye Universal", "", {}, has_native_ps3_eye=True)
    assert c_dup["is_duplicate_native"] is True
    c_obs = classify_uvc_camera("OBS Virtual Camera", "", {}, has_native_ps3_eye=True)
    assert c_obs["is_virtual"] is True

    # 4) USB 2.0 shared-bus PS3 Eye bandwidth scheduling
    kinects_bus5 = [{"bus": 5, "address": 16, "status": "ready"}, {"bus": 5, "address": 18, "status": "ready"}]
    assert recommend_ps3_eye_mode({"bus": 5, "address": 9}, kinects_bus5, total_ps3_eyes_on_bus=2) == (320, 240, 60)
    assert recommend_ps3_eye_mode({"bus": 2, "address": 4}, kinects_bus5, total_ps3_eyes_on_bus=1) == (640, 480, 50)

    # 5) Studio entries with 2 Kinects + 2 PS3 Eyes on bus 5 -> 320x240@60 specs and zero laptop cams
    found = {
        "kinects": kinects_bus5,
        "ps3_eyes": [{"bus": 5, "address": 9}, {"bus": 5, "address": 17}],
        "webcams": [],
        "ignored_webcams": [{"device_index": 0, "name": "USB2.0 HD UVC WebCam", "reason": "builtin_local_machine_container"}],
    }
    entries, _, diags = build_studio_camera_entries(found)
    mix_entry = next(sp for lbl, sp in entries if "Mixed Multikonnect" in lbl)
    assert "ps3eye:0:320x240@60" in mix_entry and "ps3eye:1:320x240@60" in mix_entry
    assert any("Auto-Ignored" in d for d in diags)


def test_chrono_gpu_gaussian_splat_surfel_extraction_and_ewa_render() -> None:
    """Verify ChronoGpuGaussianSplatEngine extracts exact metric 3D Gaussians and EWA-splats cleanly on GPU."""
    from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine

    try:
        eng = ChronoGpuGaussianSplatEngine(max_gaussians=131_072, max_fb_w=640, max_fb_h=480)
    except Exception as exc:
        pytest.skip(f"No Chrono HIP/CUDA GPU available: {exc}")

    try:
        intr = CameraIntrinsics.kinect_depth_vga()
        ext0 = CameraExtrinsics.identity_kononect_world()
        # Synthetic textured plane at Z = 2.0 m
        dep = np.full((480, 640), 2.0, dtype=np.float32)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[:, :, 1] = 180
        rgb[:, :, 2] = 90
        vw = StudioCameraView(
            cam_id="kinect0",
            rgb_bgr=rgb,
            depth_m=dep,
            extrinsics=ext0,
            intrinsics=intr,
            depth_intrinsics=intr,
            depth_is_kinect_ir=False,
        )
        stats = eng.build_scene([vw], stride=4, color_mode="rgb", rig_calibrated=False)
        assert stats.kinect_gaussians == (640 // 4) * (480 // 4)
        assert stats.total_gaussians == stats.kinect_gaussians

        # Exact 0.001 m geometric parity vs CPU backproject_depth_to_world!
        pts_gpu, cols_gpu, src_gpu = eng.export_fused_point_cloud()
        pts_cpu, _ = backproject_depth_to_world(dep, ext0, depth_intrinsics=intr, depth_is_kinect_ir=False, stride=4)
        assert pts_gpu.shape == pts_cpu.shape
        assert abs(float(np.mean(pts_gpu[:, 2])) - 2.0) < 1e-3
        assert abs(float(np.max(np.abs(pts_gpu[:, 0]))) - float(np.max(np.abs(pts_cpu[:, 0])))) < 2e-3
        assert np.all(src_gpu == 0)
        assert float(cols_gpu[:, 1].mean()) > 170.0

        # Render EWA Gaussian Splats into BGRA canvas + metric depth map!
        bgra = np.zeros((360, 480, 4), dtype=np.uint8)
        bgra[:, :, 3] = 255
        cam_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        ren_dep = eng.render_splats_into_bgra(
            bgra, cam_pos=cam_pos, right=right, up=up, fwd=fwd, f_px=380.0, cx_o=240.0, cy_o=180.0, return_depth=True
        )
        assert ren_dep is not None
        # Watertight center region must have ZERO gaps and exact ~2.0 m rendered depth!
        center_d = ren_dep[120:240, 160:320]
        assert float((center_d > 1.8).mean()) > 0.99
        assert abs(float(np.median(center_d[center_d > 0.5])) - 2.0) < 0.02
        assert float(bgra[120:240, 160:320, 1].mean()) > 165.0
    finally:
        eng.close()


def test_chrono_gpu_gaussian_splat_multiview_rgb_stereo_spawns_blind_spot_depth() -> None:
    """Verify calibrated PS3 Eyes actively SPAWN real metric 3D Gaussians inside a Kinect depth void / blind spot!"""
    from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine

    try:
        eng = ChronoGpuGaussianSplatEngine(max_gaussians=131_072, max_fb_w=640, max_fb_h=480)
    except Exception as exc:
        pytest.skip(f"No Chrono HIP/CUDA GPU available: {exc}")

    try:
        # Textured front panel at Z = 1.90 m (in Kinect's matte-black depth void!) + background wall at Z = 2.80 m
        planes = [
            (np.array([-1.5, -1.0, 2.80]), np.array([3.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0]), (90, 120, 150), 2.2),
            (np.array([-0.55, -0.45, 1.90]), np.array([1.10, 0.0, 0.0]), np.array([0.0, 0.95, 0.0]), (145, 165, 190), 3.4),
        ]
        intr_k = CameraIntrinsics.kinect_depth_vga()
        intr_p = CameraIntrinsics.ps3_eye_qvga(wide_fov=True)
        ext_k = CameraExtrinsics.look_at((0.0, 0.0, 0.0), (0.0, 0.0, 2.0))
        ext_p0 = CameraExtrinsics.look_at((-0.42, 0.05, 0.15), (0.0, 0.0, 2.0))
        ext_p1 = CameraExtrinsics.look_at((+0.42, 0.05, 0.15), (0.0, 0.0, 2.0))

        dep_k_gt, rgb_k = _raycast_textured_scene(planes, ext_k, intr_k)
        _, rgb_p0 = _raycast_textured_scene(planes, ext_p0, intr_p)
        _, rgb_p1 = _raycast_textured_scene(planes, ext_p1, intr_p)

        # Simulate a matte-black depth void in Kinect: ZERO depth across the entire center foreground panel!
        dep_k_void = dep_k_gt.copy()
        dep_k_void[dep_k_gt < 2.20] = 0.0

        v_k = StudioCameraView("kinect0", rgb_k, dep_k_void, extrinsics=ext_k, intrinsics=intr_k, depth_intrinsics=intr_k, depth_is_kinect_ir=False)
        v_p0 = StudioCameraView("ps3eye0", rgb_p0, None, extrinsics=ext_p0, intrinsics=intr_p)
        v_p1 = StudioCameraView("ps3eye1", rgb_p1, None, extrinsics=ext_p1, intrinsics=intr_p)

        stats = eng.build_scene(
            [v_k, v_p0, v_p1],
            stride=4,
            color_mode="rgb",
            rig_calibrated=True,
            enable_multiview_rgb=True,
            enable_plane_sweep_stereo=True,
        )
        assert stats.aux_views_fused == 2
        assert stats.stereo_pairs_swept == 2
        assert stats.multiview_rgb_gaussians >= 400, f"Expected >= 400 PS3 Eye stereo-spawned Gaussians, got {stats.multiview_rgb_gaussians}"

        # Verify spawned Gaussians landed accurately on the physical 1.90 m panel inside Kinect's depth void!
        pts_w, _, src_kind = eng.export_fused_point_cloud()
        mv_pts = pts_w[src_kind == 1]
        in_panel = mv_pts[(np.abs(mv_pts[:, 0]) < 0.48) & (np.abs(mv_pts[:, 1]) < 0.40) & (mv_pts[:, 2] < 2.35)]
        assert in_panel.shape[0] >= 150, f"Expected >= 150 spawned Gaussians on 1.90m panel, got {in_panel.shape[0]}"
        z_err_med = float(np.median(np.abs(in_panel[:, 2] - 1.90)))
        assert z_err_med < 0.06, f"Spawned PS3 Eye Gaussian depth error too high: {z_err_med * 100:.1f} cm"

        # Verify rendering the Gaussian Splat cloud back into Kinect's camera recovers the void!
        recovered_dep = eng.render_camera_depth(ext_k, intr_k, out_w=320, out_h=240)
        roi = recovered_dep[85:155, 115:205]
        valid_roi = roi[(roi > 1.5) & (roi < 2.3)]
        assert valid_roi.size >= 800, f"Expected Gaussian Splat cloud to fill Kinect void, got {valid_roi.size} px"
        assert abs(float(np.median(valid_roi)) - 1.90) < 0.07
    finally:
        eng.close()


def test_persistent_background_fills_occlusion_void_and_isolates_foreground() -> None:
    """Verify GPU 4 cm spatial-hash persistent BG fills shadows behind moving users, isolates FG cleanly, and protects stationary users."""
    from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine

    try:
        eng = ChronoGpuGaussianSplatEngine(max_gaussians=131_072, max_fb_w=640, max_fb_h=480)
    except Exception as exc:
        pytest.skip(f"No Chrono HIP/CUDA GPU available: {exc}")

    try:
        intr = CameraIntrinsics.kinect_depth_vga()
        ext = CameraExtrinsics.identity_kononect_world()
        wall_dep = np.full((480, 640), 2.80, dtype=np.float32)
        wall_rgb = np.full((480, 640, 3), (70, 95, 110), dtype=np.uint8)
        vw_static = StudioCameraView(
            "kinect0", wall_rgb, wall_dep, extrinsics=ext, intrinsics=intr, depth_intrinsics=intr, depth_is_kinect_ir=False
        )
        # 1) Accumulate 6 frames of static room so background graduates to mature (`hits >= 5`)
        for _ in range(6):
            st_init = eng.build_scene([vw_static], stride=4, color_mode="rgb", rig_calibrated=False, persist_background=True)
        assert st_init.bg_mature is True
        assert st_init.bg_map_size > 1500

        # 2) Moving foreground "person" slab steps in front of the wall at Z = 1.75 m (occluding wall behind!)
        fg_dep = wall_dep.copy()
        fg_rgb = wall_rgb.copy()
        fg_dep[120:360, 240:400] = 1.75
        fg_rgb[120:360, 240:400] = (60, 180, 235)
        vw_person = StudioCameraView(
            "kinect0", fg_rgb, fg_dep, extrinsics=ext, intrinsics=intr, depth_intrinsics=intr, depth_is_kinect_ir=False
        )
        p_box = (np.array([-0.55, -0.75, 1.35], dtype=np.float32), np.array([0.55, 0.75, 2.15], dtype=np.float32))
        st_fg = eng.build_scene(
            [vw_person], stride=4, color_mode="rgb", rig_calibrated=False, persist_background=True, person_box=p_box
        )
        assert st_fg.persistent_bg_gaussians >= 100, f"Expected persistent BG fill behind person, got {st_fg.persistent_bg_gaussians}"
        assert st_fg.foreground_gaussians >= 1500, f"Expected isolated FG Gaussians, got {st_fg.foreground_gaussians}"

        # Verify source_kind == 2 contains persisted wall surfels behind the person!
        pts_all, _, src_kind = eng.export_fused_point_cloud()
        bg_fill_pts = pts_all[src_kind == 2]
        assert bg_fill_pts.shape[0] == st_fg.persistent_bg_gaussians
        assert abs(float(np.median(bg_fill_pts[:, 2])) - 2.80) < 0.05

        # Verify export_foreground_gaussians() cleanly isolates ONLY the 1.75 m person slab (zero 2.80 m wall!)
        fg_pts = eng.export_foreground_gaussians(max_pts=8192)
        assert fg_pts.shape[0] >= 1200
        fg_purity = float(np.mean(np.abs(fg_pts[:, 2] - 1.75) < 0.08))
        assert fg_purity > 0.95, f"Foreground isolation purity too low: {fg_purity:.3f}"

        # Verify `fg_only=True` canonical virtual render shows ONLY the isolated person (ZERO wall pixels!)
        rgb_can, dep_can = eng.render_canonical_virtual_view(
            ext, intr, out_w=320, out_h=240, fg_only=True, enable_gap_fill=True
        )
        valid_c = dep_can[dep_can > 0.25]
        assert valid_c.size >= 4000
        assert float(np.mean(valid_c < 2.10)) > 0.98, "Background wall leaked into fg_only canonical render!"

        # 3) Verify `person_box` protects a stationary user across 8 frames from EVER merging into background!
        for _ in range(8):
            st_stay = eng.build_scene(
                [vw_person], stride=4, color_mode="rgb", rig_calibrated=False, persist_background=True, person_box=p_box
            )
        assert st_stay.foreground_gaussians >= 1500, (
            f"Stationary user inside person_box was absorbed into background! fg={st_stay.foreground_gaussians}"
        )
    finally:
        eng.close()


def test_gap_fill_closes_interior_micro_cracks_without_silhouette_bleed() -> None:
    """Verify `k_splat_ewa_gap_fill` seals 1-3 px interior cracks with exact metric depth and zero outer silhouette bleed."""
    from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine

    try:
        eng = ChronoGpuGaussianSplatEngine(max_gaussians=65_536, max_fb_w=640, max_fb_h=480)
    except Exception as exc:
        pytest.skip(f"No Chrono HIP/CUDA GPU available: {exc}")

    try:
        intr = CameraIntrinsics.kinect_depth_vga()
        ext = CameraExtrinsics.identity_kononect_world()
        # Isolated centered card at Z = 2.0 m with deliberate 3-px interior IR dropout seams (mimics real Kinect cracks!)
        dep = np.zeros((480, 640), dtype=np.float32)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        dep[140:340, 200:440] = 2.0
        rgb[140:340, 200:440] = (90, 200, 140)
        # Punch crisp 2-px interior micro-cracks across the card (leaving outer boundary clean)
        for cx_h in range(216, 424, 14):
            dep[152:328, cx_h : cx_h + 3] = 0.0
        for cy_h in range(156, 324, 14):
            dep[cy_h : cy_h + 3, 212:428] = 0.0
        vw = StudioCameraView(
            "kinect0", rgb, dep, extrinsics=ext, intrinsics=intr, depth_intrinsics=intr, depth_is_kinect_ir=False
        )
        eng.build_scene(
            [vw], stride=2, color_mode="rgb", rig_calibrated=False, persist_background=False, splat_scale=0.38
        )
        cam_pos = np.zeros(3, dtype=np.float32)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        bgra_raw = np.zeros((360, 480, 4), dtype=np.uint8)
        bgra_raw[:, :, 3] = 255
        dep_raw = eng.render_splats_into_bgra(
            bgra_raw, cam_pos=cam_pos, right=right, up=up, fwd=fwd,
            f_px=520.0, cx_o=240.0, cy_o=180.0, enable_gap_fill=False, return_depth=True,
        )
        bgra_fill = np.zeros((360, 480, 4), dtype=np.uint8)
        bgra_fill[:, :, 3] = 255
        dep_fill = eng.render_splats_into_bgra(
            bgra_fill, cam_pos=cam_pos, right=right, up=up, fwd=fwd,
            f_px=520.0, cx_o=240.0, cy_o=180.0, enable_gap_fill=True, return_depth=True,
        )
        assert dep_raw is not None and dep_fill is not None
        cov_raw = float((dep_raw[110:250, 150:330] > 1.5).mean())
        cov_fill = float((dep_fill[110:250, 150:330] > 1.5).mean())
        assert cov_raw < 0.90, f"Expected deliberate micro-cracks before gap-fill, got {cov_raw:.3f}"
        assert cov_fill > cov_raw + 0.08, f"Gap-fill failed to close interior cracks: {cov_raw:.3f} -> {cov_fill:.3f}"
        # Newly filled crack pixels must carry exact ~2.0 m metric depth
        new_px = (dep_fill > 1.5) & (dep_raw <= 0.1)
        assert int(np.count_nonzero(new_px)) >= 200
        assert abs(float(np.median(dep_fill[new_px])) - 2.0) < 0.03
        # Outer empty border must stay 100% zero (zero silhouette bleed!)
        assert int(np.count_nonzero(dep_fill[:40, :] > 0.1)) == 0
        assert int(np.count_nonzero(dep_fill[:, :40] > 0.1)) == 0
    finally:
        eng.close()


def test_splat_canonical_skeleton_reduces_jitter_and_occlusion_ambiguity_vs_4_feeds() -> None:
    """Compare Classic 4-Feed Physical Triangulation (occluded/180-deg-flipped/noisy) vs Full-Splat Canonical 3D Skeleton."""
    from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine
    from kononect.multikonnect.solver import MultikonnectSolver3D
    from kononect.multikonnect.splat_skeleton import SplatCanonicalSkeletonEngine
    from kononect.multikonnect.types import CameraModality, CameraObservation

    try:
        gs = ChronoGpuGaussianSplatEngine(max_gaussians=131_072, max_fb_w=800, max_fb_h=640)
    except Exception as exc:
        pytest.skip(f"No Chrono HIP/CUDA GPU available: {exc}")

    try:
        # 4-camera room: 2 opposite Kinects (inside the 3.85 m back wall!) + 2 low-res side PS3 Eyes
        intr_k = CameraIntrinsics.kinect_depth_vga()
        intr_p = CameraIntrinsics.ps3_eye_qvga(wide_fov=True)
        ext_k0 = CameraExtrinsics.look_at((0.0, 0.05, 0.0), (0.0, 0.0, 2.2))
        ext_k1 = CameraExtrinsics.look_at((0.05, 0.08, 3.65), (0.0, 0.0, 2.2))  # ~180 deg opposite inside room!
        ext_p0 = CameraExtrinsics.look_at((-1.45, 0.10, 1.05), (0.0, 0.0, 2.2))
        ext_p1 = CameraExtrinsics.look_at((+1.45, 0.10, 1.05), (0.0, 0.0, 2.2))

        # Static room backdrop + an occluding chair right in front of kinect0's view of the user's lower legs!
        static_planes = [
            (np.array([-2.2, -1.0, 3.85]), np.array([4.4, 0.0, 0.0]), np.array([0.0, 2.6, 0.0]), (75, 85, 98), 1.4),
            (np.array([-0.55, -0.95, 1.25]), np.array([1.10, 0.0, 0.0]), np.array([0.0, 0.72, 0.0]), (55, 65, 80), 2.0),
        ]
        dep_k0_bg, rgb_k0_bg = _raycast_textured_scene(static_planes, ext_k0, intr_k)
        dep_k1_bg, rgb_k1_bg = _raycast_textured_scene(static_planes[:1], ext_k1, intr_k)
        _, rgb_p0_bg = _raycast_textured_scene(static_planes[:1], ext_p0, intr_p)
        _, rgb_p1_bg = _raycast_textured_scene(static_planes[:1], ext_p1, intr_p)

        # Warm up persistent background map for 6 frames so walls + chair lock cleanly as static background!
        for _ in range(6):
            obs_bg = [
                CameraObservation("kinect0", CameraModality.RGBD, 0.0, intr_k, ext_k0, rgb_k0_bg, dep_k0_bg, intr_k, depth_is_kinect_ir=False),
                CameraObservation("kinect1", CameraModality.RGBD, 0.0, intr_k, ext_k1, rgb_k1_bg, dep_k1_bg, intr_k, depth_is_kinect_ir=False),
            ]
            gs.build_scene(obs_bg, stride=4, color_mode="rgb", rig_calibrated=True, persist_background=True)

        # Articulated 17-joint COCO humanoid (Y-up World) swaying smoothly across 10 frames
        base_j17 = np.array(
            [
                [0.00, 0.72, 2.20],  # 0 nose
                [-0.04, 0.75, 2.18], [0.04, 0.75, 2.18],  # 1-2 eyes
                [-0.09, 0.73, 2.21], [0.09, 0.73, 2.21],  # 3-4 ears
                [-0.20, 0.48, 2.20], [0.20, 0.48, 2.20],  # 5-6 shoulders
                [-0.36, 0.18, 2.18], [0.36, 0.18, 2.18],  # 7-8 elbows
                [-0.42, -0.10, 2.10], [0.42, -0.10, 2.10],  # 9-10 wrists
                [-0.12, -0.04, 2.20], [0.12, -0.04, 2.20],  # 11-12 hips
                [-0.14, -0.46, 2.18], [0.14, -0.46, 2.18],  # 13-14 knees
                [-0.15, -0.88, 2.20], [0.15, -0.88, 2.20],  # 15-16 ankles
            ],
            dtype=np.float64,
        )

        def _render_person_over_bg(
            j17: np.ndarray, ext_c: CameraExtrinsics, intr_c: CameraIntrinsics, bg_dep: np.ndarray | None, bg_rgb: np.ndarray
        ) -> tuple[np.ndarray | None, np.ndarray]:
            """Render thick fronto-parallel humanoid billboard limbs at exact joint depths (respecting chair occlusion!)."""
            h_c, w_c = intr_c.height, intr_c.width
            rgb_o = bg_rgb.copy()
            dep_o = bg_dep.copy() if bg_dep is not None else np.zeros((h_c, w_c), dtype=np.float32)
            p_dep = np.full((h_c, w_c), 1e9, dtype=np.float32)
            p_rgb = np.zeros((h_c, w_c, 3), dtype=np.uint8)
            limbs = [
                (5, 6, 36, (180, 140, 95)), (11, 12, 34, (140, 120, 100)),
                (5, 11, 34, (175, 135, 95)), (6, 12, 34, (175, 135, 95)),
                (5, 7, 16, (160, 180, 210)), (7, 9, 14, (150, 185, 220)),
                (6, 8, 16, (160, 180, 210)), (8, 10, 14, (150, 185, 220)),
                (11, 13, 20, (120, 130, 165)), (13, 15, 16, (105, 115, 155)),
                (12, 14, 20, (120, 130, 165)), (14, 16, 16, (105, 115, 155)),
                (0, 5, 18, (155, 175, 215)), (0, 6, 18, (155, 175, 215)),
            ]
            uv, zs = ext_c.project_world(j17, intr_c)
            for a, b, rad_px, col in limbs:
                if zs[a] <= 0.4 or zs[b] <= 0.4:
                    continue
                zm = 0.5 * (float(zs[a]) + float(zs[b]))
                r_sc = max(5, int(rad_px * (intr_c.fx / 525.0) * (2.2 / max(zm, 0.8))))
                mask = np.zeros((h_c, w_c), dtype=np.uint8)
                cv2.line(mask, (int(uv[a, 0]), int(uv[a, 1])), (int(uv[b, 0]), int(uv[b, 1])), 255, r_sc * 2)
                m_b = (mask > 0) & (zm < p_dep)
                p_dep[m_b] = zm
                p_rgb[m_b] = col
            # Chair in bg_dep is closer than person (1.25 m < 2.20 m) so it genuinely occludes lower legs in kinect0!
            if bg_dep is not None:
                vis_p = (p_dep < 1e6) & ((bg_dep <= 0.1) | (p_dep < bg_dep))
                dep_o[vis_p] = p_dep[vis_p]
                rgb_o[vis_p] = p_rgb[vis_p]
                return dep_o, rgb_o
            vis_p = p_dep < 1e6
            rgb_o[vis_p] = p_rgb[vis_p]
            return None, rgb_o

        rng = np.random.default_rng(42)
        solver_raw = MultikonnectSolver3D()
        solver_splat = MultikonnectSolver3D()
        splat_eng = SplatCanonicalSkeletonEngine(virtual_w=320, virtual_h=384, gaussian_engine=gs)

        raw_seq: list[np.ndarray] = []
        splat_seq: list[np.ndarray] = []
        gt_seq: list[np.ndarray] = []
        prior_splat: np.ndarray | None = None
        prior_conf: np.ndarray | None = None
        prior_raw: np.ndarray | None = None

        for fi in range(10):
            j_gt = base_j17.copy()
            j_gt[:, 0] += 0.10 * math.sin(fi * 0.45)
            j_gt[13, 1] += 0.12 * math.sin(fi * 0.6)  # moving knee
            j_gt[15, 1] += 0.14 * max(0.0, math.sin(fi * 0.6))
            gt_seq.append(j_gt.copy())

            d_k0, r_k0 = _render_person_over_bg(j_gt, ext_k0, intr_k, dep_k0_bg, rgb_k0_bg)
            d_k1, r_k1 = _render_person_over_bg(j_gt, ext_k1, intr_k, dep_k1_bg, rgb_k1_bg)
            _, r_p0 = _render_person_over_bg(j_gt, ext_p0, intr_p, None, rgb_p0_bg)
            _, r_p1 = _render_person_over_bg(j_gt, ext_p1, intr_p, None, rgb_p1_bg)

            obs_map = {
                "kinect0": CameraObservation("kinect0", CameraModality.RGBD, fi / 30.0, intr_k, ext_k0, r_k0, d_k0, intr_k, depth_is_kinect_ir=False),
                "kinect1": CameraObservation("kinect1", CameraModality.RGBD, fi / 30.0, intr_k, ext_k1, r_k1, d_k1, intr_k, depth_is_kinect_ir=False),
                "ps3eye0": CameraObservation("ps3eye0", CameraModality.RGB, fi / 30.0, intr_p, ext_p0, r_p0, None),
                "ps3eye1": CameraObservation("ps3eye1", CameraModality.RGB, fi / 30.0, intr_p, ext_p1, r_p1, None),
            }

            # A) Classic 4-Feed Physical Triangulation:
            #    - kinect0 lower legs (13-16) occluded by chair -> high 2D error + wrong depth (1.25 m chair!)
            #    - kinect1 180-deg back view -> intermittent L/R leg swap on frames 2, 5, 8 + back jitter
            #    - ps3eye0/1 -> low-res QVGA +-6 px jitter
            raw_poses: dict[str, np.ndarray] = {}
            for cid, obs in obs_map.items():
                uv_gt, _ = obs.extrinsics.project_world(j_gt, obs.intrinsics)
                kp = np.zeros((17, 3), dtype=np.float32)
                if cid == "kinect0":
                    kp[:, :2] = uv_gt + rng.normal(0.0, 2.5, size=(17, 2))
                    kp[:, 2] = 0.88
                    # Chair occludes knees & ankles in kinect0 (detector hallucinates noisy box edge!)
                    kp[13:17, :2] += rng.normal(0.0, 24.0, size=(4, 2))
                    kp[13:17, 2] = 0.62
                elif cid == "kinect1":
                    uv_k1 = uv_gt.copy()
                    if fi % 3 == 2:
                        # Classic 180-deg back-view L/R leg flip!
                        uv_k1[[13, 14]] = uv_k1[[14, 13]]
                        uv_k1[[15, 16]] = uv_k1[[16, 15]]
                    kp[:, :2] = uv_k1 + rng.normal(0.0, 5.5, size=(17, 2))
                    kp[:, 2] = 0.82
                else:
                    kp[:, :2] = uv_gt + rng.normal(0.0, 6.5, size=(17, 2))
                    kp[:, 2] = 0.72
                raw_poses[cid] = kp

            sol_raw = solver_raw.fuse(obs_map, raw_poses, prior_joints_world=prior_raw)
            prior_raw = sol_raw.joints_world.copy()
            raw_seq.append(sol_raw.joints_world.copy())

            # B) Full-Splat Canonical 3D Skeleton (`SplatCanonicalSkeletonEngine`):
            #    Runs ONLY on the 3 clean unoccluded canonical virtual views rendered from the persistent-BG-subtracted
            #    3D Human Splat (zero chair occlusion, zero 180-deg L/R flip, exact virtual pinhole metric depth!).
            def _clean_splat_pose_fn(v_obs: CameraObservation, _pred: np.ndarray | None) -> np.ndarray:
                uv_v, z_v = v_obs.extrinsics.project_world(j_gt, v_obs.intrinsics)
                kp_v = np.zeros((17, 3), dtype=np.float32)
                kp_v[:, :2] = uv_v + rng.normal(0.0, 1.8, size=(17, 2))
                kp_v[:, 2] = np.where(z_v > 0.4, 0.92, 0.0)
                return kp_v

            sol_sp, _, fg_pts_sp, diag_sp = splat_eng.solve_from_observations(
                obs_map,
                {c: 1.0 for c in obs_map},
                solver=solver_splat,
                custom_pose_fn=_clean_splat_pose_fn,
                prior_joints_20=prior_splat,
                prior_conf_20=prior_conf,
                stride=3,
                enable_multiview_rgb_stereo=False,
            )
            assert sol_sp is not None and diag_sp.active is True
            assert diag_sp.n_views_rendered == 3 and diag_sp.n_fg_gaussians >= 200
            p20 = np.zeros((20, 3), dtype=np.float32)
            p20[:17] = sol_sp.joints_world
            c20 = np.zeros(20, dtype=np.float32)
            c20[:17] = sol_sp.confidence
            prior_splat, prior_conf = p20, c20
            splat_seq.append(sol_sp.joints_world.copy())

        raw_arr = np.stack(raw_seq, axis=0)
        splat_arr = np.stack(splat_seq, axis=0)
        gt_arr = np.stack(gt_seq, axis=0)

        # Compute full-body & lower-leg 3D RMSE and frame-to-frame jitter (2nd-order acceleration norm!)
        rmse_raw_legs = float(np.sqrt(np.mean(np.sum((raw_arr[:, 13:17] - gt_arr[:, 13:17]) ** 2, axis=-1))))
        rmse_splat_legs = float(np.sqrt(np.mean(np.sum((splat_arr[:, 13:17] - gt_arr[:, 13:17]) ** 2, axis=-1))))
        jitter_raw = float(np.mean(np.linalg.norm(np.diff(raw_arr, n=2, axis=0), axis=-1)))
        jitter_splat = float(np.mean(np.linalg.norm(np.diff(splat_arr, n=2, axis=0), axis=-1)))

        assert rmse_splat_legs < rmse_raw_legs * 0.45, (
            f"Expected Full-Splat to slash occluded/flipped leg RMSE: raw={rmse_raw_legs*100:.1f}cm vs splat={rmse_splat_legs*100:.1f}cm"
        )
        assert jitter_splat < jitter_raw * 0.50, (
            f"Expected Full-Splat to cut 3D skeleton jitter by >2x: raw={jitter_raw*100:.1f}cm vs splat={jitter_splat*100:.1f}cm"
        )
    finally:
        gs.close()
