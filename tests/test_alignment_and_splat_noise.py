"""Depth/color registration, slow camera refinement, and splats that must not float in empty space."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from kinect_turbo_capture import CX_IR, CX_RGB, CY_IR, CY_RGB, FX_IR, FX_RGB, FY_IR, FY_RGB, T_IR_TO_RGB
from kononect.multikonnect.depth_registration import DepthRegistration, warp_depth
from kononect.multikonnect.rig import MultikonnectRig
from kononect.multikonnect.rig_refine import RigRefiner, _moved
from kononect.multikonnect.sources import CallbackCameraNode
from kononect.multikonnect.types import CameraExtrinsics, CameraIntrinsics, CameraModality, CameraObservation


# ---------------------------------------------------------------- depth registration
def _boxes_scene(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boxes in front of a wall as a perfectly average Kinect would see them: `(depth, color)`."""
    rng = np.random.default_rng(seed)
    dep, rgb = np.full((480, 640), 3.0, np.float32), np.full((480, 640, 3), 170, np.uint8)
    for _ in range(7):
        x, y, w, h = rng.integers(60, 480), rng.integers(50, 330), rng.integers(50, 110), rng.integers(50, 110)
        z = float(rng.uniform(1.3, 2.2))
        dep[y:y + h, x:x + w] = z
        c = np.array([[x, y], [x + w, y + h]], float)
        X = np.column_stack([(c[:, 0] - CX_IR) * z / FX_IR, (c[:, 1] - CY_IR) * z / FY_IR, [z, z]]) + T_IR_TO_RGB
        uv = np.column_stack([X[:, 0] / X[:, 2] * FX_RGB + CX_RGB, X[:, 1] / X[:, 2] * FY_RGB + CY_RGB]).round().astype(int)
        cv2.rectangle(rgb, tuple(uv[0].tolist()), tuple(uv[1].tolist()), tuple(int(v) for v in rng.integers(20, 110, 3)), -1)
    return dep, cv2.GaussianBlur(rgb, (0, 0), 0.8)


def _undo(w: tuple) -> tuple:
    """A correction that `w` cancels, to first order."""
    return (-w[0], -w[1], -w[2], -w[3])


@pytest.mark.parametrize("true", [(0.0, 0.0, 0.0, 0.0), (-9.0, 4.0, -0.01, -0.010), (3.0, 17.0, 0.006, 0.008)])
def test_registration_finds_a_units_offset_size_and_turn(true: tuple, tmp_path) -> None:
    f = tmp_path / "reg.json"
    reg = DepthRegistration(f, every=1)
    for i in range(30):
        dep, rgb = _boxes_scene(i)
        reg.observe("kinect0", warp_depth(dep, _undo(true)), rgb, sync=True)
    got = np.array(reg.warp.get("kinect0", (0.0, 0.0, 0.0, 0.0)))
    # compare where the correction puts the picture's corners
    corner = np.array([[x, y] for x in (-250.0, 250.0) for y in (-190.0, 190.0)])
    put = lambda w: corner * (1.0 + w[2]) + w[3] * corner[:, ::-1] * (-1.0, 1.0) + np.asarray(w[:2])
    assert np.abs(put(got) - put(true)).max() < 3.0
    if got.any():
        assert np.allclose(DepthRegistration(f).warp["kinect0"], got)       # remembered for the next start


def test_corrections_for_older_lens_constants_are_ignored(tmp_path) -> None:
    f = tmp_path / "reg.json"
    f.write_text('{"depth_shift_px": {"kinect0": [-10, 3]}}', encoding="utf-8")
    assert DepthRegistration(f).warp == {}


def test_warp_moves_readings_without_mixing_them() -> None:
    d = np.zeros((480, 640), np.float32)
    d[200:240, 300:340] = 1.5
    d[200:240, 340:380] = 3.0
    w = warp_depth(d, (12.0, -7.0, 0.01, 0.02))
    assert set(np.unique(w)) <= {0.0, 1.5, 3.0}
    y, x = np.nonzero(w == 1.5)
    # the block's center (320, 219.5) relative to the picture's, enlarged, turned and moved
    cx, cy = 319.5 - 319.5, 219.5 - 239.5
    assert abs(x.mean() - (319.5 + 1.01 * (cx - 0.02 * cy) + 12.0)) < 1.0 and abs(y.mean() - (239.5 + 1.01 * (0.02 * cx + cy) - 7.0)) < 1.0


def test_depth_and_color_lens_sit_the_right_way_round() -> None:
    """Seen from the Kinect, the color lens is right of the depth lens: near things appear further left in color."""
    from kinect_turbo_capture import rgb_to_depth_pixel

    near, far = rgb_to_depth_pixel(320.0, 240.0, 1.0, 0, False)[0], rgb_to_depth_pixel(320.0, 240.0, 4.0, 0, False)[0]
    assert near > far + 8.0
    m_near = rgb_to_depth_pixel(319.0, 240.0, 1.0, 0, True)[0]              # mirrored pictures: the same, mirrored
    assert abs((639.0 - m_near) - near) < 0.01


# ---------------------------------------------------------------- camera refinement
def _person(t: float) -> np.ndarray:
    c = np.array([0.7 * math.sin(0.23 * t), 0.0, 2.3 + 0.55 * math.sin(0.31 * t + 1.0)])
    j = np.zeros((17, 3))
    a = 0.6 * math.sin(0.4 * t)
    left = np.array([math.cos(a), 0.0, math.sin(a)])
    for k, (l, y) in {5: (.18, .45), 6: (-.18, .45), 7: (.3, .2), 8: (-.3, .2), 9: (.33, -.03), 10: (-.33, -.03),
                      11: (.1, -.02), 12: (-.1, -.02), 13: (.11, -.44), 14: (-.11, -.44), 15: (.11, -.85), 16: (-.11, -.85)}.items():
        j[k] = c + l * left + (0.0, y, 0.0)
    j[:5] = c + (0.0, 0.65, 0.0)
    return j


def _refine(noise_px: float, wrong: np.ndarray, seconds: int = 44) -> tuple[float, float, int]:
    ik = CameraIntrinsics.kinect_rgb_vga()
    ip = CameraIntrinsics.ps3_eye_vga(True)
    true = CameraExtrinsics.look_at((1.7, 0.3, 0.7), (0.0, 0.0, 2.3))
    nodes = [CallbackCameraNode("kinect0", CameraModality.RGBD, ik, CameraExtrinsics.identity_kononect_world()),
             CallbackCameraNode("ps3eye0", CameraModality.RGB, ip, _moved(true, wrong))]
    rig = MultikonnectRig(nodes)
    commits = []

    def commit(cid, ext, rep) -> None:
        rig.nodes[cid].extrinsics = ext
        commits.append(rep)

    ref = RigRefiner(rig, "kinect0", commit)
    rng = np.random.default_rng(0)
    img = np.zeros((480, 640, 3), np.uint8)
    drift = np.zeros((17, 2))
    for i in range(seconds * 15):
        t = i / 15.0
        j = _person(t)
        uv, z = nodes[0].extrinsics.project_world(j, ik)
        dep = np.zeros((480, 640), np.float32)
        for k in range(5, 17):
            u, v = int(round(uv[k, 0])), int(round(uv[k, 1]))
            if 8 < u < 632 and 8 < v < 472:
                dep[v - 7:v + 8, u - 7:u + 8] = z[k]
        drift = 0.9 * drift + rng.normal(0, noise_px * 0.44, (17, 2))
        uv1, _ = true.project_world(j, ip)
        obs = {
            "kinect0": CameraObservation("kinect0", CameraModality.RGBD, t, ik, nodes[0].extrinsics, img, dep, ik, depth_is_kinect_ir=False),
            "ps3eye0": CameraObservation("ps3eye0", CameraModality.RGB, t, ip, nodes[1].extrinsics, img, None),
        }
        c = np.full((17, 1), 0.9)
        ref.observe(obs, {"kinect0": np.hstack([uv, c]).astype(np.float32), "ps3eye0": np.hstack([uv1 + drift, c]).astype(np.float32)}, sync=True)
    dist = lambda e: float(np.linalg.norm(e.camera_center_world() - true.camera_center_world()))
    return dist(_moved(true, wrong)), dist(rig.nodes["ps3eye0"].extrinsics), len(commits)


def test_refiner_moves_a_misplaced_webcam_back() -> None:
    before, after, n = _refine(8.0, np.array([0.03, 0.05, -0.02, 0.10, -0.05, 0.08]))
    assert n >= 1 and after < 0.4 * before


def test_refiner_leaves_a_good_pose_alone() -> None:
    _, after, _ = _refine(8.0, np.zeros(6))
    assert after < 0.03


# ---------------------------------------------------------------- splats
@pytest.fixture
def engine():
    from kononect.chrono_gpu_gaussian_splat import ChronoGpuGaussianSplatEngine
    try:
        eng = ChronoGpuGaussianSplatEngine(max_gaussians=131_072, max_fb_w=640, max_fb_h=480)
    except Exception as exc:
        pytest.skip(f"No Chrono HIP/CUDA GPU available: {exc}")
    yield eng
    eng.close()


def _kinect(dep: np.ndarray, rgb: np.ndarray | None = None) -> CameraObservation:
    i = CameraIntrinsics.kinect_depth_vga()
    rgb = np.full((480, 640, 3), 120, np.uint8) if rgb is None else rgb
    return CameraObservation("kinect0", CameraModality.RGBD, 0.0, i, CameraExtrinsics.identity_kononect_world(), rgb, dep, i, depth_is_kinect_ir=False)


def test_background_forgets_what_is_no_longer_there(engine) -> None:
    wall = np.full((480, 640), 2.8, np.float32)
    chair = wall.copy()
    chair[150:400, 200:420] = 1.7
    for _ in range(30):
        engine.build_scene([_kinect(chair)], stride=4, rig_calibrated=False)
    for _ in range(40):
        engine.build_scene([_kinect(wall)], stride=4, rig_calibrated=False)
    pts, _, _ = engine.export_fused_point_cloud()
    assert (np.abs(pts[:, 2] - 1.7) < 0.2).sum() == 0
    assert (np.abs(pts[:, 2] - 2.8) < 0.1).sum() > 5000


def test_flicker_does_not_become_background(engine) -> None:
    rng = np.random.default_rng(0)
    wall = np.full((480, 640), 2.8, np.float32)
    for _ in range(80):
        d = wall.copy()
        d[rng.random(d.shape) < 0.01] = 1.5
        engine.build_scene([_kinect(d)], stride=2, rig_calibrated=False)
    engine.build_scene([_kinect(wall)], stride=2, rig_calibrated=False)
    pts, _, _ = engine.export_fused_point_cloud()
    assert (pts[:, 2] < 2.4).sum() < 20


def test_misaimed_webcams_add_no_splats(engine) -> None:
    rng = np.random.default_rng(1)
    tex = cv2.resize(rng.integers(0, 255, (60, 80, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    ip = CameraIntrinsics.ps3_eye_vga(True)

    def eye(name: str, x: float, aim: float) -> CameraObservation:
        true = CameraExtrinsics.look_at((x, 0.0, 0.2), (0.0, 0.0, 2.8))
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        n = np.column_stack([(u.ravel() - ip.cx) / ip.fx, (v.ravel() - ip.cy) / ip.fy, np.ones(u.size)])
        c = true.camera_center_world()
        d = true.cam_to_world(n) - c
        p = c + d * ((2.8 - c[2]) / d[:, 2])[:, None]
        px = np.column_stack([p[:, 0] * 180 + 320, p[:, 1] * 180 + 240]).astype(np.float32).reshape(480, 640, 2)
        img = cv2.remap(tex, px[..., 0], px[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        flat = CameraIntrinsics(640, 480, ip.fx, ip.fy, ip.cx, ip.cy)
        return CameraObservation(name, CameraModality.RGB, 0.0, flat, CameraExtrinsics.look_at((x, 0.0, 0.2), (aim, 0.0, 2.8)), img, None)

    dep = np.full((480, 640), 2.8, np.float32)
    dep[:, 420:] = 0.0                                             # nothing measured here: stereo may fill it
    good = engine.build_scene([_kinect(dep), eye("ps3eye0", -0.15, 0.0), eye("ps3eye1", 0.15, 0.0)], stride=4)
    assert good.stereo_pairs_trusted == 2 and good.multiview_rgb_gaussians > 100
    engine._stereo_votes.clear()
    bad = engine.build_scene([_kinect(dep), eye("ps3eye0", -0.15, 0.0), eye("ps3eye1", 0.15, 0.17)], stride=4)
    assert bad.stereo_pairs_trusted == 0 and bad.multiview_rgb_gaussians == 0


def test_webcam_color_is_matched_to_the_kinect(engine) -> None:
    ip = CameraIntrinsics(640, 480, 550.0, 550.0, 320.0, 240.0)
    yellow = np.full((480, 640, 3), (50, 110, 130), np.uint8)
    cam = CameraObservation("ps3eye0", CameraModality.RGB, 0.0, ip, CameraExtrinsics.look_at((0.4, 0.0, 0.2), (0.0, 0.0, 2.8)), yellow, None)
    engine.build_scene([_kinect(np.full((480, 640), 2.8, np.float32), np.full((480, 640, 3), 125, np.uint8)), cam], stride=4)
    assert np.allclose(engine._color_gain["ps3eye0"] * (50, 110, 130), 125, atol=12)
