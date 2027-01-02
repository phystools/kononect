"""3D avatar: loading, facing, grounding, Studio panes, and avatar-only video with custom backgrounds."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import time

import cv2
import math

import numpy as np
import pytest

import kononect.avatar_video as av_mod
import kononect.blend_avatar as ba
from kononect.avatar_video import (
    AvatarBackground,
    AvatarBackgroundSource,
    AvatarPose,
    AvatarPoseStabilizer,
    AvatarPreview,
    AvatarSceneRenderer,
    AvatarVideoRecorder,
    interpolate_pose,
)
from kononect.blend_avatar import SkinnedBlendAvatar, load_avatar, render_skinned_avatar_onto_bgra
from kononect.studio import STUDIO_LAYOUTS, StudioSkeletonOverlay, compose_studio_canvas

VIS = ("VISIBLE",) * 20


def _write_synthetic_glb(dst: Path) -> Path:
    """Create a minimal valid multi-material rigged glTF 2.0 `.glb` humanoid prism (zero external assets!)."""
    # Two-material humanoid box-prism: torso (cyan) + head (skin)
    verts_torso = np.array([
        [-0.18, 0.80, -0.10], [0.18, 0.80, -0.10], [0.18, 1.35, -0.10], [-0.18, 1.35, -0.10],
        [-0.18, 0.80,  0.10], [0.18, 0.80,  0.10], [0.18, 1.35,  0.10], [-0.18, 1.35,  0.10],
    ], dtype=np.float32)
    tris_torso = np.array([
        [0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6],
        [4, 0, 3], [4, 3, 7], [1, 5, 6], [1, 6, 2],
    ], dtype=np.uint16)
    j_torso = np.zeros((8, 4), dtype=np.uint8)
    w_torso = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (8, 1))

    verts_head = np.array([
        [-0.12, 1.38, -0.12], [0.12, 1.38, -0.12], [0.12, 1.65, -0.12], [-0.12, 1.65, -0.12],
        [-0.12, 1.38,  0.12], [0.12, 1.38,  0.12], [0.12, 1.65,  0.12], [-0.12, 1.65,  0.12],
    ], dtype=np.float32)
    tris_head = tris_torso.copy()
    j_head = np.full((8, 4), 2, dtype=np.uint8)
    w_head = w_torso.copy()

    chunks: list[bytes] = []
    bvs: list[dict] = []
    accs: list[dict] = []

    def _add_buf(arr: np.ndarray, comp_type: int, acc_type: str) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (4 - (len(raw) % 4)) % 4
        off = sum(len(c) for c in chunks)
        chunks.append(raw + b"\x00" * pad)
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc_idx = len(accs)
        accs.append({"bufferView": bv_idx, "componentType": comp_type, "count": int(arr.shape[0]), "type": acc_type})
        return acc_idx

    p0 = _add_buf(verts_torso, 5126, "VEC3")
    i0 = _add_buf(tris_torso.reshape(-1), 5123, "SCALAR")
    j0 = _add_buf(j_torso, 5121, "VEC4")
    w0 = _add_buf(w_torso, 5126, "VEC4")

    p1 = _add_buf(verts_head, 5126, "VEC3")
    i1 = _add_buf(tris_head.reshape(-1), 5123, "SCALAR")
    j1 = _add_buf(j_head, 5121, "VEC4")
    w1 = _add_buf(w_head, 5126, "VEC4")

    bin_blob = b"".join(chunks)
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "BodyMesh", "mesh": 0, "skin": 0},
            {"name": "root", "translation": [0.0, 0.0, 0.0], "children": [2]},
            {"name": "pelvis", "translation": [0.0, 0.85, 0.0], "children": [3]},
            {"name": "spine_02", "translation": [0.0, 0.35, 0.0], "children": [4]},
            {"name": "head", "translation": [0.0, 0.25, 0.0]},
        ],
        "skins": [{"joints": [2, 3, 4]}],
        "materials": [
            {"name": "teal_body", "pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.58, 0.68, 1.0]}},
            {"name": "warm_skin", "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.62, 0.46, 1.0]}},
        ],
        "meshes": [
            {
                "name": "SyntheticHumanoid",
                "primitives": [
                    {"attributes": {"POSITION": p0, "JOINTS_0": j0, "WEIGHTS_0": w0}, "indices": i0, "material": 0},
                    {"attributes": {"POSITION": p1, "JOINTS_0": j1, "WEIGHTS_0": w1}, "indices": i1, "material": 1},
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * j_pad

    tot_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb_bytes = (
        struct.pack("<4sII", b"glTF", 2, tot_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    dst.write_bytes(glb_bytes)
    return dst


def _standing_joints_20() -> np.ndarray:
    return np.array([
        [0.00, 0.62, 1.95], [-0.03, 0.65, 1.92], [0.03, 0.65, 1.92], [-0.07, 0.63, 1.95], [0.07, 0.63, 1.95],
        [-0.18, 0.42, 1.95], [0.18, 0.42, 1.95], [-0.30, 0.17, 1.92], [0.30, 0.17, 1.92], [-0.35, -0.06, 1.88], [0.35, -0.06, 1.88],
        [-0.10, -0.05, 1.95], [0.10, -0.05, 1.95], [-0.11, -0.45, 1.95], [0.11, -0.45, 1.95], [-0.11, -0.85, 1.95], [0.11, -0.85, 1.95],
        [0.00, 0.44, 1.95], [0.00, -0.05, 1.95], [0.00, 0.20, 1.95],
    ], dtype=np.float32)


def _facing_camera() -> np.ndarray:
    """Physically correct world: a person facing the camera has their left side at +X."""
    j = _standing_joints_20()
    j[:, 0] *= -1.0
    return j


def _turn(j: np.ndarray, deg: float) -> np.ndarray:
    a, c = np.radians(deg), np.array([0.0, 0.0, 1.95])
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return ((j - c) @ r.T + c).astype(np.float32)


@pytest.fixture(scope="module")
def avatar(tmp_path_factory: pytest.TempPathFactory) -> SkinnedBlendAvatar:
    return load_avatar(_write_synthetic_glb(tmp_path_factory.mktemp("av") / "humanoid.glb"))


def _front_minus_back_z(av: SkinnedBlendAvatar, verts: np.ndarray) -> float:
    front = av.verts_rest[:, 2] < 0.0  # avatars face -Z at rest
    return float(verts[front, 2].mean() - verts[~front, 2].mean())


def test_avatar_turns_its_back(avatar: SkinnedBlendAvatar) -> None:
    j = _facing_camera()
    assert _front_minus_back_z(avatar, avatar.skin_to_skeleton(j)) < -0.1
    assert _front_minus_back_z(avatar, avatar.skin_to_skeleton(_turn(j, 180.0))) > 0.1


def test_mirror_and_swapped_labels_give_mirror_images(avatar: SkinnedBlendAvatar) -> None:
    j = _facing_camera()
    kw = dict(cam_pos=np.array([0, 0, -0.6], np.float32), r_cam=np.eye(3, dtype=np.float32), f_px=260.0, cx_o=119.5, cy_o=120.0)
    j[9] += (0.25, 0.5, 0.0)

    def draw(joints: np.ndarray, **extra: object) -> np.ndarray:
        c = np.zeros((240, 240, 4), np.uint8)
        assert render_skinned_avatar_onto_bgra(c, avatar, joints, **kw, **extra) > 0
        return c[:, :, 3] > 0

    plain = draw(j)
    assert (draw(j, mirror=True) != plain[:, ::-1]).mean() < 0.01
    assert (draw(j[ba._LR_SWAP_20], lr_swapped=True) == plain).all()


def test_crouching_keeps_size_and_feet_on_floor(avatar: SkinnedBlendAvatar) -> None:
    stand = _facing_camera()
    crouch = stand.copy()
    up = [i for i in range(20) if i not in (13, 14, 15, 16)]
    crouch[up, 1] -= 0.30
    crouch[[13, 14], 2] -= 0.26  # knees forward, thigh and shin lengths roughly kept
    crouch[[13, 14], 1] -= 0.08
    h0, h1 = ba.estimate_skeleton_height_m(stand), ba.estimate_skeleton_height_m(crouch)
    assert abs(h0 - h1) < 0.12
    v0, v1 = avatar.skin_to_skeleton(stand), avatar.skin_to_skeleton(crouch)
    assert v1[:, 1].max() < v0[:, 1].max() - 0.15


def test_unseen_arm_and_nan_joints_stay_finite(avatar: SkinnedBlendAvatar) -> None:
    j = _facing_camera()
    st = list(VIS)
    st[7] = st[9] = "UNSEEN"
    j[9] = np.nan
    assert np.isfinite(avatar.skin_to_skeleton(j, st)).all()


def test_renderer_without_numba_matches_silhouette(avatar: SkinnedBlendAvatar, monkeypatch: pytest.MonkeyPatch) -> None:
    kw = dict(cam_pos=np.array([0, 0, -0.6], np.float32), r_cam=np.eye(3, dtype=np.float32), f_px=260.0, cx_o=120.0, cy_o=120.0)
    a, b = np.zeros((240, 240, 4), np.uint8), np.zeros((240, 240, 4), np.uint8)
    render_skinned_avatar_onto_bgra(a, avatar, _facing_camera(), **kw)
    monkeypatch.setattr(ba, "_njit", None)
    assert render_skinned_avatar_onto_bgra(b, avatar, _facing_camera(), **kw) > 0
    ma, mb = a[:, :, 3] > 0, b[:, :, 3] > 0
    assert (ma & mb).sum() / (ma | mb).sum() > 0.93


def test_stabilizer_ignores_one_frame_side_swap_but_accepts_a_real_turn() -> None:
    st, j = AvatarPoseStabilizer(), _facing_camera()
    st.update(0.0, j, VIS)
    glitch = st.update(0.033, j[ba._LR_SWAP_20], VIS)
    np.testing.assert_allclose(glitch.joints, j, atol=1e-6)
    back = _turn(j, 180.0)
    for k in range(12):
        last = st.update(0.066 + k / 30.0, back, VIS)
    np.testing.assert_allclose(last.joints, back, atol=1e-6)


def test_stabilizer_holds_short_dropouts() -> None:
    st, j = AvatarPoseStabilizer(), _facing_camera()
    st.update(0.0, j, VIS)
    gone = np.zeros((20, 3), np.float32)
    assert st.update(0.2, gone, ("UNSEEN",) * 20, active=False).active
    assert not st.update(0.9, gone, ("UNSEEN",) * 20, active=False).active


def test_interpolate_pose_wraps_yaw() -> None:
    j = _facing_camera()
    a = AvatarPose(0.0, j, VIS, yaw_deg=175.0)
    b = AvatarPose(1.0, j + 0.2, VIS, yaw_deg=-175.0)
    m = interpolate_pose(a, b, 0.5)
    assert abs(m.yaw_deg - 180.0) < 1e-6
    np.testing.assert_allclose(m.joints, j + 0.1, atol=1e-6)


def test_studio_panes_draw_avatar(avatar: SkinnedBlendAvatar) -> None:
    j = _facing_camera()
    pose, pv = AvatarPoseStabilizer().update(0.0, j, VIS), AvatarPreview(avatar)
    sk = StudioSkeletonOverlay(joints_3d=j, joints_2d=np.zeros((20, 2), np.float32), states=VIS, active=True)
    for layout in (STUDIO_LAYOUTS[2], STUDIO_LAYOUTS[6]):
        base, _ = compose_studio_canvas(None, None, layout=layout, canvas_w=640, canvas_h=480)
        img, _ = compose_studio_canvas(None, None, layout=layout, canvas_w=640, canvas_h=480, skeleton=sk, avatar=pv, avatar_pose=pose)
        assert np.any(img != base, axis=2).sum() > 1500
    green = AvatarBackground("color", (0, 255, 0))
    img, rects = compose_studio_canvas(
        None, None, layout=STUDIO_LAYOUTS[8], canvas_w=640, canvas_h=480,
        avatar=pv, avatar_pose=pose, avatar_background=green, avatar_out_size=(1080, 1920),
    )
    assert img.shape == (480, 640, 3) and "cloud" in rects
    assert (img[240, 10] == 12).all() and (img[5, 190] == (0, 255, 0)).all()  # letterbox, then background
    empty, _ = compose_studio_canvas(None, None, layout=STUDIO_LAYOUTS[8], canvas_w=640, canvas_h=480)
    assert empty.shape == (480, 640, 3)


def test_scene_transparent_alpha(avatar: SkinnedBlendAvatar) -> None:
    pose = AvatarPoseStabilizer().update(0.0, _facing_camera(), VIS)
    out = AvatarSceneRenderer(avatar, 320, 240, supersample=2).render(pose, None)
    assert out.shape == (240, 320, 4)
    assert out[0, 0, 3] == 0 and out[:, :, 3].max() == 255
    edge = (out[:, :, 3] > 0) & (out[:, :, 3] < 255)
    assert edge.any() and out[edge][:, :3].max(axis=1).min() > 20  # straight alpha: no dark fringe


def test_background_image_cover_crop_and_errors(tmp_path: Path) -> None:
    img = np.zeros((100, 400, 3), np.uint8)
    img[:, 150:250] = (10, 200, 30)
    p = tmp_path / "bäckground.png"
    cv2.imencode(".png", img)[1].tofile(str(p))
    f = AvatarBackgroundSource(AvatarBackground("image", path=str(p)), 100, 100).frame_at(0.0)
    assert f is not None and f.shape == (100, 100, 3) and (f == (10, 200, 30)).all()
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    with pytest.raises(ValueError):
        AvatarBackgroundSource(AvatarBackground("image", path=str(bad)), 64, 64)


def _write_step_video(path: Path) -> None:
    w = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(10):
        w.write(np.full((64, 64, 3), 20 + 20 * i, np.uint8))
    w.release()


def test_background_video_loops(tmp_path: Path) -> None:
    p = tmp_path / "bg.mp4"
    _write_step_video(p)
    src = AvatarBackgroundSource(AvatarBackground("video", path=str(p)), 64, 64)
    lv = [float(src.frame_at(t).mean()) for t in (0.05, 0.55, 0.95, 1.05, 2.55)]  # type: ignore[union-attr]
    src.close()
    assert lv[0] < lv[1] < lv[2]
    assert abs(lv[3] - lv[0]) < 6 and abs(lv[4] - lv[1]) < 6


@pytest.mark.parametrize("use_ffmpeg", [True, False])
@pytest.mark.parametrize("kind", ["color", "transparent"])
def test_recorder_writes_exact_length(
    avatar: SkinnedBlendAvatar, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_ffmpeg: bool, kind: str
) -> None:
    if not use_ffmpeg:
        monkeypatch.setattr(av_mod, "_ffmpeg_with", lambda _e: None)
    elif av_mod._ffmpeg_with("libx264") is None or av_mod._ffmpeg_with("prores_ks") is None:
        pytest.skip("ffmpeg not installed")
    t0 = time.perf_counter()
    rec = AvatarVideoRecorder(avatar, tmp_path / "clip", background=AvatarBackground(kind, (0, 255, 0)), width=320, height=240, fps=30, t0=t0)
    st = AvatarPoseStabilizer()
    for k in range(14):
        rec.push_pose(st.update(t0 + 0.05 + k * 0.07, _facing_camera(), VIS))
    rec.request_stop(t0 + 1.0)
    res = rec.wait(60.0)
    assert res is not None and res.error == "" and res.frames == 30
    if res.path.is_dir():
        frames = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in sorted(res.path.iterdir())]
        assert frames[0].shape == (240, 320, 4) and frames[0][:, :, 3].max() == 255
    else:
        cap, frames = cv2.VideoCapture(str(res.path)), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
    assert len(frames) == 30
    if kind == "color":
        for f in (frames[0], frames[-1]):
            assert np.abs(f[4, 4].astype(int) - (0, 255, 0)).max() < 25
            assert (np.abs(f.astype(int) - (0, 255, 0)).max(axis=2) > 60).sum() > 800  # avatar present from frame 0


def test_recorder_reports_encoder_failure(avatar: SkinnedBlendAvatar, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        path, codec = tmp_path / "x.mp4", "none"

        def write(self, _f: np.ndarray) -> None:
            raise OSError("disk full")

        def close(self) -> None:
            pass

    monkeypatch.setattr(av_mod, "_open_writer", lambda *a, **k: Broken())
    rec = AvatarVideoRecorder(avatar, tmp_path / "clip", background=AvatarBackground(), width=64, height=64)
    rec.request_stop(rec.t0 + 0.2)
    res = rec.wait(20.0)
    assert res is not None and "disk full" in res.error


def test_find_default_local_avatar(tmp_path: Path) -> None:
    assert ba.find_default_local_avatar(tmp_path) is None
    d = tmp_path / "assets" / "local_avatars" / "a"
    d.mkdir(parents=True)
    glb = _write_synthetic_glb(d / "z.glb")
    (d / "a.blend").write_bytes(b"BLENDER")
    assert ba.find_default_local_avatar(tmp_path) == glb


@pytest.mark.parametrize("name,bone", [
    ("forearm_stretch.l", 7), ("forearm_twist.r", 10), ("lowerarm_twist_01_l", 7), ("mixamorig:LeftForeArm", 7),
    ("arm_stretch.l", 6), ("upperarm_r", 9), ("hand.r", 11), ("ball_r", 15), ("ball_l", 13), ("toes_01.l", 13),
    ("ear.l", 3), ("c_ear_01.r", 3), ("hair_l", 3), ("head.x", 3), ("shoulder.r", 5), ("thigh_twist.l", 12), ("root.x", 0),
    ("J_Bip_L_LowerArm", 7), ("J_Bip_R_UpperLeg", 14), ("左ひじ", 7),
])
def test_rig_names_map_to_the_right_limb(name: str, bone: int) -> None:
    from kononect.blend_avatar import _map_vgroup_to_lbs_bone

    assert _map_vgroup_to_lbs_bone(name) == bone


def test_limbs_do_not_spin_when_they_pass_the_chest_direction(avatar: SkinnedBlendAvatar) -> None:
    """An arm sweeping through "straight forward" moves the mesh smoothly: no sudden twist about its own axis."""
    j = _standing_joints_20()
    fwd = np.array([0.0, 0.0, -1.0], np.float32)
    last = None
    for a in np.linspace(-0.3, 0.3, 61):
        q = j.copy()
        d = fwd * math.cos(a) + np.array([math.sin(a) * 0.6, math.sin(a) * 0.8, 0.0], np.float32)
        for s, e, w in ((5, 7, 9), (6, 8, 10)):
            q[e], q[w] = q[s] + 0.28 * d, q[s] + 0.53 * d
        v = avatar.skin_to_skeleton(q, height_m=1.7)
        if last is not None:
            assert np.linalg.norm(v - last, axis=1).max() < 0.04       # the hand itself moves about 1 cm per step
        last = v


def test_a_shin_turns_about_the_knee_not_about_the_calf() -> None:
    from kononect.blend_avatar import _place_pivots

    head = np.zeros((16, 3), np.float32)
    found: list[list[np.ndarray]] = [[] for _ in range(16)]
    found[0] = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.95, 0.0])]                             # root on the floor, pelvis
    found[12], found[13] = [np.array([-0.1, 0.9, 0.0])], [np.array([-0.1, 0.08, 0.0]), np.array([-0.1, 0.48, 0.0])]   # foot, knee
    found[7], found[8] = [np.array([-0.4, 1.2, 0.0])], [np.array([-0.75, 1.2, 0.0]), np.array([-0.65, 1.2, 0.0])]     # finger, wrist
    _place_pivots(head, found)
    assert np.allclose(head[0], (0.0, 0.95, 0.0)) and np.allclose(head[13], (-0.1, 0.48, 0.0)) and np.allclose(head[8], (-0.65, 1.2, 0.0))
