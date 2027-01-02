"""One probabilistic model of the moving body (`kononect.multikonnect.body_filter`).

Solving each joint by itself and then filtering, checking and repairing it needs a decision at every step: is this
joint visible, is that detection good enough, which correction wins. Each decision can flip from one frame to the next,
and every flip is a jump. Here there are no such decisions. The state is the position and velocity of all 17 joints
with their joint covariance, and one iterated Kalman update per frame weighs everything that is known at once:

  - every 2D detection of every camera. A pose network answers even when it sees nothing: a leg outside the picture gets
    a guess inside it. So each detection is either about right or junk. Its confidence tells how likely it is right
    (`_GOOD_A`, `_GOOD_B`, measured on a recording), and how well it fits the rest of the body settles the matter.
    Treating guesses as merely imprecise instead lets three cameras that do not see an ankle outvote the one that does.
  - depth readings at the detected joints. Networks also place joints that the person's own body covers; the reading then belongs to what is in
    front. How likely that is follows from joint and confidence, and covered joints lie at a typical distance behind it (`_CLEAR_A`, `_COVER`),
  - bone lengths, the roughly rigid torso, the direction knees bend in, and the floor.

Bones couple the joints, so what is seen of a limb also places the rest of it. A joint that nobody sees moves the way
inverse kinematics predicts from the seen ones: feet stay planted on the floor and step when the body moves off them,
knees bend as the hip height demands, arms come down. That prediction fades in and out with the detections' own
evidence, so there is no moment at which one takes over from the other. Outliers are handled by Student-t weights instead of rejection.

What makes quick movements arrive (a fixed amount of smoothing either trembles at rest or swallows a dance step):

  - Every part of the body has an effort: calm, quick or explosive. Each picture tells how likely each of them is, and the model is as
    stiff or as agile as that (`_weigh_effort`).
  - While the person moves, new errors of detections are taken for smaller than they are, since being late costs more; at rest for larger.
  - A detection's error is mostly an offset that stays for a while; only 5-10 mm are new in every picture. So detections are used twice:
    as weak evidence of where a joint is, and as strong evidence of how it moved (offset per camera and joint taken off). The two have
    uncertainties of their own, `Ppp` for the movement and `Pplace` for the place. With a single one, strong evidence of movement makes the
    model believe that it also knows the place, and it stops correcting it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import sys

import numpy as np

from .time_offsets import LIMIT_S, TimeOffsets

try:
    from numba import njit
except ImportError as _exc:  # pragma: no cover
    print(f"[Kononect] WARNING: Numba is not usable ({_exc}). Tracking runs about 400 times slower without it.", file=sys.stderr, flush=True)

    def njit(*a, **k):  # type: ignore[misc]
        return a[0] if a and callable(a[0]) else (lambda f: f)

N = 17
_PATH_S = 0.05                                               # s of the real path that late pictures are compared with
_REAL = 0.15                                                 # m/s; slower is mostly noise
_TRAIL, _BRISK = 0.010, 0.7                                  # s the estimate trails fast joints, measured on a recording; m/s
D = 3 * N
_JOINTS = np.arange(N)

# Typical error of a detection in meters at the joint, for confidence 0 and 1; log-linear in between
_SIGMA_LO = np.array([0.12] * 5 + [0.15] * 2 + [0.26] * 2 + [0.40] * 2 + [0.24] * 2 + [0.42] * 2 + [0.50] * 2)
_SIGMA_HI = np.array([0.03] * 5 + [0.045] * 2 + [0.032] * 2 + [0.026] * 2 + [0.045] * 2 + [0.035] * 2 + [0.038] * 2)
# How strongly each joint accelerates in everyday movement, m/s^2
_ACCEL = np.array([4.0] * 5 + [3.5] * 2 + [7.0] * 2 + [12.0] * 2 + [3.0] * 2 + [6.0] * 2 + [9.0] * 2)
# Joints rarely accelerate alone. Movements of the whole body, and of a whole arm or leg, reach all their joints together,
# so that many weak detections confirm a real movement at once, while the error of a single one does not look like it.
_ACCEL_BODY = 9.0
_ACCEL_LIMB = 6.0
_LIMBS = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16))
_ACCEL_TAU = 0.10          # s for which an acceleration persists
_VEL_TAU = 0.50            # s after which an unobserved movement dies out
_ERROR_TAU = 0.19          # s for which a detection error persists: consecutive frames are not independent evidence
_NU = 2.0                  # Student-t degrees of freedom
# Effort: how hard a part of the body accelerates, as multiples of the accelerations above
_EFFORT = np.array([0.1, 0.8, 3.0])        # calm, quick, explosive
_OFTEN = np.array([0.95, 0.04, 0.01])      # how common they are
_LIVELY = np.array([0.05, 0.35, 0.60])     # the same while the person is moving: who dances is quick everywhere, small gestures included
_LIVELY_TAU = 0.5          # s for which that lasts
_MOVING = 0.5              # m/s at which a part counts as moving by half
_LIVELY_SURE = 2.0         # exponent: only for parts that a camera really sees
_EFFORT_TAU = 0.15         # s for which a part keeps its effort
_EFFORT_SPAN = 0.035       # s over which a movement must have gone on to be told from noise, however often pictures come
_EFFORT_TRUST = 0.5        # share of a picture's likelihood that counts: its detections share errors
_EFFORT_SURE = 2.0         # exponent: a guess that jumps about is no effort
_PART = np.array([0] * 7 + [1, 2, 1, 2] + [0, 0] + [3, 4, 3, 4])      # head and torso, arms, legs
_SWING = np.array([0.0] * 7 + [0.5, 0.5, 1.0, 1.0] + [0.0, 0.0] + [0.5, 0.5, 1.0, 1.0])      # share in the movement of the whole limb
CALM = float(_EFFORT[0])
_OUT_OF_SIGHT, _FORGET_TAU = 0.15, 0.5     # s without any detection after which joints count as unseen, and how fast
# Movement seen by one camera: a detection with its offset taken off
_NEW = 0.007 * np.array([1.0] * 11 + [1.1] * 2 + [1.3] * 2 + [1.6] * 2)      # m of error that is new in every picture, across the line of sight
_NEW_DEPTH = 0.020         # m, along it
_NEW_DOUBT = 1.15          # how many times more of it there may be when telling movement from noise
_NEW_REPEATS = 2.5         # the rest of what neighbouring pictures have in common
_CAREFUL = 2.0             # how many times more new error is assumed while the person rests: then trembling shows, and nothing is lost
_NEW_SURE = 1.0            # exponent: guesses do not show movement
_OFFSET_TAU = 0.3          # s over which an offset is learned
_OFFSET_KNOWN = 0.10       # share of that after which it is half trusted
_OFFSET_FADE = 0.5         # s in which an offset is forgotten, towards what the camera says
_DRIFT = 0.10              # m by which the place of a joint may be wrong anew after a second
_DRIFT_BODY = 0.3          # share of its variance that the whole body has in common
# A detection is either about right or junk, and confidence tells how likely it is right: logit = _GOOD_A + _GOOD_B * conf
_GOOD_A = np.array([-6.3] * 5 + [-6.6] * 6 + [-3.0] * 2 + [-3.1] * 4)
_GOOD_B = np.array([9.5] * 5 + [9.7] * 6 + [6.0] * 2 + [6.2] * 4)
_JUNK = 0.35               # m by which junk misses
# Chance that nothing is in front of a joint that a camera detects rightly, so that depth there is the depth of the joint: logit = _CLEAR_A + _CLEAR_B * conf.
# Networks also place joints that are covered, with less confidence, and then the depth there is that of the arm or the chest in front.
_CLEAR_A = np.array([-2.5] * 5 + [-5.2] * 2 + [-7.0] * 2 + [-4.0] * 2 + [-3.3] * 2 + [-2.6] * 2 + [-2.6] * 2)
_CLEAR_B = np.array([5.5] * 5 + [8.2] * 2 + [9.9] * 2 + [6.6] * 2 + [7.0] * 2 + [5.0] * 2 + [5.0] * 2)
# What covers a joint is mostly the person's own body, so covered joints lie at a typical distance behind it, in m, give or take
_COVER = np.array([0.15] * 5 + [0.17] * 2 + [0.32] * 2 + [0.37] * 2 + [0.16] * 2 + [0.28] * 2 + [0.27] * 2)
_COVER_SD = np.array([0.08] * 5 + [0.05] * 2 + [0.09] * 2 + [0.10] * 2 + [0.08] * 2 + [0.14] * 2 + [0.13] * 2)
_ROOM = 1.5                 # m over which depth readings at wrong places spread
_SIGMA_RISE = 1.0          # how much wider right ones scatter at confidence 0, relative to confidence 1

# Distance from the skin to the joint inside, in meters; adapts to the person and the clothing
_SKIN = np.array([0.055, 0.035, 0.035, 0.045, 0.045, 0.065, 0.065, 0.035, 0.035, 0.022, 0.022, 0.08, 0.08, 0.045, 0.045, 0.04, 0.04])

# a, b, length in units of body height, relative flex.  Limbs are stiff; torso and head links flex.
_LINKS = (
    (5, 7, 0.165, 0.03), (6, 8, 0.165, 0.03), (7, 9, 0.148, 0.03), (8, 10, 0.148, 0.03),
    (11, 13, 0.245, 0.03), (12, 14, 0.245, 0.03), (13, 15, 0.235, 0.03), (14, 16, 0.235, 0.03),
    (5, 6, 0.205, 0.18), (11, 12, 0.125, 0.18), (5, 11, 0.285, 0.12), (6, 12, 0.285, 0.12),
    (5, 12, 0.330, 0.12), (6, 11, 0.330, 0.12),
    (0, 5, 0.170, 0.30), (0, 6, 0.170, 0.30), (3, 5, 0.150, 0.30), (4, 6, 0.150, 0.30),
    (0, 1, 0.026, 0.37), (0, 2, 0.026, 0.37), (1, 2, 0.038, 0.37), (3, 4, 0.088, 0.30), (1, 3, 0.058, 0.37), (2, 4, 0.058, 0.37),
)
_LA = np.array([l[0] for l in _LINKS])
_LB = np.array([l[1] for l in _LINKS])
_TWIN = np.array([1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 11, 10, 13, 12])      # the same link on the other side of the body
_LLEN = np.array([l[2] for l in _LINKS])
_LTOL = np.array([l[3] for l in _LINKS])
_LINK_OF_CHILD = {7: 0, 8: 1, 9: 2, 10: 3, 13: 4, 14: 5, 15: 6, 16: 7}

# Relaxed posture: child, parent, direction (left, up, forward) as a fraction of the link's length
_REST = (
    (7, 5, 0.12, -0.97, 0.0), (8, 6, -0.12, -0.97, 0.0), (9, 7, 0.0, -0.85, 0.45), (10, 8, 0.0, -0.85, 0.45),
    (13, 11, 0.05, -0.99, 0.08), (14, 12, -0.05, -0.99, 0.08), (15, 13, 0.0, -0.99, -0.06), (16, 14, 0.0, -0.99, -0.06),
)
_RC = np.array([r[0] for r in _REST])
_RP = np.array([r[1] for r in _REST])
_RD = np.array([r[2:] for r in _REST], dtype=np.float64)
_RL = np.array([_LINK_OF_CHILD[r[0]] for r in _REST])
_IK_TAU_LEG = 0.12         # s in which an unseen limb approaches the pose inverse kinematics gives it
_IK_TAU_ARM = 0.40
_IK_CALM = 0.95            # share of its own acceleration that a limb loses while it only follows inverse kinematics
# A joint that turns out to have been somewhere else is shown gliding there. Real movements hardly ever surprise by this much.
_GLIDE_FROM = 0.06         # m of correction in one update that is shown at once
GLIDE_TAU = 0.08           # s in which the rest follows
_BALANCE = 0.55            # position of the center of mass between hips (0) and shoulders (1)
_STANCE = 0.10             # m a planted foot may stand away from the point below its hip before it steps


def detection_sigma(joint: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Expected detection error in meters."""
    c = np.clip(conf, 0.0, 1.0)
    return _SIGMA_LO[joint] * (_SIGMA_HI[joint] / _SIGMA_LO[joint]) ** c


def likely_right(conf: np.ndarray) -> np.ndarray:
    """Probability, per joint, that a detection is about right and not a guess."""
    return 1.0 / (1.0 + np.exp(-(_GOOD_A + _GOOD_B * np.clip(conf, 0.0, 1.0))))


@dataclass
class BodyView:
    """One camera's view of the person."""

    R: np.ndarray            # world -> camera (OpenCV) rotation, (3, 3)
    t: np.ndarray            # (3,)
    f: float
    xyn: np.ndarray          # (17, 2) detections as undistorted, normalized image coordinates
    conf: np.ndarray         # (17,)
    depth: np.ndarray        # (17,) distance of the skin or clothing at each detection along the optical axis, NaN = none
    weight: float = 1.0
    lag: float = 0.0         # s by which this picture is older than the time passed to `update`
    depth_lag: float = 0.0   # s by which the depth picture is older than this picture; negative if it is newer
    roll: np.ndarray | None = None        # (17,) s by which the picture row of each joint was taken after the picture's middle
    depth_roll: np.ndarray | None = None  # the same for the row of the depth picture
    name: str = ""           # which camera; with a name, its delay is learned from motion


@njit(cache=True)
def _add_point(L, b, j, w3, r3):
    """Add information w3 (3x3) with residual vector r3 = w3 @ (measured - x) for joint j."""
    for a in range(3):
        b[3 * j + a] += r3[a]
        for c in range(3):
            L[3 * j + a, 3 * j + c] += w3[a, c]


@njit(cache=True)
def _linearize(x, off, R, t, xy, conf, dep, vw, sig, swap, ka, kb, klen, ksig,
               up, floor_d, has_floor, fwd, corr, nu, pg, var, junk, offset, known, blur):
    """Equations of everything that is known, around the pose `x`. `offset` and `known`: see `_learn_offsets`; `known` 0 = place only.
    `blur`: m^2 by which the movement since each detection is uncertain."""
    n = x.shape[0]
    L = np.zeros((3 * n, 3 * n))
    b = np.zeros(3 * n)
    seen = np.zeros(n)                              # information from detections alone
    mirror = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
    W = np.empty((3, 3))
    r3 = np.empty(3)
    for c in range(R.shape[0]):
        for k in range(n):
            if conf[c, k] <= 0.0:
                continue
            for h in range(2):                       # detection k belongs to joint k, or to its mirror image
                p = swap[c, k] if h == 1 else 1.0 - swap[c, k]
                if p < 0.02:
                    continue
                j = mirror[k] if h == 1 else k
                q = R[c] @ (x[j] + off[c, j]) + t[c]
                z = q[2] if q[2] > 0.35 else 0.35
                iz = 1.0 / z
                ex = xy[c, k, 0] - q[0] * iz
                ey = xy[c, k, 1] - q[1] * iz
                s = sig[c, k]
                e2 = (ex * ex + ey * ey) * z * z
                v = s * s + var[j]                       # a joint that may be anywhere makes far detections plausible
                lg = pg[c, k] * (1.0 + e2 / (nu * v)) ** (-0.5 * (nu + 2.0)) / v
                bare = 1.0
                v = junk * junk + var[j]
                d = dep[c, k]
                if d == d:
                    # Depth at the spot is a second opinion. About right: it shows the joint, or now and then something in front.
                    # Junk: anything within a room's range. A view blocked by furniture gives itself away like this.
                    sz2 = 0.045 * 0.045 + 1.4 * s * s + var[j]
                    clear = 1.0 / (1.0 + math.exp(-_CLEAR_A[k] - _CLEAR_B[k] * min(conf[c, k], 1.0)))
                    bare = clear * 0.37 / math.sqrt(sz2) * (1.0 + (d - q[2]) ** 2 / (nu * sz2)) ** (-0.5 * (nu + 1.0))
                    su2 = sz2 + _COVER_SD[k] ** 2
                    under = (1.0 - clear) * 0.37 / math.sqrt(su2) * (1.0 + (d + _COVER[k] - q[2]) ** 2 / (nu * su2)) ** (-0.5 * (nu + 1.0))
                    lg *= (bare + under) * _ROOM
                    bare /= bare + under + 1e-12                 # chance that the depth is that of the joint and not of what covers it
                # Against the joint's own uncertainty, too: who has just leapt off is not where the model expects it, and no outlier
                good = lg / (lg + (1.0 - pg[c, k]) * math.exp(-0.5 * e2 / v) / v + 1e-12)
                w = good * p * vw[c] * (nu + 2.0) / (nu + e2 / (s * s + var[j])) / (s * s * corr)
                # That a guess agrees with the model does not mean that anybody saw the joint
                fits = (nu + e2 / (s * s + var[j])) / (nu + e2 / (s * s))      # what counts as seen is judged against the pose itself
                seen[j] += w * corr * fits * min(1.0, pg[c, k] / max(good, 1e-9))
                # Rows of the Jacobian in meters: across the line of sight
                ax = R[c, 0] - q[0] * iz * R[c, 2]
                ay = R[c, 1] - q[1] * iz * R[c, 2]
                # The same detection as evidence of movement
                move = known[c, k] / (known[c, k] + _OFFSET_KNOWN) * good * p * vw[c] * pg[c, k] ** _NEW_SURE if h == 0 else 0.0
                new = (_NEW[k] * s / _SIGMA_HI[k]) ** 2 + blur[c, k]
                mx, my = ex * z - offset[c, k, 0], ey * z - offset[c, k, 1]
                wm = move * (nu + 2.0) / (nu + (mx * mx + my * my) / (new + var[j])) / (new * _NEW_REPEATS)
                for a in range(3):
                    r3[a] = ax[a] * (w * z * ex + wm * mx) + ay[a] * (w * z * ey + wm * my)
                w += wm
                for a in range(3):
                    for e in range(3):
                        W[a, e] = w * (ax[a] * ax[e] + ay[a] * ay[e])
                _add_point(L, b, j, W, r3)
                if d == d:
                    # A depth reading is only as well placed as the detection it was taken at
                    sd = math.sqrt(0.045 * 0.045 + 1.4 * s * s)
                    ez = d - q[2]
                    wz = bare * good * p * vw[c] * (nu + 1.0) / (nu + ez * ez / (sd * sd + var[j])) / (sd * sd * corr)
                    mz, new = ez - offset[c, k, 2], _NEW_DEPTH**2 + 1.4 * new
                    wm = bare * move * (nu + 1.0) / (nu + mz * mz / (new + var[j])) / (new * _NEW_REPEATS)
                    rz = wz * ez + wm * mz
                    wz += wm
                    # Or it is behind what was measured
                    sd2 = sd * sd + _COVER_SD[k] ** 2
                    ez += _COVER[k]
                    wm = (1.0 - bare) * good * p * vw[c] * (nu + 1.0) / (nu + ez * ez / (sd2 + var[j])) / (sd2 * corr)
                    rz += wm * ez
                    wz += wm
                    for a in range(3):
                        r3[a] = R[c, 2, a] * rz
                        for e in range(3):
                            W[a, e] = wz * R[c, 2, a] * R[c, 2, e]
                    _add_point(L, b, j, W, r3)
    for i in range(ka.shape[0]):
        a, e = ka[i], kb[i]
        d = x[e] - x[a]
        ln = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-9
        u = d / ln
        w = 1.0 / (ksig[i] * ksig[i] * corr)           # the same bone in every frame is no new information either
        g = w * (klen[i] - ln)
        for p1 in range(3):
            b[3 * e + p1] += g * u[p1]
            b[3 * a + p1] -= g * u[p1]
            for p2 in range(3):
                v = w * u[p1] * u[p2]
                L[3 * e + p1, 3 * e + p2] += v
                L[3 * a + p1, 3 * a + p2] += v
                L[3 * e + p1, 3 * a + p2] -= v
                L[3 * a + p1, 3 * e + p2] -= v
    # Knees bend forward
    for s in range(2):
        hp, kn, an = 11 + s, 13 + s, 15 + s
        m = 0.0
        for a in range(3):
            m += (x[kn, a] - 0.5 * (x[hp, a] + x[an, a])) * fwd[a]
        if m < 0.0:
            w = 1.0 / (0.05 * 0.05 * corr)
            for ja, ca in ((kn, 1.0), (hp, -0.5), (an, -0.5)):
                for p1 in range(3):
                    b[3 * ja + p1] -= w * m * ca * fwd[p1]
                    for jb, cb in ((kn, 1.0), (hp, -0.5), (an, -0.5)):
                        for p2 in range(3):
                            L[3 * ja + p1, 3 * jb + p2] += w * ca * cb * fwd[p1] * fwd[p2]
    if has_floor:
        for j in range(15, 17):
            h = x[j, 0] * up[0] + x[j, 1] * up[1] + x[j, 2] * up[2] - floor_d - 0.08
            if h >= 0.0:
                continue
            w = 1.0 / (0.02 * 0.02 * corr)                # below the floor is impossible
            for p1 in range(3):
                b[3 * j + p1] -= w * h * up[p1]
                for p2 in range(3):
                    L[3 * j + p1, 3 * j + p2] += w * up[p1] * up[p2]
    return L, b, seen


_FAST = {"reassoc", "contract", "arcp", "nsz", "afn"}       # not "nnan": NaN means "no depth here"


@njit(cache=True, fastmath=_FAST)
def _cholesky(A):
    """Lower factor of a symmetric matrix, in place."""
    n = A.shape[0]
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= A[i, k] * A[j, k]
            if i == j:
                A[i, i] = math.sqrt(max(s, 1e-18))
            else:
                A[i, j] = s / A[j, j]
        for j in range(i + 1, n):
            A[i, j] = 0.0


@njit(cache=True, fastmath=_FAST)
def _information(C, L, A):
    """Lower factor of `I + C' L C`, where `C C'` is the predicted covariance. `L` consists of 3x3 blocks, most of them empty."""
    n = C.shape[0]
    LC = np.zeros((n, n))
    for bi in range(0, n, 3):
        for bj in range(0, n, 3):
            if L[bi, bj] == 0.0 and L[bi + 1, bj + 1] == 0.0 and L[bi + 2, bj + 2] == 0.0:
                continue                                          # blocks are sums of w u u', so an empty diagonal is an empty block
            for a in range(3):
                for b in range(3):
                    f = L[bi + a, bj + b]
                    for q in range(bj + b + 1):
                        LC[bi + a, q] += f * C[bj + b, q]
    A[:] = 0.0
    for k in range(n):
        for i in range(k + 1):
            f = C[k, i]
            for j in range(i + 1):
                A[i, j] += f * LC[k, j]
    for i in range(n):
        A[i, i] += 1.0
    _cholesky(A)


@njit(cache=True, fastmath=_FAST)
def _step(C, A, b, r):
    """`(S^-1 + L)^-1 (b + S^-1 r)` with `S = C C'`, without inverting S."""
    n = C.shape[0]
    y, d = np.zeros(n), np.empty(n)
    for i in range(n):                                            # C^-1 r
        s = r[i]
        for k in range(i):
            s -= C[i, k] * y[k]
        y[i] = s / C[i, i]
    for k in range(n):                                            # + C' b
        for i in range(k + 1):
            y[i] += C[k, i] * b[k]
    for i in range(n):
        s = y[i]
        for k in range(i):
            s -= A[i, k] * y[k]
        y[i] = s / A[i, i]
    for i in range(n - 1, -1, -1):
        y[i] /= A[i, i]
        for k in range(i):
            y[k] -= A[i, k] * y[i]
    for i in range(n):
        s = 0.0
        for k in range(i + 1):
            s += C[i, k] * y[k]
        d[i] = s
    return d


@njit(cache=True, fastmath=_FAST)
def _shrink(C, A, P):
    """Covariance after an update, into `P`."""
    n = C.shape[0]
    V = np.zeros((n, n))                                          # A^-1 C'; the new covariance is V' V
    for i in range(n):
        for q in range(i, n):
            V[i, q] = C[q, i]
        for k in range(i):
            f = A[i, k]
            for q in range(n):
                V[i, q] -= f * V[k, q]
        f = 1.0 / A[i, i]
        for q in range(n):
            V[i, q] *= f
    P[:] = 0.0
    for k in range(n):
        for i in range(n):
            f = V[k, i]
            for j in range(i + 1):
                P[i, j] += f * V[k, j]
    for i in range(n):
        for j in range(i):
            P[j, i] = P[i, j]


@njit(cache=True, fastmath=_FAST)
def _posterior(C, A, L, b, v, Ppp, Pvp, Pvv):
    """New covariance and the matching velocity, in place."""
    n = C.shape[0]
    _shrink(C, A, Ppp)
    # G = Pvp L, H = G Ppp: everything else follows from these two
    G, H = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for bk in range(0, n, 3):
            for bj in range(0, n, 3):
                if L[bk, bj] == 0.0 and L[bk + 1, bj + 1] == 0.0 and L[bk + 2, bj + 2] == 0.0:
                    continue
                for a in range(3):
                    f = Pvp[i, bk + a]
                    G[i, bj] += f * L[bk + a, bj]
                    G[i, bj + 1] += f * L[bk + a, bj + 1]
                    G[i, bj + 2] += f * L[bk + a, bj + 2]
        for k in range(n):
            f = G[i, k]
            for j in range(n):
                H[i, j] += f * Ppp[k, j]
    for i in range(n):                                            # v += Pvp (b - L Ppp b)
        s = 0.0
        for j in range(n):
            s += (Pvp[i, j] - H[i, j]) * b[j]
        v[i // 3, i % 3] += s
    HL = np.zeros((n, n))
    for i in range(n):
        for bk in range(0, n, 3):
            for bj in range(0, n, 3):
                if L[bk, bj] == 0.0 and L[bk + 1, bj + 1] == 0.0 and L[bk + 2, bj + 2] == 0.0:
                    continue
                for a in range(3):
                    f = H[i, bk + a]
                    HL[i, bj] += f * L[bk + a, bj]
                    HL[i, bj + 1] += f * L[bk + a, bj + 1]
                    HL[i, bj + 2] += f * L[bk + a, bj + 2]
    for i in range(n):
        for j in range(i + 1):
            s = 0.0
            for k in range(n):
                s += (G[i, k] - HL[i, k]) * Pvp[j, k]
            Pvv[i, j] -= s
            Pvv[j, i] = Pvv[i, j]
    for i in range(n):
        for j in range(n):
            Pvp[i, j] -= H[i, j]


@njit(cache=True, fastmath=_FAST)
def _body_axes(x, up):
    """Horizontal unit vectors to the person's left and to the front."""
    l0 = (x[5, 0] - x[6, 0]) + (x[11, 0] - x[12, 0])
    l1 = (x[5, 1] - x[6, 1]) + (x[11, 1] - x[12, 1])
    l2 = (x[5, 2] - x[6, 2]) + (x[11, 2] - x[12, 2])
    h = l0 * up[0] + l1 * up[1] + l2 * up[2]
    l0, l1, l2 = l0 - h * up[0], l1 - h * up[1], l2 - h * up[2]
    n = math.sqrt(l0 * l0 + l1 * l1 + l2 * l2)
    left = np.array([l0 / n, l1 / n, l2 / n]) if n > 0.05 else np.array([1.0, 0.0, 0.0])
    return left, np.array([up[1] * left[2] - up[2] * left[1], up[2] * left[0] - up[0] * left[2], up[0] * left[1] - up[1] * left[0]])


@njit(cache=True, fastmath=_FAST)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, fastmath=_FAST)
def _ik_pose(x, up, ln, floor_d, has_floor):
    """Where elbows, wrists, knees and ankles would be if only the torso and the floor were known."""
    left, fwd = _body_axes(x, up)
    out = x.copy()
    for i in range(2):
        side = 1.0 - 2.0 * i
        for a in range(3):
            out[7 + i, a] = x[5 + i, a] + ln[i] * (0.12 * side * left[a] - 0.99 * up[a])
            out[9 + i, a] = out[7 + i, a] + ln[2 + i] * (0.45 * fwd[a] - 0.89 * up[a])
    # Feet stand below the center of mass, not below the hips: who leans forward pushes the hips back
    lean = _BALANCE * 0.5 * (x[5] + x[6] - x[11] - x[12])
    lean = lean - _dot(lean, up) * up
    for i in range(2):
        side = 1.0 - 2.0 * i
        hip, l1, l2 = x[11 + i], ln[4 + i], ln[6 + i]
        reach = 0.995 * (l1 + l2)
        below = hip + 0.03 * side * left + lean
        # The foot stays where it is, unless that is too far off balance
        flat = x[15 + i] - below
        flat = flat - _dot(flat, up) * up
        far = math.sqrt(_dot(flat, flat))
        if far > _STANCE:
            flat = flat * (_STANCE / far)
        foot = below + flat
        flat = foot - hip
        flat = flat - _dot(flat, up) * up
        drop = _dot(foot, up) - floor_d - 0.08 if has_floor else reach
        drop = min(max(drop, 0.25 * reach), math.sqrt(max(reach * reach - _dot(flat, flat), 0.0)))
        foot = foot - drop * up
        axis = foot - hip
        d = max(math.sqrt(_dot(axis, axis)), 1e-6)
        axis = axis / d
        along = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
        bend = fwd - _dot(fwd, axis) * axis
        bend = bend / max(math.sqrt(_dot(bend, bend)), 1e-6)
        out[15 + i] = foot
        out[13 + i] = hip + along * axis + math.sqrt(max(l1 * l1 - along * along, 0.0)) * bend
    return out


@njit(cache=True, fastmath=_FAST)
def _agitate(effort2, dt, acc, calm, Ppp, Pvp, Pvv):
    """Uncertainty from accelerations during `dt`, in place. `effort2`: squared multiple of the everyday ones, per part of the body."""
    n = acc.shape[0]
    for i in range(n):
        for j in range(n):
            q = effort2[0] * _ACCEL_BODY**2
            if _PART[i] and _PART[i] == _PART[j]:
                q += effort2[_PART[i]] * _ACCEL_LIMB**2 * _SWING[i] * _SWING[j] * calm[i] * calm[j]
            if i == j:
                q += effort2[_PART[i]] * acc[j] * acc[j]
            q *= 2.0 * _ACCEL_TAU
            for a in range(3):
                Ppp[3 * i + a, 3 * j + a] += q * dt**3 / 3.0 + (1e-8 if i == j else 0.0)
                Pvp[3 * i + a, 3 * j + a] += q * dt**2 / 2.0
                Pvv[3 * i + a, 3 * j + a] += q * dt


@njit(cache=True, fastmath=_FAST)
def _predict(dt, x, v, Ppp, Pvp, Pvv, unseen, up, floor_d, has_floor, links, effort):
    """Let the body move on for dt seconds, in place. `effort`: multiple of the everyday accelerations to allow for."""
    n = x.shape[0]
    acc, calm, damp = _ACCEL.copy(), np.ones(n), np.full(n, _VEL_TAU)
    for j in range(7, n):
        if 7 <= j < 11 or j >= 13:
            calm[j] = 1.0 - _IK_CALM * unseen[j] ** 2
            acc[j] *= calm[j]
    if has_floor:                          # a foot on the floor tends to stay there, as far as nobody sees otherwise
        for j in range(15, 17):
            h = max(_dot(x[j], up) - floor_d - 0.08, 0.0) / 0.06
            on = math.exp(-h * h) * math.exp(-_dot(v[j], v[j]) / 0.36) * unseen[j]
            acc[j] *= 1.0 - 0.75 * on
            damp[j] = _VEL_TAU * (1.0 - 0.75 * on)
    phi, g = np.empty(3 * n), np.empty(3 * n)
    for j in range(n):
        f = math.exp(-dt / damp[j])
        for a in range(3):
            phi[3 * j + a] = f
            g[3 * j + a] = damp[j] * (1.0 - f)
            x[j, a] += g[3 * j + a] * v[j, a]
            v[j, a] *= f
    m = 3 * n
    for i in range(m):
        for j in range(m):
            Ppp[i, j] += g[i] * Pvp[i, j] + g[j] * Pvp[j, i] + g[i] * Pvv[i, j] * g[j]
    for i in range(m):
        for j in range(m):
            Pvp[i, j] = phi[i] * (Pvp[i, j] + Pvv[i, j] * g[j])
            Pvv[i, j] *= phi[i] * phi[j]
    # Movements of the whole body and of whole limbs; the body carries an unseen limb along, but its own swing is unknown
    _agitate(np.full(5, effort * effort), dt, acc, calm, Ppp, Pvp, Pvv)
    # Unseen limb joints move towards the inverse kinematics pose, and their uncertainty with them
    goal = _ik_pose(x, up, links, floor_d, has_floor)
    for j in range(7, n):
        if j == 11 or j == 12:
            continue
        k = (1.0 - math.exp(-dt / (_IK_TAU_ARM if j < 11 else _IK_TAU_LEG))) * unseen[j] ** 2
        root = (5 if j < 11 else 11) + (j + 1) % 2
        for a in range(3):
            x[j, a] += k * (goal[j, a] - x[j, a])
            v[j, a] += k * (v[root, a] - v[j, a])
        for P in (Ppp, Pvp, Pvv):
            for a in range(3):
                for q in range(m):
                    P[3 * j + a, q] = (1.0 - k) * P[3 * j + a, q] + k * P[3 * root + a, q]
            for q in range(m):
                for a in range(3):
                    P[q, 3 * j + a] = (1.0 - k) * P[q, 3 * j + a] + k * P[q, 3 * root + a]


@njit(cache=True)
def _weigh_effort(x, off, R, t, xy, conf, dep, vw, sig, pg, swap, var, offset, blur, dt, had, often, odds):
    """Probability of every level of `_EFFORT` for each part of the body, `(5, 3)`, in place: how well it explains how far the detections are
    from where the model expected them. `had`: the effort that `var` already allows for. `often`: how common the levels are at the moment, per part."""
    n, m = x.shape[0], _EFFORT.shape[0]
    ll = np.zeros((5, m))
    for c in range(R.shape[0]):
        for k in range(n):
            if conf[c, k] <= 0.0 or swap[c, k] > 0.3:
                continue
            q = R[c] @ (x[k] + off[c, k]) + t[c]
            z = max(q[2], 0.35)
            ex = xy[c, k, 0] * z - q[0] - offset[c, k, 0]
            ey = xy[c, k, 1] * z - q[1] - offset[c, k, 1]
            e2 = ex * ex + ey * ey
            ez = dep[c, k] - q[2] - offset[c, k, 2]
            a2 = _ACCEL[k] ** 2 + (_ACCEL_LIMB**2 if _PART[k] else _ACCEL_BODY**2)
            new = (_NEW_DOUBT * _NEW[k] * sig[c, k] / _SIGMA_HI[k]) ** 2 + blur[c, k]
            for i in range(m):
                may = var[k] + a2 * max(_EFFORT[i] ** 2 - had * had, 0.0) * 2.0 * _ACCEL_TAU * max(dt, _EFFORT_SPAN) ** 3 / 3.0
                v = new + may
                u = _JUNK**2 + v
                good, junk = pg[c, k] * math.exp(-0.5 * e2 / v) / v, (1.0 - pg[c, k]) * math.exp(-0.5 * e2 / u) / u
                if ez == ez:                                      # towards the camera or away from it; only depth shows that
                    v = (_NEW_DOUBT * _NEW_DEPTH) ** 2 + 1.4 * new + may
                    clear = 1.0 / (1.0 + math.exp(-_CLEAR_A[k] - _CLEAR_B[k] * min(conf[c, k], 1.0)))
                    good *= clear * 0.4 * math.exp(-0.5 * ez * ez / v) / math.sqrt(v) * _ROOM + 1.0 - clear
                ll[_PART[k], i] += _EFFORT_TRUST * vw[c] * pg[c, k] ** _EFFORT_SURE * math.log(good + junk + 1e-9)
    keep = math.exp(-dt / _EFFORT_TAU)
    for g in range(5):
        top, tot = ll[g].max(), 0.0
        for i in range(m):
            odds[g, i] = (keep * odds[g, i] + (1.0 - keep) * often[g, i]) * math.exp(ll[g, i] - top)
            tot += odds[g, i]
        odds[g] /= tot


@njit(cache=True)
def _learn_offsets(x, off, R, t, xy, conf, dep, pg, swap, dts, offset, known):
    """By how much every camera sees each joint beside the body model: right, down and behind it, in meters. In place. `known`: 0..1."""
    for c in range(R.shape[0]):
        f, fade = math.exp(-dts[c] / _OFFSET_TAU), math.exp(-dts[c] / _OFFSET_FADE)
        for k in range(x.shape[0]):
            known[c, k] *= f
            for a in range(3):
                offset[c, k, a] *= fade
            if conf[c, k] <= 0.0 or swap[c, k] > 0.3:
                continue
            q = R[c] @ (x[k] + off[c, k]) + t[c]
            z = max(q[2], 0.35)
            ex, ey = xy[c, k, 0] * z - q[0] - offset[c, k, 0], xy[c, k, 1] * z - q[1] - offset[c, k, 1]
            w = (1.0 - f) * pg[c, k] / (1.0 + (ex * ex + ey * ey) / 0.05**2)
            known[c, k] += w
            g = w / max(known[c, k], 0.02)
            offset[c, k, 0] += g * ex
            offset[c, k, 1] += g * ey
            ez = dep[c, k] - q[2] - offset[c, k, 2]
            if ez == ez:
                offset[c, k, 2] += g * ez / (1.0 + ez * ez / 0.05**2)


@njit(cache=True, fastmath=_FAST)
def _settle(x, P, offset, off, R, t, xy, conf, dep, vw, sig, pg, swap, links, link_info, up, floor_d, has_floor, corr, junk, dt):
    """Correct where the body is, as opposed to how it moved: shift it towards what the detections themselves say. In place.

    The cameras' offsets go along, so that the correction does not look like a movement in the next picture.
    """
    n = x.shape[0]
    m = 3 * n
    for i in range(n):
        for j in range(n):
            q = _DRIFT**2 * dt * (1.0 if i == j else _DRIFT_BODY)
            for a in range(3):
                P[3 * i + a, 3 * j + a] += q
    C = 0.5 * (P + P.T)
    var = np.empty(n)
    for j in range(n):
        var[j] = (C[3 * j, 3 * j] + C[3 * j + 1, 3 * j + 1] + C[3 * j + 2, 3 * j + 2]) / 3.0
    _cholesky(C)
    L, b, _ = _linearize(x, off, R, t, xy, conf, dep, vw, sig, swap, _LA, _LB, links, links * np.sqrt(1.0 / link_info + _LTOL**2), up, floor_d,
                         has_floor, _body_axes(x, up)[1], corr, _NU, pg, var, junk, offset, np.zeros(conf.shape), np.zeros(conf.shape))
    A = np.empty((m, m))
    _information(C, L, A)
    d = _step(C, A, b, np.zeros(m))
    _shrink(C, A, P)
    for c in range(R.shape[0]):
        for k in range(n):
            q = R[c] @ (x[k] + off[c, k]) + t[c]
            z = max(q[2], 0.35)
            u = R[c] @ d[3 * k:3 * k + 3]
            offset[c, k, 0] -= u[0] - q[0] / z * u[2]
            offset[c, k, 1] -= u[1] - q[1] / z * u[2]
            offset[c, k, 2] -= u[2]
    for k in range(n):
        for a in range(3):
            x[k, a] += d[3 * k + a]


@njit(cache=True, fastmath=_FAST)
def _update(x, v, Ppp, Pvp, Pvv, off, R, t, xy, conf, dep, vw, sig, pg, swap, links, link_info, up, floor_d, has_floor, corr, junk, iterations, offset, known, blur):
    """One iterated update. Returns the new joints and the information that detections gave about each."""
    n = x.shape[0]
    m = 3 * n
    link_sigma = links * np.sqrt(1.0 / link_info + _LTOL**2)
    C = 0.5 * (Ppp + Ppp.T)
    var = np.empty(n)
    for j in range(n):
        var[j] = (C[3 * j, 3 * j] + C[3 * j + 1, 3 * j + 1] + C[3 * j + 2, 3 * j + 2]) / 3.0
    _cholesky(C)
    A = np.empty((m, m))
    x0, y = x.copy(), x.copy()
    for _ in range(iterations):
        fwd = _body_axes(y, up)[1]
        L, b, seen = _linearize(y, off, R, t, xy, conf, dep, vw, sig, swap, _LA, _LB, links, link_sigma, up, floor_d, has_floor, fwd, corr, _NU, pg, var, junk, offset, known, blur)
        _information(C, L, A)
        d = _step(C, A, b, (x0 - y).ravel())
        b_last = b + L @ (y - x0).ravel()                         # gradient seen from the prediction
        big = np.abs(d).max()
        y = y + d.reshape(n, 3) * min(1.0, 0.35 / max(big, 1e-9))
        if big < 2e-3:
            break
    _posterior(C, A, L, b_last, v, Ppp, Pvp, Pvv)
    return y, seen


@njit(cache=True, fastmath=_FAST)
def _learn_links(x, seen, dt, links, info, height):
    """Adapt the body proportions to joints that detections place well. Both sides of the body share a length."""
    rate = dt / (dt + 2.0 * _ERROR_TAU)                           # neighbouring frames repeat the same errors
    for i in range(14):
        a, b, twin = _LA[i], _LB[i], _TWIN[i]
        var = 1.0 / max(seen[a], 1e-6) + 1.0 / max(seen[b], 1e-6)
        if var > 0.12**2:
            continue
        d = x[a] - x[b]
        ln = math.sqrt(_dot(d, d))
        if not 0.6 < ln / (_LLEN[i] * height) < 1.5:
            continue
        new = rate * links[i] ** 2 / (var + (_LTOL[i] * links[i]) ** 2)
        tot = info[i] + new
        ln = (links[i] * info[i] + ln * new) / tot
        info[i] = info[twin] = min(tot, 1.0 / 0.01**2)
        links[i] = links[twin] = ln


@njit(cache=True)
def _skin_error(R, t, xy, conf, dep, off, vw, swap):
    """How much deeper each joint lies than depth reading plus current skin thickness, averaged over left and right."""
    m, n = conf.shape
    out = np.zeros(n)
    A, b, ray, p = np.zeros((3, 3)), np.zeros(3), np.zeros(3), np.zeros(3)
    use = np.zeros(m, dtype=np.bool_)
    for j in range(5, n, 2):
        num = den = 0.0
        for s in range(j, j + 2):
            A[:] = 0.0
            b[:] = 0.0
            cnt = 0
            has_depth = False
            for c in range(m):
                use[c] = conf[c, s] >= 0.6 and vw[c] >= 0.45 and swap[c, s] < 0.2
                if not use[c]:
                    continue
                cnt += 1
                has_depth = has_depth or dep[c, s] == dep[c, s]
                ln = 0.0
                for a in range(3):
                    ray[a] = R[c, 0, a] * xy[c, s, 0] + R[c, 1, a] * xy[c, s, 1] + R[c, 2, a]
                    ln += ray[a] * ray[a]
                ln = math.sqrt(ln)
                for a in range(3):
                    ray[a] /= ln
                for a in range(3):
                    for e in range(3):
                        P = (1.0 if a == e else 0.0) - ray[a] * ray[e]
                        o = -(R[c, 0, e] * t[c, 0] + R[c, 1, e] * t[c, 1] + R[c, 2, e] * t[c, 2]) - off[c, s, e]
                        A[a, e] += P
                        b[a] += P * o
            if cnt < 2 or not has_depth:
                continue
            c00 = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]
            c01 = A[1, 2] * A[2, 0] - A[1, 0] * A[2, 2]
            c02 = A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]
            det = A[0, 0] * c00 + A[0, 1] * c01 + A[0, 2] * c02
            # Near 0 for parallel lines of sight; at least 1 for two at a right angle
            w = min(1.0, det / cnt)
            if w < 0.25:
                continue
            p[0] = (b[0] * c00 + b[1] * (A[0, 2] * A[2, 1] - A[0, 1] * A[2, 2]) + b[2] * (A[0, 1] * A[1, 2] - A[0, 2] * A[1, 1])) / det
            p[1] = (b[0] * c01 + b[1] * (A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]) + b[2] * (A[0, 2] * A[1, 0] - A[0, 0] * A[1, 2])) / det
            p[2] = (b[0] * c02 + b[1] * (A[0, 1] * A[2, 0] - A[0, 0] * A[2, 1]) + b[2] * (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])) / det
            for c in range(m):
                if use[c] and dep[c, s] == dep[c, s]:
                    r = R[c, 2, 0] * (p[0] + off[c, s, 0]) + R[c, 2, 1] * (p[1] + off[c, s, 1]) + R[c, 2, 2] * (p[2] + off[c, s, 2]) + t[c, 2] - dep[c, s]
                    if abs(r) < 0.15:
                        num += w * r
                        den += w
        if den > 0.0:
            out[j] = out[j + 1] = num / den
    return out


@njit(cache=True)
def _swap_odds(x, off, R, t, xy, conf, sig, vw, nu, prior_odds):
    """Probability, per camera, that its left/right labels are exchanged; arms, legs and head/torso separately.

    Also returns the log-likelihood ratio of all its labels for "the tracked body is mirrored" against "it is not".
    """
    pairs = np.array([[7, 8], [9, 10], [13, 14], [15, 16], [5, 6], [11, 12], [1, 2], [3, 4]])
    grp = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    out = np.zeros((R.shape[0], x.shape[0]))
    mirrored = np.zeros(R.shape[0])
    for c in range(R.shape[0]):
        ll = np.zeros(3)
        for i in range(pairs.shape[0]):
            for h in range(2):
                for s in range(2):
                    k = pairs[i, s]
                    j = pairs[i, 1 - s] if h == 1 else k
                    if conf[c, k] <= 0.0:
                        continue
                    q = R[c] @ (x[j] + off[c, j]) + t[c]
                    z = max(q[2], 0.35)
                    ex, ey = xy[c, k, 0] - q[0] / z, xy[c, k, 1] - q[1] / z
                    m2 = (ex * ex + ey * ey) * z * z / (sig[c, k] * sig[c, k])
                    v = -0.5 * (nu + 2.0) * math.log(1.0 + m2 / nu)
                    ll[grp[i]] += v if h == 1 else -v
        whole = ll[0] + ll[1] + ll[2]
        mirrored[c] = whole
        for i in range(pairs.shape[0]):
            # A model that mixes up the torso mixes up everything; a single limb can also be mixed up alone
            e = max(whole, ll[grp[i]]) - prior_odds if grp[i] < 2 else whole - prior_odds
            p = 1.0 / (1.0 + math.exp(-min(max(e, -30.0), 30.0)))
            out[c, pairs[i, 0]] = p
            out[c, pairs[i, 1]] = p
    return out, mirrored


class BodyFilter:
    """Tracks one person. Call `update` once per synchronized set of pictures."""

    def __init__(self, height_m: float = 1.68) -> None:
        self.height_m = float(height_m)
        self.ahead_s = 0.0                                        # s after `ts` at which `shown` will be seen: finding it takes time, too
        self.offsets = TimeOffsets()                              # belongs to the cameras, so it outlives the person
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.x = np.zeros((N, 3))
        self.v = np.zeros((N, 3))
        self.v_slow = np.zeros((N, 3))
        self._behind = np.zeros((N, 3))                           # shown minus estimated position
        self.Ppp = np.eye(D)
        self.Pvp = np.zeros((D, D))
        self.Pvv = np.eye(D)
        self.ts = self._t_start = -1e9
        self.lead = 0.0                                           # s that `x` is behind `ts`; `shown` makes up for it
        self.offsets.forget_motion()
        self._path: deque[list] = deque()                         # [time, joints] of the last moments
        self.links = _LLEN * self.height_m
        self.skin = _SKIN.copy()
        self._link_info = np.full(len(_LLEN), 1.0 / 0.12**2)      # 1 / relative variance: people differ from the average by about this
        self._fresh()
        self.up = np.array([0.0, 1.0, 0.0])
        self.floor_d: float | None = None                         # up @ point of the floor
        self.swap = np.zeros((0, N))
        self.evidence = np.zeros(N)                               # recent detection information per joint, 1/m^2
        self.mirror_logit = -4.0                                  # log odds that left and right of the state are exchanged

    def _fresh(self) -> None:
        self.Pplace = np.eye(D) * 0.05**2                         # uncertainty of where the body is, beside that of its movement
        self.effort = np.tile(_OFTEN, (5, 1))                     # probability of each level of effort, per part of the body
        self._sure = np.zeros(N)                                  # how surely any camera has seen each joint just now
        self.lively = 0.0                                         # how much the person is moving, 0..1
        self._allowed = 0.0                                       # s x squared effort that the model has been allowed since the last pictures
        self._updated = -1e9
        self._seen_beside: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}      # per camera: offset of every joint, how well known, when

    @property
    def shown(self) -> np.ndarray:
        """The joints now, for display: the estimate moved on by `lead`, without snapping to it when it corrects itself."""
        # Any filter trails a fast movement a little. Its speed is known, so this can be made up for; at rest, speed is only noise.
        s2 = (self.v * self.v).sum(axis=1, keepdims=True)
        return self.x + self.gliding + (self.lead + self.ahead_s + _TRAIL * s2 / (s2 + _BRISK**2)) * self.pace

    @property
    def pace(self) -> np.ndarray:
        """Speed with which `shown` goes on, m/s: that of the joints, but none where it is only noise."""
        s2 = (self.v * self.v).sum(axis=1, keepdims=True)
        return s2 / (s2 + _REAL**2) * self.v

    @property
    def gliding(self) -> np.ndarray:
        """Part of `shown` that is left of earlier corrections. It fades with `GLIDE_TAU`."""
        return self._behind * math.exp(-max(self.ahead_s, 0.0) / GLIDE_TAU)

    # ------------------------------------------------------------
    def set_floor(self, up: np.ndarray, d: float) -> None:
        n = float(np.linalg.norm(up))
        self.up, self.floor_d = np.asarray(up, dtype=np.float64) / n, float(d) / n

    def swap_sides(self, a: int, b: int) -> None:
        """Exchange the identity of two joints."""
        ia, ib = np.arange(3 * a, 3 * a + 3), np.arange(3 * b, 3 * b + 3)
        perm = np.arange(D)
        perm[ia], perm[ib] = ib, ia
        for m in (self.x, self.v, self.v_slow, self.evidence, self._behind):
            m[[a, b]] = m[[b, a]]
        for _, m in self._path:
            m[[a, b]] = m[[b, a]]
        for name in ("Ppp", "Pvp", "Pvv", "Pplace"):
            setattr(self, name, getattr(self, name)[np.ix_(perm, perm)])
        for offset, known, _ in self._seen_beside.values():          # learned against the other joint
            offset[[a, b]] = known[[a, b]] = 0.0

    def start(self, joints: np.ndarray, sigma: np.ndarray, ts: float) -> None:
        self.x = np.asarray(joints, dtype=np.float64)[:N].copy()
        self.v[:] = self.v_slow[:] = 0.0
        self._behind[:] = 0.0
        s = np.repeat(np.asarray(sigma, dtype=np.float64)[:N], 3)
        self.Ppp = np.diag(s**2)
        self.Pvp = np.zeros((D, D))
        self.Pvv = np.eye(D) * 0.5**2
        self._fresh()
        self.mirror_logit = 0.0
        self.ts = self._t_start = float(ts)
        self.active = True

    def bootstrap(self, views: list[BodyView], ts: float) -> bool:
        """Start from the depth readings of the camera that shows the most of the body."""
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for v in views:
            ok = np.isfinite(v.depth) & (v.conf >= 0.4)
            if ok.sum() < 5 or not ok[[5, 6]].any():
                continue
            pts = (np.column_stack([v.xyn * v.depth[:, None], v.depth]) - v.t) @ v.R
            score = float(v.conf[ok].sum()) * v.weight
            if best is None or score > best[0]:
                best = (score, pts, ok)
        if best is None:
            return False
        _, pts, ok = best
        self.start_partial(pts, ok, ts)
        return True

    def start_partial(self, pts: np.ndarray, ok: np.ndarray, ts: float) -> None:
        """Start from some joints; the others hang below them in the relaxed posture, with a large uncertainty."""
        ev, swap = self.evidence, self.swap
        x = np.full((N, 3), np.nan)
        x[ok] = pts[ok]
        h = self.links
        left = np.zeros(3)
        for a, b in ((5, 6), (11, 12)):
            if ok[a] and ok[b]:
                left += pts[a] - pts[b]
        left -= (left @ self.up) * self.up
        n = float(np.linalg.norm(left))
        left = left / n if n > 0.05 else np.array([1.0, 0.0, 0.0])
        for a, b, w in ((5, 6, h[8]), (11, 12, h[9])):
            if ok[a] and not ok[b]:
                x[b] = x[a] - w * left
            elif ok[b] and not ok[a]:
                x[a] = x[b] + w * left
        torso = 0.95 * h[10]
        if np.isnan(x[5]).any():
            c = 0.5 * (x[11] + x[12]) + torso * self.up if np.isfinite(x[11]).all() else np.nanmean(x, axis=0)
            x[5], x[6] = c + 0.5 * h[8] * left, c - 0.5 * h[8] * left
        if np.isnan(x[11]).any():
            c = 0.5 * (x[5] + x[6]) - torso * self.up
            x[11], x[12] = c + 0.5 * h[9] * left, c - 0.5 * h[9] * left
        fwd = np.cross(self.up, left)
        neck = 0.5 * (x[5] + x[6])
        for j, (l, u, f) in zip(range(5), ((0, 0.10, 0.06), (0.02, 0.12, 0.05), (-0.02, 0.12, 0.05), (0.045, 0.11, 0.0), (-0.045, 0.11, 0.0))):
            if np.isnan(x[j]).any():
                x[j] = neck + self.height_m * (l * left + u * self.up + f * fwd)
        for (c, p, l, u, f), i in zip(_REST, _RL):
            if np.isnan(x[c]).any():
                x[c] = x[p] + h[i] * (l * left + u * self.up + f * fwd)
        self.start(x, np.where(ok, 0.12, 0.45), ts)
        self.evidence, self.swap = ev * 0.0, swap

    def sigma(self) -> np.ndarray:
        """Uncertainty of every joint in meters (standard deviation along the worst direction is at most sqrt(3) of it)."""
        d = (np.diag(self.Ppp) + np.diag(self.Pplace)).reshape(N, 3)
        return np.sqrt(np.maximum(d.sum(axis=1) / 3.0, 0.0))

    def predict(self, ts: float, effort: float = 1.0) -> None:
        """Move on without pictures. `effort`: multiple of the everyday accelerations to allow for; `update` adds what turns out to be missing."""
        gone = ts - self.ts
        self.ts = float(ts)
        if ts - self._updated > _OUT_OF_SIGHT:                    # more than a pause between pictures: nobody sees the person any more
            effort = max(effort, 1.0)
            self.evidence *= math.exp(-min(max(gone, 0.0), 0.5) / _FORGET_TAU)
        self._advance(gone, effort)

    def _advance(self, dt: float, effort: float = 1.0) -> None:
        dt = float(min(max(dt, 0.0), 0.5))
        if dt > 0.0:
            self._behind *= math.exp(-dt / GLIDE_TAU)
            self._own()
            self._allowed += dt * effort**2
            _predict(dt, self.x, self.v, self.Ppp, self.Pvp, self.Pvv, 1.0 - self.confidence(), self.up, self.floor_d or 0.0, self.floor_d is not None, self.links, effort)

    def _own(self) -> None:
        """The compiled functions work in place on plain row-major arrays."""
        for name in ("x", "v", "Ppp", "Pvp", "Pvv", "Pplace"):
            setattr(self, name, np.array(getattr(self, name), dtype=np.float64, order="C"))

    def update(self, views: list[BodyView], ts: float, iterations: int = 4, since: float | None = None) -> None:
        """`since`: s since the last pictures of this kind, if the model has been moved on by something else meanwhile."""
        # The model stands at the newest moment that any camera has seen, not at `ts`: no picture shows that yet. With one slow
        # camera in the rig, all of them would be old compared with the time it delivers, and the model would only guess.
        ages = [v.lag + self.offsets.color.get(v.name, 0.0) for v in views if v.weight >= 0.3]
        lead = float(np.clip(min(ages), -0.05, LIMIT_S)) if ages else self.lead
        dt = float(min(max(ts - self.ts, 1e-3, since or 0.0), 0.5))
        between = min(max(ts - self._updated, dt), 0.5) if self._updated > -1e8 else dt      # s since the last pictures; `dt` may be a part of it
        self._updated = float(ts)
        back = min(lead - self.lead, 0.8 * max(ts - self.ts, 0.0))       # never back in time
        self.lead += back
        gone, self.ts = ts - self.ts - back, float(ts)
        self._advance(gone, CALM)                                 # until the pictures say otherwise
        m = len(views)
        R = np.array([v.R for v in views], dtype=np.float64).reshape(m, 3, 3)
        t = np.array([v.t for v in views], dtype=np.float64).reshape(m, 3)
        xy = np.array([v.xyn for v in views], dtype=np.float64).reshape(m, N, 2)
        conf = np.array([v.conf for v in views], dtype=np.float64).reshape(m, N)
        dep = np.array([v.depth for v in views], dtype=np.float64).reshape(m, N) + self.skin[None]
        vw = np.array([v.weight for v in views], dtype=np.float64).reshape(m)
        names = [v.name for v in views]
        none = np.zeros(N)
        roll = np.array([none if v.roll is None else v.roll for v in views], dtype=np.float64).reshape(m, N)
        droll = np.array([none if v.depth_roll is None else v.depth_roll for v in views], dtype=np.float64).reshape(m, N)
        # A camera reads its picture row by row, so each joint has its own time
        for v in views:
            if v.name and v.weight >= 0.3:
                self.offsets.see(v.name, ts - v.lag, v.R, v.t, v.xyn, v.conf, none if v.roll is None else v.roll)
        self.offsets.compare(ts)
        lag = np.array([v.lag + self.offsets.color.get(v.name, 0.0) for v in views], dtype=np.float64).reshape(m, 1) - roll
        lag = np.clip(lag - self.lead, -0.1, 0.3)
        c = np.clip(conf, 0.0, 1.0)
        right = likely_right(c)
        sig = _SIGMA_HI * (1.0 + _SIGMA_RISE * (1.0 - c))
        vote_sig = detection_sigma(_JOINTS, c)
        # Velocity over the last tenth of a second. The instantaneous one would feed the late picture back into itself.
        kv = math.exp(-dt / 0.10)
        self.v_slow = kv * self.v_slow + (1.0 - kv) * self.v
        off = self._earlier(ts, lag)                               # where the joints were when each picture was taken
        # Depth pictures come at their own times: where the surface was when the color picture was taken
        late = np.array([v.depth_lag + self.offsets.depth.get(v.name, 0.0) - self.offsets.color.get(v.name, 0.0) for v in views], dtype=np.float64)
        late = np.clip(late.reshape(m, 1) + roll - droll, -0.15, 0.15)
        if late.any():
            dep = dep + late * (R[:, 2, :] @ self.v_slow.T)
        # Right after the start every picture is news; later ones mostly repeat the errors of those before
        corr = 1.0 + 2.0 * _ERROR_TAU / dt * (1.0 - math.exp(-(ts - self._t_start) / _ERROR_TAU))
        self.swap = np.zeros((m, N))
        if m:
            self.swap, votes = _swap_odds(self.x, off, R, t, xy, conf, vote_sig, vw, _NU, 3.0)
            if self._mirror_step(votes, vw, dt):
                self._mirror()
                off = self._earlier(ts, lag)
                self.swap, _ = _swap_odds(self.x, off, R, t, xy, conf, vote_sig, vw, _NU, 3.0)
                self._own()
        offset, known, dts = np.zeros((m, N, 3)), np.zeros((m, N)), np.full(m, 0.5)
        cams = [v.name or f"view {i}" for i, v in enumerate(views)]
        for i, v in enumerate(views):
            if cams[i] in self._seen_beside:
                offset[i], known[i], last = self._seen_beside[cams[i]]
                dts[i] = min(max(ts - v.lag - last, 1e-3), 0.5)
        self._own()
        settled = ts - self._t_start > 0.3                        # the first pictures correct the start, which nobody has seen
        careful = (_CAREFUL**2 - 1.0) * (1.0 - self.lively) * (_NEW * sig / _SIGMA_HI) ** 2
        blur = careful + lag**2 * np.diag(self.Pvv).reshape(N, 3).mean(axis=1)       # the older the picture, the less is known about what came since
        had = math.sqrt(min(self._allowed / between, 1.0))
        self._allowed = 0.0
        if m and settled:
            self._sure = np.maximum(right.max(axis=0), self._sure * math.exp(-between / 0.15))
            seen_part = np.bincount(_PART, self._sure, 5) / np.bincount(_PART, minlength=5)
            _weigh_effort(self.x, off, R, t, xy, conf, dep, vw, sig, right, self.swap, np.diag(self.Ppp).reshape(N, 3).mean(axis=1), offset, blur, between, had,
                          _OFTEN + (self.lively * seen_part**_LIVELY_SURE)[:, None] * (_LIVELY - _OFTEN), self.effort)
            s2 = (self.v * self.v).sum(axis=1)
            pace = np.bincount(_PART, s2, 5) / np.bincount(_PART, minlength=5)
            pace = float((seen_part * pace / (pace + _MOVING**2)).max())
            self.lively = max(self.lively * math.exp(-between / _LIVELY_TAU), self.lively + (1.0 - math.exp(-between / 0.05)) * (pace - self.lively))
            more = np.maximum(self.effort @ _EFFORT**2 - had**2, 0.0)
            calm = np.where(_PART > 0, 1.0 - _IK_CALM * (1.0 - self.confidence()) ** 2, 1.0)
            _agitate(more, between, _ACCEL * calm, calm, self.Ppp, self.Pvp, self.Pvv)
            blur = careful + lag**2 * np.diag(self.Pvv).reshape(N, 3).mean(axis=1)
        expected = self.x
        self.x, seen = _update(
            self.x, self.v, self.Ppp, self.Pvp, self.Pvv, off, R, t, xy, conf, dep, vw, sig, right, self.swap, self.links, self._link_info,
            self.up, self.floor_d or 0.0, self.floor_d is not None, corr, _JUNK, iterations, offset, known, blur,
        )
        if m and settled:
            _settle(self.x, self.Pplace, offset, off, R, t, xy, conf, dep, vw, sig, right, self.swap, self.links, self._link_info,
                    self.up, self.floor_d or 0.0, self.floor_d is not None, corr, _JUNK, dt)
        _learn_offsets(self.x, off, R, t, xy, conf, dep, right, self.swap, dts, offset, known)
        for i, v in enumerate(views):
            self._seen_beside[cams[i]] = offset[i], known[i], ts - v.lag
        move = self.x - expected
        far = np.sqrt((move * move).sum(axis=1, keepdims=True))
        if settled:
            self._behind -= move * np.maximum(0.0, 1.0 - _GLIDE_FROM / np.maximum(far, 1e-9))
        if any(names) and ts - self._t_start > 1.0:
            self._learn_offsets(names, off, R, t, xy, conf, dep, vw, right)
        _learn_links(self.x, seen, dt, self.links, self._link_info, self.height_m)
        self._learn_skin(R, t, xy, conf, dep, off, vw, dt)
        k = math.exp(-dt / 0.15) if ts > self._t_start else 0.0   # the first pictures count in full
        self.evidence = k * self.evidence + (1.0 - k) * seen
        # What is learned now also corrects the past. Otherwise an error that has been corrected would come back with the next
        # late picture, and the model would swing.
        for p in self._path:
            p[1] += move
        self._path.append([ts - self.lead, self.x.copy()])
        while len(self._path) > 2 and ts - self.lead - self._path[1][0] > _PATH_S:
            self._path.popleft()

    def _earlier(self, ts: float, lag: np.ndarray) -> np.ndarray:
        """How far each joint was from where it is now, `lag` `(cameras, joints)` seconds ago: along the path it has taken, and straight on
        beyond the last moments of it."""
        off = -lag[:, :, None] * self.v_slow[None]
        if self._path:
            ts -= self.lead
            T = np.array([p[0] for p in self._path] + [ts])
            X = np.array([p[1] for p in self._path] + [self.x])
            start = max(float(T[0]), ts - _PATH_S)
            at = np.maximum(ts - lag, start)
            i = np.clip(np.searchsorted(T, at, side="right"), 1, len(T) - 1)
            w = ((at - T[i - 1]) / np.maximum(T[i] - T[i - 1], 1e-4))[..., None]
            j = np.arange(N)[None, :]
            was = X[i - 1, j] * (1.0 - w) + X[i, j] * w - self.x
            off = np.where((lag > 0.0)[..., None], was - np.maximum(start - (ts - lag), 0.0)[..., None] * self.v_slow[None], off)
        return off

    def _learn_offsets(self, names, off, R, t, xy, conf, dep, vw, right) -> None:
        q = np.einsum("cab,cjb->cja", R, self.x[None] + off) + t[:, None, :]
        v = np.einsum("cab,jb->cja", R, self.v_slow)
        z = np.maximum(q[..., 2], 0.35)[..., None]
        ray = q[..., :2] / z
        res = (xy - ray) * z
        vel = v[..., :2] - ray * v[..., 2:]
        w = np.where((conf >= 0.5) & (self.swap < 0.2), right, 0.0) * vw[:, None]
        rz = dep - q[..., 2]
        wz = np.where(np.isfinite(rz) & (np.abs(rz) < 0.15), w, 0.0)
        self.offsets.see_depth(names, res, vel, w, np.nan_to_num(rz), v[..., 2], wz)

    def _mirror_step(self, votes: np.ndarray, vw: np.ndarray, dt: float) -> bool:
        """Two hypotheses, "as tracked" and "mirrored", compared over time. True if the second has become the likelier.

        A pose model's labels are right more often than not, whatever the history says, and a nose points forward
        whatever the labels say.
        """
        rate = dt / (dt + 2.0 * _ERROR_TAU)                       # share of independent evidence in one frame
        ev = float(np.sum(np.clip(votes, -2.5, 2.5) * np.minimum(vw, 1.0)))
        fwd = _body_axes(self.x, self.up)[1]
        s2 = 0.10**2 + float(self.sigma()[[0, 3, 4]].max()) ** 2
        ev -= float(np.clip(2.0 * 0.10 * ((self.x[0] - 0.5 * (self.x[3] + self.x[4])) @ fwd) / s2, -2.5, 2.5))
        keep = math.exp(-dt / 3.0)                                # old evidence fades: people turn, trackers err
        self.mirror_logit = float(np.clip(keep * self.mirror_logit + (1.0 - keep) * -1.0 + rate * ev, -8.0, 8.0))
        return self.mirror_logit > 1.5

    def _mirror(self) -> None:
        for a in range(1, N, 2):
            self.swap_sides(a, a + 1)
        self.effort = self.effort[[0, 2, 1, 4, 3]]
        self.mirror_logit = -self.mirror_logit

    def _learn_skin(self, R, t, xy, conf, dep, off, vw, dt: float) -> None:
        """Lines of sight from two directions place a joint without any depth; what depth reads in front of it is skin."""
        shift = _skin_error(R, t, xy, conf, dep, off, vw, self.swap)
        new = self.skin + min(1.0, dt / 2.0) * shift
        self.skin = np.clip(new, 0.3 * _SKIN, _SKIN + 0.06)

    def confidence(self) -> np.ndarray:
        """How well detections support each joint, 0..1. Low means the joint is mostly inferred from the rest of the body."""
        return self.evidence / (self.evidence + 1.0 / 0.10**2)

    def fit(self, views: list[BodyView]) -> float:
        """Share of the confident shoulder and hip detections that the current pose explains (1 when there are none)."""
        good = tot = 0.0
        for v in views:
            for j in (5, 6, 11, 12):
                c = float(v.conf[j])
                if c < 0.5 or v.weight < 0.4:
                    continue
                near = 9.0
                for k in (j, j + 1 if j % 2 else j - 1):
                    q = v.R @ self.x[k] + v.t
                    z = max(float(q[2]), 0.35)
                    near = min(near, z * math.hypot(float(v.xyn[j, 0] - q[0] / z), float(v.xyn[j, 1] - q[1] / z)))
                tot += c
                good += c * (near < 0.35)
        return good / tot if tot > 0.0 else 1.0


__all__ = ["GLIDE_TAU", "BodyFilter", "BodyView", "detection_sigma", "likely_right"]
