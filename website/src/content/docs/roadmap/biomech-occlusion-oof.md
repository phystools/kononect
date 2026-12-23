---
title: "Next-Gen Occlusion, Biomechanics & Missing-Limb (OOF) Research"
description: "Living research & architecture roadmap for phystools/kononect v3.7.0+ -> v4.0: out-of-frame limb frustum barriers, coupled joint-limit manifolds, 2.5D scene-aware through-wall tracking, fast flow-matching hypotheses, and VR HMD 6-DoF conditioning."
---

> **Status:** Living Research & Architecture Notes for `phystools/kononect` (`v3.7.0+` -> `v4.0` Roadmap)
> **Updated:** 2026-12-23 · **Baseline:** `KinectBioHybrid-SwivelIK v10.2 / v10.3` (`25-ch`, `< 0.80 ms` Chrono-HIP, `0.0%` floor pen / pelvis inv / occluded knee hyper)

---

## 1. Missing-Limb & Out-of-Frame (`OOF`) Limb Prediction

Real-world single-Kinect and compact-room VR setups routinely clip limbs outside the camera frustum: standing close (`0.8–1.5 m`) crops ankles/knees below the bottom border, sitting at a desk hides/crops the lower body, raising arms in VR clips wrists above the top border, and stepping laterally clips one arm/leg off the left or right edge.

### 1.1 Why Standard Occlusion Tracking Fails on Out-of-Frame Limbs
- Current trackers collapse `out-of-frame` into generic `vis = 0` (`OCCLUDED`), giving the temporal network **no geometric signal** distinguishing *"hidden behind a foreground occluder at depth `z_occ`"* from *"physically outside the top/bottom/left/right camera frustum or inside the Kinect near-clip deadzone (`z < 0.45 m`)"*.
- Without frustum constraints, a neural network predicting `vis = 0` limbs often hallucinates cropped ankles or wrists **back inside the visible RGB frame** (where the camera would have clearly observed them if they were really there!).

### 1.2 Frustum-Boundary Geometry Channels (`+4` to `+5` Channels -> `v11` 30-Ch Input)
Extend the `25-ch` `KinectBioHybrid` tensor with explicit camera-frustum boundary features computed directly from intrinsics `(FX, FY, CX, CY)`:
1. **`oof_edge_mask` (`4` signed frustum-plane margins or `2` signed `(u_margin, v_margin)` + `is_oof` flag):**
   - Signed normalized distance from each joint's predicted/prior image projection `(u, v)` to the nearest frustum boundary (`< 0` inside FOV, `>= 0` outside FOV on `left / right / top / bottom`), plus a near-clip channel `clamp((0.55 - z_prior) / 0.30, 0, 1)`.
2. **In-Graph Inverse-Visibility Frustum Barrier (C1 Smooth):**
   - Exact geometric dual of our behind-wall `z_floor` free-space barrier: when a limb is flagged `oof_bottom == 1` (e.g., cropped ankles while standing close), enforce via C1 `_safe_softplus` that the predicted 3D joint's image projection stays **outside** the visible frustum (`v_proj >= H - margin`), preventing cropped feet from jumping up into the camera view.
   - Same smooth C1 frustum half-space barrier for `oof_left` (`u_proj <= margin`), `oof_right` (`u_proj >= W - margin`), and `oof_top` (`v_proj <= margin`).

### 1.3 Dedicated Out-of-Frame Training Regimes (`Modes 30–34`)
Add realistic frustum-cropping corruptions directly into `BioV10ThroughWallCorruptor` (using true camera projection of the synthetic + real 3-cam trajectories):
- **Mode 30 — Close-Range Lower-Body Bottom Crop (`0.8–1.6 m`):** Ankles and/or knees exit below `v = 480`. Couple **pelvis floor clearance (`y_pelv - floor_y`)**, visible hip/thigh pitch & angular velocity, and gait-phase momentum so unseen feet stay planted cleanly on `floor_y` during walking or standing without floating or backward-bending knees.
- **Mode 31 — Seated Desk / Chair Bottom + Occluder Crop:** Pelvis and torso visible while knees/ankles exit bottom or pass under a desk surface (`z_occ` + `oof_bottom`). Couple chair-height prior (`y_knee ≈ y_pelv - 0.05`, `y_ankle ≈ floor_y`) with torso yaw/lean.
- **Mode 32 — Overhead & Lateral VR Arm Reach Crop:** Wrists and/or elbows leave `v < 0`, `u < 0`, or `u > 640` during waving, stretching, or reaching. Extrapolate along visible shoulder-elbow vectors and shoulder angular velocity while clamping to exact arm lengths and shoulder ROM cone.
- **Mode 33 — Dynamic Zoom / Camera-Edge Entry & Exit:** Person walks partially across the left/right frame edge (`0.5–2.5 s` half-body OOF) and re-enters; minimize `ReAcq` snap jump upon re-entry using persistent `v_entry_3d` + frustum edge anchor.
- **Mode 34 — Long-Horizon Missing-Limb Gracefulness (`> 4 s` OOF / Partial-Body Safety):** Calibrate `sigma_out` and `conf_out` so short-term OOF limbs (`0–2.5 s`) track dynamic inertia crisply, while long-term unobserved limbs (`> 4 s`) smoothly decay toward a gravity-plausible anatomically neutral resting pose rather than drifting outward or freezing awkwardly.

---

## 2. Next-Generation Occlusion & Biomechanics-Aware Model Architectures (`v11` / `v12`)

### 2.1 Coupled Anatomical Joint-Limit Manifolds (Beyond Independent Swivel Bounds)
- **Current (`v10.2 / v10.3`):** Independent pelvis pitch/roll bounds, per-limb workspace cones, `[1.5°, 150°]` knee flex, `[2°, 152°]` elbow flex, and C1 bilateral knee/ankle separation.
- **Next (`v11`):**
  - **Pose-Dependent Joint Limits (Akhter & Black CVPR'15 / SKEL SIGGRAPH Asia'23):** Shoulder abduction/flexion couples with clavicle elevation/protraction; hip internal/external rotation tightens as hip flexion increases; lumbar and thoracic spine share coupled flexion/twist budgets.
  - **Full Capsule-vs-Capsule Self-Contact SDF:** Extend bilateral knee/ankle separation to all body capsules (forearms vs torso/head, thighs vs torso, hands vs opposite arm) using differentiable C1 capsule distance barriers so crossed arms, hand-on-hip, and crouched VR poses stay natural with zero mesh/limb interpenetration.
  - **Kinematic Energy / Torque Regularizer:** Penalize implausible high-torque hanging postures during long occlusions (e.g., holding a hidden leg suspended horizontally in mid-air for `2 s` without velocity support).

### 2.2 Explicit Contact-Aware Dynamics & Zero-Foot-Skate
- Add a lightweight **3-bit Contact Head (`c_lfoot, c_rfoot, c_seat`)** trained from ground-truth foot height/velocity (`y_ankle - floor_y < 0.06 m` and `||v_ankle|| < 0.12 m/s`).
- During inference and temporal rollouts, when `c_foot > 0.7` (stance phase), softly damp predicted foot tangential velocity toward `0` (`v_foot_xz -> 0`) and anchor `y_foot -> floor_y` — eliminating full-body VR foot skating even under heavy black clothing, baggy pants, or bottom-edge OOF crops.

### 2.3 Rolling 2.5D Scene-Occluder Map (True Scene-Aware Through-Wall Tracking)
- **Current (`v10.x`):** Per-joint scalar `occluder_front_dz` + `(gx, gy)` sampled at the occluded joint's pixel.
- **Next (`v11`):** Maintain a compact static/slow-EMA **non-person background depth map** (`~person_mask`, updated only when the person is away from those pixels) representing room geometry (desk top, chair backrest, doorway jamb, partition wall).
- Querying this 2.5D scene map along the person's forward velocity trajectory `(x + v_x * dt, z + v_z * dt)` lets the network anticipate **when** a walking person is about to emerge from behind a wall/doorway edge (true MIT RF-Pose / scene-aware behind-the-wall reasoning!) and prevents false wall barriers from transient self-occlusion.

### 2.4 Fast Multimodal Hypothesis Modeling (`1–2` Step Consistency / Flow-Matching Head)
- **Why:** Deterministic L1/SmoothL1 regression averages over multimodal futures during `2–3 s` total occlusion or long OOF crops (e.g., blending left-leg-forward and right-leg-forward into an unnatural dead-center stride).
- **Real-Time Solution (`< 0.3 ms` overhead):** Keep the `v10` spatio-temporal backbone deterministic and fast (`~0.6 ms` Chrono-HIP), and attach a tiny **1-step Shortcut / Consistency Flow-Matching velocity refinement head** over the low-dimensional Swivel-IK parameters (`23` torso + `16` limb params = `39` scalars!).
- **Temporal Coherence Trick:** Persist a slowly evolving latent noise code `z(t) = rho * z(t-1) + sqrt(1 - rho^2) * eps` (`rho ≈ 0.96`) during occlusion so the sampled hypothesis stays smooth and physically consistent frame-to-frame rather than flickering between modes.

### 2.5 End-to-End Volumetric Depth-Silhouette & Multi-Camera Ray Tokens
- **Silhouette Integration:** Feed compact radial thickness & silhouette-center offsets from `kononect/silhouette_skeleton.py` (360° calibrated subject radii + live depth silhouette width/centroid per vertical slice) directly into the backbone so baggy trench coats and loose fabric geometrically bound the internal skeleton inside the network itself.
- **Native Multi-View Token Attention (`Multikonnect`):** When 2–4+ cameras (Kinects + PS Eyes / webcams) are active, attend over per-camera 2D rays + depth confidence tokens directly before the 3D Swivel-IK head rather than fusing only via classical triangulation, preserving partial-view visibility when one camera sees an arm and another sees the legs.

### 2.6 Optional VR HMD + Controller 6-DoF Conditioning (`AvatarPoser / EgoAllo` Mode)
- Many Kononect users run Full-Body Tracking alongside a VR headset + hand controllers (SteamVR / Amethyst / Resonite).
- Adding an optional masked **Head + L/R Wrist 6-DoF conditioning channel** (`has_vr_anchor` flag + exact 3D position + 6D orientation when available, zeroed when Kinect-only) anchors the upper kinematic tree to millimeter-accurate HMD/controller truth — dramatically improving behind-wall walking, seated lower-body estimation, and out-of-frame arm tracking.

### 2.7 Zero-Lag Smoothness Architecture & Evaluation Protocol
- **Model-Level Zero-Lag Denoising (`v10.3`+):** Always train with realistic correlated + white Kinect RGB-D sensor noise on **100%** of clean visible frames supervised against smooth exact-time `p_gt(t)` (`0.0 ms` phase lag) + 3-frame consecutive `(t-2, t-1, t)` `L_vel_diff + L_accel_jitter`.
- **Runtime Predictive Feedforward (`KononectPostStabilizer(mode="predictive")`):** Always use model `vel_out`-guided predictive projection `p_pred = p_s(t-1) + v_eff * dt` with `sigma_out`-gated C1 acceleration-onset gain instead of stale-state One-Euro (`9.2×` less added phase lag, `-73%` jitter, `0.0 mm` stop overshoot).
- **Mandatory Ship-Gate Metrics:** Gate every future model on **all 6 axes** simultaneously: (1) Blind25 3-cam MPJPE, (2) `0.5–2.5 s` Through-Wall MPJPE & ReAcq Jump, (3) Out-of-Frame (`Modes 30–34`) MPJPE & Frustum-Violation %, (4) Raw & Stabilized Temporal Jitter (`mm/f²`), (5) Cross-Correlation Phase Lag (`LAG ms` vs 3-cam GT), and (6) Anatomical Feasibility (`0.0%` floor pen, `0.0%` pelvis inv, `0.0%` occluded knee/elbow hyper, `< 1.0 ms` Chrono-HIP inference).

---

## 3. Chrono Engine Co-Design Notes for `v11`+
- **Training (`ChronoHipV10FullTrainer` -> `v11`):** Keep all geometric barriers (including new OOF frustum barriers & capsule SDFs) expressible as C1 smooth closed-form FP32 expressions inside the per-sample Wave32 `hiprtc` head+loss kernel (`~2–4 ms` for `B=576`, `~6,500–7,000 seqs/s` = `< 4 min` multi-million-exposure local training on a single RX 6800S!).
- **Runtime (`ChronoSTOccNetV10HIP`):** Keep inference in ONE static `hipGraph` / `cuGraph` (`< 0.80 ms` RX 6800S / `< 0.95 ms` 680M iGPU, zero DirectML WDDM conflict) so `BodyTracker` sustains `~190–200 Hz` end-to-end with async ViTPose overlap.
