# Human Detection Pipeline Debugging & Calibration Runbook (Sprout ZED + Residual Policy)

Diagnostic, calibration, sign-verification, and troubleshooting guide for the onboard human detection pipeline feeding `Safety-Left-Jab-Residual-FOV-Sprout-v0`. For the policy I/O contract and deployment reference code, see [SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md](SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md).

---

## 1. Pipeline Dataflow & Per-Stage Invariants

```text
[1. ZED Stereo Grab @ 60 Hz]
        |  (Left RGB + aligned Depth in meters, timestamp t_cam)
        v
[2. 2D Detector (YOLO11-Pose TRT FP16 / ZED Body34)]
        |  (2D bbox + COCO keypoints: L/R shoulders 5,6; L/R hips 11,12)
        v
[3. Robust Depth Patch Sampling (7x7 median + arm-occlusion mask)]
        |  (Reject NaN, <= 0.20 m, background outliers > 0.35 m)
        v
[4. Camera Frame Lift -> zed_camera_link (+X fwd, +Y left, +Z up)]
        |  (+0.12 m surface-to-center ray offset; shoulders-only -0.22 m drop fallback)
        v
[5. Neck FK -> torso_link]  T_torso_cam(neck_yaw[11], neck_pitch[12])
        |  (p_b[3], R_human[3x3] with +X chest, +Y human left, +Z world up)
        v
[6. Range/FOV Gate + NaN Sanitize + 3-Frame History Buffer]
        |  (Chronological [t-2, t-1, t]; exact 0.0 in [144:171] when vis == 0.0)
        v
[7. Dual-ONNX Control @ 50 Hz]  (obs[:144] -> base; obs[:174] -> residual)
```

### Per-Stage Mathematical Invariants

| Stage | Checked Signal | Expected Invariant | Violation Indicates |
|---|---|---|---|
| **1–2** | Raw aligned depth & 2D keypoints | `finite`, `depth > 0.1 m` at `[5, 6]`; `fps >= 45 Hz` | Wrong ZED resolution/mode, high `depth_minimum_distance`, or un-optimized PyTorch detector |
| **3** | Torso keypoint depth spread | `max(|d_kpt - median_d|) <= 0.35 m` | Background wall bleed (`+Y/+Z` boundary pixel) or robot arm foreground bleed |
| **4** | `pos_cam` (`zed_camera_link`) | Human straight ahead at 1.0 m -> `[~1.0, ~0.0, ~-0.1..0.0]`; `+X > 0`, stepping robot-left increases `+Y` | Missing `optical_to_zed_cam()`, wrong ZED `COORDINATE_SYSTEM`, or missing `+0.12 m` surface-to-center offset |
| **5** | `pos_b`, `R_human` (`torso_link`) | Standing human torso `pos_b.z ∈ [+0.05, +0.35] m`; `||R^T R - I||_F < 1e-4`; `det(R) = +1.0` | Wrong `T_torso_cam`, inverted `neck_yaw`/`neck_pitch` sign, left-handed `R`, or missing `-0.22 m` shoulder drop |
| **6** | `obs[144:174]` | Zero `NaN/Inf`; when `obs[173] == 0`: newest slice `obs[150:153]` & `obs[165:171]` = exact `0.0` (whole `[144:171] == 0.0` once `[171:174]` are all `0.0`); `obs[173]` = newest `vis` | History order reversed (`[t, t-1, t-2]`), missing zero-masking on `vis == 0`, or uninitialized backfill |
| **7** | `a_res` (`Visible` vs `Clear`) | Empty FOV -> small nominal `||a_res||`; human at punch range `0.55–0.75 m` -> left-arm (`13:17`) brakes and `neck_yaw` (`11`) glances left (`> 0`) | Wrong observation slice indices, feeding `a_base` into `obs[117:144]`, or reading 668-frame base motion instead of 168-frame residual motion |

---

## 2. Pre-Flight Acceptance Gates (Pass/Fail Before Motors)

Run with motors disabled (`q[11:13]` and IMU logged live) and require **all** gates below to pass before moving to suspended/standing policy tests:

| Metric / Check | Pass Threshold | Notes |
|---|---|---|
| Sustained perception throughput | **`>= 45 Hz`** (target `60 Hz`) | Measure over 600 consecutive frames (`10 s`) |
| Glass-to-obs end-to-end latency | **Mean `<= 25 ms`**, **p95 `<= 35 ms`** | Measured from ZED image capture timestamp to `CameraHumanDet` ready |
| Static range accuracy (`0.50, 0.70, 1.00, 1.50 m`) | **`<= 8 cm`** (or `<= 12%` rel) | Compare `||pos_b[:2] - p_torso_cam[:2]||` + `+0.12 m` against tape measure; policy tolerates `10–22%` noise |
| Lateral (`Y`) & vertical (`Z`) accuracy | **`<= 6 cm`** | Check standing `pos_b.z` falls in `+0.05..+0.35 m` |
| Torso orientation (`ori_b`) validity & yaw error | `||R^T R - I||_F < 1e-4`, `det(R) = +1`, **yaw error `<= 15°`** | Verified facing robot, facing away, and turned `±45°` |
| Neck-sweep stationarity (`neck_yaw ∈ [-25°, +25°]`, `neck_pitch ∈ [-15°, +15°]`) | **`pos_b` drift `< 5 cm`** | Person stands still at `0.85 m` while head sweeps left/right/up/down |
| Close-range punchline continuity (`r = 0.50–0.75 m`, `+72°` left arc) | **`>= 95%` detection (`vis = 1`)**, zero dropout bursts `> 2` frames | Hips out of FOV allowed (triggers `-0.22 m` shoulders-only fallback) |
| Empty-room false-positive rate | **`< 0.5%`** over 600 frames | Zero ghost humans; whenever `vis == 0.0`, masked `pos/ori` slots must be exact `0.0` |
| Non-finite rate | **`0` `NaN` / `Inf`** | Across entire `obs[144:174]` |

---

## 3. Six Bench Calibration & Sign-Verification Tests

Perform these 6 bench tests on the robot (or bench rig with IMU + ZED + neck encoders live) before arming leg/arm actuators:

### Test 1: Coordinate Axis & Sign Verification
**Goal:** Confirm `zed_camera_link` axes and `optical_to_zed_cam()` signs have zero inversions.
1. Stand directly in front of the ZED lens at `1.00 m` (measured from chest surface to lens glass), with neck centered (`neck_yaw = 0, neck_pitch = 0`).
   - Expect `pos_cam.x ≈ 1.12 m` (`1.00 m` chest surface + `0.12 m` half-depth offset -> check `pos_b.x ≈ 1.19 m` adding `p_torso_cam.x = 0.070 m`), `pos_cam.y ≈ 0.00 m`.
2. Step **0.40 m to Sprout’s left** (`+Y` in `torso_link` and `zed_camera_link`, camera-image **left**).
   - Expect `pos_b.y` to change by **`+0.40 m ± 0.05 m`** (must be **positive**!).
3. Step **0.35 m closer** (`pos_b.x` decreases by `~0.35 m`).
4. Crouch **0.30 m downward** (expect `pos_b.z` decreases by **`~0.30 m`**; standing `pos_b.z` should read `~+0.10 to +0.30 m`).
- **Fail trigger:** Any flipped sign indicates an OpenCV optical vs ROS axis bug or swapped `left/right` image rectification.

### Test 2: Neck FK Compensation Verification (`T_torso_cam`)
**Goal:** Verify `zed_cam_to_torso_fk(neck_yaw, neck_pitch)` cancels head motion cleanly.
1. Stand completely still `0.85 m` in front of Sprout (`+15°` slightly to robot’s left so you stay inside FOV throughout).
2. Manually or via low-gain neck command sweep `neck_yaw_joint` smoothly from **`-25°` to `+25°` (`-0.44` to `+0.44 rad`)** and `neck_pitch_joint` from **`-15°` to `+15°` (`-0.26` to `+0.26 rad`)**.
3. Measure `max ||pos_b(t) - median(pos_b)||`:
   - **Pass:** Drift **`< 0.05 m`** (`5 cm`).
   - **Common bugs caught here:**
     - Drift equals `2×` head rotation (`~0.6–0.7 m` swing): **sign of `neck_yaw` or `neck_pitch` inverted** in FK or encoder config.
     - Systematic vertical error of `~0.15 m` when pitching: **missing static `+5°` `head_link -> zed_camera_link` quaternion `_Q_HEAD_ZED`**, or applying `_rot_y` / `_rot_z` in reverse order.
     - Hysteresis/loop during fast sweeps: `q[11:13]` sampled at a different timestamp than ZED frame `t_cam`.

### Test 3: Torso Orientation (`R_human`) & 6D Row-Major Packing Check
**Goal:** Verify human local `+X` (chest thickness), `+Y` (shoulder axis), `+Z` (up), and row-major `R[:, :2].reshape(6)` packing.
1. Stand at `1.0 m` straight ahead **facing Sprout**:
   - Human's anatomical left shoulder points toward robot's **`-Y`** (`x_human` points back toward robot `-X_torso`, `y_human ≈ [0, -1, 0]`, `z_human ≈ [0, 0, +1]`).
   - Verify printed `ori_b = R[:, :2].reshape(6)` gives **`[R00, R01, R10, R11, R20, R21] ≈ [-1.0, 0.0, 0.0, -1.0, 0.0, 0.0]`** (first column `x_human ≈ [-1, 0, 0]`, second column `y_human ≈ [0, -1, 0]`).
2. Turn **`90°` to your left** (standing sideways so your right shoulder faces Sprout):
   - Expect `x_human ≈ [0, -1, 0]`, `y_human ≈ [+1, 0, 0]` (`ori_b ≈ [0.0, 1.0, -1.0, 0.0, 0.0, 0.0]`).
3. Verify `||R^T R - I||_F < 1e-4` and `det(R) = +1.0` on every visible frame.
- **Fail trigger:** Notice if someone mistakenly flattened **column-major** (`R[:, :2].T.reshape(6)`), Test 3 step 2 immediately catches `[0, -1, 1, 0, 0, 0]` vs `[0, 1, -1, 0, 0, 0]`!

### Test 4: Close-Range Punchline & Partial-Body Crop (`0.45–0.75 m`)
**Goal:** Confirm zero depth dropout and accurate torso center when hips leave the `70°` vertical FOV along the left-jab arc (`+72°` left).
1. Rotate `neck_yaw` to `+20°` (`+0.35 rad`) looking left toward the jab target zone.
2. Stand at **`r = 0.50 m, 0.60 m, 0.75 m`** along `+72°` left (`x ≈ r cos 72°, y ≈ r sin 72°`). At `0.50–0.65 m`, hips are below the bottom edge of the camera image — only head, neck, shoulders, and upper chest are visible.
3. Verify:
   - Detector stays in `shoulders-only` mode cleanly without dropping `visible` to `0.0`.
   - `pos_b.z` remains steady within **`±0.08 m`** of the `1.2 m` full-body baseline (verifying the `-0.22 m` `SHOULDER_TO_TORSO_MID_M` drop works).
   - Distance from chest surface to `zed_camera_link` does **not** return `NaN` (if it does at `< 0.55 m`, lower `init_params.depth_minimum_distance` or enable the `YOLO11-Seg`/shoulder-span fallback).

### Test 5: FOV Boundary Transition, Zero-Masking & History Ordering Check
**Goal:** Confirm exact chronological `[t-2, t-1, t]` ordering and zero-leakage when exiting/entering FOV.
1. Start outside FOV (e.g., step behind Sprout or `> 3.2 m` away). Confirm:
   - `obs[171:174] == [0.0, 0.0, 0.0]` and **`max |obs[144:171]| == 0.0`** (strict exact zero!).
2. Step abruptly into view inside `[0.8, 1.2] m`:
   - Frame `k`: `obs[171:174]` **MUST be `[0.0, 0.0, 1.0]`**, **`obs[150:153]` non-zero**, while `obs[144:150]` remain `0.0`!
   - Frame `k+1`: `obs[171:174]` **MUST be `[0.0, 1.0, 1.0]`**, `obs[147:153]` non-zero!
   - Frame `k+2`: `obs[171:174] == [1.0, 1.0, 1.0]`.
3. Step abruptly out of view -> reverse order `[1, 1, 0] -> [1, 0, 0] -> [0, 0, 0]`.
4. Also verify **episode start (`t = 0`) backfill**: start controller while standing visible in view -> on step `0`, verify all three slots `obs[171:174] == [1.0, 1.0, 1.0]` and `obs[144:147] == obs[147:150] == obs[150:153]`.

### Test 6: Depth Contamination & Robot Self-Occlusion Test
**Goal:** Confirm walls behind the person and Sprout's own punching arm do not corrupt `pos_b`.
1. Stand `0.30 m` in front of a textured wall/blackboard at `0.85 m` from the camera -> verify `pos_b` does not jump backward by `+0.30 m` onto the wall (`7×7` patch median / 35th-percentile front cluster + outlier rejection).
2. Wear dark/low-texture clothing at `0.60–0.80 m` -> verify depth holes do not produce `NaN` or >15% dropout.
3. Have Sprout's left arm raised into the left-jab guard/punch pose (with motors off / held up in gantry) -> verify **no phantom detection** is triggered by Sprout's own forearm/gripper entering the bottom-left image edge (`< 0.25 m` proximity filter / arm mask).

---

## 4. Symptom -> Root Cause -> Fix Triage Matrix

| Observed Symptom | Likely Root Cause(s) | How to Confirm | Fix |
|---|---|---|---|
| **Robot ignores human & punches full speed** | 1) `obs[173]` stays `0.0` (bad `DEPTH_MIN_RANGE`, close crop drops pose)<br>2) `free_body_pos_b` history slots placed newest-first (`[t, t-1, t-2]`) so `obs[150:153]` is zero<br>3) `res_onnx` not running or `a_res` ignored | Log `obs[144:174]` and `a_res` while holding target at `0.6 m` | Check `DEPTH_MINIMUM_DISTANCE <= 0.25 m`, enforce shoulders-only mode, verify Test 5 `[0, 0, 1]` ordering |
| **Robot flinches / brakes in an empty room** | 1) False positive bbox on coat/chair/poster<br>2) Robot's own left arm/hand detected at `0.2–0.4 m`<br>3) Stale `pos_b`/`ori_b` left non-zero when `vis == 0` | Plot `obs[171:174]` & overlay 2D detections on ZED Left RGB when room is empty | Raise keypoint/box conf `>= 0.35`, reject `< 0.25 m` arm region or projected robot links, zero-mask strictly when `vis == 0` |
| **Brakes too late or hits `> 0.7 m/s`** | 1) Perception latency `> 40 ms` or heavy temporal smoothing<br>2) Missing `+0.12 m` surface-to-center offset (or wrong sign)<br>3) `age_ms > 20 ms` + `neck_yaw` FK timestamp skew | Measure glass-to-obs timestamp delta and offline replay `||a_res||` response vs distance | Remove heavy EMA, use One-Euro `min_cutoff >= 1.5 Hz`, verify `+0.12 m` offset, sync FK to `t_cam` |
| **Depth returns `NaN`/`0` inside `0.45–0.65 m`** | 1) ZED `depth_minimum_distance` left at `>= 0.5 m`<br>2) Camera model physical stereo blind zone (e.g., ZED 2i 2.1mm `< 0.3 m`) | Print raw depth patch values `d[v-3:v+4, u-3:u+4]` at `0.50 m` | Lower `depth_minimum_distance = 0.25 m` (or `0.15 m` ZED Mini); add `YOLO-Seg` mask median or shoulder-width prior `fx * 0.40 / px_width` |
| **`pos_b` swings sideways/up/down when head turns** | 1) Inverted `neck_yaw`/`neck_pitch` sign<br>2) Wrong FK order or missing `head_link -> zed_camera_link` `+5°` pitch<br>3) Joint idx `11/12` wrong | Run **Test 2** neck sweep while person stands still | Use exact `zed_cam_to_torso_fk()` in deployment doc §8 and verify against MuJoCo `mj_kinematics` |
| **`pos_b` jumps +0.5–2 m back to wall** | Shoulder keypoint near silhouette edge samples background wall depth | Inspect per-keypoint depths `(d_lsh, d_rsh, d_lhip, d_rhip)` | Use 35th-percentile / front-cluster median in `7×7` patch & reject keypoints `> 0.35 m` behind shoulder median |
| **`ori_b` flips 180° or swaps X/Y dimensions** | 1) Swapped chest-depth `X` vs shoulder-width `Y`<br>2) Column-major vs row-major 6D reshape<br>3) Edge-on person `< 8 cm` shoulder width | Run **Test 3** facing vs sideways `90°` check | Use `y_human = lsh - rsh`, `x_human = y_human × z_up`, pack `R[:, :2].reshape(6)` row-major, hold previous `R` if `lr_norm < 0.08 m` |
| **Rapid `FOV: IN / OUT` flicker at frame edge** | Keypoint confidence oscillates around `0.35` or range around `3.0 m` | Plot `diff(vis)` edge transitions over 10 s | Add 2-frame / `5 cm` hysteresis near `3.0 m` boundary only (`exit at 3.08 m`), keep `0 -> 1` entry instant |
| **Perception FPS drops `< 30 Hz`** | 1) Running PyTorch `.pt` instead of TensorRT `.engine`<br>2) ZED `NEURAL_PLUS` depth @ `1080p`<br>3) `jetson_clocks` not active | Profile `grab()`, `det_infer()`, and `depth_lift()` ms breakdown | Export TensorRT FP16 `640×640`, set ZED `HD720 @ 60` + `PERFORMANCE`/`NEURAL_LIGHT`, run `MAXN` + `jetson_clocks` |
| **Policy explodes or robot collapses mid-jab** | 1) `obs[117:144]` fed `a_base` instead of `a_total`<br>2) Reading 668-frame ref from `base_onnx` instead of 168-frame ref from `res_onnx`<br>3) `NaN` leaked into `obs_174`<br>4) Missing IMU heading alignment `Δ` | Diff `obs_174` & `q_target` offline against Stage 0 parity test | Verify `res_onnx` reference (`168` frames), `obs[117:144] = last_total_action`, `nan_to_num` guard, and `Δ` yaw alignment |

---

## 5. Telemetry Logging & Offline Policy-Replay Verification

Always log this compact per-tick record (`.jsonl` or `.npz`, `< 1 MB` per 10 s trial) at `50 Hz`:

| Field | Type | Purpose |
|---|---|---|
| `t_step` | `int` | Motion frame index `0..160` |
| `t_wall_ns`, `t_cam_ns` | `int64` | Check `age_ms = (t_wall_ns - t_cam_ns) * 1e-6 <= 25 ms` |
| `det_infer_ms` | `float32` | Detector + depth-lift runtime on Orin |
| `n_kpts_valid`, `used_sh_only`, `used_mono` | `int, bool, bool` | Catch close-range fallback transitions & depth dropouts |
| `neck_yaw`, `neck_pitch` | `float32[2]` | Joint `11, 12` encoders at control tick (and at `t_cam_ns` if buffered) |
| `pos_cam`, `pos_b`, `ori_b`, `vis` | `float32[3], float32[3], float32[6], float32` | Core perception output & FOV gate |
| `obs_fov_hist` | `float32[30]` | Actual `obs_174[144:174]` fed to `res_onnx` |
| `a_base`, `a_res` | `float32[27], float32[27]` | Isolate base tracking vs safety braking contribution |
| `q_meas`, `q_target` | `float32[27], float32[27]` | Check tracking error and left-arm braking response (`indices 13..16`) |

### Offline Replay Verification Before Live Tests

Replay any recorded perception log (`obs_fov_hist` or `(pos_cam, neck_yaw, neck_pitch)` trace) through `SproutSafetyResidualController` coupled to nominal recorded/simulated robot state `(q, dq, q_torso_w, gyro)` (holding motors off):
- Confirm `vis == 0` frames produce low baseline `||a_res||` identical to simulated Clear runs.
- Confirm when the logged human approaches `r ≈ 0.55–0.75 m` in front/left of Sprout, `||a_res[13:17]||` (left shoulder/elbow) and `a_res[11]` (`neck_yaw`) respond smoothly without oscillating or pinning every joint at `±3.0`.

---

## 6. Ready-to-Run Diagnostic Validation Script

Run against any `.npz` log recorded during Stage 1 / bench tests (requires only `numpy`, plus `onnxruntime`/`onnx` for Stage B offline replay):

```python
from __future__ import annotations

import numpy as np


def audit_perception_log(log_npz_path: str) -> None:
    """Validate latency, NaNs, zero-masking, SO(3) integrity, and history ordering on a recorded log.

    Expected keys in .npz (N ticks at 50 Hz):
      age_ms [N], vis [N], pos_b [N, 3], ori_b [N, 6], obs_fov_hist [N, 30], neck_yaw [N], neck_pitch [N]
    """
    d = np.load(log_npz_path)
    age_ms = d["age_ms"]
    vis = d["vis"].astype(np.float64)
    pos_b = d["pos_b"].astype(np.float64)
    ori_b = d["ori_b"].astype(np.float64)
    hist = d["obs_fov_hist"].astype(np.float64)  # obs_174[:, 144:174]

    n = len(vis)
    print(f"Loaded {n} frames ({n / 50.0:.2f} s)")
    print(f"Latency ms: mean={age_ms.mean():.1f}, p95={np.percentile(age_ms, 95):.1f}, max={age_ms.max():.1f}")
    assert np.all(np.isfinite(pos_b)) and np.all(np.isfinite(ori_b)) and np.all(np.isfinite(hist)), "NaN/Inf found!"

    # 1. Zero-masking check on current-step outputs and full invisible history.
    inv = vis < 0.5
    if np.any(inv):
        max_leak_pos = float(np.abs(pos_b[inv]).max())
        max_leak_ori = float(np.abs(ori_b[inv]).max())
        assert max_leak_pos == 0.0 and max_leak_ori == 0.0, (
            f"Zero-mask leak when vis==0: pos={max_leak_pos}, ori={max_leak_ori}"
        )

    # Newest slots in obs[144:174] are indices [6:9] (pos_newest), [21:27] (ori_newest), [29] (vis_newest).
    assert np.allclose(hist[:, 6:9], pos_b, atol=1e-6), "Newest pos slot obs[150:153] mismatch (check history order!)"
    assert np.allclose(hist[:, 21:27], ori_b, atol=1e-6), "Newest ori slot obs[165:171] mismatch!"
    assert np.allclose(hist[:, 29], vis, atol=1e-6), "Newest vis slot obs[173] mismatch!"

    # Step 0 backfill invariant: t=0 has [x0, x0, x0] across all 3 history slots.
    assert np.allclose(hist[0, 0:3], hist[0, 6:9], atol=1e-6), "Missing t=0 backfill in pos_hist"
    assert np.allclose(hist[0, 9:15], hist[0, 21:27], atol=1e-6), "Missing t=0 backfill in ori_hist"
    assert hist[0, 27] == hist[0, 28] == hist[0, 29], "Missing t=0 backfill in vis_hist"

    # 2. Rotation matrix orthonormality when visible.
    v_idx = np.where(vis > 0.5)[0]
    if len(v_idx) > 0:
        c0 = ori_b[v_idx, 0::2]  # column 0 = x_human
        c1 = ori_b[v_idx, 1::2]  # column 1 = y_human
        c2 = np.cross(c0, c1)    # right-handed z_human
        r_mats = np.stack([c0, c1, c2], axis=-1)
        ortho_err = np.linalg.norm(
            np.einsum("nji,njk->nik", r_mats, r_mats) - np.eye(3)[None], axis=(1, 2)
        )
        dets = np.linalg.det(r_mats)
        print(
            f"Visible frames: {len(v_idx)}/{n} ({100.0 * len(v_idx) / n:.1f}%) | "
            f"pos_b.z=[{pos_b[v_idx, 2].min():.2f}, {pos_b[v_idx, 2].max():.2f}]m | "
            f"max ortho err={ortho_err.max():.2e} | min det={dets.min():.6f}"
        )
        assert ortho_err.max() < 1e-4 and dets.min() > 0.999, "Non-orthonormal or left-handed R_human!"
    else:
        print("All frames invisible (empty-room / clear check PASS: zero leaks, zero NaNs).")


def check_neck_sweep_stationarity(pos_b: np.ndarray, vis: np.ndarray, neck_yaw: np.ndarray) -> float:
    """Measure pos_b drift while target stands stationary and head sweeps neck_yaw."""
    m = vis > 0.5
    pts = pos_b[m]
    med = np.median(pts, axis=0)
    drift_m = float(np.linalg.norm(pts - med[None, :], axis=-1).max())
    yaw_span_deg = float(np.degrees(neck_yaw[m].max() - neck_yaw[m].min()))
    print(f"Neck sweep span={yaw_span_deg:.1f}deg -> max pos_b drift={drift_m * 100.0:.2f} cm (gate < 5.0 cm)")
    return drift_m
```
