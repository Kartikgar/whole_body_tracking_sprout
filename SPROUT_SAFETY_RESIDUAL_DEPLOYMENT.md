# Sprout left-jab residual safety policy: onboard deployment I/O contract

This is an agent and engineer handoff for running the **FOV-gated residual safety policy** (`Safety-Left-Jab-Residual-FOV-Sprout-v0`) on Sprout together with an onboard ZED stereo-camera human detection pipeline.

Shared robot details (27-DOF joint order, `DEFAULT_JOINT_POS`, `imu_site` `quat="0 0 0 1"` and gyro axis flip `(-ωx, -ωy, ωz)`, IMU heading alignment, PD gains `Kp = 32.5 Nm/rad, Kd = 1.0 Nm·s/rad`, motor torque–speed limits, and gravity safety stop) match [SPROUT_DEPLOYMENT.md](SPROUT_DEPLOYMENT.md). This document specifies everything needed on top of that baseline to run the **dual-ONNX residual safety architecture** and **3D human perception -> `obs[144:174]`** pipeline onboard. For calibration and troubleshooting, see [HUMAN_DETECTION_DEBUGGING.md](HUMAN_DETECTION_DEBUGGING.md).

Source of truth in `~/whole_body_tracking`:

| What | File |
|---|---|
| Task cfg, ZED FOV params, actor/critic obs, rewards, terminations | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/config/sprout/punch_safety_env_cfg.py` |
| FOV visibility (`free_body_in_fov`) & observation terms | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/mdp/observations.py` |
| Dual-policy mixing (`ResidualJointPositionAction`, `FrozenBasePolicy`) | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/mdp/actions.py` |
| Human proxy geometry (`HUMAN_PROXY_HALF_EXTENTS`) | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/human_proxy.py` |
| ONNX export metadata helper | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/rl/safety_runner.py` |
| Joint order, action scale, default pose | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/robots/sprout.py` |
| Kinematic chain (`torso_link -> neck_link -> head_link -> zed_camera_link`) | `~/sprout-model-v0.1.4/sprout.xml` |
| Base tracking contract (joint table, IMU frame, motors) | `SPROUT_DEPLOYMENT.md` |

---

## 1. Architecture & Summary I/O Contract

> **CRITICAL — Two ONNX models must run together every 20 ms.**
> Exported safety checkpoints (`*fov15k.onnx`) contain **only the residual actor** and the left-jab reference motion. The frozen base policy (`obs [1, 144] -> actions [1, 27]`) is **not** embedded inside the residual ONNX graph.

| Item | Value |
|---|---|
| Task ID | `Safety-Left-Jab-Residual-FOV-Sprout-v0` |
| Control loop rate | **50 Hz** (`dt = 0.02 s`; training physics `200 Hz`, `decimation = 4`) |
| Perception loop rate | **60 Hz async** (e.g., ZED `HD720 @ 60 FPS`) publishing latest torso detection to the 50 Hz loop |
| **Base ONNX** | `logs/rsl_rl/sprout_flat/2026-11-30_01-17-37_E1_jab_left_stand5/2026-11-30_01-17-37_E1_jab_left_stand5.onnx` (`model_29999.pt`) |
| Base ONNX I/O | Inputs: `obs [1, 144]`, `time_step [1, 1]` -> Output: `actions [1, 27]` (`actions` is invariant to `time_step`; `max |PT - ONNX| = 8.6e-6`) |
| **Residual FOV ONNX** | `logs/rsl_rl/sprout_left_jab_safety/2026-12-01_16-39-27_E1_jab_left_residual_trackrew_standfront_fov15k/2026-12-01_16-39-27_E1_jab_left_residual_trackrew_standfront_fov15k.onnx` (`model_14999.pt`) |
| Residual ONNX I/O | Inputs: `obs [1, 174]`, `time_step [1, 1]` -> Output: `actions [1, 27]` + bundled `motions/sprout_jab_left.npz` reference (`168` frames @ `50 Hz`; `max |PT - ONNX| = 3.1e-6`) |
| Obs normalization | **Inside both ONNX graphs** (running mean/std). Feed raw, unnormalized floats. |
| Action -> target | `a_res = clip(a_res_raw, -3.0, 3.0)`; `a_total = a_base + a_res`; `q_target = default_joint_pos + 0.25 * a_total` (rad) |
| Low-level PD | `Kp = 32.5 Nm/rad`, `Kd = 1.0 Nm·s/rad`, `dq_target = 0`, torque-clipped per `SPROUT_DEPLOYMENT.md` §6 |
| Safety training spec | Unsafeness threshold `0.7 m/s` peak normal impact velocity (`IMPACT_VELOCITY_THRESHOLD = 0.7`) |

> **CRITICAL TRAP — Bundled reference motion mismatch:**
> The **base ONNX** bundles a **668-frame** motion (`E1_jab_left_stand5`), whereas the **residual ONNX** bundles the **168-frame** left-jab motion (`motions/sprout_jab_left.npz`, `3.36 s` @ 50 Hz; training horizon `160` steps = `3.20 s`). Always read `joint_pos`, `joint_vel`, and `body_quat_w[0]` (`torso_link`) from the **RESIDUAL ONNX** (`res_onnx`), never from `base_onnx`. As in `SPROUT_DEPLOYMENT.md`, ignore `joint_stiffness`, `joint_damping`, and rounded `default_joint_pos` in ONNX metadata; use the exact 27-DOF table in `SPROUT_DEPLOYMENT.md` §2.

---

## 2. Complete 174-Dim Observation Vector

Every control step constructs a single `float32[174]` observation vector `obs`. The first 144 floats (`obs[:144]`) are passed to `base_onnx`, and all 174 floats (`obs[:174]`) are passed to `res_onnx`.

| Slice | Term | Dim | History | How to compute | Training noise / masking |
|---|---|---|---|---|---|
| `0:27` | `command` (`joint_pos`) | 27 | current | Reference `joint_pos[t]` from **residual ONNX** (absolute, **not** minus default) | none |
| `27:54` | `command` (`joint_vel`) | 27 | current | Reference `joint_vel[t]` from **residual ONNX** | none |
| `54:60` | `motion_anchor_ori_b` | 6 | current | `R = mat(q_torso_w⁻¹ ⊗ q_ref_torso_w')`, flattened `[R00, R01, R10, R11, R20, R21]` (first 2 columns, row-major) | `±0.05` uniform, 0–20 ms lag |
| `60:63` | `base_ang_vel` | 3 | current | Gyro (rad/s) in `imu_site` frame (`(-ωx, -ωy, ωz)` in `torso_link` axes) | `±0.2` uniform, 0–20 ms lag |
| `63:90` | `joint_pos` | 27 | current | `q_measured - DEFAULT_JOINT_POS` (27-joint MJCF order) | `±0.01` (+ `±0.01` encoder bias), 0–20 ms lag |
| `90:117` | `joint_vel` | 27 | current | `dq_measured` (rad/s) | `±0.5` uniform, 0–20 ms lag |
| `117:144` | `actions` (`last_total_action`) | 27 | current | **Previous step's `a_total = a_base + clip(a_res, -3.0, 3.0)`** (`0.0` on step 0) | none |
| `144:153` | `free_body_pos_b` | 9 (`3×3`) | `t-2, t-1, t` | Human torso center `[x, y, z]` (m) in `torso_link` frame; exact `0.0` if `vis == 0` | `1 ± U(0.10, 0.22)` per-element when visible; `0.0` outside FOV |
| `153:171` | `free_body_ori_b` | 18 (`3×6`) | `t-2, t-1, t` | `[R00, R01, R10, R11, R20, R21]` of `R_torso_human` (human torso rotation in `torso_link`); exact `0.0` if `vis == 0` | `1 ± U(0.10, 0.22)` per-element when visible; `0.0` outside FOV |
| `171:174` | `free_body_visible` | 3 (`3×1`) | `t-2, t-1, t` | `1.0` if human proxy/person detected in camera FOV & `[0.1, 3.0] m`, else `0.0` | none |

### Critical Observation Details

1. **`obs[117:144]` MUST be `last_total_action`, not `a_base` and not `a_res`.**
   In `ResidualJointPositionAction` (`actions.py`), both `actor_terms["actions"]` and the base policy read `last_total_action = a_base + (residual_scale / scale) * clip(a_res, -3.0, 3.0)` from the previous step (see `observations.py` `last_total_action` and `punch_safety_env_cfg.py` line 124). Feeding only `a_base` or `a_res` breaks closed-loop residual stability.
2. **History layout (`obs[144:174]`) is chronological: oldest -> newest (`[t-2, t-1, t]`).**
   Verified directly from `mjlab.utils.buffers.CircularBuffer.buffer` (`(batch, max_len, feat).reshape(batch, -1)`):
   - `obs[144:147]` = `pos[t-2]`, `obs[147:150]` = `pos[t-1]`, **`obs[150:153]` = `pos[t]` (newest)**
   - `obs[153:159]` = `ori[t-2]`, `obs[159:165]` = `ori[t-1]`, **`obs[165:171]` = `ori[t]` (newest)**
   - `obs[171]` = `vis[t-2]`, `obs[172]` = `vis[t-1]`, **`obs[173]` = `vis[t]` (newest)**
3. **Episode start backfill (`t = 0`).**
   `CircularBuffer.append()` on first step after reset fills all 3 history slots with `[x0, x0, x0]`. Replicate this exact backfill at policy start.
4. **Strict zero-masking & NaN sanitization.**
   When `vis == 0.0`, push exact `[0.0, 0.0, 0.0]` for `pos` and `[0.0]*6` for `ori` (do not emit stale pose). If depth returns `NaN`/`Inf` on all keypoints, treat `vis = 0.0` and push zeros (mirroring `nan_policy = "sanitize"`).

---

## 3. Coordinate Frames & `zed_camera_link -> torso_link` Kinematics

### 3.1 Exact Camera-to-Torso Forward Kinematics (`sprout.xml`)

`zed_camera_link` sits on the articulated head (`neck_yaw_joint` = joint index `11`, `neck_pitch_joint` = joint index `12`). Do **not** assume a fixed camera transform; evaluate the neck FK at every step from live joint encoders `(q[11], q[12])`.

From `~/sprout-model-v0.1.4/sprout.xml`:

| Transform | Translation `[x, y, z]` (m) | Rotation | Limits / Notes |
|---|---|---|---|
| `torso_link -> neck_link` | `[0.0036, 0.0, 0.318]` | `Rz(q_neck_yaw)` (axis `[0, 0, 1]`) | Joint idx `11`, `[-1.5708, +1.5708] rad` |
| `neck_link -> head_link` | `[0.0094, 0.02155, 0.044]` | `Ry(q_neck_pitch)` (axis `[0, 1, 0]`) | Joint idx `12`, `[-0.785398, +0.785398] rad` |
| `head_link -> zed_camera_link` | `[0.057246, -0.02155, 0.024283]` | Static `quat = [0.999048, 1.80595e-07, 0.0436197, 1.80595e-07]` (`w,x,y,z`) | Fixed `+5.00°` (`0.087267 rad`) pitch downward (`+Y` axis) |

At `neck_yaw = 0, neck_pitch = 0`:
`p_torso_cam = [0.070246, 0.0, 0.386283] m`, pitched `+5.00°` downward.

Let `T_torso_cam = T_torso_neck(q_yaw) @ T_neck_head(q_pitch) @ T_head_zed`, with rotation `R_torso_cam` and translation `p_torso_cam`:
```text
p_torso = R_torso_cam @ p_cam + p_torso_cam
R_torso_human = R_torso_cam @ R_cam_human
```

### 3.2 Camera Axis Convention & OpenCV Conversion

- **`zed_camera_link` (and `torso_link`) use ROS REP-103 axes:** `+X` forward, `+Y` left, `+Z` up.
- **ZED SDK native configuration:** Initialize with `sl.COORDINATE_SYSTEM.RIGHT_HANDED_Z_UP_X_FWD` so ZED point clouds / skeletons arrive directly in `zed_camera_link` coordinates.
- **OpenCV pinhole unprojection `(x_opt, y_opt, z_opt)`** (from `(u, v)` depth `d`, intrinsics `(fx, fy, cx, cy)` where `x_opt = (u - cx) * d / fx` right, `y_opt = (v - cy) * d / fy` down, `z_opt = d` forward):
  ```python
  p_cam = np.array([z_opt, -x_opt, -y_opt], dtype=np.float64)
  ```
- **Training FOV bounds** (`punch_safety_env_cfg.py` lines 35–38):
  - `hfov_deg = 110.0°` (`±55°` around `+X_cam`), `vfov_deg = 70.0°` (`±35°` around `+X_cam`)
  - `min_range = 0.10 m`, `max_range = 3.00 m` along `+X_cam`:
    `vis_pt = (x >= 0.1) & (x <= 3.0) & (|y| <= x * tan(55°)) & (|z| <= x * tan(35°))`
  - **Real ZED camera note:** Real camera lenses vary (e.g., ZED 2i 2.1mm is ~110° H × 70° V, ZED Mini ~90° H × 60° V). Any human visible inside the physical ZED image whose depth along `+X_cam` falls inside `[0.1, 3.0] m` (or within physical ZED minimum depth up to `3.0 m`) should trigger `visible = 1.0`. Do **not** artificially hide a valid real detection just because a sub-part exceeds `110°`.

### 3.3 Human Torso Proxy Geometry (`human_proxy.py`)

The simulation trained against a gravity-compensated rigid torso box `HUMAN_PROXY_HALF_EXTENTS = (0.12, 0.20, 0.38)` m (`0.24 m` chest depth × `0.40 m` shoulder width × `0.76 m` height):
- Human frame `+X_human`: outward chest normal (`0.24 m` thickness axis).
- Human frame `+Y_human`: human anatomical left axis (`l_shoulder - r_shoulder`, `0.40 m` width axis).
- Human frame `+Z_human`: upward vertical torso axis (`0.76 m` height axis).

Two critical offsets align a real human with this simulated box:
1. **Front-surface-to-center depth offset (`+0.12 m`):** Stereo depth returns the front surface of chest/clothing, whereas `free_body_pos_b` is the **box center**. Shift `pos_cam_center = pos_cam_surface + 0.12 * normalize(pos_cam_surface)`.
2. **Expected vertical coordinate (`pos_b.z`):** In training (`events.py`), `human_proxy` world center `z ∈ [0.76, 1.00] m` while standing `torso_link` is at `z ≈ 0.70 m`, so in `torso_link` coordinates a standing human torso center sits around **`pos_b.z ≈ +0.05 to +0.35 m`**.

---

## 4. Onboard Human Detection Pipeline

### 4.1 Recommended Primary Stack: `YOLO11-Pose` (TensorRT FP16) + ZED Stereo Depth

The residual policy was trained with **`10–22%` per-element multiplicative noise** (~`100–130 mm` error at punch range). Consequently, **low latency (`< 25 ms`, `>= 45–60 FPS`) and close-range partial-body stability (`0.45–0.85 m`, where hips and legs are outside the `70°` vertical FOV)** matter much more than millimeter mesh accuracy.

1. **ZED Camera Settings:**
   - Resolution & FPS: `HD720 @ 60 FPS` (minimum acceptable `30 FPS`).
   - Coordinate system: `RIGHT_HANDED_Z_UP_X_FWD` (or `IMAGE` + `optical_to_zed_cam()`).
   - Depth mode: `PERFORMANCE` or `NEURAL_LIGHT` (avoid heavy `NEURAL_PLUS` if it pushes ZED latency > 15 ms).
   - `depth_minimum_distance`: **`0.25–0.30 m`** for ZED 2i (2.1 mm) or **`0.10–0.15 m`** for ZED Mini. **Do not** leave at default `0.50 m`+, or punchline contacts at `0.45–0.60 m` will return `NaN` depth!
   - Enable depth aligned to the left RGB image (`VIEW.LEFT`, `MEASURE.XYZ` or `MEASURE.DEPTH`).
2. **Detector:**
   - Export `yolo11n-pose.pt` (or `yolo11s-pose.pt` on Orin NX / AGX Orin) to TensorRT FP16 at `640×640`:
     `yolo export model=yolo11n-pose.pt format=engine half=True imgsz=640 simplify=True`
   - Set Jetson power mode to `MAXN` and lock clocks with `sudo jetson_clocks`.
3. **3D Torso Keypoint Lifting & Robust Depth Sampling:**
   - Track COCO keypoints: `5 = left_shoulder`, `6 = right_shoulder`, `11 = left_hip`, `12 = right_hip` (requiring confidence `>= 0.35`).
   - For each valid `(u, v)`, sample depth in a `7×7` pixel patch centered at `(u, v)`:
     - Discard non-finite (`NaN`/`Inf`) and `d <= 0.20 m` (or inside robot self-mask if Sprout's left arm enters the left edge of the camera image).
     - Take the **median** (or 35th-percentile front-cluster median to reject background bleed behind thin shoulders).
     - **Outlier rejection across torso joints:** Reject any keypoint whose depth differs from the shoulder median by `> 0.35 m` (catches background wall bleed on a single loose hip/shoulder keypoint).
   - **Torso Position (`pos_cam_center` / `pos_b`):**
     - **Case A (4-keypoint mode: both shoulders + >= 1 valid hip, or 2 hips):** `pos_surface = mean(valid_torso_kpts)`, then add `+0.12 m` along camera ray `pos_surface / ||pos_surface||`. Transform to `torso_link` via `T_torso_cam`.
     - **Case B (Close-range shoulders-only fallback: both shoulders valid, hips out of frame or depth-invalid):**
       - `pos_surface = 0.5 * (p_lsh + p_rsh)` in `zed_camera_link`.
       - Add `+0.12 m` along ray, transform to `torso_link`.
       - Shift downward by **`0.22 m`** along world vertical up expressed in `torso_link` frame (`z_up_torso = -g_torso = -R_torso_w.T @ [0, 0, -1]`): `pos_b = pos_sh_torso - 0.22 * z_up_torso` (accounts for chest center sitting ~22 cm below shoulder line).
     - **Case C (Single-shoulder / extreme close `<= 0.50 m` or depth `NaN` fallback):**
       - Either use `YOLO11n-Seg` binary person mask median depth, **or** if depth drops out completely at `< 0.35 m` while both 2D shoulders are detected, estimate metric distance from adult biacromial shoulder span `z_est ≈ fx * 0.40 / hypot(u_lsh - u_rsh, v_lsh - v_rsh)`. (Log a warning flag when using monocular fallback.)
   - **Torso Orientation (`R_torso_human`):**
     - Transform `p_lsh` and `p_rsh` into `torso_link`.
     - Let `z_human = z_up_torso` (unit world up in `torso_link` from IMU `R_torso_w.T @ [0, 0, 1]`).
     - Project shoulder span horizontal: `v_lr = (p_lsh_torso - p_rsh_torso)`; `v_lr -= dot(v_lr, z_human) * z_human`.
     - If `||v_lr|| > 0.08 m`:
       - `y_human = v_lr / ||v_lr||` (anatomical left of human)
       - `x_human = cross(y_human, z_human)` (anatomical chest forward; verified `det([x, y, z]) = +1`)
     - Else (person turned completely edge-on, `< 8 cm` horizontal shoulder separation): hold last valid `R_torso_human` or align `x_human` horizontally along camera ray `normalize(proj_perp_z(pos_b))`, `y_human = cross(z_human, x_human)`.
     - Pack **`ori_b = R_torso_human[:, :2].reshape(6)`** (columns `0` and `1` flattened row-major: `[R00, R01, R10, R11, R20, R21]`).
4. **Target Selection (Multi-Person & Self-Occlusion Guard):**
   - Filter out invalid candidates with `pos_cam[0] < 0.1` or `> 3.0 m`, or candidates smaller than `0.15 m` in pixel height that correspond to false detections.
   - Ignore detections whose projected torso 3D point falls inside Sprout's own left-arm reach bubble `< 0.25 m` in front of `zed_camera_link` with bbox smaller than `120 px` (or mask out pixels inside projected robot arm links).
   - Among remaining humans in `[0.1, 3.0] m`, select the **nearest human to `torso_link`** (`argmin ||pos_b[:2]||`).
5. **Filtering & Watchdog:**
   - Apply a light One-Euro filter (`min_cutoff ≈ 1.5–2.0 Hz`, `beta ≈ 0.3–0.5`) to `pos_b` and torso yaw **only when consecutive frames have `visible == 1.0`**; reset the filter whenever `visible` transitions `0 -> 1` so re-entry has zero lag. Never apply heavy moving-average smoothing (causes delayed braking).
   - Attach monotonic timestamp `t_det_ns`. In the 50 Hz loop, compute `age_ms = (now_ns - t_det_ns) * 1e-6`:
     - If `age_ms <= 80 ms`: use current detection normally.
     - If `80 ms < age_ms <= 160 ms`: log `[WARN] perception stale` (hold last state at most 1–2 ticks if already braking, or mark degraded).
     - If `age_ms > 160 ms` during an active punch: **raise perception watchdog fault -> zero residual/abort punch or trigger safe stop**. Do not silently punch blindly into stale space.

### 4.2 Alternatives

| Option | When to use | Notes / caveats |
|---|---|---|
| **ZED SDK Body Tracking (`BODY_34`, `HUMAN_BODY_FAST`, `enable_body_fitting=True`)** | Fastest same-day bring-up with no custom TensorRT model | Disable or minimize SDK temporal smoothing (`prediction_timeout_s`, skeleton smoothing `0.0–0.2`) to cut lag. Watch carefully for dropouts at `0.45–0.70 m` when lower body leaves FOV. |
| **YOLO11-Seg + ZED `ingestCustomMaskObjects()`** | If shoulders leave image at ultra-close `< 0.50 m` range | Uses binary pixel mask so background walls never bleed into depth; estimate torso yaw from horizontal PCA of masked point cloud (180° flip ambiguity is safe since `human_proxy` is symmetric). |

---

## 5. Dual-ONNX Residual Inference & Action Mixing

Exact match to `ResidualJointPositionAction.process_actions` (`actions.py` lines 148–173):

```python
a_base_obs = obs_174[:144]                                    # Base actor obs slice
a_base     = base_onnx(a_base_obs, time_step=0.0)["actions"]  # 27 floats
a_res_raw  = res_onnx(obs_174, time_step=float(t))["actions"] # 27 floats
a_res      = np.clip(a_res_raw, -3.0, 3.0)                    # residual_clip = 3.0
a_total    = a_base + a_res                                   # residual_scale / scale = 0.25 / 0.25 = 1.0
q_target   = DEFAULT_JOINT_POS + 0.25 * a_total               # rad, 27 joints
last_total_action = a_total                                   # feeds obs[117:144] on step t+1
```

Hardware safeguards:
- If you clamp `q_target` to MJCF joint limits before sending to motor drivers, **keep `last_total_action = a_total` unclipped** (before `q_target` clamping, after `residual_clip = 3.0`), matching training.
- Rate/torque protection: send `q_target` with `Kp = 32.5 Nm/rad`, `Kd = 1.0 Nm·s/rad`, `dq_target = 0`, matching `SPROUT_DEPLOYMENT.md` §5–6.

---

## 6. Runtime Loop, Startup/Shutdown & Safety Stops

### 6.1 Decoupled Two-Thread Loop

- **Thread 1 (Perception @ 60 Hz):** Grabs ZED frame + aligned depth (`t_cam`), runs YOLO11-Pose TensorRT, samples `7×7` median depth, keeps 2D/3D points in `zed_camera_link`, writes `CameraHumanDet(timestamp_ns, visible, pos_lsh_cam, pos_rsh_cam, pos_lhip_cam, pos_rhip_cam, depth_mode)` into a lock-protected slot (transform to `torso_link` inside the 50 Hz RT thread using the **exact synchronized `q[11:13]` and `q_torso_w`** from that control tick — or sample `(q[11:13], R_torso_w)` closest to `t_cam` for fast head motion!).
  > **Timing tip:** During a fast jab, if `neck_yaw` rotates quickly, transforming `p_cam -> torso_link` with the encoder/IMU reading timestamped at `t_cam` rather than `t_control` prevents `neck_yaw` motion lag from appearing as box velocity!
- **Thread 2 (Control @ 50 Hz, 20 ms period):**
  1. Read IMU `(q_imu_w, gyro_raw)` and 27 joint encoders `(q, dq)`.
  2. Read latest `CameraHumanDet`; check age (`<= 80 ms`) and finite bounds.
  3. Transform detected torso `(pos_b, ori_b)` into `torso_link`, apply `[0.1, 3.0] m` range check, zero-mask if invalid/out-of-range.
  4. Push `(pos_b, ori_b, vis)` into the 3-frame chronological history buffer (backfill `[x0, x0, x0]` on `t == 0`).
  5. Fetch reference `joint_pos[t]`, `joint_vel[t]`, `body_quat_w[0]` from **`res_onnx`** (heading-aligned by `Δ`).
  6. Assemble `obs_174`, run `base_onnx` + `res_onnx`, compute `q_target`, send to PD controllers, save `last_total_action = a_total`, increment `t += 1`.

### 6.2 Startup & End of Motion

1. **Inspecting frame 0 of `sprout_jab_left`:** Frame 0 is a **left-jab guard stance** (bent knees `~0.49 rad`, elbows bent `-1.84 / +2.11 rad`, `max|dq_ref| ≈ 0.016 rad/s`), **not** T-pose and **not** `DEFAULT_JOINT_POS`.
2. Before engaging RL control, linearly interpolate all 27 joints smoothly over `2.0–3.0 s` from current pose to `ref["joint_pos"][0]` under PD control (with robot supported / balanced), hold `0.3 s` to settle.
3. Compute heading alignment offset: `Δ = yaw(q_torso_w) - yaw(q_ref_torso_w[0])` and apply `q_ref_aligned = Rz(Δ) ⊗ q_ref_torso_w[t]` for every step `t`.
4. Reset `last_total_action = np.zeros(27)`, reset the 3-frame FOV history buffer, run at `t = 0 .. 160` (`3.20 s`, clamped inside ONNX at max index `167`).
5. At `t >= 160` (end of jab cycle), hold final guard pose briefly and smoothly ramp back to `DEFAULT_JOINT_POS` / standing controller.

### 6.3 Onboard Safety Stops

Trigger immediate e-stop / damping mode (`Kp = 0, Kd > 0`) if any of the following occur:
1. **Gravity tilt termination:** `|g_ref_z - g_robot_z| > 0.8` (same as `SPROUT_DEPLOYMENT.md` §7). Note `ee_body_pos` termination was intentionally **removed** in safety training so the residual policy can brake/pull back the left arm without triggering a false stop.
2. **Perception watchdog timeout:** Camera/detector thread stalls (`age_ms > 160 ms`) while `t < 160`.
3. **NaN / Inf guard:** Any non-finite value in `q`, `dq`, `q_imu_w`, `a_base`, or `a_res`.
4. **Unexpected joint jump:** `|q_target - q_measured| > 1.2 rad` on non-compliant axes or sustained saturation against hardware stop.

---

## 7. Staged Onboard Bring-Up Checklist (for the Deploying Agent)

Complete in strict order; do not skip stages:

1. **Stage 0 — Offline Dual-ONNX Parity (Zero Hardware):**
   Run the Section 8 reference script offline (`dummy` inputs + replayed perception log); confirm `144`-dim base + `174`-dim residual inference time `< 5 ms` on Orin, reference length `168` frames, and exact match to `model_29999.pt` / `model_14999.pt`.
2. **Stage 1 — Perception Bench Validation (Motors Disabled):**
   Run the ZED + YOLO11-Pose node live and verify **every** Pre-Flight Acceptance Gate in [HUMAN_DETECTION_DEBUGGING.md](HUMAN_DETECTION_DEBUGGING.md) §2 (sign test, neck sweep stationarity `< 5 cm`, close-range `0.50 m` test, empty-room `visible == 0.0` & exact zeros, latency `<= 25 ms`).
3. **Stage 2 — Suspended / Gantry Policy Dry-Run (Motors Active, Feet Unloaded):**
   - Run with empty FOV (`vis = 0`): confirm Sprout executes the clean left jab matching the base policy (`a_res` stays near nominal, `FOV: OUT`).
   - Place a foam target or stand at `r ≈ 0.55–0.70 m` along the punchline (`+60°` to `+80°` left): confirm `vis = 1`, `neck_yaw` turns slightly left toward the target, and the left arm smoothly slows/redirects instead of punching full speed.
4. **Stage 3 — Standing Run with Foam/Cardboard Box (`60 kg`-sized visual target):**
   Test `r = 0.70 m` then `r = 0.55 m` static and slow-moving box trajectories while recording telemetry (§5 of debugging doc). Verify zero falls and soft contact.
5. **Stage 4 — Live Human Trial:**
   Stand outside keepout (`>= 0.55 m`), dedicate a second operator to the physical e-stop, inspect telemetry logs after every trial.

---

## 8. Verified Pure-NumPy Reference Implementation

Exact drop-in implementation of `zed_cam_to_torso_fk`, 3D torso estimation (`4-kpt` + `shoulders-only` close-range fallback), chronological 3-frame `CircularBuffer` backfill/masking, and dual-ONNX residual mixing (`a_base + clip(a_res, -3.0, 3.0)`):

```python
from __future__ import annotations

import math
import numpy as np
import onnx
import onnxruntime as ort

DEFAULT_JOINT_POS = np.array([
    0.0, -0.06981317, 0.0, 0.0, 0.122173048, -0.034906585,
    -0.06981317, 0.0, 0.0, 0.122173048, -0.034906585,
    0.0, 0.0,
    0.073303829, -1.420698011, 0.212930169, -0.174532925, 0.0, 0.0, 0.0,
    0.073303829, 1.420698011, 0.212930169, 0.174532925, 0.0, 0.0, 0.0,
], dtype=np.float64)

ACTION_SCALE = 0.25
RESIDUAL_SCALE = 0.25
RESIDUAL_CLIP = 3.0
BASE_OBS_DIM = 144
RES_OBS_DIM = 174
ANCHOR_BODY_IDX = 0          # torso_link is body 0 of ONNX body_names
NECK_YAW_JOINT_IDX = 11
NECK_PITCH_JOINT_IDX = 12

# Exact ZED kinematics from ~/sprout-model-v0.1.4/sprout.xml
_P_TORSO_NECK = np.array([0.0036, 0.0, 0.318], dtype=np.float64)
_P_NECK_HEAD = np.array([0.0094, 0.02155, 0.044], dtype=np.float64)
_P_HEAD_ZED = np.array([0.057246, -0.02155, 0.024283], dtype=np.float64)
_Q_HEAD_ZED = np.array([0.999048, 1.80595e-07, 0.0436197, 1.80595e-07], dtype=np.float64)  # (w, x, y, z)

HUMAN_HALF_DEPTH_M = 0.12          # HUMAN_PROXY_HALF_EXTENTS[0]: surface-to-center depth offset
SHOULDER_TO_TORSO_MID_M = 0.22     # Vertical drop from shoulder midpoint to torso center
DETECTION_MIN_RANGE_M = 0.10
DETECTION_MAX_RANGE_M = 3.00


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.asarray(q, dtype=np.float64) * np.array([1.0, -1.0, -1.0, -1.0], dtype=np.float64)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def zed_cam_to_torso_fk(neck_yaw: float, neck_pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact FK from zed_camera_link to torso_link: p_torso = R @ p_cam + p."""
    r_z = _rot_z(float(neck_yaw))
    r_y = _rot_y(float(neck_pitch))
    r_head_zed = quat_to_mat(_Q_HEAD_ZED)

    p_torso_head = _P_TORSO_NECK + r_z @ _P_NECK_HEAD
    r_torso_head = r_z @ r_y

    p_torso_zed = p_torso_head + r_torso_head @ _P_HEAD_ZED
    r_torso_zed = r_torso_head @ r_head_zed
    return r_torso_zed, p_torso_zed


def optical_to_zed_cam(p_opt: np.ndarray) -> np.ndarray:
    """Convert OpenCV optical point (x right, y down, z forward) to zed_camera_link (+X fwd, +Y left, +Z up)."""
    x_opt, y_opt, z_opt = p_opt
    return np.array([z_opt, -x_opt, -y_opt], dtype=np.float64)


def compute_torso_box_in_torso_frame(
    p_lsh_cam: np.ndarray | None,
    p_rsh_cam: np.ndarray | None,
    p_lhip_cam: np.ndarray | None,
    p_rhip_cam: np.ndarray | None,
    neck_yaw: float,
    neck_pitch: float,
    torso_quat_w: np.ndarray,
    prev_ori_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build (pos_b[3], ori_b_6d[6], visible) in torso_link frame from 3D keypoints in zed_camera_link.

    Supports both 4-keypoint mode (shoulders + >=1 hip) and close-range shoulders-only fallback.
    Returns exact zeros for (pos_b, ori_b_6d) when invalid, NaN, or outside [0.1, 3.0] m.
    """
    zero_pos = np.zeros(3, dtype=np.float64)
    zero_ori = np.zeros(6, dtype=np.float64)

    def _valid(p: np.ndarray | None) -> bool:
        return p is not None and p.shape == (3,) and bool(np.all(np.isfinite(p))) and float(p[0]) > 0.05

    if not (_valid(p_lsh_cam) and _valid(p_rsh_cam)):
        return zero_pos, zero_ori, 0.0

    assert p_lsh_cam is not None and p_rsh_cam is not None
    hips = [p for p in (p_lhip_cam, p_rhip_cam) if _valid(p)]
    r_torso_cam, p_torso_cam = zed_cam_to_torso_fk(neck_yaw, neck_pitch)

    # World-up axis expressed in torso_link frame via IMU orientation.
    r_torso_w = quat_to_mat(torso_quat_w)
    z_up_torso = r_torso_w.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_norm = float(np.linalg.norm(z_up_torso))
    if not math.isfinite(z_norm) or z_norm < 1e-6:
        return zero_pos, zero_ori, 0.0
    z_up_torso = z_up_torso / z_norm

    if hips:
        surface_cam = np.mean([p_lsh_cam, p_rsh_cam, *hips], axis=0)
        v_drop = 0.0
    else:
        surface_cam = 0.5 * (p_lsh_cam + p_rsh_cam)
        v_drop = SHOULDER_TO_TORSO_MID_M

    ray_norm = float(np.linalg.norm(surface_cam))
    if not math.isfinite(ray_norm) or ray_norm < 1e-5:
        return zero_pos, zero_ori, 0.0

    # Offset from front skin surface to 0.24 m torso box center along camera ray.
    center_cam = surface_cam + HUMAN_HALF_DEPTH_M * (surface_cam / ray_norm)
    x_cam_depth = float(center_cam[0])
    if x_cam_depth < DETECTION_MIN_RANGE_M or x_cam_depth > DETECTION_MAX_RANGE_M:
        return zero_pos, zero_ori, 0.0

    pos_b = r_torso_cam @ center_cam + p_torso_cam - v_drop * z_up_torso

    # Upright human frame in torso_link: +Y_human = human's anatomical left (l_shoulder - r_shoulder),
    # +X_human = y_human x z_up (chest normal), +Z_human = z_up -> det(R) = +1.
    p_lsh_t = r_torso_cam @ p_lsh_cam + p_torso_cam
    p_rsh_t = r_torso_cam @ p_rsh_cam + p_torso_cam
    v_lr = p_lsh_t - p_rsh_t
    v_lr_horiz = v_lr - np.dot(v_lr, z_up_torso) * z_up_torso
    lr_norm = float(np.linalg.norm(v_lr_horiz))

    if lr_norm > 0.08:
        y_human = v_lr_horiz / lr_norm
        x_human = np.cross(y_human, z_up_torso)
        x_human = x_human / np.linalg.norm(x_human)
        r_human = np.column_stack([x_human, y_human, z_up_torso])
    elif prev_ori_mat is not None:
        r_human = prev_ori_mat
    else:
        ray_t = pos_b - p_torso_cam
        ray_horiz = ray_t - np.dot(ray_t, z_up_torso) * z_up_torso
        rh_norm = float(np.linalg.norm(ray_horiz))
        if rh_norm < 1e-5:
            return zero_pos, zero_ori, 0.0
        x_human = ray_horiz / rh_norm
        y_human = np.cross(z_up_torso, x_human)
        y_human = y_human / np.linalg.norm(y_human)
        r_human = np.column_stack([x_human, y_human, z_up_torso])

    ori_b_6d = r_human[:, :2].reshape(-1)  # [R00, R01, R10, R11, R20, R21] row-major
    if not (np.all(np.isfinite(pos_b)) and np.all(np.isfinite(ori_b_6d))):
        return zero_pos, zero_ori, 0.0
    return pos_b, ori_b_6d, 1.0


class SproutSafetyResidualController:
    """Dual-ONNX runner matching Safety-Left-Jab-Residual-FOV-Sprout-v0."""

    def __init__(self, base_onnx_path: str, res_onnx_path: str, providers: list[str] | None = None) -> None:
        prov = providers or ["CPUExecutionProvider"]
        self.base_sess = ort.InferenceSession(base_onnx_path, providers=prov)
        self.res_sess = ort.InferenceSession(res_onnx_path, providers=prov)
        m_res = onnx.load(res_onnx_path)
        self.num_frames = next(
            i.dims[0] for i in m_res.graph.initializer if i.name.split(".")[0] == "joint_pos"
        )
        self._res_out_names = [o.name for o in self.res_sess.get_outputs()]
        self.reset()

    def reset(self) -> None:
        self.last_total_action = np.zeros(27, dtype=np.float64)
        self.pos_hist = np.zeros((3, 3), dtype=np.float64)   # oldest [0] .. newest [2]
        self.ori_hist = np.zeros((3, 6), dtype=np.float64)
        self.vis_hist = np.zeros((3, 1), dtype=np.float64)
        self._hist_initialized = False

    def reference(self, t: int) -> dict[str, np.ndarray]:
        """Read reference motion at frame t from RESIDUAL ONNX (never from base_onnx)."""
        t_clamped = float(min(max(t, 0), self.num_frames - 1))
        out = self.res_sess.run(
            None,
            {
                "obs": np.zeros((1, RES_OBS_DIM), dtype=np.float32),
                "time_step": np.array([[t_clamped]], dtype=np.float32),
            },
        )
        return {name: val[0].astype(np.float64) for name, val in zip(self._res_out_names, out)}

    def _push_perception_history(self, pos_b: np.ndarray, ori_b: np.ndarray, visible: float) -> None:
        if (visible <= 0.5) or (not np.all(np.isfinite(pos_b))) or (not np.all(np.isfinite(ori_b))):
            pos_val = np.zeros(3, dtype=np.float64)
            ori_val = np.zeros(6, dtype=np.float64)
            vis_val = np.array([0.0], dtype=np.float64)
        else:
            pos_val = np.asarray(pos_b, dtype=np.float64)
            ori_val = np.asarray(ori_b, dtype=np.float64)
            vis_val = np.array([1.0], dtype=np.float64)

        if not self._hist_initialized:
            # Matches mjlab CircularBuffer first-push backfill: [x0, x0, x0].
            self.pos_hist[:] = pos_val[None, :]
            self.ori_hist[:] = ori_val[None, :]
            self.vis_hist[:] = vis_val[None, :]
            self._hist_initialized = True
        else:
            self.pos_hist[:-1] = self.pos_hist[1:]
            self.pos_hist[-1] = pos_val
            self.ori_hist[:-1] = self.ori_hist[1:]
            self.ori_hist[-1] = ori_val
            self.vis_hist[:-1] = self.vis_hist[1:]
            self.vis_hist[-1] = vis_val

    def build_obs(
        self,
        ref: dict[str, np.ndarray],
        torso_quat_w: np.ndarray,
        gyro_imu: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        pos_b: np.ndarray,
        ori_b: np.ndarray,
        visible: float,
    ) -> np.ndarray:
        """Assemble raw 174-dim actor observation (apply heading alignment to ref['body_quat_w'] first)."""
        self._push_perception_history(pos_b, ori_b, visible)
        rel = quat_mul(quat_conj(torso_quat_w), ref["body_quat_w"][ANCHOR_BODY_IDX])
        return np.concatenate([
            ref["joint_pos"],                             # 0:27
            ref["joint_vel"],                             # 27:54
            quat_to_mat(rel)[:, :2].reshape(-1),          # 54:60
            gyro_imu,                                     # 60:63
            joint_pos - DEFAULT_JOINT_POS,                # 63:90
            joint_vel,                                    # 90:117
            self.last_total_action,                       # 117:144  <- total action, NOT base/res alone
            self.pos_hist.reshape(-1),                    # 144:153  <- [t-2, t-1, t]
            self.ori_hist.reshape(-1),                    # 153:171  <- [t-2, t-1, t]
            self.vis_hist.reshape(-1),                    # 171:174  <- [t-2, t-1, t]
        ]).astype(np.float64)

    def act(self, obs_174: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run dual-ONNX inference and return (q_target, a_base, a_res_clipped)."""
        obs_174_f32 = np.nan_to_num(obs_174, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)[None]
        obs_144_f32 = obs_174_f32[:, :BASE_OBS_DIM]
        t_base = np.array([[0.0]], dtype=np.float32)
        t_res = np.array([[float(min(max(t, 0), self.num_frames - 1))]], dtype=np.float32)

        a_base = self.base_sess.run(["actions"], {"obs": obs_144_f32, "time_step": t_base})[0][0].astype(np.float64)
        a_res_raw = self.res_sess.run(["actions"], {"obs": obs_174_f32, "time_step": t_res})[0][0].astype(np.float64)
        a_res = np.clip(a_res_raw, -RESIDUAL_CLIP, RESIDUAL_CLIP)

        a_total = a_base + (RESIDUAL_SCALE / ACTION_SCALE) * a_res
        self.last_total_action = a_total
        q_target = DEFAULT_JOINT_POS + ACTION_SCALE * a_total
        return q_target, a_base, a_res
```
