# Sprout Sim2Real Changes & ONNX Transfer Manifest (2026-12-07)

This document details **every model, physics, observation, reward, and operational change** since the previous Sprout sim2real deployment package documented in [`SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md`](SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md) (2026-12-02, which shipped `2026-11-30_01-17-37_E1_jab_left_stand5` + `2026-12-01_16-39-27_E1_jab_left_residual_trackrew_standfront_fov15k`).

All five new verified ONNX policies are bundled in `onnx_transfer_2026-12-07/` (and `onnx_transfer_2026-12-07.tar.gz`) together with a standalone verification script (`verify_onnx_transfer.py`), `manifest.json`, `SHA256SUMS.txt`, and copies of the baseline deployment docs (`docs/`).

---

## 1. Transfer Bundle Inventory & Pairing Matrix

> **CRITICAL — NEVER MIX PRE-FAUNALAB AND FAUNALAB MODELS.**
> All five policies below were trained on the updated `fauna-lab` Sprout model (`robot.xml` + `sprout-motor-params`). Never pair an older `2026-11-30` base ONNX with a `2026-12-04+` residual ONNX (or vice versa), and never cross-pair a Left-Jab base with an Arms-Out residual.

| Bundle File | Role / Task | Obs → Act | Bundled Motion (Frames @ 50 Hz) | Pairs With | Verified `max \|PT - ONNX\|` | CPU ORT Latency (mean / p95) | SHA256 (prefix) |
|---|---|---:|---|---|---:|---:|---|
| `01_jab_base_faunalab.onnx` | Left-Jab Base (`faunalab`, `model_29999.pt`) | `144 → 27` | `E1_jab_left_stand5_faunalab` (`668`, `13.36 s`) | Standalone, or base for `02`, `03` | `6.68e-06` | `0.018 / 0.019 ms` | `4c44c069c417` |
| `02_jab_residual_lagrangian.onnx` | **Left-Jab Residual — Lagrangian + Safety Critic (Primary)** (`model_14999.pt`) | `174 → 27` | `sprout_jab_left_faunalab` (`168`, `3.36 s`) | `01_jab_base_faunalab.onnx` | `2.03e-06` | `0.023 / 0.039 ms` | `3e5bb2e10ba1` |
| `03_jab_residual_reward_only.onnx` | Left-Jab Residual — Reward-Only Ablation (`λ = 0`, no Safety Critic) (`model_14999.pt`) | `174 → 27` | `sprout_jab_left_faunalab` (`168`, `3.36 s`) | `01_jab_base_faunalab.onnx` | `3.30e-07` | `0.019 / 0.021 ms` | `585bcbdb8ef6` |
| `04_arms_out_base.onnx` | Arms-Out Base (`sprout_stand_arms_raised`, `model_29999.pt`) | `144 → 27` | `sprout_stand_arms_raised` (`500`, `10.00 s`) | Standalone, or base for `05` | `3.81e-06` | `0.019 / 0.021 ms` | `ff47ce0b5de1` |
| `05_arms_out_residual_lagrangian.onnx` | **Arms-Out Residual — Lagrangian + Safety Critic** (`model_14999.pt`) | `174 → 27` | `sprout_stand_arms_raised_hold` (`350`, `7.00 s`) | `04_arms_out_base.onnx` | `2.03e-06` | `0.020 / 0.022 ms` | `9d2621a5019c` |

Valid dual-ONNX deployment pairs (combined CPU `onnxruntime` single-thread latency `0.043–0.044 ms` mean, `0.046–0.049 ms` p95):
1. **Left-Jab Primary (`lagrangian`):** `01_jab_base_faunalab.onnx` + `02_jab_residual_lagrangian.onnx`
2. **Left-Jab Ablation (`reward_only`):** `01_jab_base_faunalab.onnx` + `03_jab_residual_reward_only.onnx`
3. **Arms-Out Primary (`lagrangian`):** `04_arms_out_base.onnx` + `05_arms_out_residual_lagrangian.onnx`

Source W&B runs and training checkpoints are recorded in full in `onnx_transfer_2026-12-07/manifest.json`.

---

## 2. What Did NOT Change (Drop-In Onboard I/O Compatibility)

Your existing onboard `SproutSafetyResidualController` and ZED + YOLO11-Pose perception pipeline from `SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md` require **zero observation or action code changes** to run all three pairs above:

- **Control & physics timing:** Still **50 Hz** control (`dt = 0.02 s`), `200 Hz` physics (`decimation = 4`).
- **27-DOF joint order, default pose & limits:** Identical MJCF joint ordering (`SPROUT_JOINT_NAMES`), identical `DEFAULT_JOINT_POS`, and **zero joint range diffs** between old `sprout.xml` and new `fauna-lab/robot.xml`.
- **Action scaling & dual-ONNX mixing:** Still `ACTION_SCALE = 0.25`, `RESIDUAL_SCALE = 0.25`, `RESIDUAL_CLIP = 3.0`, `a_total = a_base + clip(a_res, -3.0, 3.0)`, `q_target = DEFAULT_JOINT_POS + 0.25 * a_total`.
- **Low-level PD gains & torque-speed bounds:** Still **`Kp = 32.5 Nm/rad`, `Kd = 1.0 Nm·s/rad`**, `dq_target = 0`, and identical `effort_limit`, `saturation_effort`, and `velocity_limit` per motor class.
- **Observation vector layout (`144`-dim base / `174`-dim residual):**
  - `obs[0:144]` exact same layout (`command[0:54]`, `motion_anchor_ori_b[54:60]`, `base_ang_vel[60:63]`, `joint_pos[63:90]`, `joint_vel[90:117]`, `actions[117:144] = last_total_action`).
  - `obs[144:174]` exact same 3-frame chronological history `[t-2, t-1, t]` (`free_body_pos_b[144:153]`, `free_body_ori_b[153:171]`, `free_body_visible[171:174]`), first-step `[x0, x0, x0]` backfill, and strict `0.0` zero-masking when `visible == 0.0`.
  - Obs normalizers remain embedded inside each ONNX graph (feed raw unnormalized floats).
- **ZED Camera FK & FOV bounds:** `torso_link -> neck_link -> head_link -> zed_camera_link` translations (`[0.0036, 0, 0.318]`, `[0.0094, 0.02155, 0.044]`, `[0.057246, -0.02155, 0.024283]`) and fixed `+5.00°` downward pitch (`quat = [0.999048, 0, 0.043619, 0]`) are **unchanged** in `fauna-lab/robot.xml`. Training FOV bounds remain `110° H × 70° V`, `[0.1, 3.0] m`.
- **IMU frame & gyro sign convention:** `fauna-lab/robot.xml` removed the standalone `<site name="imu_site">` and placed `quat="0 0 0 1"` on `imu_link` (with `z` shifted by `+0.78 mm`: `0.05085 -> 0.05163`). `sprout.py` attaches `imu_site` directly to `imu_link` with identity `quat=[1, 0, 0, 0]`, so `imu_site` orientation and the gyro axis flip `(-ωx, -ωy, ωz)` are **unchanged**.
- **Safety threshold & human proxy dimensions:** Still `IMPACT_VELOCITY_THRESHOLD = 0.7 m/s` and `HUMAN_PROXY_HALF_EXTENTS = (0.12, 0.20, 0.38)` m (keep the `+0.12 m` surface-to-center ray offset in perception).

---

## 3. Concrete Changes Since Last Sim2Real Setup (2026-12-02)

### A. Robot Model & Motor Dynamics Upgraded to `fauna-lab`

The training robot switched from legacy `~/sprout-model-v0.1.4/sprout.xml` + guessed armatures to `fauna-lab/assets/robots/sprout/robot.xml` + `fauna-lab/packages/sprout-motor-params`:

| Parameter | Previous Sim2Real (`2026-12-02`) | New Bundle (`2026-12-07`) | Hardware / Deployment Impact |
|---|---|---|---|
| MJCF model | `~/sprout-model-v0.1.4/sprout.xml` (`24.9403 kg`, `62` geoms) | `fauna-lab/.../robot.xml` (`25.0142 kg`, `118` geoms) | Updated masses/inertias across 42 links; massless dummy sensor links (`0.001 -> 0.0 kg`); multi-geom feet (`foot_link_collision_[0-9]+`) |
| Passive MJCF `dof_damping` | `0.10 Nm·s/rad` on all 27 joints | **`0.00 Nm·s/rad`** | Matches `fauna-lab`; all joint damping in sim comes purely from PD `Kd = 1.0` |
| `motor-xl` armature (`48V-EC-A6408`: hip pitch/roll, knee, ankle) | `0.0068 kg·m²` (guess) | **`0.03875 kg·m²`** (`5.7×`, vendor) | Much closer match to real lower-body rotor reflected inertia |
| `motor-l` armature (`48V-EC-A4310`: shoulder pitch, hip yaw, waist yaw) | `0.0068 kg·m²` (guess) | **`0.024624 kg·m²`** (`3.6×`, vendor) | Much closer match to real shoulder/waist reflected inertia |
| `motor-m / s / xs` armature | `0.027 kg·m²` | `0.027 kg·m²` (unchanged) | Unchanged |
| Nominal bus voltage | `54.6 V` | `48.0 V` | Torque-speed clip (`effort_limit`, `saturation_effort`, `velocity_limit`) unchanged |
| **Actuator command delay** (`DELAY_MIN_LAG..MAX_LAG`) | `2–5` physics steps (**`10–25 ms`**) | **`1–2` physics steps (`5–10 ms`)** | Matches `fauna-lab SIM_MOTOR_PROPERTIES`. **Keep onboard control-to-driver command latency `<= 10 ms`.** |

### B. Simulated Perception Delay Added to Box Observations (`obs[144:174]`)

- **Previous (`2026-12-01`):** `free_body_pos_b`, `free_body_ori_b`, and `free_body_visible` had **`delay_min_lag = 0, delay_max_lag = 0`** (zero simulated perception lag).
- **New (`02`, `03`, `05`):** All three box observation terms are trained with per-env randomized **`delay_min_lag = 1, delay_max_lag = 2` policy steps (`20–40 ms`)** on top of the `10–22%` per-element multiplicative noise (`SignedUniformScaleNoiseCfg`).
- **Onboard implication:** Real ZED + YOLO11-Pose glass-to-obs latency of **`20–40 ms` is now explicitly in-distribution**. Do **not** add extra smoothing or artificial buffering delay on top of the detector; keep the existing `> 160 ms` perception watchdog.

### C. Residual Action Squared-L2 Penalty Added (`residual_action_l2`)

- **Previous (`2026-12-01`):** Only `residual_action_norm` (`-0.1 * ||a_res||_2`).
- **New (`02`, `03`, `05`):** Added **`residual_action_l2` (`-0.1 * sum(a_res^2)`)** alongside `residual_action_norm` (`-0.1`), producing visibly smoother, lower-peak residual commands on hardware while keeping clear-FOV motion tracking crisp.

### D. Left-Jab Residual Policies: Lagrangian Primary (`02`) vs Reward-Only Ablation (`03`)

Both `02_jab_residual_lagrangian.onnx` and `03_jab_residual_reward_only.onnx` share identical architecture, `01_jab_base_faunalab.onnx` base, rewards, terminations, and bundled `168`-frame `sprout_jab_left_faunalab.npz` reference motion (`max |Δq| = 0.0` vs the legacy `sprout_jab_left.npz`; **still always read `ref` from the residual ONNX, never from `01`'s 668-frame motion**).

| Eval Suite (`Safety-Left-Jab-Residual-FOV-Sprout-v0`, noisy + 1–2 step delay) | `01` Base Only (Unsafe / p95 `v`) | `02` Lagrangian (Primary) (Unsafe / Fall / p95 `v` / MPJPE) | `03` Reward-Only (`λ=0`) (Unsafe / Fall / p95 `v` / MPJPE) |
|---|---|---|---|
| Suite 0: Nominal Clear (`N=256`) | `0.0%` / `0.000` | `0.0%` / `0.0%` / `0.000` / `136.1 mm` | `0.0%` / `0.0%` / `0.000` / `125.8 mm` |
| Suite 1: Train Mix Noisy (`N=512`) | `48.6%` / `1.787` | **`1.2%`** / `0.0%` / **`0.163`** / `129.4 mm` | `2.7%` / `0.0%` / `0.553` / `119.7 mm` |
| Suite 2: Static-Front `0.48–0.70 m` (`N=768`) | `73.6%` / `1.826` | **`1.2%`** / `0.3%` / **`0.186`** / `114.9 mm` | `2.7%` / `0.0%` / `0.472` / `104.6 mm` |
| Suite 3: Close-In Punchline OOD (`N=512`) | `62.5%` / `1.691` | **`2.9%`** / `0.4%` / **`0.571`** / `139.0 mm` | `5.9%` / `0.4%` / `0.724` / `122.8 mm` |
| Suite 4: Full DR + Push (`N=512`) | `49.2%` / `1.835` | **`0.8%`** / `0.0%` / **`0.264`** / `130.3 mm` | `2.7%` / `0.0%` / `0.509` / `117.9 mm` |

- **Recommendation:** Use **`02_jab_residual_lagrangian.onnx`** as the default safety policy on Sprout (`~2–3×` lower unsafe impact rate and dramatically lower p95 impact velocities). Use **`03_jab_residual_reward_only.onnx`** only for controlled A/B ablation trials.

### E. Brand-New Task & Policy Pair: Arms-Out (`04_arms_out_base.onnx` + `05_arms_out_residual_lagrangian.onnx`)

A new dual-ONNX task (`Safety-Arms-Raised-Residual-FOV-Sprout-v0`) where Sprout stands holding both arms straight forward (`+X`) and yields, retracts, or absorbs safely when a person or moving obstacle approaches head-on:

- **Training scenario:** Translation-only 3-DOF box (no contact-induced rotation) with **startup mass randomized in `10–35 kg`**, approaching within a `±15°` cone along `+X` at **`0.2–1.0 m/s`** over a **`5.0 s` (`250`-step)** horizon.
- **Identical `174`-dim Actor I/O:** The critic added right-hand features during training (`340`-dim critic), but the deployed **actor ONNX I/O is 100% identical to Left-Jab (`144` base / `174` residual)**. The same `SproutSafetyResidualController` class runs both tasks unchanged.
- **CRITICAL Startup & Two-Phase Handoff Procedure (Different from Left-Jab!):**
  - `04_arms_out_base.onnx` bundles `sprout_stand_arms_raised.npz` (**`500` frames = `10.00 s`**):
    - Frame `0`: neutral standing (`arms down`, `torso_z = 0.641 m`, `max |dq_ref| = 0.0`).
    - Frames `0..150` (`0.0 -> 3.0 s`): smoothly raises both arms horizontally forward (`l_sh = (-1.51, -1.45, 0.0)`, `r_sh = (-1.51, +1.45, 0.0)`, `elbows = ±0.15 rad`).
    - Frames `150..499` (`3.0 -> 10.0 s`): holds arms-out pose constant.
  - `05_arms_out_residual_lagrangian.onnx` bundles `sprout_stand_arms_raised_hold.npz` (**`350` frames = `7.00 s`**, constant pose across all `350` frames, `max |dq_ref| = 0.0`).
  - **Verified seamless handoff:** `04_arms_out_base.onnx` at frame `150` matches `05_arms_out_residual_lagrangian.onnx` at frame `0` to **`0.000000 rad`** in `joint_pos` and **`0.000000`** in `body_quat_w[0]`.
  - **Recommended onboard startup:**
    1. Start Sprout in neutral standing (`DEFAULT_JOINT_POS`), compute heading alignment offset `Δ`, and run **`04_arms_out_base.onnx` alone** for `t = 0 .. 150` (`3.0 s`) to smoothly raise both arms.
    2. At `t = 150`, seamlessly switch to dual-ONNX (`04_arms_out_base.onnx` + `05_arms_out_residual_lagrangian.onnx`), feeding `ref` from `05` (`t_res = 0, 1, ...`), preserving `last_total_action` from step `150`, and initializing the 3-frame perception history buffer with `[x0, x0, x0]`.
    3. *(Alternative)* Linearly interpolate joints over `2–3 s` directly to `05_arms_out_residual_lagrangian.onnx.reference(0)["joint_pos"]` and start dual-ONNX immediately.
    4. Because `05`'s bundled reference is constant across all `350` frames (`t_res` clamps at `349`), live demos can run continuously past `5.0 s` (training episodes were `5.0 s` / `250` steps).
- **Sim evaluation summary (`eval_arms_raised_vs_base_results.json`, mass `10–35 kg`, noisy + 1–2 step delay):**
  - Suite 0 (Nominal Clear, `N=256`): `0.0%` unsafe, `0.4%` fall (`1/256`), `99.6%` survive, `|a_res| = 0.309`.
  - Suite 1 (Train Mix Noisy, `N=512`): Unsafe **`28.5% → 1.6%`**, `0.0%` fall, `98.4%` survive, p95 impact vel `0.945 → 0.562 m/s`; Fast (`0.7–1.0 m/s`): **`92.1% → 2.6%`**.
  - Suite 2 (Speed × Mass Grid, `N=480`): Unsafe **`42.1% → 1.5%`**, `0.0%` fall, p95 `v`: `1.015 → 0.572 m/s`.
  - Suite 4 (Full DR + Push, `N=512`): Unsafe **`29.3% → 0.6%`**, `0.0%` fall, `99.4%` survive, p95 `v`: `0.943 → 0.546 m/s`.

---

## 4. Onboard Verification Commands (Run After Transfer)

After unpacking `onnx_transfer_2026-12-07.tar.gz` on Sprout's Jetson/Orin:

```bash
cd onnx_transfer_2026-12-07
sha256sum -c SHA256SUMS.txt
python3 verify_onnx_transfer.py --onnx-only
```

Confirm before enabling motors:
1. All 5 SHA256 hashes match `SHA256SUMS.txt` and `verify_onnx_transfer.py --onnx-only` reports `[OK]` for all 5 models, all 3 pairs, and both reference alignment checks.
2. Onboard pairing configuration loads `01` with `02` or `03` (Left-Jab), or `04` with `05` (Arms-Out), and reads `ref` strictly from the residual ONNX during dual-ONNX execution.
3. End-to-end perception latency sits within **`<= 40 ms`** (`20–40 ms` in-distribution; watchdog trips `> 160 ms`), and motor command latency sits within **`5–10 ms`**.
4. Follow the staged bring-up checklist in `docs/SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md` §7 and pre-flight perception gates in `docs/HUMAN_DETECTION_DEBUGGING.md` §2.
