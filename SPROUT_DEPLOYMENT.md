# Sprout tracking policy: deployment I/O contract

This is a handoff for whoever runs the exported Sprout motion-tracking policy (`*.onnx`) on the robot. It covers how
each observation is built, how it is fed to the network, and what to do with the network's output. Everything here
was read from the training code and the ONNX files. The Python reference at the end was checked against the repo's
sim-to-sim runner: it produced identical observations (largest difference 4e-16) and identical joint targets over 300
policy steps.

Source of truth in the training repo (`~/whole_body_tracking` on the training machine):

| What | File |
|---|---|
| Observation / action / timing config | `source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/tracking/tracking_env_cfg.py` |
| Sprout overrides (action scale, anchor, bodies, obs delays) | `.../tasks/tracking/config/sprout/flat_env_cfg.py` |
| Default pose, joint order, IMU sensors | `.../robots/sprout.py` |
| Motor model, PD gains, actuator delay | `.../robots/sprout_motors.py` |
| Reference deployment loop (CPU MuJoCo + onnxruntime) | `.../scripts/sim2sim.py` |

## 1. Summary

| Item | Value |
|---|---|
| Task | `Tracking-Flat-Sprout-Wo-State-Estimation-v0` (no base position or linear velocity needed) |
| Policy rate | **50 Hz** (dt = 0.02 s). Training physics ran at 200 Hz with decimation 4. |
| ONNX inputs | `obs`: float32 `[1, 144]`; `time_step`: float32 `[1, 1]` (motion frame index) |
| ONNX outputs | `actions` `[1, 27]`, plus the bundled reference motion at `time_step`: `joint_pos` `[1,27]`, `joint_vel` `[1,27]`, `body_pos_w` `[1,15,3]`, `body_quat_w` `[1,15,4]` (w,x,y,z), `body_lin_vel_w` `[1,15,3]`, `body_ang_vel_w` `[1,15,3]` |
| Obs normalization | **Inside the ONNX** (running mean/std). Feed raw, unnormalized observations. |
| Obs scaling / clipping | None (all scales 1, clips ±inf) |
| Action → target | `q_target = default_joint_pos + 0.25 * action` (rad), all 27 joints, **no clipping** |
| Low-level control | PD on every joint: **Kp = 32.5 Nm/rad, Kd = 1.0 Nm·s/rad**, torque-limited per motor (section 6) |
| Bundled motion | LAFAN1 `walk1_subject1` retargeted to Sprout: 13065 frames at 50 Hz (261.3 s) |

> **Do not use `joint_stiffness` / `joint_damping` from the ONNX metadata** (they read 1.0 and 0.0). The training
> actuators are torque-level DC-motor models, and the exporter only records that motor "gain" of 1. The real gains are
> Kp 32.5 and Kd 1.0 (section 6). `default_joint_pos` in the metadata is rounded to 3 decimals; use the exact values in
> section 2.

## 2. Joint order and default pose

Every 27-vector (observation joint terms, actions, the reference `joint_pos` / `joint_vel`) uses this order. It is the
vendor MJCF order and the ONNX `joint_names` metadata order:

| idx | joint | default (rad) | idx | joint | default (rad) |
|---|---|---|---|---|---|
| 0 | waist_yaw_joint | 0.0 | 14 | left_shoulder_roll_joint | -1.420698011 |
| 1 | left_hip_pitch_joint | -0.06981317 | 15 | left_shoulder_yaw_joint | 0.212930169 |
| 2 | left_hip_roll_joint | 0.0 | 16 | left_elbow_joint | -0.174532925 |
| 3 | left_hip_yaw_joint | 0.0 | 17 | left_wrist_roll_joint | 0.0 |
| 4 | left_knee_joint | 0.122173048 | 18 | left_wrist_pitch_joint | 0.0 |
| 5 | left_ankle_joint | -0.034906585 | 19 | left_gripper_joint | 0.0 |
| 6 | right_hip_pitch_joint | -0.06981317 | 20 | right_shoulder_pitch_joint | 0.073303829 |
| 7 | right_hip_roll_joint | 0.0 | 21 | right_shoulder_roll_joint | 1.420698011 |
| 8 | right_hip_yaw_joint | 0.0 | 22 | right_shoulder_yaw_joint | 0.212930169 |
| 9 | right_knee_joint | 0.122173048 | 23 | right_elbow_joint | 0.174532925 |
| 10 | right_ankle_joint | -0.034906585 | 24 | right_wrist_roll_joint | 0.0 |
| 11 | neck_yaw_joint | 0.0 | 25 | right_wrist_pitch_joint | 0.0 |
| 12 | neck_pitch_joint | 0.0 | 26 | right_gripper_joint | 0.0 |
| 13 | left_shoulder_pitch_joint | 0.073303829 | | | |

Joint zero is the MJCF zero, which is the T-pose. The default pose is the vendor's standing pose with the arms down.
Signs and zeros must match the MJCF (`sprout-model-v0.1.4/sprout.xml`). Check encoder offsets and directions on the
hardware against the MJCF before running the policy.

## 3. Observation vector (144 floats, in this order)

| Slice | Term | Dim | How to compute | Training noise (±, uniform) |
|---|---|---|---|---|
| 0:27 | `command` (ref joint pos) | 27 | Reference `joint_pos` at the current frame `t` (absolute, **not** minus default) | none |
| 27:54 | `command` (ref joint vel) | 27 | Reference `joint_vel` at frame `t` | none |
| 54:60 | `motion_anchor_ori_b` | 6 | `R = mat(q_torso_w⁻¹ ⊗ q_ref_torso_w)`, then `[R00, R01, R10, R11, R20, R21]` (first two **columns**, flattened row-major) | 0.05 |
| 60:63 | `base_ang_vel` | 3 | Gyro, rad/s, in the **IMU site frame** (see the note below) | 0.2 |
| 63:90 | `joint_pos` | 27 | `q_measured - default_joint_pos` | 0.01 (+ ±0.01 encoder-bias DR) |
| 90:117 | `joint_vel` | 27 | `dq_measured` (rad/s; the default velocity is 0) | 0.5 |
| 117:144 | `actions` | 27 | The **raw** `actions` output of the previous policy step (before scaling or offset). Zeros on the first step. | none |

Notes:

- **Reference frame `t`.** The observation at step `t` uses the reference for frame `t`, and the same step calls the
  ONNX with `time_step = t`. Then `t += 1`. To get the reference before you have an observation, either run the ONNX
  once with a zero `obs` and read its reference outputs (the reference does not depend on `obs`; this is what
  `sim2sim.py` does), or read the motion buffers out of the ONNX initializers (`joint_pos.*`, `joint_vel.*`,
  `body_quat_w.*`, ...) once at startup. `time_step` is clamped to `num_frames - 1` inside the graph, so past the end
  it holds the last frame.
- **Anchor body** is `torso_link`, index 0 of the 15 `body_names`. So `q_ref_torso_w = body_quat_w[0]` (w,x,y,z).
- **`q_torso_w`** is the world orientation of `torso_link` (the floating base). On hardware, get it from the IMU's
  orientation estimate: `q_torso_w = q_imu_w ⊗ q_site⁻¹`. In the MJCF the IMU site sits on `torso_link` with
  `quat="0 0 0 1"`, a 180° rotation about z.
- **Gyro frame.** In training, `base_ang_vel` is a MuJoCo gyro on `imu_site`, so it reads angular velocity in the
  site frame. Because the site is yawed 180° from the torso, `gyro_site = (-ωx, -ωy, ωz)` in torso axes. Whatever
  frame the physical IMU reports in, rotate it into the `imu_site` frame. This is a common sign bug, so check it by
  rolling and pitching the robot by hand.
- **Heading alignment (required on hardware).** `motion_anchor_ori_b` includes yaw, and the reference motion's world
  yaw is arbitrary relative to your IMU's yaw. In training the robot always starts within ±0.2 rad of the reference
  heading. At policy start, compute `Δ = yaw(q_torso_w) - yaw(q_ref_torso_w[t0])` and from then on use
  `q_ref' = Rz(Δ) ⊗ q_ref_torso_w`. Without this the policy sees a large heading error and will try to turn or fall.
  Slow yaw drift in the IMU feeds straight into this term.
- Base linear velocity and anchor position are **not** observed by this task. The other variants (`Tracking-Flat-Sprout-v0`
  and its low-frequency version) need 3 more dims each and are not used by these checkpoints.
- **Delays seen in training.** The terms `motion_anchor_ori_b`, `base_ang_vel`, `joint_pos` and `joint_vel` were delayed
  by 0 or 1 policy steps (0–20 ms), resampled every step. So up to about one step of sensor latency is in-distribution.

## 4. Network output → joint targets

```
action   = onnx(obs, t)["actions"]                # 27 floats, unbounded
q_target = default_joint_pos + 0.25 * action      # rad, all 27 joints including neck and grippers
last_action = action                              # raw, goes into obs[117:144] next step
```

There is no action clipping in training (`JointPositionActionCfg.clip` is unset). If you add a safety clip, clip
`q_target` to the joint limits, not `action`, and keep `last_action` equal to the unclipped raw output so the
observation matches training. In training, `q_target` also subtracts a simulated encoder bias. That bias is unknown on
hardware, so leave it out.

## 5. Control loop

```
every 20 ms (50 Hz):
    read IMU (orientation, gyro) and all 27 joint encoders (pos, vel)
    ref  = reference at frame t
    obs  = build_obs(ref, ...)                     # section 3
    act  = policy(obs, t)                          # section 4
    send q_target to the motor drivers (PD: Kp 32.5, Kd 1.0, dq_target = 0)
    t   += 1
between policy steps: the drivers hold q_target and run PD at their own rate
```

- In training the PD torque was recomputed every 5 ms from a q_target that lagged by **10–25 ms** (2–5 physics
  steps, resampled every 4 s). Command latency in that range is in-distribution.
- PD law used in training, per joint: `τ = 32.5·(q_target − q) − 1.0·dq`, clipped to ±effort_limit and to the DC-motor
  torque–speed curve (section 6). Use the drivers' built-in PD position mode with these gains (velocity target 0) if
  they have one.
- **Startup.** The bundled motion starts (frame 0) in a **T-pose**: shoulder roll ≈ 0, arms out. That is far from the
  default arms-down pose. Before engaging the policy, move the joints smoothly to `ref.joint_pos[t0]` (for example,
  linear interpolation over 2–3 s under the same PD, with the robot supported), let it settle, run the heading
  alignment, then start the policy at `t = t0`. Training resets start within ±0.1 rad of the reference joints, near
  zero joint velocity, with the base matching the reference.
- **End.** After frame 13064 the reference holds the last frame. Stop the policy or switch to a standing controller
  there.

## 6. Motors and torque limits (training values)

Every joint uses Kp 32.5 and Kd 1.0. The torque clip is `min(effort_limit, saturation_effort·(1 − |dq|/velocity_limit))`
in the direction of motion. These are the vendor values from `sprout_motors.py`:

| Motor | Joints | effort_limit (Nm) | saturation (Nm) | vel limit (rad/s) |
|---|---|---|---|---|
| 48V-EC-A6408 | hip pitch, hip roll, knee, ankle | 30 | 128.2 | 15.4 |
| 48V-EC-A4310 | shoulder pitch, hip yaw, waist yaw | 24 | 105.12 | 19.04 |
| 48V-HTDW-5047-36 | shoulder roll, shoulder yaw, elbow | 30 | 114.72 | 15.72 |
| 48V-HTDW-4438-30 | neck yaw, wrist roll | 18 | 28.5 | 37.48 |
| 48V-HTDW-3536-32 | neck pitch, wrist pitch, grippers | 3.5 | 4.5 | 17.5 |

Joint damping, friction and armature come from the MJCF.

## 7. Safety stop (mirrors the training terminations)

Training ended an episode when any of these held:

- torso height differs from the reference by > 0.25 m (needs a height estimate; skip it if you don't have one),
- `|g_ref_z − g_robot_z| > 0.8`, where `g_z` is the z component of world gravity `(0,0,−1)` expressed in the torso frame
  (`R_torsoᵀ·(0,0,−1)`) for the reference and the robot. **This one is computable from the IMU alone.**
- any end effector (feet, gripper lower links) differs from the heading-aligned reference by > 0.25 m in height.

The policy was never trained past these, so treat the orientation check as an e-stop trigger.

## 8. Checkpoints

All five have identical I/O (`obs` 144, 27 actions, the same metadata and the same bundled walk1_subject1 motion).
They differ in training randomization:

| Run (`logs/rsl_rl/sprout_flat/<run>/<run>.onnx`) | Obs noise | Pushes | Notes |
|---|---|---|---|
| `2026-10-05_14-47-25_sprout_walk1_wo_se` | yes | yes (G1 range × 0.5) | Sim-to-sim: full 261 s motion, no termination |
| `2026-10-06_12-03-44_walk1_subject1_wose_push0.5` | yes | yes (× 0.5) | Most recent full run |
| `2026-10-06_00-06-25_walk1_subject1_no_dr` | no | no | No domain randomization; least robust to real-world mismatch |
| `2026-10-05_23-34-59_walk1_subject1`, `2026-10-05_23-39-17_walk1_subject1` | no | no | Short runs (1 and 3 checkpoints saved) |

For hardware, prefer a run trained with domain randomization (one of the first two). Their training also randomized
foot friction (0.3–1.2), torso CoM (±2.5 cm x, ±5 cm y and z), encoder bias (±0.01 rad) and the delays above.

## 9. Reference implementation (verified)

Plain numpy + onnxruntime. Feeding it the same state as `scripts/sim2sim.py` gives identical observations and joint
targets. Hardware-specific parts (IMU frame, heading alignment, startup ramp) are left out; see section 3 and section 5.

```python
import numpy as np
import onnx
import onnxruntime as ort

DEFAULT_JOINT_POS = np.array([
    0.0, -0.06981317, 0.0, 0.0, 0.122173048, -0.034906585, -0.06981317, 0.0, 0.0, 0.122173048, -0.034906585,
    0.0, 0.0,
    0.073303829, -1.420698011, 0.212930169, -0.174532925, 0.0, 0.0, 0.0,
    0.073303829, 1.420698011, 0.212930169, 0.174532925, 0.0, 0.0, 0.0,
])
ACTION_SCALE = 0.25
ANCHOR = 0  # torso_link is body 0 of the ONNX body_names


def quat_mul(a, b):  # (w, x, y, z)
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def quat_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


class SproutPolicy:
    def __init__(self, path):
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        m = onnx.load(path)
        self.num_frames = next(i.dims[0] for i in m.graph.initializer if i.name.split(".")[0] == "joint_pos")
        self.last_action = np.zeros(27)

    def run(self, obs, t):
        out = self.sess.run(None, {"obs": obs.astype(np.float32)[None], "time_step": np.array([[t]], np.float32)})
        names = [o.name for o in self.sess.get_outputs()]
        return {n: o[0].astype(np.float64) for n, o in zip(names, out)}

    def reference(self, t):
        """Reference motion at frame t (obs does not affect it)."""
        return self.run(np.zeros(144), t)

    def build_obs(self, ref, torso_quat_w, gyro_imu, joint_pos, joint_vel):
        """torso_quat_w: (w,x,y,z) torso_link world orientation; gyro_imu: rad/s in the imu_site frame;
        joint_pos / joint_vel: measured, in the joint order of section 2."""
        rel = quat_mul(quat_conj(torso_quat_w), ref["body_quat_w"][ANCHOR])  # apply heading alignment to the ref first
        return np.concatenate([
            ref["joint_pos"], ref["joint_vel"],     # 0:54    command
            quat_to_mat(rel)[:, :2].reshape(-1),    # 54:60   motion_anchor_ori_b
            gyro_imu,                               # 60:63   base_ang_vel
            joint_pos - DEFAULT_JOINT_POS,          # 63:90   joint_pos
            joint_vel,                              # 90:117  joint_vel
            self.last_action,                       # 117:144 actions
        ])

    def act(self, obs, t):
        """Returns q_target (rad) for the PD drivers."""
        action = self.run(obs, t)["actions"]
        self.last_action = action
        return DEFAULT_JOINT_POS + ACTION_SCALE * action


# loop at 50 Hz:
#   ref = policy.reference(t); obs = policy.build_obs(ref, q_torso, gyro, q, dq)
#   q_target = policy.act(obs, t); send_pd_targets(q_target, kp=32.5, kd=1.0); t += 1
```

To check a deployment build in simulation first, on the training machine:

```bash
cd ~/whole_body_tracking
uv run wbt-sim2sim Tracking-Flat-Sprout-Wo-State-Estimation-v0 --onnx-file <run>.onnx --viewer   # add --dr for training randomization
```
