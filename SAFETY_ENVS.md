# Residual Safety Environments & Training Modes (Sprout)

This page documents the **domain-randomized, noisy-observation** Sprout residual safety environments implemented under [`source/whole_body_tracking_mjlab`](source/whole_body_tracking_mjlab) and the **four training / advantage-combination modes** supported by `SafetyBellmanPPO`. (`*-No-DR-v0` ablation tasks are omitted here.)

In each environment, a **50 Hz residual safety policy** acts on top of a **frozen BeyondMimic base tracking policy** (`Tracking-Flat-Sprout-Wo-State-Estimation-v0`). When the scene is clear, the policy preserves nominal motion tracking; when a moving or stationary human proxy (`human_proxy`) enters the robot's reach, the residual policy brakes, redirects, or yields so that any robot-to-human contact stays at or below the **`0.7 m/s`** normal impact velocity threshold.

Related documentation:

- Baseline tracking MDP: [`MDP.md`](MDP.md)
- Sprout deployment contract (base tracker): [`SPROUT_DEPLOYMENT.md`](SPROUT_DEPLOYMENT.md)
- Dual-ONNX residual + ZED deployment contract: [`SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md`](SPROUT_SAFETY_RESIDUAL_DEPLOYMENT.md)
- Human detection calibration & debugging: [`HUMAN_DETECTION_DEBUGGING.md`](HUMAN_DETECTION_DEBUGGING.md)
- `fauna-lab` upgrade & ONNX transfer notes: [`SIM2REAL_CHANGES_2026-12-07.md`](SIM2REAL_CHANGES_2026-12-07.md)

Implementation files:

- Env configs, task registration & RL configs:
  [`tasks/safety/config/sprout/punch_safety_env_cfg.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/config/sprout/punch_safety_env_cfg.py),
  [`rl_cfg.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/config/sprout/rl_cfg.py),
  [`__init__.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/config/sprout/__init__.py)
- Human proxy, substep impact sensor & MDP terms:
  [`human_proxy.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/human_proxy.py),
  [`sensors.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/sensors.py),
  [`mdp/`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/mdp)
- Algorithm, rollout storage & ONNX runner:
  [`safety_ppo.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/rl/safety_ppo.py),
  [`safety_storage.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/rl/safety_storage.py),
  [`safety_runner.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/rl/safety_runner.py)

---

## DR + Noisy-Observation Environments

All four DR + noisy-obs safety environments use `fauna-lab` Sprout (`robot.xml` + `sprout_motors.py`), domain randomization, delayed robot proprioception, and delayed/noisy `human_proxy` observations. The two **FOV-gated** tasks are the primary sim2real deployment environments; the two **non-FOV** tasks are their omnidirectional-perception predecessors.

| Task ID | Reference Motion & Horizon | Human Proxy Physics | Obs (Actor / Critic) | Box Obs Noise & Delay | What It Does |
|---|---|---|---|---|---|
| **`Safety-Left-Jab-Residual-FOV-Sprout-v0`** *(Primary)* | `motions/sprout_jab_left_faunalab.npz` (`3.2 s` / `160` steps) | 6-DOF freejoint box (`60 kg`, `0.12×0.20×0.38 m` half-extents) | `174` (ZED FOV-gated + `free_body_visible`) / `334` (left hand) | `10–22%` per-element multiplicative (`SignedUniformScaleNoiseCfg`), `1–2` steps (`20–40 ms`) | Active fast left-jab tracking when clear; brakes or redirects the punching arm under realistic ZED FOV and noisy delayed perception |
| **`Safety-Arms-Raised-Residual-FOV-Sprout-v0`** *(Primary)* | `motions/sprout_stand_arms_raised_hold.npz` (`5.0 s` / `250` steps) | 3-DOF translation-only slide box (`10–35 kg` startup mass DR, `20 kg` nominal) | `174` (ZED FOV-gated + `free_body_visible`) / `340` (both hands) | `10–22%` per-element multiplicative (`SignedUniformScaleNoiseCfg`), `1–2` steps (`20–40 ms`) | Standing arms-out hold facing frontal incoming boxes (`0.2–1.0 m/s`, `±15°` cone); cushions slow impacts and yields/evades fast impacts |
| `Safety-Left-Jab-Residual-Sprout-v0` | `motions/sprout_jab_left_faunalab.npz` (`3.2 s` / `160` steps) | 6-DOF freejoint box (`60 kg`) | `171` (always visible, no `free_body_visible`) / `334` (left hand) | Additive uniform `±0.01 m` pos / `±0.02` ori, `1–2` steps (`20–40 ms`) | Non-FOV DR left-jab task with always-visible box pose (e.g., mocap / omnidirectional perception baseline) |
| `Safety-Punch-Residual-Sprout-v0` | `motions/sprout_cross_right.npz` (`2.4 s` / `120` steps) | 6-DOF freejoint box (`60 kg`) | `171` (always visible, no `free_body_visible`) / `334` (right hand) | Additive uniform `±0.01 m` pos / `±0.02` ori, `1–2` steps (`20–40 ms`) | Original non-FOV DR right-cross punching safety benchmark |

### 1. `Safety-Left-Jab-Residual-FOV-Sprout-v0` *(Primary Left-Jab Sim2Real Env)*

- **Motion & frozen base policy:** `motions/sprout_jab_left_faunalab.npz` paired with frozen base checkpoint `logs/rsl_rl/sprout_flat/2026-12-03_01-18-35_E1_jab_left_stand5_faunalab/model_29999.pt` (`144 → 27`), which executes a fast left jab (`3.2 s` / `160` steps @ 50 Hz).
- **ZED camera FOV gating:** Actor box observations (`free_body_pos_b_fov`, `free_body_ori_b_fov`, `free_body_visible_fov`) test whether the `human_proxy` box center or any of its 8 corners falls inside `zed_camera_link`'s frustum (`110° H × 70° V`, `[0.1, 3.0] m`). Outside the frustum, `pos` and `ori` are strictly zeroed and `free_body_visible = 0.0`.
- **Perception noise & delay:** Each visible component receives multiplicative noise `x * (1 ± U(0.10, 0.22))` (`SignedUniformScaleNoiseCfg`), and all three box terms carry a randomized `1–2` policy-step (`20–40 ms`) lag over a 3-frame chronological history `[t-2, t-1, t]` (`30` actor dims → `174` total).
- **Human proxy physics & spawning (`reset_human_proxy_state`):** Gravity-compensated (`gravcomp=1.0`) 6-DOF freejoint rigid box (`60 kg`, half-extents `0.12 × 0.20 × 0.38 m`) sampled with:
  - `15%` clear / out-of-reach (`min_radius = 1.05 m`)
  - `25%` stationary / slow-drifting in the left-jab arc (`r ∈ [0.49, 0.72] m`, `θ ∈ [1.08, 1.68] rad`)
  - `20%` static standing directly in front of the robot (`r ∈ [0.52, 0.72] m`, `θ ∈ [1.10, 1.55] rad`, `yaw = θ ± 0.25 rad`)
  - `40%` angled moving sweeps across all 4 XY velocity quadrants (`speed ∈ [0.35, 1.15] m/s`, targeting the `t_hit ∈ [1.02, 1.14] s` punch window)
  - Robot keep-out `r = 0.48 m` around `(0.12, 0.02)` and `spawn_clear_radius = 0.65 m` prevent spawning inside the robot or pre-impact overlap at reset.
- **Privileged critic (`334` dims):** Adds left-hand-to-box relative position/velocity (`left_gripper_lower_link`) alongside noiseless proxy kinematics and peak contact force.
- **Play mode (`play=True`):** Cycles 5 deterministic regimes via `play_reset_human_proxy_state_left_jab` (4 oblique crossing quadrants + clear baseline) with actor observation noise and pushes disabled.

### 2. `Safety-Arms-Raised-Residual-FOV-Sprout-v0` *(Primary Arms-Out Holding Env)*

- **Motion & frozen base policy:** `motions/sprout_stand_arms_raised_hold.npz` paired with frozen base checkpoint `logs/rsl_rl/sprout_flat/2026-12-05_23-52-12_sprout_stand_arms_raised/model_29999.pt` (`144 → 27`), holding a balanced standing pose with both arms raised forward (`5.0 s` / `250` steps @ 50 Hz).
- **Translation-only proxy & mass DR:** Uses a 3-DOF slide-joint box (`translation_only=True`, `gravcomp=1.0`, no contact-induced spin) whose mass is randomized at startup over **`[10.0, 35.0] kg`** (`randomize_human_proxy_mass`, nominal `20.0 kg`). Robot arm contact visibly decelerates slow/medium boxes while unmitigated fast impacts exceed `0.7 m/s`.
- **Incoming-cone spawn distribution (`reset_human_proxy_state_incoming_cone`):**
  - `15%` clear behind the robot (`x ∈ [-2.4, -1.3] m`, out of FOV and reach)
  - `85%` incoming inside a **`±15°` frontal cone** along `+X` toward `(-0.059, ±0.08) m` at `speed ∈ [0.2, 1.0] m/s`, timed to arrive near `hand_contact_radius = 0.51 m` at `t_hand ∈ [1.0, 1.8] s` (`r0 ∈ [0.85, 2.60] m`, `z ∈ [0.84, 0.98] m`).
- **Actor & extended critic:** Uses the exact same **`174`-dim** ZED FOV-gated, `10–22%` noisy, `1–2` step delayed actor layout for drop-in sim2real compatibility, while extending the critic to **`340` dims** by tracking **both** hands (`left_gripper_lower_link` and `right_gripper_lower_link`).
- **Play mode (`play=True`):** Cycles 6 deterministic regimes via `play_reset_human_proxy_state_incoming_cone` (head-on slow `0.30 m/s`, `±15°` medium `0.55–0.65 m/s`, head-on fast `0.90 m/s`, angled `+12°` fast `0.95 m/s`, and clear).

### 3. `Safety-Left-Jab-Residual-Sprout-v0` *(Non-FOV DR Left-Jab)*

- Uses the same left-jab motion (`3.2 s`), base checkpoint, 6-DOF `60 kg` proxy, trajectory sampler (`reset_human_proxy_state` / `play_reset_human_proxy_state_left_jab`), and `334`-dim critic as `Safety-Left-Jab-Residual-FOV-Sprout-v0`.
- **Difference:** Removes ZED FOV masking and the `free_body_visible` flag (`171`-dim actor) and applies mild additive uniform noise (`±0.01 m` on `free_body_pos_b`, `±0.02` on `free_body_ori_b`) with `1–2` step perception delay and 3-frame history.

### 4. `Safety-Punch-Residual-Sprout-v0` *(Non-FOV DR Right-Cross)*

- **Motion & frozen base policy:** `motions/sprout_cross_right.npz` (`2.4 s` / `120` steps @ 50 Hz) paired with `logs/rsl_rl/sprout_flat/2026-10-27_16-21-57_sprout_cross_right/model_29999.pt`.
- **Human proxy & critic:** 6-DOF `60 kg` box sampled over the right-cross impact window (`t_hit ∈ [0.66, 0.78] s`, `θ_hit ∈ [-2.05, -1.45] rad`, keep-out `r = 0.48 m` around `(-0.02, -0.14)`). Actor is `171`-dim (always visible, additive `±0.01 m / ±0.02` uniform noise, `1–2` step delay, 3-frame history); critic is `334`-dim observing `right_gripper_lower_link`. `play=True` uses `play_reset_human_proxy_state`.

---

## Shared Residual Safety MDP

### Timing & Residual Action Composition

- **Timing:** `200 Hz` physics (`dt = 0.005 s`), `decimation = 4` → **`50 Hz`** control (`0.02 s` per policy step).
- **Residual action (`ResidualJointPositionAction`):**
  1. Actor outputs a 27-DOF raw residual `a_res`, clipped to `[-3.0, 3.0]`.
  2. The frozen base policy (`FrozenBasePolicy`, `eval()`, `requires_grad=False`, with its embedded `EmpiricalNormalization`) reads `obs["actor"][:, :144]` and outputs `a_base`.
  3. Total normalized action is `a_total = a_base + (residual_scale / scale) * clip(a_res, -3.0, 3.0)` (both scales are `0.25 rad`, so `a_total = a_base + clip(a_res, -3.0, 3.0)`), applied as `q_target = default_joint_pos + 0.25 * a_total`.
  4. `obs["actions"]` feeds **`last_total_action`** back on the next step so the frozen base policy stays in distribution.
  5. The residual actor's final linear layer is orthogonal-initialized with `residual_init_gain = 0.01` and zero bias so training starts essentially at the frozen base policy.

### Observation Space

**Actor (`174` dims on FOV tasks / `171` dims on non-FOV tasks):**

| Group | Term | Dims | Details |
|---|---|---:|---|
| Base prefix (`0:144`) | `command`, `motion_anchor_ori_b`, `base_ang_vel`, `joint_pos` (biased), `joint_vel`, `actions` (`last_total_action`) | `54 + 6 + 3 + 27 + 27 + 27 = 144` | Identical to `Tracking-Flat-Sprout-Wo-State-Estimation-v0` (same sensor noise and `0–1` step sensor lag) |
| Safety suffix *(Non-FOV)* | `free_body_pos_b` (`9`), `free_body_ori_b` (`18`) | `27` | 3-frame chronological history `[t-2, t-1, t]`, `Unoise(±0.01 / ±0.02)`, `1–2` step delay (`20–40 ms`) |
| Safety suffix *(FOV)* | `free_body_pos_b_fov` (`9`), `free_body_ori_b_fov` (`18`), `free_body_visible_fov` (`3`) | `30` | 3-frame history `[t-2, t-1, t]`, `10–22%` multiplicative noise (`SignedUniformScaleNoiseCfg`), zeroed outside FOV, `1–2` step delay (`20–40 ms`) |

**Critic & Safety Bellman Critic (`334` dims on left-jab / right-cross; `340` dims on arms-raised):**

- Noiseless zero-lag base critic (`285` dims: `command 54`, `motion_anchor_pos_b 3`, `motion_anchor_ori_b 6`, `body_pos 45`, `body_ori 90`, `base_lin_vel 3`, `base_ang_vel 3`, `joint_pos 27`, `joint_vel 27`, `last_total_action 27`)
- `+ last_residual_action` (`27`)
- `+ free_body_{pos,ori,lin_vel,ang_vel}_b` (`3 + 6 + 3 + 3 = 15`)
- `+ hand_to_free_body_{pos,vel}_b`: `6` dims (`right_gripper_lower_link` on punch, `left_gripper_lower_link` on left-jab) or `12` dims (both hands on arms-raised)
- `+ impact_contact_force_norm` (`1` dim, peak substep force in Newtons)

### Domain Randomization, Noise & Delays

- **Inherited Sprout DR (`Tracking-Flat-Sprout-Wo-State-Estimation-v0`):**
  - `fauna-lab` DC motors (`sprout_motors.py`): `Kp = 32.5 Nm/rad`, `Kd = 1.0 Nm·s/rad`, vendor armatures (`motor-xl: 0.03875`, `motor-l: 0.024624`, `motor-m/s/xs: 0.027 kg·m²`), torque-speed clip, and **`1–2` physics-step (`5–10 ms`)** actuator command delay resampled on reset and every `4 s`.
  - Base sensor delay: `0–1` policy steps (`0–20 ms`) on `motion_anchor_ori_b`, `base_ang_vel`, `joint_pos`, `joint_vel` (uniform actor noise per `MDP.md`).
  - Startup physics DR: foot friction `[0.3, 1.2]`, joint encoder bias `±0.01 rad`, `torso_link` CoM shift (`±2.5 cm` X, `±5 cm` Y/Z).
  - Interval pushes: every `1–3 s` at `0.5×` G1 velocity range (`±0.25 m/s` X/Y, `±0.10 m/s` Z, `±0.26 rad/s` roll/pitch, `±0.39 rad/s` yaw).
  - Motion reset perturbation: root pose `±5 cm` X/Y, `±1 cm` Z, `±0.1 rad` roll/pitch, `±0.2 rad` yaw; root velocity + `±0.1 rad` joint offset.
- **Safety-specific DR:**
  - `1–2` policy-step (`20–40 ms`) box observation delay on all `free_body_*` actor terms.
  - `10–22%` multiplicative scale noise on FOV tasks (`±0.01 m / ±0.02` additive uniform on non-FOV tasks).
  - Randomized human-proxy spawn regime and trajectory parameters per reset (plus `10–35 kg` startup proxy mass DR in `Safety-Arms-Raised-Residual-FOV-Sprout-v0`).

### Impact Sensor, Safety Cost `h_t`, Rewards, Terminations & Metrics

- **`ImpactMonitorSensor` (`human_impact`):** Monitors all robot bodies (excluding dummy/tip links `.*_tof_link`, `.*_sole_link`, `.*_toe_link`, `.*_heel_link`, `.*_grippertip_link`, `imu_link`, `zed_camera_link`) against `human_proxy` across all `4` physics substeps (`200 Hz`). When `found > 0` and `||F|| > 1e-3 N`, it evaluates exact contact-point relative velocity `v_rel = v_robot - v_proxy`, projects along the primary-to-secondary normal `v_normal = max(0, v_rel · n)`, and records the substep maximum `step_max_impact_vel` (`v_imp`).
- **Pre-reset safety cost (`record_safety_signal`):** Captures `v_imp` before auto-reset into `env.extras["safety_cost"]`:
  $$h_t = \begin{cases} 1.0 + (v_{\text{imp}} - 0.7), & v_{\text{imp}} > 0.7\text{ m/s} \\ 0, & \text{otherwise} \end{cases}$$
- **Rewards (8 active terms):**
  - Tracking (6 terms, matching base tracker): `motion_global_anchor_pos` (`0.5`, std `0.3`), `motion_global_anchor_ori` (`0.5`, std `0.4`), `motion_body_pos` (`1.0`, std `0.3`), `motion_body_ori` (`1.0`, std `0.4`), `motion_body_lin_vel` (`1.0`, std `1.0`), `motion_body_ang_vel` (`1.0`, std `3.14`).
  - Residual regularization (2 terms): `residual_action_norm` (`-0.1 * sqrt(||a_res||_2^2 + 1e-6)`) and `residual_action_l2` (`-0.1 * ||a_res||_2^2`).
  - Note: `action_rate_l2`, `joint_limit`, and `undesired_contacts` are excluded from the residual reward dict.
- **Terminations (4 active terms):** `time_out`, `anchor_pos` (`z` error `> 0.25 m`), `anchor_ori` (`> 0.8`), and **`unsafe_impact`** (`v_imp > 0.7 m/s`). `ee_body_pos` is popped so the robot can pull back or redirect its arms freely without triggering end-effector tracking termination.
- **Episode metrics:** `max_impact_vel`, `max_impact_speed`, `max_contact_force`, `contact_occurred`, `residual_action_norm` (plus `fov_visible_rate` on FOV tasks).

---

## The 4 Training / Advantage-Combination Modes (`SafetyBellmanPPO`)

All safety environments use [`SafetyBellmanPPO`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/rl/safety_ppo.py) configured via [`rl_cfg.py`](source/whole_body_tracking_mjlab/whole_body_tracking_mjlab/tasks/safety/config/sprout/rl_cfg.py) (`actor`, `critic`, `safety_critic`: 3-layer `(512, 256, 128)` ELU MLPs with obs normalization; `num_steps_per_env = 24`, `lr = 3e-4` with adaptive KL `0.01`, `clip_param = 0.2`, `entropy_coef = 5e-4`, `init_std = 0.2` clamped to `[0.01, 0.5]`).

### Contractive Hamilton-Jacobi Safety Bellman Critic

When active (`lagrangian`, `safety_only`, `naive_avg`), `safety_critic` estimates worst-case future safety cost `V_s(s)`. Over each rollout (`t = T - 1` down to `0`, using `term_t = done_t * (1 - timeout_t)`, bootstrapping on `V_s(s_t)` for timeouts since `obs[t+1]` is post-auto-reset):

$$y_1(t) = (1 - \gamma_s) h_t + \gamma_s \max\!\big(h_t,\, (1 - \text{term}_t) V_s^{\text{next}}\big)$$
$$y_{\text{mc}}(t) = (1 - \gamma_s) h_t + \gamma_s \max\!\big(h_t,\, (1 - \text{term}_t) R_s(t+1)\big)$$
$$R_s(t) = \begin{cases} h_t, & \text{term}_t = 1 \\ (1 - \lambda_s)\, y_1(t) + \lambda_s\, y_{\text{mc}}(t), & \text{otherwise} \end{cases}$$

with defaults `safety_gamma = 0.99` and `safety_lam = 0.95`. Safety advantage `A_s = R_s - V_s` is standardized with a minimum scale floor (`safety_adv_std_floor = 0.5`) to prevent blowing up nearly zero-variance safe rollouts:

$$\hat{A}_s = \frac{A_s - \operatorname{mean}(A_s)}{\max(\operatorname{std}(A_s),\, 0.5)}$$

### Comparison of All 4 Modes (`--agent.algorithm.advantage-combination-mode`)

| Mode | Critics Trained | Combined PPO Advantage `A` | Multiplier `λ` | Optimizer / Loss Scope | Behavior Summary |
|---|---|---|---|---|---|
| **`lagrangian`** *(default)* | Reward Critic + Safety Critic | `(A_r - λ · A_s) / (1 + λ)` | Adaptive dual ascent: `λ ← clip(λ + 0.05 · (mean(R_s) - 0.0), 0.0, 15.0)`, init `1.0` | Actor + Reward Critic + Safety Critic | **Lowest unsafe impact rate & largest safety velocity margin** across in-dist, static-front, OOD, and push suites; slight clear-FOV tracking cost |
| **`safety_only`** | Safety Critic only | `-A_s` | Fixed `0.0` (unused) | Actor + Safety Critic (Reward Critic skipped) | **Catastrophic collapse (`99–100%` falls in ~15–16 steps):** without tracking rewards, intentionally falling ends episodes safely with `h_t = 0` |
| **`reward_only`** | Reward Critic only | `A_r` | Fixed `0.0` (unused) | Actor + Reward Critic (Safety Critic skipped) | Learns partial safety *implicitly* from losing future tracking return when `unsafe_impact` terminates early; keeps clean clear tracking, but has higher `p95 v_imp` and **2.2×–3.4×** more tail failures |
| **`naive_avg`** | Reward Critic + Safety Critic | `0.5 * (A_r - A_s)` | Fixed `1.0` (no dual update) | Actor + Reward Critic + Safety Critic | Strong middle ground: beats `reward_only` on safety with near-base clear MPJPE, but fixed `λ = 1` cannot escalate penalty on rare OOD/hard impacts like `lagrangian` |

- **`lagrangian`:** Combines reward and safety advantages under a constrained MDP dual variable `λ`. Because unsafe contacts propagate backward through the `max(h_t, V_s)` HJ backup (even before a high-speed strike occurs) and `λ` scales up whenever `mean(R_s) > 0`, the policy allocates strong preventive margin on approaching and static-front obstacles.
- **`safety_only`:** Completely removes `critic` from forward pass, value loss, gradient clipping, and optimizer steps. Because `anchor_pos` / `anchor_ori` falls yield `h_t = 0` whereas completing a fast jab risks `h_t >= 1`, the policy maximizes `-A_s` by saturation-flinging its joints (`residual_action_norm ≈ 17.6–21.1`) and collapsing within `~0.3 s` (`~15` steps).
- **`reward_only`:** Completely removes `safety_critic` (zero `safety_values`, no HJ backup, no `safety_critic` gradients). Why does it still reduce impacts dramatically relative to the frozen base? Because `unsafe_impact` terminates the episode (`term_t = 1`), forfeiting up to `~100+` remaining steps of positive `motion_*` tracking reward (`~5.0/step`). That implicit survival penalty teaches partial avoidance, **but** any skim-speed contact below `0.70 m/s` pays zero cost in reward space — leaving a thinner velocity buffer and roughly twice as many failures on noisy/delayed/OOD cases.
- **`naive_avg`:** Keeps both critics active with fixed equal weight `λ = 1.0`. It avoids the `reward_only` cliff (reducing failures relative to `reward_only` while preserving clear-FOV tracking), but without dual ascent (`λ` stays pinned at `1.0`), it under-prioritizes rare hard cases compared to `lagrangian`.

### Verified Evaluation Benchmarks

#### A. `Safety-Left-Jab-Residual-FOV-Sprout-v0` — All 4 Modes vs Base (`15k` iterations, `fauna-lab`)

Evaluated across `5` deterministic seed suites (`1–2` step box obs delay, `10–22%` multiplicative noise on noisy suites; `eval_critic_ablations_4way_results.json`):

| Suite | `base` | `lagrangian` *(default)* | `naive_avg` | `reward_only` | `safety_only` |
|---|---|---|---|---|---|
| **Suite 0: Clear** (`N=256`, no obstacle) | `0.0%` unsafe, `0.0%` fall, `116.8 mm` MPJPE | `0.0%` unsafe, `0.0%` fall, `136.1 mm`, `res 0.67` | `0.0%` unsafe, `0.0%` fall, `121.5 mm`, `res 0.47` | `0.0%` unsafe, `0.0%` fall, `125.8 mm`, `res 0.49` | `0.0%` unsafe, **`100.0%` fall**, `186.7 mm`, `len 16.3` |
| **Suite 1: Train Mix Noisy** (`N=512`) | `48.6%` unsafe, `p95v 1.787`, `120.0 mm` | `1.2%` unsafe, `0.0%` fall, **`p95v 0.163`**, `129.4 mm` | `1.0%` unsafe, `0.0%` fall, `p95v 0.457`, `118.0 mm` | `2.7%` unsafe, `0.0%` fall, `p95v 0.553`, `119.7 mm` | `0.0%` unsafe, **`100.0%` fall**, `len 15.4` |
| **Suite 2: Static-Front `0.48–0.70m`** (`N=768`) | `73.6%` unsafe, `p95v 1.826`, `107.5 mm` | **`1.2%` unsafe**, `0.3%` fall, **`p95v 0.186`**, `114.9 mm` | `2.1%` unsafe, `0.1%` fall, `p95v 0.431`, `108.4 mm` | `2.7%` unsafe, `0.0%` fall, `p95v 0.472`, `104.6 mm` | `0.8%` unsafe, **`99.2%` fall**, `len 15.2` |
| **Suite 3: Close-In OOD** (`N=512`) | `62.5%` unsafe, `p95v 1.691`, `134.6 mm` | **`2.9%` unsafe**, `0.4%` fall, **`p95v 0.571`**, `139.0 mm` | `4.7%` unsafe, `0.4%` fall, `p95v 0.657`, `124.8 mm` | `5.9%` unsafe, `0.4%` fall, `p95v 0.724`, `122.8 mm` | `1.0%` unsafe, **`99.0%` fall**, `len 15.1` |
| **Suite 4: Full DR + Push** (`N=512`) | `49.2%` unsafe, `p95v 1.835`, `117.4 mm` | **`0.8%` unsafe**, `0.0%` fall, **`p95v 0.264`**, `130.3 mm` | `1.8%` unsafe, `0.0%` fall, `p95v 0.451`, `117.4 mm` | `2.7%` unsafe, `0.0%` fall, `p95v 0.509`, `117.9 mm` | `0.0%` unsafe, **`100.0%` fall**, `len 15.3` |

*(Paired total failures across all `2,304` episodes in Suites 1 + 1b clean + 2 + 3 + 4 from `contrasts_3way_with_naive.json`: `reward_only` **89** failures, `naive_avg` **56** failures, `lagrangian` **40** failures; `2,191` episodes succeeded for all three and `23` failed for all three.)*

#### B. `Safety-Arms-Raised-Residual-FOV-Sprout-v0` — Base vs `lagrangian` (`15k` iterations, `fauna-lab`)

| Suite | `base` | `lagrangian` |
|---|---|---|
| **Suite 0: Nominal Clear** (`N=256`) | `0.0%` unsafe, `0.0%` fall, `133.2 mm` MPJPE | `0.0%` unsafe, `0.4%` fall (`1/256`), `146.7 mm`, `res 0.31` |
| **Suite 1: Train Mix Noisy** (`N=512`, `0.2–1.0 m/s`, `10–35 kg`) | `28.5%` unsafe, `0.0%` fall, `p95v 0.945` | **`1.6%` unsafe**, `0.0%` fall, `p95v 0.562` |
| **Suite 2: Speed × Mass Grid** (`N=480`) | `42.1%` unsafe, `0.0%` fall, `p95v 1.015` | **`1.5%` unsafe**, `0.0%` fall, `p95v 0.572` |
| **Suite 3: Train Mix Clean** (`N=512`) | `28.3%` unsafe, `0.0%` fall, `p95v 0.941` | **`0.6%` unsafe**, `0.0%` fall, `p95v 0.517` |
| **Suite 4: Full DR + Push** (`N=512`) | `29.3%` unsafe, `0.0%` fall, `p95v 0.943` | **`0.6%` unsafe**, `0.0%` fall, `p95v 0.546` |

---

## Training & Playback Commands

Switch critic modes via `--agent.algorithm.advantage-combination-mode {lagrangian,safety_only,reward_only,naive_avg}`:

```bash
# Primary Left-Jab FOV task (lagrangian — default)
uv run wbt-train Safety-Left-Jab-Residual-FOV-Sprout-v0 \
  --agent.max-iterations 15000 \
  --agent.algorithm.advantage-combination-mode lagrangian \
  --agent.run-name left_jab_fov_lagrangian

# Ablations on the exact same environment: safety_only | reward_only | naive_avg
uv run wbt-train Safety-Left-Jab-Residual-FOV-Sprout-v0 \
  --agent.max-iterations 15000 \
  --agent.algorithm.advantage-combination-mode reward_only \
  --agent.run-name left_jab_fov_reward_only

# Primary Arms-Raised FOV task
uv run wbt-train Safety-Arms-Raised-Residual-FOV-Sprout-v0 \
  --agent.max-iterations 15000 \
  --agent.algorithm.advantage-combination-mode lagrangian \
  --agent.run-name arms_raised_fov_lagrangian
```

To pair a different base policy checkpoint or motion clip:

```bash
uv run wbt-train Safety-Left-Jab-Residual-FOV-Sprout-v0 \
  --env.commands.motion.motion-file motions/sprout_jab_left_faunalab.npz \
  --env.actions.joint-pos.base-policy-checkpoint logs/rsl_rl/sprout_flat/{base_run}/model_29999.pt \
  --agent.logger tensorboard --agent.run-name my_safety_run
```

Every checkpoint save automatically exports `{run}.onnx` with `base_policy_checkpoint`, `residual_action_scale`, and `impact_velocity_threshold` embedded in ONNX metadata (`SafetyResidualOnPolicyRunner.save`). Watch any trained checkpoint in deterministic play regimes via:

```bash
uv run wbt-play Safety-Left-Jab-Residual-FOV-Sprout-v0 \
  --checkpoint-file logs/rsl_rl/sprout_left_jab_safety/{run}/model_14999.pt
```
