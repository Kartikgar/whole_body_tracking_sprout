from mjlab.tasks.registry import register_mjlab_task

from whole_body_tracking_mjlab.rl import SafetyResidualOnPolicyRunner

from .punch_safety_env_cfg import (
    sprout_arms_raised_safety_fov_env_cfg,
    sprout_arms_raised_safety_fov_no_dr_env_cfg,
    sprout_left_jab_safety_env_cfg,
    sprout_left_jab_safety_fov_adv2p_env_cfg,
    sprout_left_jab_safety_fov_env_cfg,
    sprout_left_jab_safety_fov_no_dr_env_cfg,
    sprout_left_jab_safety_fov_pelvis_bound_env_cfg,
    sprout_left_jab_safety_no_dr_env_cfg,
    sprout_punch_safety_env_cfg,
    sprout_punch_safety_no_dr_env_cfg,
)
from .rl_cfg import (
    sprout_arms_raised_safety_ppo_runner_cfg,
    sprout_left_jab_safety_adv2p_ppo_runner_cfg,
    sprout_left_jab_safety_ppo_runner_cfg,
    sprout_punch_safety_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="Safety-Punch-Residual-Sprout-v0",
    env_cfg=sprout_punch_safety_env_cfg(),
    play_env_cfg=sprout_punch_safety_env_cfg(play=True),
    rl_cfg=sprout_punch_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Punch-Residual-Sprout-No-DR-v0",
    env_cfg=sprout_punch_safety_no_dr_env_cfg(),
    play_env_cfg=sprout_punch_safety_no_dr_env_cfg(play=True),
    rl_cfg=sprout_punch_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Left-Jab-Residual-Sprout-v0",
    env_cfg=sprout_left_jab_safety_env_cfg(),
    play_env_cfg=sprout_left_jab_safety_env_cfg(play=True),
    rl_cfg=sprout_left_jab_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Left-Jab-Residual-Sprout-No-DR-v0",
    env_cfg=sprout_left_jab_safety_no_dr_env_cfg(),
    play_env_cfg=sprout_left_jab_safety_no_dr_env_cfg(play=True),
    rl_cfg=sprout_left_jab_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Left-Jab-Residual-FOV-Sprout-v0",
    env_cfg=sprout_left_jab_safety_fov_env_cfg(),
    play_env_cfg=sprout_left_jab_safety_fov_env_cfg(play=True),
    rl_cfg=sprout_left_jab_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Left-Jab-Residual-FOV-Sprout-No-DR-v0",
    env_cfg=sprout_left_jab_safety_fov_no_dr_env_cfg(),
    play_env_cfg=sprout_left_jab_safety_fov_no_dr_env_cfg(play=True),
    rl_cfg=sprout_left_jab_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Left-Jab-Residual-FOV-PelvisBound-Sprout-v0",
    env_cfg=sprout_left_jab_safety_fov_pelvis_bound_env_cfg(),
    play_env_cfg=sprout_left_jab_safety_fov_pelvis_bound_env_cfg(play=True),
    rl_cfg=sprout_left_jab_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Left-Jab-Residual-FOV-Adv2P-Sprout-v0",
    env_cfg=sprout_left_jab_safety_fov_adv2p_env_cfg(),
    play_env_cfg=sprout_left_jab_safety_fov_adv2p_env_cfg(play=True),
    rl_cfg=sprout_left_jab_safety_adv2p_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Arms-Raised-Residual-FOV-Sprout-v0",
    env_cfg=sprout_arms_raised_safety_fov_env_cfg(),
    play_env_cfg=sprout_arms_raised_safety_fov_env_cfg(play=True),
    rl_cfg=sprout_arms_raised_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)

register_mjlab_task(
    task_id="Safety-Arms-Raised-Residual-FOV-Sprout-No-DR-v0",
    env_cfg=sprout_arms_raised_safety_fov_no_dr_env_cfg(),
    play_env_cfg=sprout_arms_raised_safety_fov_no_dr_env_cfg(play=True),
    rl_cfg=sprout_arms_raised_safety_ppo_runner_cfg(),
    runner_cls=SafetyResidualOnPolicyRunner,
)
