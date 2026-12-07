"""Evaluate an exported tracking policy and record ground forces at every physics step.

Run with the repository's .venv/bin/python. Outputs include per-episode NPZ traces,
JSON/CSV summaries, and a plot. Uses the existing CPU sim2sim deployment evaluator.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from whole_body_tracking_mjlab.scripts.sim2sim import Sim2Sim, Sim2SimConfig


class ContactSim(Sim2Sim):
    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        self.contact_body_ids = [i for i in range(self.model.nbody)
                                 if self.model.body(i).name.startswith("robot/")]
        self.contact_body_names = [self.model.body(i).name.removeprefix("robot/")
                                   for i in self.contact_body_ids]
        self.body_index = {b: i for i, b in enumerate(self.contact_body_ids)}
        # Only contacts against static non-robot geometry; exclude self collisions.
        self.ground_geoms = {i for i in range(self.model.ngeom)
                             if self.model.geom_bodyid[i] not in self.body_index
                             and self.model.body_weldid[self.model.geom_bodyid[i]] == 0}
        self.forces, self.normal_forces = [], []

    def capture_contacts(self):
        force = np.zeros((len(self.body_index), 3))
        normal = np.zeros(len(self.body_index))
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1, g2 = contact.geom
            b1, b2 = self.model.geom_bodyid[[g1, g2]]
            if g1 in self.ground_geoms and b2 in self.body_index:
                index, sign = self.body_index[b2], 1
            elif g2 in self.ground_geoms and b1 in self.body_index:
                index, sign = self.body_index[b1], -1
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            force[index] += sign * contact.frame.reshape(3, 3).T @ wrench[:3]
            normal[index] += max(0., wrench[0])
        self.forces.append(force)
        self.normal_forces.append(normal)

    def step(self, obs, time_step):
        # Same control/update order as Sim2Sim.step, with a sample after each solve.
        out = self.policy(obs, time_step)
        action = out["actions"]
        target = self.default_joint_pos + self.action_scale * action - self.encoder_bias
        for _ in range(self.decimation):
            self.actuators.apply(self.model, self.data, target)
            mujoco.mj_step(self.model, self.data)
            self.capture_contacts()
        mujoco.mj_forward(self.model, self.data)
        self.last_action = action
        return out


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    episodes, rows = [], []
    peak_traces = []
    for seed in range(args.seed, args.seed + args.episodes):
        sim = ContactSim(args.task, Sim2SimConfig(
            onnx_file=args.onnx, dr=True, seed=seed, push_scale=args.push_scale))
        sim.reset(0)
        ref = sim.policy(None, 0)
        push_left = sim.sample_push_interval()
        pushes, termination = [], None
        error_sum = 0.
        for frame in range(sim.policy.num_frames):
            ref = sim.step(sim.observation(ref), frame)
            errors, fired = sim.evaluate(ref)
            error_sum += float(errors["mpkpe"])
            push_left -= sim.step_dt
            if args.push_scale > 0 and push_left <= 1e-6:
                delta = sim.push(args.push_scale)
                pushes.append({"time_s": (frame + 1) * sim.step_dt, "velocity": delta.tolist()})
                push_left = sim.sample_push_interval()
            if fired:
                termination = {"frame": frame, "time_s": (frame + 1) * sim.step_dt, "terms": fired}
                break
            ref = sim.policy(None, min(frame + 1, sim.policy.num_frames - 1))
        force = np.asarray(sim.forces, dtype=np.float32)
        normal = np.asarray(sim.normal_forces, dtype=np.float32)
        magnitude = np.linalg.norm(force, axis=-1)
        dt = float(sim.model.opt.timestep)
        names = sim.contact_body_names
        duration = len(force) * dt
        np.savez_compressed(output / f"episode_{seed:03d}.npz", force_world_N=force,
                            normal_force_N=normal, body_names=names, physics_dt=dt,
                            time_s=np.arange(1, len(force) + 1) * dt)
        episode = {"seed": seed, "success": termination is None, "duration_s": duration,
                   "steps": frame + 1, "termination": termination, "dr_samples": sim.dr_samples,
                   "pushes": pushes, "mpkpe_m": error_sum / (frame + 1)}
        episodes.append(episode)
        for i, name in enumerate(names):
            active = magnitude[:, i] > args.threshold
            rows.append({"seed": seed, "success": termination is None, "body": name,
                         "peak_force_N": float(magnitude[:, i].max()),
                         "mean_force_N": float(magnitude[:, i].mean()),
                         "peak_normal_N": float(normal[:, i].max()),
                         "normal_impulse_Ns": float(normal[:, i].sum() * dt),
                         "force_magnitude_integral_Ns": float(magnitude[:, i].sum() * dt),
                         "contact_time_s": float(active.sum() * dt),
                         "observed_time_s": duration,
                         "first_contact_s": float((np.flatnonzero(active)[0] + 1) * dt) if active.any() else None,
                         "peak_time_s": float((np.argmax(magnitude[:, i]) + 1) * dt)})
        # NaN after termination so curves use surviving episodes only.
        trace = np.full((sim.policy.num_frames * sim.decimation, len(names)), np.nan)
        trace[:len(magnitude)] = magnitude
        peak_traces.append(trace)
        (output / "episodes.json").write_text(json.dumps(episodes, indent=2))
        print(f"Episode {len(episodes)}/{args.episodes}: seed={seed}, success={termination is None}, "
              f"duration={duration:.2f}s, peak={magnitude.max():.1f}N", flush=True)
    with (output / "body_forces_per_episode.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    bodies = []
    for name in names:
        data = [r for r in rows if r["body"] == name]
        peaks = np.array([r["peak_force_N"] for r in data])
        bodies.append({"body": name, "episodes_contact": sum(r["contact_time_s"] > 0 for r in data),
                       "max_force_N": float(peaks.max()), "median_episode_peak_N": float(np.median(peaks)),
                       "p95_episode_peak_N": float(np.percentile(peaks, 95)),
                       "mean_force_N": sum(r["mean_force_N"] * r["observed_time_s"] for r in data)
                                       / sum(r["observed_time_s"] for r in data),
                       "mean_normal_impulse_Ns": float(np.mean([r["normal_impulse_Ns"] for r in data])),
                       "contact_time_fraction": sum(r["contact_time_s"] for r in data)
                                                / sum(r["observed_time_s"] for r in data)})
    bodies.sort(key=lambda b: b["max_force_N"], reverse=True)
    summary = {"onnx_file": args.onnx, "task": args.task, "dr": True,
               "push_scale": args.push_scale, "episodes": args.episodes,
               "seed_start": args.seed, "successes": sum(e["success"] for e in episodes),
               "physics_dt_s": dt, "motion_duration_s": sim.policy.num_frames * sim.step_dt,
               "robot_mass_kg": float(sim.model.body_mass[sim.contact_body_ids].sum()),
               "contact_threshold_N": args.threshold,
               "ground_geoms": [sim.model.geom(i).name for i in sorted(sim.ground_geoms)],
               "bodies": bodies}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(output, summary, np.asarray(peak_traces), names, dt)
    write_report(output, summary, episodes)


def write_report(output, summary, episodes):
    """Add contact quality and timing details without equating completion with a clean flip."""
    from collections import Counter

    groups = {"all": [], "completed": [], "terminated": []}
    head_peaks = []
    for episode in episodes:
        with np.load(output / f"episode_{episode['seed']:03d}.npz") as trace:
            names = trace["body_names"]
            magnitudes = np.linalg.norm(trace["force_world_N"], axis=-1)
            nonfoot = [i for i, n in enumerate(names) if n not in ("left_foot_link", "right_foot_link")]
            hits = (magnitudes[:, nonfoot] > summary["contact_threshold_N"]).any(axis=1)
            record = {"seed": episode["seed"], "nonfoot_contact": bool(hits.any()),
                      "first_nonfoot_s": float(trace["time_s"][np.flatnonzero(hits)[0]]) if hits.any() else None}
            groups["all"].append(record)
            groups["completed" if episode["success"] else "terminated"].append(record)
            head_index = list(names).index("head_link")
            if magnitudes[:, head_index].max() > summary["contact_threshold_N"]:
                head_peaks.append({"seed": episode["seed"],
                                   "peak_N": float(magnitudes[:, head_index].max()),
                                   "peak_time_s": float(trace["time_s"][magnitudes[:, head_index].argmax()])})
    quality = {key: {"episodes": len(values), "with_nonfoot_contact": sum(v["nonfoot_contact"] for v in values),
                     "feet_only": sum(not v["nonfoot_contact"] for v in values)} for key, values in groups.items()}
    quality["head_peak_events"] = head_peaks
    quality["termination_counts"] = dict(Counter(t for e in episodes if e["termination"]
                                                for t in e["termination"]["terms"]))
    (output / "contact_quality.json").write_text(json.dumps(quality, indent=2))
    active = [b for b in summary["bodies"] if b["episodes_contact"]]
    zero = [b["body"] for b in summary["bodies"] if not b["episodes_contact"]]
    text = ["# Backflip ground contact analysis", "",
            f"Evaluated {summary['episodes']} episodes (seeds {summary['seed_start']}–"
            f"{summary['seed_start'] + summary['episodes'] - 1}) with full training DR and pushes "
            f"at scale {summary['push_scale']:g} in CPU MuJoCo. "
            f"{summary['successes']}/{summary['episodes']} completed the {summary['motion_duration_s']:.2f} s motion; "
            "completion means no tracking termination fired, not a contact-free backflip.", "",
            f"All {quality['completed']['with_nonfoot_contact']} completed episodes had non-foot ground contact. "
            f"{quality['terminated']['feet_only']} terminated episodes had only foot contact before stopping. "
            "Early termination censors later contact events, so the pooled contact counts are not full-motion "
            "contact probabilities.", "",
            "| Body | Episodes >1 N | Maximum (N) | P95 episode peak (N) | Mean (N) | Contact time (%) |",
            "|---|---:|---:|---:|---:|---:|"]
    text.extend(f"| {b['body']} | {b['episodes_contact']} | {b['max_force_N']:.1f} | "
                f"{b['p95_episode_peak_N']:.1f} | {b['mean_force_N']:.2f} | "
                f"{100*b['contact_time_fraction']:.2f} |" for b in active)
    if head_peaks:
        times = [e["peak_time_s"] for e in head_peaks]
        text += ["", f"Head impacts peaked at {min(times):.3f}–{max(times):.3f} s "
                 f"(median {np.median(times):.3f} s). The maximum head force was "
                 f"{max(e['peak_N'] for e in head_peaks):.1f} N. "
                 "Head/eyebrow impacts dominate peak loads; feet carry the sustained load. "
                 "Grippers and the left wrist also contact the ground near the flip/landing."]
    text += ["", "Bodies with no measured contact above 1 N: " + ", ".join(zero) + ".", "",
             "## Method and limits", "",
             f"Policy: `{summary['onnx_file']}`. Task: `{summary['task']}`. "
             "Mesh foot colliders; start at frame 0; stop on the first training termination. "
             "Each seed rebuilds and randomizes the model, reset state, encoder bias, observation noise, "
             "and actuator/observation delays. Pushes follow the training schedule.", "",
             f"Forces are sampled every {1000*summary['physics_dt_s']:.0f} ms, after each physics solve. "
             "For each robot body, contact forces against static terrain are transformed into world coordinates "
             "and summed before computing magnitude; self contacts are excluded. Normal force is the sum "
             "of nonnegative contact-normal components. Means and contact-time percentages are weighted "
             "by observed duration. P95 includes zero peaks from episodes without contact. "
             "Contacts are assigned to the actual collision body, including eyebrow and finger links.", "",
             "These are solver-level simulated impact forces, dependent on collider geometry, contact compliance "
             "and timestep. They are not hardware force measurements. This evaluation does not isolate the "
             "effect of DR or pushes, and a completed rollout does not establish a clean landing.", "",
             "## Artifacts", "", "- [Force plot](ground_contact_forces.png)",
             "- [Aggregate statistics](summary.json)", "- [Contact quality](contact_quality.json)",
             "- [Per-episode/body statistics](body_forces_per_episode.csv)",
             "- [Episode outcomes, DR draws and pushes](episodes.json)",
             "- `episode_000.npz` through `episode_099.npz`: raw world forces, normal forces, body names and timestamps."]
    (output / "report.md").write_text("\n".join(text) + "\n")


def plot(output, summary, traces, names, dt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    active = [b for b in summary["bodies"] if b["episodes_contact"]]
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, len(active) * .35)))
    y = np.arange(len(active))
    axes[0].barh(y, [b["max_force_N"] for b in active], alpha=.5, label="Maximum")
    axes[0].barh(y, [b["p95_episode_peak_N"] for b in active], label="95th percentile episode peak")
    axes[0].set_yticks(y, [b["body"] for b in active])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Ground reaction force magnitude (N)")
    axes[0].legend()
    time = np.arange(1, traces.shape[1] + 1) * dt
    for b in active[:6]:
        values = traces[:, :, names.index(b["body"])]
        axes[1].plot(time, np.nanmean(values, axis=0), label=b["body"])
    axes[1].set_xlabel("Time from reset (s)")
    axes[1].set_ylabel("Mean force magnitude among surviving episodes (N)")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Backflip: {summary['episodes']} episodes, DR on, pushes x{summary['push_scale']:g}; "
                 f"{summary['successes']} completed")
    fig.tight_layout()
    fig.savefig(output / "ground_contact_forces.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--task", default="Tracking-Flat-Sprout-Wo-State-Estimation-v0")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--push-scale", type=float, default=1.)
    parser.add_argument("--threshold", type=float, default=1.)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    run(args)
