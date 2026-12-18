"""Reproduce the study table and learning curves from saved run artifacts."""

import csv
import json
from collections import defaultdict
from html import escape
from statistics import mean, stdev

import numpy as np

METRICS = (
    "reward", "waves_survived", "base_hp", "gold_spent", "wait_frequency",
    "path_coverage", "off_path_towers", "never_fired_towers", "invalid_actions",
    "kills_per_gold", "wait_when_can_buy",
    "opening_gold_spent", "opening_off_route_gold", "opening_off_route_build_rate",
    "wave_3_completed", "wave_3_hp",
)
PAIRED_METRICS = ("win_rate", "reward", "waves_survived", "base_hp", "gold_spent", "kills_per_gold")
COLORS = ("#2563eb", "#a21caf", "#047857", "#c2410c", "#475569", "#b91c1c")


def validation_auc(curve, expected_steps):
    if [p["step"] for p in curve] != list(expected_steps):
        raise ValueError("Incomplete or mismatched validation steps")
    return sum((b["step"] - a["step"]) * (a["mean_reward"] + b["mean_reward"]) / 2
               for a, b in zip(curve, curve[1:]))


def learning_auc(runs):
    """Compare runs on the intersection of their logged episode-end intervals."""
    curves = [run["learning_curve"] for run in runs]
    if not curves or any(len(curve) < 2 for curve in curves):
        return None, [None] * len(curves)
    start = max(curve[0]["step"] for curve in curves)
    end = min(curve[-1]["step"] for curve in curves)
    if start >= end:
        return None, [None] * len(curves)
    aucs = []
    for curve in curves:
        steps = np.array([point["step"] for point in curve])
        rewards = [point["reward"] for point in curve]
        x = np.r_[start, steps[(steps > start) & (steps < end)], end]
        y = np.interp(x, steps, rewards)
        aucs.append(float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2)))
    return (start, end), aucs


def evaluation_rows(reports):
    """Aggregate episodes within each model seed before comparing training seeds."""
    protocols = {report.get("protocol", "pilot") for report in reports}
    if len(protocols) > 1:
        raise ValueError("Separate evaluation reports by simulator protocol")
    training = [report for report in reports if report["training_seed"] is not None]
    budgets = {
        (report.get("training_steps"), tuple(sorted((report.get("map_steps") or {}).items())))
        for report in training
    }
    if len(budgets) > 1:
        raise ValueError("Use matching training budgets and per-map step counts")
    if len({report.get("training_protocol", "pilot") for report in training}) > 1:
        raise ValueError("Separate checkpoints by training protocol")
    groups = defaultdict(lambda: defaultdict(dict))
    for report in reports:
        spending = report.get("spending_cap")
        training_spending = report.get("training_spending_cap")
        for row in report["episodes"]:
            models = groups[
                report["policy"], row["map"], report["max_episode_steps"],
                report.get("training_range_mask", False), report.get("range_mask", False),
                -1 if spending is None else spending,
                -1 if training_spending is None else training_spending,
            ]
            episodes = models[report["training_seed"]]
            if row["seed"] in episodes:
                raise ValueError("Duplicate evaluation episode for policy, mask settings, training seed, map, cap and seed")
            episodes[row["seed"]] = row
    # Refuse to average policies over different episode seeds for the same scenario.
    seed_sets = {}
    for (_, map_name, cap, _, _, _, _), models in groups.items():
        for episodes in models.values():
            expected = seed_sets.setdefault((map_name, cap), episodes.keys())
            if episodes.keys() != expected:
                raise ValueError(f"Use matching evaluation seeds on {map_name} at step cap {cap}")

    rows = []
    for (policy, map_name, cap, training_mask, eval_mask, spending, training_spending), models in sorted(groups.items()):
        values = defaultdict(list)
        for episodes in models.values():
            for key in METRICS:
                samples = [row[key] for row in episodes.values() if row.get(key) is not None]
                if samples:
                    values[key].append(mean(samples))
            values["win_rate"].append(mean(row["phase"] == "won" for row in episodes.values()))
            values["truncation_rate"].append(mean(row["truncated"] for row in episodes.values()))
        result = {
            "policy": policy, "map": map_name, "step_cap": cap,
            "spending_cap": None if spending == -1 else spending,
            "training_spending_cap": None if training_spending == -1 else training_spending,
            "protocol": next(iter(protocols)),
            "training_steps": next(iter(budgets))[0] if models.keys() != {None} else None,
            "training_range_mask": training_mask, "range_mask": eval_mask,
            "training_seeds": sum(seed is not None for seed in models),
            "episodes": sum(map(len, models.values())),
        }
        for key in (*METRICS, "win_rate", "truncation_rate"):
            samples = values[key]
            complete = len(samples) == len(models)
            result[f"mean_{key}"] = mean(samples) if complete else None
            result[f"sd_{key}"] = stdev(samples) if complete and len(samples) > 1 else None
        rows.append(result)
    return rows


def paired_mask_rows(reports):
    groups = defaultdict(lambda: defaultdict(list))
    for report in reports:
        seed = report["training_seed"]
        mask = report.get("range_mask", False)
        if seed is None or mask != report.get("training_range_mask", False):
            continue
        spending = report.get("spending_cap")
        training_spending = report.get("training_spending_cap")
        for row in report["episodes"]:
            key = (report["policy"], row["map"], report["max_episode_steps"], seed,
                   -1 if spending is None else spending, -1 if training_spending is None else training_spending)
            groups[key][mask].append({**row, "win_rate": float(row["phase"] == "won")})
    rows = []
    for (policy, map_name, cap, seed, spending, training_spending), conditions in sorted(groups.items()):
        if conditions.keys() != {False, True}:
            continue
        base, masked = conditions[False], conditions[True]
        row = {
            "policy": policy, "map": map_name, "step_cap": cap, "training_seed": seed,
            "spending_cap": None if spending == -1 else spending,
            "training_spending_cap": None if training_spending == -1 else training_spending,
        }
        for metric in PAIRED_METRICS:
            results = []
            for episodes in (base, masked):
                values = [ep[metric] for ep in episodes if ep.get(metric) is not None]
                results.append(mean(values) if values else None)
            a, b = results
            row[f"base_{metric}"], row[f"range_{metric}"] = a, b
            row[f"delta_{metric}"] = b - a if a is not None and b is not None else None
        rows.append(row)
    return rows


def paired_budget_rows(reports):
    groups = defaultdict(dict)
    for report in reports:
        seed = report["training_seed"]
        cap = report.get("spending_cap")
        trained_cap = report.get("training_spending_cap")
        if seed is None or cap is None or trained_cap not in (None, cap):
            continue
        for row in report["episodes"]:
            key = (
                report["policy"], row["map"], report["max_episode_steps"], cap, seed, row["seed"],
                report.get("training_range_mask", False), report.get("range_mask", False),
            )
            groups[key][trained_cap is not None] = {**row, "win_rate": float(row["phase"] == "won")}
    rows = []
    for (policy, map_name, step_cap, cap, seed, eval_seed, train_mask, eval_mask), pair in sorted(groups.items()):
        if pair.keys() != {False, True}:
            continue
        row = {
            "policy": policy, "map": map_name, "step_cap": step_cap, "spending_cap": cap,
            "training_seed": seed, "eval_seed": eval_seed,
            "training_range_mask": train_mask, "range_mask": eval_mask,
        }
        for metric in PAIRED_METRICS:
            a, b = pair[False].get(metric), pair[True].get(metric)
            row[f"eval_only_{metric}"], row[f"retrained_{metric}"] = a, b
            row[f"delta_{metric}"] = b - a if a is not None and b is not None else None
        rows.append(row)
    return rows


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def learning_svg(runs, *, validation=False):
    curves = [run for run in runs if run["learning_curve"]]
    points = [point for run in curves for point in run["learning_curve"]]
    step_max = max((point["step"] for point in points), default=1)
    low = min((point["reward"] for point in points), default=0.0)
    high = max((point["reward"] for point in points), default=1.0)
    if low == high:
        low, high = low - 1, high + 1
    policies = sorted({run["config"]["architecture"] for run in curves})
    color = dict(zip(policies, COLORS))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="470" viewBox="0 0 900 470">',
        '<rect width="900" height="470" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#172033">',
        f'<text x="70" y="25" font-size="20">{"Validation" if validation else "Training"} return by environment step</text>',
        '<text x="70" y="47">Each line is one training seed.</text>',
    ]
    for i in range(6):
        x, y = 70 + 152 * i, 390 - 63 * i
        svg.extend((
            f'<path d="M70 {y}H830 M{x} 75V390" stroke="#e5e7eb"/>',
            f'<text x="62" y="{y + 4}" text-anchor="end">{low + (high - low) * i / 5:.1f}</text>',
            f'<text x="{x}" y="411" text-anchor="middle">{step_max * i / 5:,.0f}</text>',
        ))
    for run in curves:
        coords = [
            (70 + 760 * p["step"] / step_max, 390 - 315 * (p["reward"] - low) / (high - low))
            for p in run["learning_curve"]
        ]
        config = run["config"]
        ink = color[config["architecture"]]
        pairs = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        masked = config.get("range_mask", False)
        dash = ' stroke-dasharray="5 4"' if masked else ""
        svg.append(f'<polyline points="{pairs}" fill="none" stroke="{ink}" opacity=".7"{dash}>')
        svg.append(f'<title>{escape(config["architecture"])} seed {config["seed"]}, range mask {masked}</title></polyline>')
        svg.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{ink}"/>' for x, y in coords)
    for i, policy in enumerate(policies):
        svg.append(f'<text x="{70 + 260 * (i % 3)}" y="{440 + 18 * (i // 3)}" fill="{color[policy]}">{escape(policy)}</text>')
    if not curves:
        svg.append('<text x="325" y="230">No completed training episodes</text>')
    return "\n".join([*svg, "</g></svg>"])


def write_report(run_dirs, output_dir):
    def load(pattern):
        paths = {path.resolve() for directory in run_dirs for path in directory.glob(pattern)}
        return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(paths)]

    runs, evaluations = load("*.training.json"), load("*.eval.json")
    if not runs and not evaluations:
        raise ValueError("No training or evaluation JSON found in the supplied directories")
    rows = evaluation_rows(evaluations)
    interval, aucs = learning_auc(runs)
    output_dir.mkdir(parents=True, exist_ok=True)
    if runs:
        (output_dir / "learning-curves.svg").write_text(learning_svg(runs), encoding="utf-8")
        data = {
            "interval_steps": interval,
            "runs": [
                {"policy": run["config"]["architecture"], "seed": run["config"]["seed"], "auc": auc,
                 "range_mask": run["config"].get("range_mask", False)}
                for run, auc in zip(runs, aucs)
            ],
        }
        (output_dir / "learning-auc.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write_csv(output_dir / "comparison.csv", rows)
    write_csv(output_dir / "paired-mask-effects.csv", paired_mask_rows(evaluations))
    write_csv(output_dir / "paired-budget-effects.csv", paired_budget_rows(evaluations))
    validated = [run for run in runs if run["config"].get("validation_steps")]
    if validated:
        grid = validated[0]["config"]["validation_steps"]
        if any(run["config"]["validation_steps"] != grid for run in validated):
            raise ValueError("Runs use different validation steps")
        auc_rows, point_rows, plot_runs = [], [], []
        for run in validated:
            curve = run["validation_curve"]
            key = {"policy": run["config"]["architecture"], "training_seed": run["config"]["seed"]}
            auc_rows.append({
                **key, "auc": validation_auc(curve, grid), "actor_parameters": run["actor_parameters"],
                "training_wall_seconds": run["training_wall_seconds"],
            })
            plot_runs.append({**run, "learning_curve": [
                {"step": point["step"], "reward": point["mean_reward"]} for point in curve
            ]})
            for point in curve:
                for name, metrics in point["maps"].items():
                    point_rows.append({**key, "step": point["step"], "map": name, **metrics})
        write_csv(output_dir / "validation-auc.csv", auc_rows)
        write_csv(output_dir / "validation-by-map.csv", point_rows)
        (output_dir / "validation-curves.svg").write_text(learning_svg(plot_runs, validation=True), encoding="utf-8")
