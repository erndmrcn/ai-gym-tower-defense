"""Run the frozen 100k final study with isolated, resumable output directories."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

POLICIES = ("flat", "independent", "autoregressive", "hybrid", "hybrid-one-region", "autoregressive-shared")
GRID = [0, 10240, 25600, 50176, 75008, 100000]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_cli(log, *arguments):
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, "-m", "ai_gym_td.scripts.research", *map(str, arguments)],
            stdout=stream, stderr=subprocess.STDOUT, check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/final-study-v2_100k"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.out
    for folder in ("train", "validation", "eval", "logs", "report"):
        (root / folder).mkdir(parents=True, exist_ok=True)

    def run(policy, seed):
        label = f"{policy}__seed-{seed:02d}"
        weight = root / "train" / f"{label}.pt"
        metadata = weight.with_suffix(".training.json")
        if not metadata.is_file():
            run_cli(root / "logs" / f"{label}.train.log", "train", "--policy", policy,
                    "--seed", seed, "--steps", 100000, "--max-episode-steps", 12000,
                    "--validate", "--out", weight)
        data = read(metadata)
        config = data["config"]
        if (
            not weight.is_file() or (config["architecture"], config["seed"]) != (policy, seed)
            or config["range_mask"] or config["spending_cap"] is not None
            or config["max_episode_steps"] != 12000 or data["steps"] != 100000
            or data["map_steps"] != {"s_curve": 50000, "straight": 50000}
            or [p["step"] for p in data["validation_curve"]] != GRID
        ):
            raise ValueError(f"Incomplete or incompatible training result: {metadata}")
        for step in GRID:
            validation = read(root / "validation" / label / f"step-{step:06d}.validation.json")
            if validation["run_id"] != data["run_id"] or validation["step"] != step or {
                (row["map"], row["seed"], row["policy_seed"]) for row in validation["episodes"]
            } != {(name, s, s + 1_000_000) for name in ("s_curve", "straight") for s in range(10001, 10004)}:
                raise ValueError(f"Mismatched validation scenarios: {label} at {step}")
        print(f"Trained {label}", flush=True)
        evaluate(label, weight, data["run_id"])

    def evaluate(label, weight=None, run_id=None):
        out = root / "eval" / f"{label}.eval.json"
        if not out.is_file():
            checkpoint = ("--checkpoint", weight) if weight is not None else ()
            run_cli(root / "logs" / f"{label}.eval.log", "eval", *checkpoint,
                    "--map", "test", "--episodes", 5, "--seed", 149, "--policy-seed-offset", 1_000_000,
                    "--max-episode-steps", 12000, "--out", out)
        result = read(out)
        episodes = result["episodes"]
        expected = {(m, s) for m in ("chokepoint", "spiral") for s in range(149, 154)}
        if (
            {(row["map"], row["seed"]) for row in episodes} != expected or len(episodes) != len(expected)
            or any(row["invalid_actions"] for row in episodes)
            or result.get("run_id") != run_id or result["range_mask"]
            or result["spending_cap"] is not None or result["max_episode_steps"] != 12000
            or any(row["policy_seed"] != row["seed"] + 1_000_000 for row in episodes if run_id is not None)
        ):
            raise ValueError(f"Mismatched evaluation file: {out}")
        print(f"Evaluated {label}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, "greedy-coverage")]
        jobs.extend(pool.submit(run, policy, seed) for policy, seed in product(POLICIES, (1, 2, 3)))
        for job in as_completed(jobs):
            job.result()
    run_cli(root / "logs" / "report.log", "report", "--runs", root / "train", root / "eval",
            "--out", root / "report")
    print(f"Final reports written to {root / 'report'}", flush=True)


if __name__ == "__main__":
    main()
