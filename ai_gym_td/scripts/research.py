"""Train and evaluate the resource-aware tower defense study."""

import argparse
import json
import platform
from pathlib import Path
from uuid import uuid4

from ai_gym_td.research_env import (
    GREEDY_LABELS,
    GREEDY_SCORERS,
    MAPS,
    PROTOCOL,
    STUDY_POLICIES,
    TEST_MAPS,
    TRAIN_MAPS,
)
from ai_gym_td.research_eval import evaluate_research
from ai_gym_td.research_watch import SPEEDS, watch_research


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--policy", choices=STUDY_POLICIES, required=True)
    train.add_argument("--steps", type=positive_int, default=50_000)
    train.add_argument("--rollout-steps", type=positive_int, default=256)
    train.add_argument("--max-episode-steps", type=positive_int, default=8_000)
    train.add_argument("--seed", type=int, default=1)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--range-mask", action="store_true")
    train.add_argument("--spending-cap", type=int, help="Maximum total gold spent on builds per episode.")
    train.add_argument("--log-every", type=positive_int, default=4096, help="Progress interval in environment steps.")
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--checkpoint", type=Path, help="Omit to use the greedy heuristic.")
    evaluate.add_argument("--map", choices=(*MAPS, "train", "test"), default="test")
    evaluate.add_argument("--episodes", type=positive_int, default=3)
    evaluate.add_argument("--seed", type=int, default=100)
    evaluate.add_argument("--policy-seed-offset", type=int, default=0)
    evaluate.add_argument("--max-episode-steps", type=positive_int)
    evaluate.add_argument("--gif", type=Path, help="Replay of the first episode.")
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--spending-cap", type=int, help="Maximum total gold spent on builds per episode.")
    watch = commands.add_parser("watch", help="Watch an AI play in a live Pygame window.")
    watch.add_argument("--checkpoint", type=Path, help="Omit to watch the greedy heuristic.")
    watch.add_argument("--map", choices=MAPS, default="chokepoint")
    watch.add_argument("--seed", type=int, default=100)
    watch.add_argument("--max-episode-steps", type=positive_int)
    watch.add_argument("--speed", type=float, choices=SPEEDS, default=1)
    for command in (evaluate, watch):
        command.add_argument("--greedy-scorer", choices=GREEDY_SCORERS, default="coverage",
                             help="Scoring rule for Greedy without a checkpoint.")
        command.add_argument("--range-mask", action=argparse.BooleanOptionalAction, default=None,
                             help="Restrict placements to route reach. Defaults to checkpoint setting.")
    args = parser.parse_args()
    if args.command in ("eval", "train") and args.spending_cap is not None and args.spending_cap < 0:
        parser.error("--spending-cap must be non-negative")

    if args.command == "train" or args.checkpoint:
        import torch

        torch.set_num_threads(1)
    if args.command == "train":
        from ai_gym_td.research_train import TrainingConfig, train_research

        next_log = args.log_every
        run_id = uuid4().hex
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists() or args.out.with_suffix(".training.json").exists():
            parser.error("Training output already exists; choose a new output path")
        def progress(steps, latest_episode):
            nonlocal next_log
            if steps < next_log and steps != args.steps:
                return
            episode = (
                f"last_episode={latest_episode['reward']:.2f} ({latest_episode['map']})"
                if latest_episode else "no completed episodes yet"
            )
            print(f"{args.policy} seed={args.seed} {steps}/{args.steps} steps  {episode}", flush=True)
            next_log = (steps // args.log_every + 1) * args.log_every

        payload = train_research(TrainingConfig(
            architecture=args.policy, seed=args.seed, total_steps=args.steps,
            rollout_steps=args.rollout_steps, max_episode_steps=args.max_episode_steps,
            range_mask=args.range_mask,
            spending_cap=args.spending_cap,
        ), on_rollout=progress)
        payload["run_id"] = run_id
        payload["runtime"] = {"python": platform.python_version(), "torch": str(torch.__version__)}
        torch.save(payload, args.out)
        write_json(args.out.with_suffix(".training.json"), {
            key: value for key, value in payload.items() if key != "weights"
        })
        print(f"Saved {args.out} after {payload['steps']} environment steps")
        return

    checkpoint = None
    if args.checkpoint:
        if args.greedy_scorer != "coverage":
            parser.error("--greedy-scorer combat is for Greedy without a checkpoint")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != 1:
            parser.error("--checkpoint must be produced by research train")
    max_steps = args.max_episode_steps or (
        checkpoint["config"]["max_episode_steps"] if checkpoint else 8_000
    )
    trained_with_mask = bool(checkpoint and checkpoint["config"].get("range_mask", False))
    range_mask = trained_with_mask if args.range_mask is None else args.range_mask
    if args.command == "watch":
        try:
            watch_research(
                args.map, args.seed, max_steps, checkpoint, args.speed,
                range_mask=range_mask, greedy_scorer=args.greedy_scorer,
            )
        except ImportError as exc:
            parser.exit(1, f"{exc}\n")
        return

    maps = {"train": TRAIN_MAPS, "test": TEST_MAPS}.get(args.map, (args.map,))
    results = evaluate_research(
        maps, range(args.seed, args.seed + args.episodes), max_steps, checkpoint, args.gif,
        range_mask=range_mask, greedy_scorer=args.greedy_scorer, spending_cap=args.spending_cap,
        policy_seed_offset=args.policy_seed_offset,
    )
    results["policy"] = checkpoint["config"]["architecture"] if checkpoint else GREEDY_LABELS[args.greedy_scorer]
    results["training_seed"] = checkpoint["config"]["seed"] if checkpoint else None
    results["max_episode_steps"] = max_steps
    results["range_mask"] = range_mask
    results["training_range_mask"] = trained_with_mask
    results["training_spending_cap"] = checkpoint["config"].get("spending_cap") if checkpoint else None
    results["protocol"] = PROTOCOL
    results["policy_seed_offset"] = args.policy_seed_offset
    if checkpoint is not None:
        results["training_protocol"] = checkpoint.get("protocol", "pilot")
        results["training_steps"] = checkpoint["steps"]
        results["map_steps"] = checkpoint.get("map_steps")
        results["training_config"] = checkpoint["config"]
        results["run_id"] = checkpoint.get("run_id")
    write_json(args.out, results)
    print(json.dumps(results["maps"], indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
