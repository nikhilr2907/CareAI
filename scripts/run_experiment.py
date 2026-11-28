import argparse
import csv
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run one recorded training job or one held-out baseline/policy evaluation."
    )
    parser.add_argument("mode", choices=("train", "baseline", "policy"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Policy evaluation weights or training warm restart (iterations are additional).",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=8)
    parser.add_argument("--num-robots", type=int)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument(
        "--input-encoding",
        choices=("standard", "fourier"),
        default=None,
        help="Input encoding for a fresh model (default: the checkpoint's, else fourier).",
    )
    parser.add_argument(
        "--routing-model",
        choices=("checkpoint", "initial"),
        default="checkpoint",
        help="Use saved routing weights or the same initial routing model for policy ablations.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--disable-optional-transformers", action="store_true")
    parser.add_argument("--max-episode-time", type=float, default=float("inf"))
    parser.add_argument("--stochastic-tasks-per-hour", type=float, default=0)
    parser.add_argument("--feature-mode", choices=("full", "hidden"), default="full")
    for setting in ("domain-randomization", "telemetry-noise", "movement-failures"):
        parser.add_argument(
            f"--{setting}",
            choices=("enabled", "disabled"),
            default="disabled" if setting == "domain-randomization" else "enabled",
        )
    args = parser.parse_args(argv)
    if (
        min(args.iterations, args.rollout_steps, args.eval_steps, args.cpu_threads, args.hidden_dim)
        <= 0
    ):
        parser.error("Job lengths, hidden dimension and CPU threads must be positive")
    if args.num_robots is not None and args.num_robots <= 0:
        parser.error("--num-robots must be positive")
    if args.save_interval is not None and args.save_interval <= 0:
        parser.error("--save-interval must be positive")
    if args.stochastic_tasks_per_hour < 0 or args.max_episode_time <= 0:
        parser.error("Demand rate must be nonnegative and episode duration positive")
    if args.mode == "policy" and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("Policy evaluation requires an existing --checkpoint")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if not args.config.is_file():
        parser.error(f"Config does not exist: {args.config}")
    return args


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git_revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
    )
    return {"revision": result.stdout.strip() or None, "dirty": bool(dirty.stdout.strip())}


def prepare_runtime(args):
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.disable_optional_transformers:
        sys.modules["transformers"] = None  # type: ignore[assignment]
    sys.path.insert(0, str(ROOT))
    import random

    import numpy as np
    import torch

    from src.environment.graph import edge
    from src.environment.robot.robot_simulator import RobotSimulator
    from src.utils import training_utils

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    edge.INCLUDE_EQUIPMENT_EMERGENCY_FEATURES = args.feature_mode == "full"
    if args.movement_failures == "disabled":
        RobotSimulator._STUCK_TRIGGER_RATE_PER_S = 0.0
        RobotSimulator._SLIP_TRIGGER_PROB = 0.0
    original_factory = training_utils.create_env_from_config_file

    def create_env(*positional, **keywords):
        keywords["use_task_creation_actor"] = False
        env, count = original_factory(*positional, **keywords)
        env.seed_exogenous(args.seed)
        env.congestion_randomizer.enable = args.domain_randomization == "enabled"
        env.telemetry_noise_manager.enable = args.telemetry_noise == "enabled"
        return env, count

    training_utils.create_env_from_config_file = create_env
    return training_utils


def train(args):
    sys.argv = [
        "run_training.py",
        "--config",
        str(args.config.resolve()),
        "--output-dir",
        str(args.output_dir.parent.resolve()),
        "--exp-name",
        args.output_dir.name,
        "--seed",
        str(args.seed),
        "--iterations",
        str(args.iterations),
        "--rollout-steps",
        str(args.rollout_steps),
        "--device",
        args.device,
        "--hidden-dim",
        str(args.hidden_dim),
        "--warmup-iters",
        "0",
        "--eval-interval",
        "0",
        "--log-interval",
        "1",
        "--save-interval",
        str(args.save_interval or max(1, args.iterations // 4)),
        "--max-episode-time",
        "inf",
        "--stochastic-tasks-per-hour",
        str(args.stochastic_tasks_per_hour),
    ]
    if args.num_robots is not None:
        sys.argv += ["--num-robots", str(args.num_robots)]
    if args.checkpoint is not None:
        sys.argv += ["--checkpoint", str(args.checkpoint.resolve())]
    if args.input_encoding is not None:
        sys.argv += ["--input-encoding", args.input_encoding]
    runpy.run_path(str(ROOT / "run_training.py"), run_name="__main__")
    with (args.output_dir / "logs" / "training_iterations.csv").open(newline="") as stream:
        iterations = list(csv.DictReader(stream))
    write_json(
        args.output_dir / "training_summary.json",
        {
            "mode": "train",
            "iterations": len(iterations),
            "ppo_updates": sum(row["ppo_updated"] == "True" for row in iterations),
            "final": iterations[-1],
            "note": "Training statistics are not held-out baseline comparisons.",
        },
    )


def evaluate(args, runtime, on_step=None):
    import torch

    env, _ = runtime.create_env_from_config_file(
        str(args.config),
        num_robots=args.num_robots,
        max_episode_time=args.max_episode_time,
        stochastic_tasks_per_hour=args.stochastic_tasks_per_hour,
    )
    policy = None
    if args.mode == "policy":
        from src.multi_agent_ppo.gapo_ppo import GAPOPPO

        state = env.reset()
        sku_features = state.get("node_sku_features")
        sku_dim = sku_features.shape[2] if sku_features is not None else None
        device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        device = "cpu" if device == "auto" else device
        policy = GAPOPPO(
            node_continuous_dim=state["node_continuous"].shape[1] + (16 if sku_dim else 0),
            num_departments=len(env.graph_state.department_order or []) or 10,
            edge_feat_dim=state["edge_features"].shape[1],
            robot_feat_dim=state["robot_features"].shape[1],
            task_feat_dim=state["task_features"].shape[0],
            queue_feat_dim=state["queue_features"].shape[0],
            num_categories=len(env.graph_state.category_order or []),
            sku_feat_dim=sku_dim,
            hidden_dim=args.hidden_dim,
            input_encoding=GAPOPPO.resolve_input_encoding(
                str(args.checkpoint), args.input_encoding
            ),
            use_debiasing=False,
            edge_cost_manager=env.edge_cost_manager if args.routing_model == "checkpoint" else None,
            device=device,
        )
        policy.load(str(args.checkpoint))
        policy.policy.eval()
        policy.policy_old.eval()
    start = time.perf_counter()
    metrics = runtime.run_evaluation(
        env,
        args.eval_steps,
        args.seed,
        policy,
        10,
        10.0,
        200.0,
        use_baseline=args.mode == "baseline",
        output_dir=args.output_dir,
        on_step=on_step,
    )
    metrics.update(
        {
            "schema_version": 1,
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "config": args.config.stem,
            "mode": args.mode,
            "seed": args.seed,
            "num_robots": env.num_robots,
            "wall_seconds": time.perf_counter() - start,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "feature_mode": args.feature_mode,
            "routing_model": args.routing_model if policy is not None else "initial",
            "eval_steps": args.eval_steps,
            "max_episode_time": args.max_episode_time
            if args.max_episode_time != float("inf")
            else None,
            **{
                key: getattr(args, key)
                for key in (
                    "stochastic_tasks_per_hour",
                    "domain_randomization",
                    "telemetry_noise",
                    "movement_failures",
                )
            },
            "metric_notes": {
                "on_time_rate": "Among completed deliveries with an original deadline; null if none.",
                "total_unfinished": "Unique delivery requests across pending, queues and manual recovery.",
                "stockout_sku_hours": "End-of-step stockout count integrated over sampled simulation time.",
                "fractions": "Robot-time fractions sampled at each step, not instantaneous fleet counts.",
            },
        }
    )
    write_json(args.output_dir / "metrics.json", metrics)
    print(
        json.dumps(
            {
                key: metrics[key]
                for key in (
                    "mode",
                    "config",
                    "seed",
                    "completed",
                    "total_unfinished",
                    "throughput_per_hour",
                )
            }
        ),
        flush=True,
    )


def main(argv=None, on_step=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, args.output_dir / "config_snapshot.json")
    manifest = {
        "schema_version": 1,
        "status": "running",
        "code": git_revision(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "command": sys.argv,
        "settings": {
            key: str(value) if isinstance(value, Path) else None if value == float("inf") else value
            for key, value in vars(args).items()
        },
        "training_horizon": "Continuous; no automatic config curriculum or episode resets.",
    }
    if args.mode == "train" and args.checkpoint is not None:
        manifest["training_restart"] = {
            "checkpoint": str(args.checkpoint.resolve()),
            "additional_iterations": args.iterations,
            "semantics": "Warm restart; fresh simulation, counters, warmup schedules and PPO buffers. "
            "Saved edge-cost replay is restored.",
            "optimizer_learning_rates": "Restored from checkpoint when optimizer state is present.",
            "task_creation_actor": "Disabled by wrapper; saved actor state is ignored.",
        }
    path = args.output_dir / "manifest.json"
    write_json(path, manifest)
    start = time.perf_counter()
    try:
        runtime = prepare_runtime(args)
        if args.mode == "train":
            train(args)
        else:
            evaluate(args, runtime, on_step=on_step)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest["wall_seconds"] = time.perf_counter() - start
        write_json(path, manifest)


if __name__ == "__main__":
    main()
