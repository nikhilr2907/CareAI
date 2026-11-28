import argparse
import csv
import hashlib
import json
import logging
import random
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from src.environment.gapo_env import GAPOTaskAssignmentEnv
from src.environment.graph.config_loader import (
    get_num_robots_from_config,
    get_robot_max_capacity_from_config,
    load_config_from_file,
)
from src.environment.graph.edge import GraphEdge
from src.environment.graph.graph_state import GraphState
from src.environment.graph_helpers import validate_connectivity
from src.utils.evaluation_metrics import EvaluationMetrics


def seed_all(seed: int) -> None:
    """Seed the Python, NumPy and Torch generators that every simulation component draws from."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


DEFAULT_REWARD_SCALE = 1.0


def scale_credit(credit: float, reward_scale: float, reward_clip: float | None) -> float:
    """Scale a per-task credit and clip it the same way for training and evaluation."""
    scaled = credit * reward_scale
    if reward_clip is not None and reward_clip > 0:
        return float(np.clip(scaled, -reward_clip, reward_clip))
    return scaled


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Restore the Python, NumPy and Torch generators on exit so side work leaves training unchanged."""
    saved = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])
        torch.random.set_rng_state(saved[2])
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train GAPO policy for hospital robot task assignment"
    )

    config_group = parser.add_mutually_exclusive_group(required=False)
    config_group.add_argument("--config", type=str, help="Path to hospital config JSON file")
    config_group.add_argument(
        "--configs-dir",
        type=str,
        default=None,
        help="Directory containing multiple config files for curriculum learning",
    )
    config_group.add_argument(
        "--config-list",
        type=str,
        nargs="+",
        help="List of specific config files for curriculum learning",
    )

    parser.add_argument(
        "--curriculum",
        type=str,
        default="none",
        choices=["adaptive", "fixed", "random", "none"],
        help="Curriculum learning schedule (default: none)",
    )
    parser.add_argument(
        "--config-interval",
        type=int,
        default=500,
        help="Config switch interval for fixed schedule (default: 500)",
    )
    parser.add_argument(
        "--perf-threshold",
        type=float,
        default=50.0,
        help="Performance threshold for adaptive schedule (default: 50.0)",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10000,
        help="Number of training iterations (default: 10000)",
    )
    parser.add_argument("--lr", type=float, default=0.0003, help="Learning rate (default: 0.0003)")
    parser.add_argument(
        "--actor-lr", type=float, default=None, help="Actor learning rate (default: same as --lr)"
    )
    parser.add_argument(
        "--critic-lr", type=float, default=None, help="Critic learning rate (default: same as --lr)"
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=64, help="Hidden dimension for GNN (default: 64)"
    )
    parser.add_argument(
        "--input-encoding",
        type=str,
        default=None,
        choices=["standard", "fourier"],
        help="Input encoding after normalisation (default: the checkpoint's, else fourier)",
    )
    parser.add_argument(
        "--critic-coef", type=float, default=0.5, help="Critic loss coefficient (default: 0.5)"
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.01,
        help="Entropy coefficient magnitude (default: 0.01)",
    )
    parser.add_argument(
        "--min-adv-std",
        type=float,
        default=1e-3,
        help="Minimum advantage std for normalization (default: 1e-3)",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=1000,
        help="Rollout steps per iteration (default: 1000)",
    )

    parser.add_argument(
        "--bridge-url",
        type=str,
        default=None,
        help="WebSocket URL of the ROS bridge server (overrides ROS_BRIDGE_URL in .env)",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint file to resume from"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use (default: auto)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")

    parser.add_argument(
        "--num-robots",
        type=int,
        default=None,
        help="Number of robots (default: read from config or 5)",
    )
    parser.add_argument(
        "--max-episode-time",
        type=float,
        default=float("inf"),
        help="Max episode time in seconds (default: inf = no episode resets)",
    )
    parser.add_argument(
        "--stochastic-tasks-per-hour",
        type=float,
        default=2.0,
        help="Expected stochastic ad-hoc task generation rate per simulated hour (default: 2.0)",
    )
    parser.add_argument(
        "--stochastic-task-cap-per-hour",
        type=int,
        default=2,
        help="Hard cap on stochastic ad-hoc tasks created in any rolling simulated hour (default: 2)",
    )
    parser.add_argument(
        "--initial-stochastic-tasks",
        type=int,
        default=0,
        help="Initial stochastic ad-hoc tasks at reset (bounded by hourly cap, default: 0)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for checkpoints and logs (default: outputs)",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Experiment name (default: auto-generated timestamp)",
    )
    parser.add_argument(
        "--log-interval", type=int, default=10, help="Logging interval in iterations (default: 10)"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=100,
        help="Model save interval in iterations (default: 100)",
    )
    parser.add_argument(
        "--max-assignments-per-step",
        type=int,
        default=10,
        help="Max task assignments per simulation step (default: 10)",
    )
    parser.add_argument(
        "--reward-clip",
        type=float,
        default=200.0,
        help="Clip per-step rewards to [-reward_clip, reward_clip] (default: 200)",
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=DEFAULT_REWARD_SCALE,
        help=f"Scale per-task credits (default: {DEFAULT_REWARD_SCALE})",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=50,
        help="Warmup iterations using heuristic/mild penalties (default: 50)",
    )
    parser.add_argument(
        "--warmup-mix",
        type=float,
        default=0.8,
        help="Probability of heuristic action during warmup (default: 0.8)",
    )
    parser.add_argument(
        "--warmup-consumption-scale",
        type=float,
        default=0.6,
        help="Scale consumption rates during warmup (default: 0.6)",
    )
    parser.add_argument(
        "--warmup-entropy-mult",
        type=float,
        default=2.0,
        help="Entropy coefficient multiplier during warmup (default: 2.0)",
    )

    parser.add_argument(
        "--ranking-max-pairs-per-group",
        type=int,
        default=64,
        help="Max sampled assignment pairs per env-step group for ranking losses (default: 64)",
    )
    parser.add_argument(
        "--ranking-min-adv-gap",
        type=float,
        default=1e-4,
        help="Skip ranking pairs with |adv_i-adv_j| below this threshold (default: 1e-4)",
    )

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=200,
        help="Evaluation interval in iterations (default: 200)",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=1000,
        help="Number of environment steps per evaluation (default: 1000)",
    )
    parser.add_argument(
        "--eval-seeds",
        type=int,
        nargs="*",
        default=[123, 456, 789],
        help="Fixed seeds for evaluation runs (default: 123 456 789)",
    )

    return parser.parse_args()


def load_curriculum_from_configs(config_paths: List[str]) -> List[Tuple[str, str]]:
    """Build curriculum list of (config_path, description) from file paths, skipping missing files."""
    curriculum = []

    for config_path in config_paths:
        config_file = Path(config_path)
        if not config_file.exists():
            print(f"Warning: Config file not found: {config_path}, skipping...")
            continue

        description = config_file.stem.replace("_", " ").title()
        curriculum.append((str(config_path), description))

    if not curriculum:
        raise ValueError("No valid config files found for curriculum!")

    return curriculum


def _build_graph_state(nodes, edge_pairs, meta) -> GraphState:
    """Parse nodes + edge pairs from config into a GraphState with fully populated GraphEdge objects."""
    graph_state = GraphState()
    graph_state.nodes = nodes
    edges_detailed = {(e.get("from"), e.get("to")): e for e in meta.get("edges_detailed", [])}
    graph_state.edges = []
    for from_idx, to_idx in edge_pairs:
        from_node = nodes[from_idx]
        to_node = nodes[to_idx]
        distance = np.sqrt(
            (from_node.center_x - to_node.center_x) ** 2
            + (from_node.center_y - to_node.center_y) ** 2
        )
        detail = edges_detailed.get((from_idx, to_idx)) or edges_detailed.get((to_idx, from_idx))
        graph_state.edges.append(
            GraphEdge(
                from_node=from_node.node_id,
                to_node=to_node.node_id,
                distance_m=float(detail.get("distance_m", distance)) if detail else distance,
                corridor_width=float(detail.get("corridor_width", 1.9)) if detail else 1.9,
                entry_point=(from_node.center_x, from_node.center_y),
                exit_point=(to_node.center_x, to_node.center_y),
                max_v_ms=0.5,
                clutter_level=np.random.random() * 0.3,
                active_robot_ids=[],
                has_patient_bed=np.random.random() < 0.1,
                edge_id=detail.get("edge_id") if detail else None,
                mode=detail.get("mode") if detail else None,
                bidirectional=detail.get("bidirectional", True) if detail else True,
                floor_delta=int(detail.get("floor_delta", 0)) if detail else 0,
                travel_time_model=detail.get("travel_time_model") if detail else None,
                constraints=detail.get("constraints", "") if detail else "",
                robot_restricted=detail.get("robot_restricted", False) if detail else False,
                equipment_base_rate=dict(detail.get("equipment_base_rate", {})) if detail else {},
                emergency_rate_per_hour=float(detail.get("emergency_rate_per_hour", 0.01))
                if detail
                else 0.01,
            )
        )
    graph_state.sku_database = meta.get("sku_database")
    graph_state.demand_profiles = meta.get("demand_profiles")
    graph_state.category_order = meta.get("category_order")
    graph_state.department_order = meta.get("department_order")
    graph_state.robot_initial_nodes = meta.get("robot_initial_nodes")
    validate_connectivity(graph_state)
    return graph_state


def create_env_from_config_file(
    config_path: str,
    num_robots: Optional[int] = None,
    max_episode_time: float = 28800.0,
    timestep_seconds: float = 1.0,
    stochastic_tasks_per_hour: float = 2.0,
    stochastic_task_cap_per_hour: int = 2,
    initial_stochastic_tasks: int = 0,
    fleet_event_logger=None,
    log_dir=None,
    use_task_creation_actor: bool = True,
    edge_cost_manager=None,
):
    """Create a simulation environment from a config JSON file."""
    nodes, edge_pairs, meta = load_config_from_file(config_path)
    if num_robots is None:
        num_robots = get_num_robots_from_config(config_path)
    robot_max_capacity = get_robot_max_capacity_from_config(config_path)
    graph_state = _build_graph_state(nodes, edge_pairs, meta)
    env = GAPOTaskAssignmentEnv(
        num_robots=num_robots,
        num_nodes=len(nodes),
        max_episode_time=max_episode_time,
        timestep_seconds=timestep_seconds,
        stochastic_tasks_per_hour=stochastic_tasks_per_hour,
        max_stochastic_tasks_per_hour=stochastic_task_cap_per_hour,
        initial_stochastic_tasks=initial_stochastic_tasks,
        use_task_creation_actor=use_task_creation_actor,
        robot_max_capacity=robot_max_capacity,
        fleet_event_logger=fleet_event_logger,
        log_dir=log_dir,
        edge_cost_manager=edge_cost_manager,
    )
    env.graph_state = graph_state
    env._custom_graph_state = graph_state
    return env, len(nodes)


def create_real_env_from_config_file(
    config_path: str,
    robot_backend,
    num_robots: Optional[int] = None,
    max_episode_time: float = 28800.0,
    timestep_seconds: float = 1.0,
    stochastic_tasks_per_hour: float = 2.0,
    stochastic_task_cap_per_hour: int = 2,
    initial_stochastic_tasks: int = 0,
    fleet_event_logger=None,
    log_dir=None,
):
    """Create a real-deployment environment (GAPOTaskAssignmentEnvReal) from a config JSON file."""
    from ..environment.gapo_env_real import GAPOTaskAssignmentEnvReal

    nodes, edge_pairs, meta = load_config_from_file(config_path)
    if num_robots is None:
        num_robots = get_num_robots_from_config(config_path)
    robot_max_capacity = get_robot_max_capacity_from_config(config_path)
    graph_state = _build_graph_state(nodes, edge_pairs, meta)
    env = GAPOTaskAssignmentEnvReal(
        robot_backend=robot_backend,
        num_robots=num_robots,
        num_nodes=len(nodes),
        max_episode_time=max_episode_time,
        timestep_seconds=timestep_seconds,
        stochastic_tasks_per_hour=stochastic_tasks_per_hour,
        max_stochastic_tasks_per_hour=stochastic_task_cap_per_hour,
        initial_stochastic_tasks=initial_stochastic_tasks,
        robot_max_capacity=robot_max_capacity,
        fleet_event_logger=fleet_event_logger,
        log_dir=log_dir,
    )
    env.graph_state = graph_state
    env._custom_graph_state = graph_state
    return env, len(nodes)


def setup_logging_and_output(args):
    """Set up logging, output directories, and system monitoring for GPU cluster training."""
    if args.exp_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.exp_name = f"gapo_{timestamp}"

    output_dir = Path(args.output_dir) / args.exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "checkpoints").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)
    (output_dir / "metrics").mkdir(exist_ok=True)

    logger = logging.getLogger("GAPO_Training")
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    log_file = output_dir / "logs" / "training.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    logger.info(f"Logging to file: {log_file}")

    logger.info("=" * 80)
    logger.info("GAPO Training Session")
    logger.info("=" * 80)
    logger.info(f"Experiment: {args.exp_name}")
    logger.info(f"Output Directory: {output_dir}")

    if torch.cuda.is_available():
        logger.info(f"GPU Available: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Version: {torch.version.cuda}")
        logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            logger.info(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.2f} GB)")
    else:
        logger.info("GPU: Not available, using CPU")

    config_dict = vars(args)
    config_file = output_dir / "config.json"
    with open(config_file, "w") as f:
        json.dump(config_dict, f, indent=2, default=str)
    logger.info(f"Configuration saved to: {config_file}")
    logger.info("=" * 80)

    return logger, output_dir, args.exp_name


def log_gpu_memory(logger):
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9
            reserved = torch.cuda.memory_reserved(i) / 1e9
            logger.info(f"GPU {i} Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")


def select_nearest_robot(task, robots, graph_state, action_mask):
    available = [i for i in range(len(robots)) if action_mask[i]]
    if not available:
        available = list(range(len(robots)))
    task_node = graph_state.nodes[task.from_location_index]
    best_robot = available[0]
    best_dist = float("inf")
    for robot_id in available:
        robot = robots[robot_id]
        rx, ry = robot.current_position
        dist = ((task_node.center_x - rx) ** 2 + (task_node.center_y - ry) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_robot = robot_id
    return best_robot


def apply_consumption_scale(env, scale: Optional[float]):
    if scale is None:
        return
    if hasattr(env, "graph_state") and env.graph_state is not None:
        env.graph_state.consumption_scale = float(scale)
    for node in env.graph_state.nodes:
        if not hasattr(node, "_base_consumption_rate"):
            node._base_consumption_rate = node.consumption_rate
        node.consumption_rate = node._base_consumption_rate * scale


def run_evaluation(
    eval_env,
    eval_steps,
    eval_seed,
    policy,
    max_assignments_per_step,
    timesteps_per_decision,
    reward_clip,
    reward_scale,
    use_baseline=False,
    output_dir=None,
    on_step=None,
):
    """Evaluate without changing the training process's random-number streams."""
    model = policy.policy if policy is not None else None
    was_training = model.training if model is not None else None
    if model is not None:
        model.eval()
    try:
        with preserve_rng_state():
            return _evaluation_rollout(
                eval_env,
                eval_steps,
                eval_seed,
                policy,
                max_assignments_per_step,
                timesteps_per_decision,
                reward_clip,
                reward_scale,
                use_baseline,
                output_dir,
                on_step,
            )
    finally:
        if model is not None:
            model.train(bool(was_training))


def _evaluation_rollout(
    eval_env,
    eval_steps,
    eval_seed,
    policy,
    max_assignments_per_step,
    timesteps_per_decision,
    reward_clip,
    reward_scale,
    use_baseline,
    output_dir,
    on_step=None,
):
    """Measure a single finite horizon; count full deliveries rather than pickup legs."""
    if eval_steps <= 0 or timesteps_per_decision <= 0:
        raise ValueError("Evaluation steps and decision interval must be positive")
    if use_baseline and eval_env.edge_cost_manager.using_learned_model:
        raise ValueError("Baseline evaluation requires a fresh, untrained edge-cost manager")
    torch.manual_seed(eval_seed)
    np.random.seed(eval_seed)
    random.seed(eval_seed)
    eval_env.seed_exogenous(eval_seed)
    initial_rng = np.random.RandomState(eval_seed)
    for edge in eval_env.graph_state.edges:
        edge.clutter_level = float(initial_rng.random_sample() * 0.3)
        edge.has_patient_bed = bool(initial_rng.random_sample() < 0.1)
    eval_env.learn_edge_costs = False
    state = eval_env.reset()
    initial_state = {
        "edges": [
            (edge.clutter_level, edge.has_patient_bed) for edge in eval_env.graph_state.edges
        ],
        "robot_starts": [sim.current_node_index for sim in eval_env.robot_simulators],
        "stock": [node.sku_inventory for node in eval_env.graph_state.nodes],
    }
    initial_digest = hashlib.sha256(json.dumps(initial_state, sort_keys=True).encode()).hexdigest()
    metrics = EvaluationMetrics(eval_env, output_dir)
    eval_reward = 0.0
    late_at_assignment = 0
    try:
        for _ in range(eval_steps):
            if use_baseline:
                eval_env.pending_tasks.sort(key=lambda task: (task.arrival_time, task.task_id))
            else:
                if eval_env.pending_tasks:
                    eval_env.pending_tasks = policy.score_and_rank_tasks(
                        eval_env.pending_tasks,
                        state,
                        eval_env.current_time,
                        temperature=0.0,
                    )
                score_and_resort_robot_queues(eval_env, policy, state)
            for robot in eval_env.robots:
                robot.enforce_capacity_limits()
                robot.promote_from_overflow()
            assignments_this_step = 0
            while eval_env.pending_tasks and assignments_this_step < max_assignments_per_step:
                task = eval_env.pending_tasks[0]
                robot_mask = eval_env.get_robot_availability_mask(task)
                if not robot_mask.any():
                    break
                action = (
                    select_nearest_robot(task, eval_env.robots, eval_env.graph_state, robot_mask)
                    if use_baseline
                    else policy.select_action_greedy(eval_env._get_state_dict(), robot_mask)[0]
                )
                if not eval_env.assign_task_to_robot(action, task):
                    break
                metrics.record_assignment(task)
                assignments_this_step += 1
                if task.get_time_to_deadline(eval_env.current_time) < 0:
                    late_at_assignment += 1
            before = eval_env.current_time
            state, _, done, info = eval_env.step(dt=timesteps_per_decision)
            metrics.record_step(eval_env, eval_env.current_time - before)
            if on_step is not None:
                on_step(eval_env, metrics)
            # Matches the training reward: per-task credits, scaled and clipped per task.
            eval_reward += sum(
                scale_credit(credit, reward_scale, reward_clip)
                for credit in info["task_completion_credits"].values()
            )
            if done:
                break
        return {
            **metrics.summary(eval_env),
            "reward": eval_reward,
            "late_at_assignment": late_at_assignment,
            "initial_state_sha256": initial_digest,
        }
    finally:
        metrics.close()


EVAL_METRICS = (
    "reward",
    "completed",
    "completed_on_time",
    "completed_late",
    "pending",
    "latency_mean_min",
    "latency_p90_min",
    "stockout_sku_hours",
    "rescues",
    "throughput_per_hour",
    "on_time_rate",
    "completion_rate",
    "total_unfinished",
    "queued_tasks",
    "overdue_unfinished",
)


def log_eval_comparison(rows, iteration, csv_path: Path, logger) -> None:
    """Append per-seed policy/baseline rows to csv_path and log each metric's mean paired delta."""
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["iteration", "seed", "mode", *EVAL_METRICS])
        for seed, policy_m, baseline_m in rows:
            writer.writerow([iteration, seed, "policy", *(policy_m[m] for m in EVAL_METRICS)])
            writer.writerow([iteration, seed, "baseline", *(baseline_m[m] for m in EVAL_METRICS)])

    logger.info(f"  Eval vs non-learned baseline (paired, n={len(rows)} seeds):")
    for m in EVAL_METRICS:
        policy_v = np.array([p[m] for _, p, _ in rows], dtype=float)
        baseline_v = np.array([b[m] for _, _, b in rows], dtype=float)
        delta = policy_v - baseline_v
        if np.isnan(delta).all():
            continue
        logger.info(
            f"    {m:<20} policy={np.nanmean(policy_v):9.2f} baseline={np.nanmean(baseline_v):9.2f} "
            f"delta={np.nanmean(delta):+9.2f} sd={np.nanstd(delta):.2f}"
        )


def score_and_resort_robot_queues(env, ppo, state=None) -> None:
    """Re-sort queued tasks by the learned scorer; ppo=None keeps arrival order."""
    if ppo is None:
        for robot in env.robots:
            robot.resort_queue()
            robot.resort_overflow()
        return

    if state is None:
        state = env._get_state_dict()

    state_tensor = ppo._state_dict_to_tensor(state)
    with torch.no_grad():
        context = ppo.policy.encode_context(state_tensor)

    for robot in env.robots:
        all_tasks = robot.task_queue[1:] + robot.overflow_queue
        if all_tasks:
            task_inputs = ppo.task_inputs(all_tasks, env.current_time)
            with torch.no_grad():
                scores = ppo.policy.score_tasks(task_inputs, context).cpu().numpy()
            for task, score in zip(all_tasks, scores):
                task.learned_score = float(score)
        robot.resort_queue()
        robot.resort_overflow()
