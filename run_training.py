import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.analytics.realtime_collector import RealtimeAnalyticsCollector
from src.environment.gapo_env import GAPOTaskAssignmentEnv
from src.environment.graph.config_loader import list_available_configs
from src.environment.state_layout import (
    QUEUE_FEATURE_NAMES,
    ROBOT_FEATURE_NAMES,
    TASK_FEATURE_NAMES,
)
from src.multi_agent_ppo.gapo_ppo import GAPOPPO, Memory
from src.utils.decision_logger import DecisionLogger
from src.utils.evaluation_metrics import append_training_metrics, unfinished_tasks
from src.utils.fleet_event_logger import FleetEventLogger
from src.utils.policy_inspector import PolicyInspector
from src.utils.ranking_snapshot_logger import RankingSnapshotLogger
from src.utils.robot_sample_logger import RobotSampleLogger
from src.utils.task_logger import TaskLogger
from src.utils.training_utils import (
    apply_consumption_scale,
    create_env_from_config_file,
    load_curriculum_from_configs,
    log_eval_comparison,
    log_gpu_memory,
    parse_args,
    preserve_rng_state,
    run_evaluation,
    scale_credit,
    score_and_resort_robot_queues,
    seed_all,
    select_nearest_robot,
    setup_logging_and_output,
)

# Embedding table size used when a config lists no departments.
DEFAULT_NUM_DEPARTMENTS = 10
# Default actor and critic learning rates relative to --lr.
ACTOR_LR_SCALE = 1.2
CRITIC_LR_SCALE = 0.5
# Smoothing weight of the running reward.
RUNNING_REWARD_ALPHA = 0.05
# Adaptive curriculum averages this many recent iteration rewards.
ADAPTIVE_REWARD_WINDOW = 20
# Random curriculum waits this long on a config, then switches with this probability.
RANDOM_SWITCH_MIN_ITERATIONS = 100
RANDOM_SWITCH_PROBABILITY = 0.1
# Iterations between metric and analytics snapshots.
SNAPSHOT_INTERVAL = 50
# Bounds outside which the PPO health warnings fire.
CLIP_FRACTION_LOW = 0.01
CLIP_FRACTION_HIGH = 0.5
GRAD_NORM_LOW = 1e-3
GRAD_NORM_HIGH = 10.0
ENTROPY_LOSS_NEAR_ZERO = -0.001


@dataclass(frozen=True)
class PolicyInputDims:
    """Graph-dependent input sizes that a policy network is built for."""

    base_node_dim: int
    sku_feat_dim: int | None
    edge_feat_dim: int
    num_departments: int
    num_categories: int


def policy_input_dims(env: GAPOTaskAssignmentEnv) -> PolicyInputDims:
    """Read the policy input sizes an environment's graph produces."""
    graph = env.graph_state
    if graph is None:
        raise ValueError("The environment has no graph loaded")
    if graph.category_order:
        base_node_dim = graph.get_node_features_with_category_stats()[0].shape[1]
        sku_feat_dim = graph.get_node_sku_features()[0].shape[2]
    else:
        base_node_dim = graph.get_node_features_complete()[0].shape[1]
        sku_feat_dim = None
    return PolicyInputDims(
        base_node_dim=base_node_dim,
        sku_feat_dim=sku_feat_dim,
        edge_feat_dim=graph.get_edge_features_complete()[0].shape[1],
        num_departments=(
            len(graph.department_order) if graph.department_order else DEFAULT_NUM_DEPARTMENTS
        ),
        num_categories=len(graph.category_order or []),
    )


def main():
    args = parse_args()
    if args.checkpoint and not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {args.checkpoint}")

    logger, output_dir, _ = setup_logging_and_output(args)

    task_logger = TaskLogger(output_dir / "logs")
    decision_logger = DecisionLogger(output_dir / "logs")
    ranking_logger = RankingSnapshotLogger(output_dir / "logs")
    robot_sample_logger = RobotSampleLogger(output_dir / "logs")

    analytics = RealtimeAnalyticsCollector(
        output_dir=output_dir / "analytics",
        mode="sim",
        snapshot_frequency=50,
        task_logger=task_logger,
        robot_sample_logger=robot_sample_logger,
    )

    if args.seed is not None:
        seed_all(args.seed)
        logger.info(f"Random seed set to: {args.seed}")

    use_curriculum = args.curriculum != "none"

    if not args.config and not args.config_list and not args.configs_dir:
        default_config = Path("configs") / "revised_hospital_config_v3.json"
        args.config = str(default_config)

    if args.config:
        if not Path(args.config).exists():
            raise FileNotFoundError(f"Config file not found: {args.config}")
        curriculum_configs = [(args.config, Path(args.config).stem)]
        use_curriculum = False
        logger.info(f"Single-config mode: {args.config}")

    elif args.config_list:
        curriculum_configs = load_curriculum_from_configs(args.config_list)
        logger.info(f"Multi-config mode: {len(curriculum_configs)} configs specified")

    elif args.configs_dir:
        available_configs = list_available_configs(args.configs_dir)
        if not available_configs:
            raise ValueError(f"No config files found in directory: {args.configs_dir}")
        curriculum_configs = load_curriculum_from_configs(available_configs)
        logger.info(f"Curriculum mode: {len(curriculum_configs)} configs from {args.configs_dir}")

    else:
        raise ValueError("Must specify --config, --config-list, or --configs-dir")

    if len(curriculum_configs) == 1:
        use_curriculum = False

    current_config_idx = 0

    num_robots = args.num_robots  # Can be None (will be read from config)
    max_episode_time = args.max_episode_time
    timestep_seconds = 1.0
    stochastic_tasks_per_hour = args.stochastic_tasks_per_hour
    stochastic_task_cap_per_hour = args.stochastic_task_cap_per_hour
    initial_stochastic_tasks = args.initial_stochastic_tasks

    curriculum_schedule = args.curriculum
    config_switch_interval = args.config_interval
    performance_threshold = args.perf_threshold

    hidden_dim = args.hidden_dim
    num_attention_heads = 4

    lr = args.lr
    actor_lr = args.actor_lr if args.actor_lr is not None else lr * ACTOR_LR_SCALE
    critic_lr = args.critic_lr if args.critic_lr is not None else lr * CRITIC_LR_SCALE
    gamma = 0.99  # Discounts future rewards: bounds critic targets, differentiates fast vs slow completions.
    K_epochs = 4
    eps_clip = 0.2
    lambda_gae = 0.95
    critic_coef = args.critic_coef
    entropy_coef = args.entropy_coef
    min_adv_std = args.min_adv_std

    max_training_iterations = args.iterations
    rollout_steps = args.rollout_steps
    timesteps_per_decision = 10.0
    save_interval = args.save_interval
    log_interval = args.log_interval
    max_assignments_per_step = args.max_assignments_per_step
    reward_clip = args.reward_clip
    reward_scale = args.reward_scale
    warmup_iters = args.warmup_iters
    warmup_mix = args.warmup_mix
    warmup_consumption_scale = args.warmup_consumption_scale
    warmup_entropy_mult = args.warmup_entropy_mult
    ranking_max_pairs_per_group = args.ranking_max_pairs_per_group
    ranking_min_adv_gap = args.ranking_min_adv_gap

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    checkpoint_dir = output_dir / "checkpoints"

    logger.info("\n" + "=" * 80)
    logger.info("GAPO TRAINING - Hospital Robot Task Assignment")
    logger.info("=" * 80)
    logger.info(f"Device: {device}")
    logger.info(f"Hidden Dimension: {hidden_dim}")
    logger.info(f"Attention Heads: {num_attention_heads}")
    logger.info(f"Learning Rate: {lr}")
    logger.info(f"Actor LR: {actor_lr}")
    logger.info(f"Critic LR: {critic_lr}")
    logger.info(f"Max Iterations: {max_training_iterations}")
    logger.info(f"Rollout Steps: {rollout_steps}")
    logger.info(f"Save Interval: {save_interval}")
    logger.info(f"Log Interval: {log_interval}")
    logger.info(f"Critic Coef: {critic_coef}")
    logger.info(f"Entropy Coef: {entropy_coef}")
    logger.info(f"Min Advantage Std: {min_adv_std}")
    logger.info(
        f"Warmup: iters={warmup_iters} mix={warmup_mix} consumption_scale={warmup_consumption_scale} entropy_mult={warmup_entropy_mult}"
    )
    logger.info(f"Max Assignments Per Step: {max_assignments_per_step}")
    logger.info(
        f"Stochastic Tasks: rate_per_hour={stochastic_tasks_per_hour} "
        f"cap_per_hour={stochastic_task_cap_per_hour} "
        f"initial={initial_stochastic_tasks}"
    )
    logger.info(
        f"Ranking Aux: max_pairs_per_group={ranking_max_pairs_per_group} "
        f"min_adv_gap={ranking_min_adv_gap}"
    )
    logger.info(f"Eval Interval: {args.eval_interval}")
    logger.info(f"Eval Steps: {args.eval_steps}")
    logger.info(f"Eval Seeds: {args.eval_seeds}")

    if use_curriculum:
        logger.info(
            f"Curriculum Learning: Enabled ({curriculum_schedule} schedule), {len(curriculum_configs)} stages"
        )
        if curriculum_schedule == "fixed":
            logger.info(f"  Switch interval: {config_switch_interval} iterations")
        elif curriculum_schedule == "adaptive":
            logger.info(f"  Performance threshold: {performance_threshold} avg reward")
        for idx, (path, desc) in enumerate(curriculum_configs):
            logger.info(f"  Config {idx + 1}: {desc} ({path})")
    else:
        logger.info(
            f"Single Config Training: {curriculum_configs[0][1]} ({curriculum_configs[0][0]})"
        )

    logger.info("=" * 80)

    def create_env_with_config(config_idx, for_eval=False, edge_cost_manager=None):
        """Create environment from curriculum config at the given index; eval envs get no loggers or learned demand."""
        config_path, config_desc = curriculum_configs[config_idx]
        if for_eval:
            env, _ = create_env_from_config_file(
                config_path,
                num_robots=num_robots,
                max_episode_time=max_episode_time,
                timestep_seconds=timestep_seconds,
                stochastic_tasks_per_hour=stochastic_tasks_per_hour,
                stochastic_task_cap_per_hour=stochastic_task_cap_per_hour,
                initial_stochastic_tasks=initial_stochastic_tasks,
                use_task_creation_actor=False,
                edge_cost_manager=edge_cost_manager,
            )
            return env, config_desc

        label = (
            f"Config {config_idx + 1}/{len(curriculum_configs)}: {config_desc}"
            if use_curriculum
            else f"Config: {config_desc}"
        )
        logger.info(f"Loading {label} ({config_path})")

        env, num_nodes = create_env_from_config_file(
            config_path,
            num_robots=num_robots,
            max_episode_time=max_episode_time,
            timestep_seconds=timestep_seconds,
            stochastic_tasks_per_hour=stochastic_tasks_per_hour,
            stochastic_task_cap_per_hour=stochastic_task_cap_per_hour,
            initial_stochastic_tasks=initial_stochastic_tasks,
            fleet_event_logger=FleetEventLogger(output_dir / "logs"),
            log_dir=output_dir / "logs",
        )

        total_categories = set()
        for node in env.graph_state.nodes:
            total_categories.update(node.get_all_categories())
        cat_str = f", categories={len(total_categories)}" if total_categories else ""
        logger.info(
            f"  nodes={num_nodes} robots={env.num_robots} edges={len(env.graph_state.edges)}{cat_str}"
        )

        return env, config_desc

    env, current_config_desc = create_env_with_config(current_config_idx)
    analytics.sku_logger = env.sku_logger
    analytics.initialize(env.graph_state.nodes)
    input_dims = policy_input_dims(env)
    sku_feat_dim = input_dims.sku_feat_dim
    sku_embed_dim = 16
    node_continuous_dim = input_dims.base_node_dim + (
        sku_embed_dim if sku_feat_dim is not None else 0
    )
    num_shift_periods = 4  # night, morning, afternoon, evening

    ppo = GAPOPPO(
        node_continuous_dim=node_continuous_dim,
        num_node_types=4,
        num_departments=input_dims.num_departments,
        num_shift_periods=num_shift_periods,
        num_day_types=2,
        edge_feat_dim=input_dims.edge_feat_dim,
        node_type_embedding_dim=8,
        department_embedding_dim=16,
        shift_embedding_dim=4,
        day_type_embedding_dim=4,
        robot_feat_dim=len(ROBOT_FEATURE_NAMES),
        task_feat_dim=len(TASK_FEATURE_NAMES),
        queue_feat_dim=len(QUEUE_FEATURE_NAMES),
        num_categories=input_dims.num_categories,
        sku_feat_dim=sku_feat_dim,
        sku_embed_dim=sku_embed_dim,
        hidden_dim=hidden_dim,
        num_attention_heads=num_attention_heads,
        input_encoding=GAPOPPO.resolve_input_encoding(args.checkpoint, args.input_encoding),
        lr=lr,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        gamma=gamma,
        K_epochs=K_epochs,
        eps_clip=eps_clip,
        lambda_gae=lambda_gae,
        critic_coef=critic_coef,
        entropy_coef=entropy_coef,
        min_adv_std=min_adv_std,
        ranking_max_pairs_per_group=ranking_max_pairs_per_group,
        ranking_min_adv_gap=ranking_min_adv_gap,
        task_creation_actor=getattr(env, "task_creation_actor", None),
        edge_cost_manager=getattr(env, "edge_cost_manager", None),
        device=device,
        logger=logger,
    )
    if args.checkpoint:
        ppo.load(str(Path(args.checkpoint).resolve()), edge_cost_manager=env.edge_cost_manager)
        logger.info(
            "Warm restart from %s: restored policy, available optimizer and edge-cost state. "
            "Running %s additional iterations on a fresh simulation; iteration counters, "
            "warmup schedules and PPO rollout buffers restart; saved edge-cost replay is restored. "
            "This is not an exact simulation resume.",
            args.checkpoint,
            max_training_iterations,
        )
        logger.info(
            "Optimizer learning rates after checkpoint load (saved rates retained when present): %s",
            [group["lr"] for group in ppo.optimizer.param_groups],
        )
        if ppo.task_creation_actor is None:
            logger.info("Task creation actor disabled; any saved actor state is ignored.")
    initial_checkpoint = checkpoint_dir / "gapo_initial.pth"
    ppo.save(str(initial_checkpoint), edge_cost_manager=env.edge_cost_manager)
    logger.info(
        "Saved initial policy for matched learning-curve evaluation: %s", initial_checkpoint
    )
    policy_params = sum(p.numel() for p in ppo.policy.parameters())
    edge_cost_params = 0
    if (
        hasattr(env, "edge_cost_manager")
        and getattr(env.edge_cost_manager, "model", None) is not None
    ):
        edge_cost_params = sum(p.numel() for p in env.edge_cost_manager.model.parameters())
    # policy_old is a frozen copy of the policy, so it is not counted again.
    total_params = policy_params + edge_cost_params
    trainable_params = sum(p.numel() for p in ppo.policy.parameters() if p.requires_grad)
    logger.info(
        f"Model parameters: policy={policy_params:,} "
        f"edge_cost={edge_cost_params:,} total={total_params:,} "
        f"trainable={trainable_params:,}"
    )

    policy_inspector = PolicyInspector(ppo.policy, device=device)

    memory = Memory()
    task_to_memory_idx: dict = {}  # task_id -> memory index at assignment; routes completion bonuses to causal slot
    rollout_entries: list = []  # open_assignments entry per in-rollout memory index; holds that decision's next_state
    open_assignments: dict = {}  # task_id -> {state, next_state, action, logprob, mask, reward, born_iter}; survives clear_memory()
    closed_buffer: list = []  # completed open_assignment entries ready for next PPO update
    OPEN_ASSIGNMENT_TTL = (
        5  # discard open_assignments entries older than this many rollouts (stuck/lost tasks)
    )
    running_reward = 0.0
    iteration_rewards = []
    config_rewards = []
    total_timesteps = 0
    iterations_on_current_config = 0
    clip_fraction_history: deque[float] = deque(maxlen=50)
    grad_norm_history: deque[float] = deque(maxlen=50)
    entropy_history: deque[float] = deque(maxlen=50)
    completion_time_history: deque[float] = deque(maxlen=1000)

    logger.info("\nStarting Training...")
    logger.info("-" * 80)

    log_gpu_memory(logger)

    start_time = time.time()
    prev_process_time = time.process_time()

    state_dict = env.reset()

    for iteration in range(1, max_training_iterations + 1):
        logger.debug(f"Iteration {iteration} start")

        try:
            if device == "cuda":
                torch.cuda.synchronize()
        except Exception as e:
            logger.error(f"CUDA sync error at iteration {iteration}: {e}", exc_info=True)
            raise

        if iteration <= warmup_iters:
            apply_consumption_scale(env, warmup_consumption_scale)
            ppo.entropy_coef = entropy_coef * warmup_entropy_mult
        else:
            apply_consumption_scale(env, 1.0)
            ppo.entropy_coef = entropy_coef

        iterations_on_current_config += 1
        iteration_reward = 0.0
        num_assignments = 0
        iteration_start_time = time.time()
        buffer_size = 0
        iteration_completion_times = []

        for step in range(rollout_steps):
            total_timesteps += 1

            if env.pending_tasks:
                scorer_temp = max(0.5, 1.0 - iteration / max(max_training_iterations, 1))
                env.pending_tasks = ppo.score_and_rank_tasks(
                    env.pending_tasks, state_dict, env.current_time, temperature=scorer_temp
                )

            # Re-score and re-sort each robot's queued tasks (keep current task fixed)
            score_and_resort_robot_queues(env, ppo, state_dict)

            for robot in env.robots:
                robot.enforce_capacity_limits()
                robot.promote_from_overflow()

            assignments_this_step = 0
            step_memory_indices = []  # Track memory indices for this step's assignments
            # open_assignments entries whose post-decision state is the next refresh
            awaiting_next_state: list[dict] = []
            while len(env.pending_tasks) > 0 and assignments_this_step < max_assignments_per_step:
                task = env.pending_tasks[0]
                # Ranking can change the current task since the preceding env.step().
                state_dict = env._get_state_dict()
                for entry in awaiting_next_state:
                    entry["next_state"] = state_dict
                awaiting_next_state.clear()
                robot_mask = env.get_robot_availability_mask(task)
                if not robot_mask.any():
                    # No robot can take work this step — leave the task pending rather than force an assignment.
                    break

                heuristic_action = select_nearest_robot(
                    task, env.robots, env.graph_state, robot_mask
                )
                _used_heuristic = False
                robot_logits = None
                action_entropy = None
                # Action isn't written to the rollout buffer until the env accepts the assignment.
                try:
                    if iteration <= warmup_iters and np.random.random() < warmup_mix:
                        action = heuristic_action
                        _used_heuristic = True
                        state_tensor = ppo._state_dict_to_tensor(state_dict)
                        mask_tensor = torch.tensor(robot_mask, dtype=torch.bool).to(ppo.device)
                        with torch.no_grad():
                            logprob_t = ppo.policy_old.evaluate_actions(
                                [state_tensor],
                                torch.tensor([action], dtype=torch.long).to(ppo.device),
                                [mask_tensor],
                            ).log_probs
                        logprob = logprob_t.item()
                    else:
                        action, logprob, robot_logits, action_entropy = ppo.select_action_no_store(
                            state_dict, robot_mask
                        )
                except Exception as e:
                    logger.error(
                        f"Action selection error at iter={iteration} step={step}: {type(e).__name__}: {e} | "
                        f"state keys={list(state_dict.keys())} "
                        f"nodes={state_dict.get('node_continuous', np.array([])).shape} "
                        f"edges={state_dict.get('edge_features', np.array([])).shape}",
                        exc_info=True,
                    )
                    raise

                if not env.assign_task_to_robot(action, task):
                    # Robot rejected the assignment; nothing was written to memory, so just stop for this step.
                    break

                # Assignment accepted — only now commit the experience to the buffer.
                mem_idx_before = len(memory.actions)
                memory.state_dicts.append(state_dict)
                memory.actions.append(action)
                memory.logprobs.append(logprob)
                memory.robot_masks.append(robot_mask)

                task.source = "heuristic" if _used_heuristic else "policy"

                step_memory_indices.append(mem_idx_before)

                ranking_logger.log_snapshot(task, env.pending_tasks, env.current_time, iteration)
                decision_logger.log(
                    task,
                    action,
                    heuristic_action,
                    env,
                    env.current_time,
                    is_warmup=(iteration <= warmup_iters),
                    used_heuristic=_used_heuristic,
                    action_logprob=logprob,
                    action_entropy=action_entropy,
                    top_robot_prob=max(robot_logits) if robot_logits is not None else None,
                    queue_features=state_dict.get("queue_features"),
                    robot_logits=robot_logits,
                )

                num_assignments += 1
                assignments_this_step += 1
                # Records the memory slot so this task's completion bonus can be routed back to it later.
                task_to_memory_idx[task.task_id] = mem_idx_before
                feasibility = (
                    task.get_time_to_deadline(env.current_time) / max(task.estimated_duration, 1.0)
                    - 1.0
                )
                assignment_reward = 0.5 * max(-1.0, min(1.0, feasibility))
                open_assignments[task.task_id] = {
                    "state": state_dict,
                    "next_state": None,
                    "action": action,
                    "logprob": memory.logprobs[mem_idx_before],
                    "mask": robot_mask,
                    "reward": 0.0,
                    "assignment_reward": assignment_reward,
                    "born_iter": iteration,
                }
                awaiting_next_state.append(open_assignments[task.task_id])
                rollout_entries.append(open_assignments[task.task_id])

                task_logger.log_assignment(
                    task,
                    action,
                    assignment_reward,
                    iteration,
                    env.current_time,
                    num_assignments,
                    len(memory.actions),
                )
                memory.rewards.append(0.0)
                memory.is_terminals.append(False)
                memory.bootstrap_states.append(None)

            # Record step assignment group for ranking loss
            if len(step_memory_indices) > 1:
                memory.step_assignment_groups.append(step_memory_indices)

            prev_completed = len(env.completed_tasks)
            state_dict, _, _, info = env.step(dt=timesteps_per_decision)
            for entry in awaiting_next_state:
                entry["next_state"] = state_dict

            # Per-task completion credits (base + timeliness + stock bonuses) come back via info.
            newly_completed = env.completed_tasks[prev_completed:]

            for task in newly_completed:
                if task.arrival_time is not None:
                    iteration_completion_times.append(env.current_time - task.arrival_time)

            task_completion_credits: dict = info.get("task_completion_credits", {})
            completed_task_legs = info.get("completed_task_legs", [])
            completed_leg_credits: dict = info.get("completed_leg_credits", {})

            for leg_task in completed_task_legs:
                raw_leg_reward = float(
                    completed_leg_credits.get((leg_task.task_id, leg_task.leg_type), 0.0)
                )
                scaled_leg_reward = scale_credit(raw_leg_reward, reward_scale, reward_clip)
                task_logger.log_completion(
                    leg_task.task_id,
                    scaled_leg_reward,
                    env.current_time - leg_task.arrival_time
                    if leg_task.arrival_time is not None
                    else None,
                    env.current_time,
                    distance_traveled=getattr(leg_task, "distance_traveled", 0.0),
                    energy_consumed=getattr(leg_task, "energy_consumed_wh", 0.0),
                    completed_task=leg_task,
                )

            if len(newly_completed) > 0 and len(task_completion_credits) > 0:
                logger.debug(
                    f"[DEBUG iter={iteration}] newly_completed={len(newly_completed)} "
                    f"tasks, task_ids=[{', '.join(str(t.task_id) for t in newly_completed[:5])}...] | "
                    f"completion_credits={len(task_completion_credits)}, "
                    f"parent_ids=[{', '.join(str(p) for p in list(task_completion_credits.keys())[:5])}...]"
                )

            deadline_met_by_task = {}
            for leg in completed_task_legs:
                if leg.leg_type == "dropoff":
                    dl = getattr(leg, "current_deadline", None) or getattr(leg, "deadline", None)
                    deadline_met_by_task[leg.task_id] = (
                        (env.current_time <= dl) if dl is not None else None
                    )

            # Route each completion bonus to the causal memory slot; cross-rollout completions go via closed_buffer.
            released_ids = set(info.get("released_task_ids", []))
            for parent_id, bonus in task_completion_credits.items():
                scaled_bonus = scale_credit(bonus, reward_scale, reward_clip)

                # Released tasks were requeued, not delivered: only their assignment slot is closed here.
                if parent_id not in released_ids:
                    if env.task_creation_actor is not None:
                        env.task_creation_actor.record_completion(parent_id, scaled_bonus)
                    decision_logger.queue_outcome(
                        parent_id,
                        scaled_bonus,
                        deadline_met=deadline_met_by_task.get(parent_id),
                    )
                iteration_reward += scaled_bonus
                orig_idx = task_to_memory_idx.get(parent_id)
                if orig_idx is not None:
                    # In-rollout: write combined reward to causal memory slot.
                    entry = open_assignments.pop(parent_id, None)
                    a_rew = entry["assignment_reward"] if entry else 0.0
                    memory.rewards[orig_idx] = a_rew + scaled_bonus
                else:
                    # Cross-rollout: push to closed_buffer for next PPO update; else credit dropped (predates tracking).
                    entry = open_assignments.pop(parent_id, None)
                    if entry is not None:
                        entry["reward"] = entry["assignment_reward"] + scaled_bonus
                        closed_buffer.append(entry)

            analytics.record_robot_telemetry(
                env.robots, env.current_time, iteration=iteration, step=step
            )

            # No episode resets — simulation runs continuously.

        # Inject cross-rollout entries; each bootstraps from its own post-decision state, not its neighbours.
        for entry in closed_buffer:
            if iteration - entry["born_iter"] <= OPEN_ASSIGNMENT_TTL:
                memory.state_dicts.append(entry["state"])
                memory.actions.append(entry["action"])
                memory.logprobs.append(entry["logprob"])
                memory.rewards.append(entry["reward"])
                memory.is_terminals.append(False)
                memory.robot_masks.append(entry["mask"])
                memory.bootstrap_states.append(entry["next_state"])
        closed_buffer.clear()

        # The last in-rollout entry bootstraps from its own next state, not the carried block appended after it.
        if rollout_entries:
            memory.bootstrap_states[len(rollout_entries) - 1] = rollout_entries[-1]["next_state"]

        # Strip incomplete-task entries (reward=0) from memory; their bonus arrives via closed_buffer later.
        if open_assignments and task_to_memory_idx:
            pending_mem_indices = {
                task_to_memory_idx[tid] for tid in open_assignments if tid in task_to_memory_idx
            }
            if pending_mem_indices:
                keep = [i for i in range(len(memory.actions)) if i not in pending_mem_indices]
                # A kept entry whose successor is stripped bootstraps from its own next state, cutting the λ-chain there.
                for i in keep:
                    if i + 1 in pending_mem_indices:
                        memory.bootstrap_states[i] = rollout_entries[i]["next_state"]
                idx_remap = {old: new for new, old in enumerate(keep)}
                memory.state_dicts = [memory.state_dicts[i] for i in keep]
                memory.actions = [memory.actions[i] for i in keep]
                memory.logprobs = [memory.logprobs[i] for i in keep]
                memory.rewards = [memory.rewards[i] for i in keep]
                memory.is_terminals = [memory.is_terminals[i] for i in keep]
                memory.robot_masks = [memory.robot_masks[i] for i in keep]
                memory.bootstrap_states = [memory.bootstrap_states[i] for i in keep]
                new_groups = []
                for group in memory.step_assignment_groups:
                    new_group = [idx_remap[i] for i in group if i in idx_remap]
                    if len(new_group) > 1:
                        new_groups.append(new_group)
                memory.step_assignment_groups = new_groups

        buffer_size = len(memory.actions)

        next_state_dict = state_dict
        logger.debug(f"PPO update: buffer={buffer_size}")
        if buffer_size < 2:
            logger.warning(
                f"Skipping PPO update at iter={iteration}: buffer too small ({buffer_size} samples)"
            )
        else:
            try:
                ppo.update(memory, next_state_dict)
            except Exception as e:
                logger.error(
                    f"PPO update error at iteration {iteration}: {type(e).__name__}: {e} | "
                    f"buffer: {len(memory.actions)} actions, {len(memory.state_dicts)} states",
                    exc_info=True,
                )
                raise
        memory.clear_memory()
        task_to_memory_idx.clear()  # indices invalid after clear; reset before next rollout
        rollout_entries.clear()
        # Prune open_assignments beyond TTL (stuck/lost tasks that never completed).
        stale_ids = [
            pid
            for pid, e in open_assignments.items()
            if iteration - e["born_iter"] > OPEN_ASSIGNMENT_TTL
        ]
        for pid in stale_ids:
            open_assignments.pop(pid)
        iteration_time = time.time() - iteration_start_time
        process_time_now = time.process_time()
        cpu_time_delta = process_time_now - prev_process_time
        prev_process_time = process_time_now
        cpu_util = (cpu_time_delta / iteration_time * 100.0) if iteration_time > 0 else 0.0
        iteration_rewards.append(iteration_reward)
        config_rewards.append(iteration_reward)
        running_reward = (
            RUNNING_REWARD_ALPHA * iteration_reward + (1 - RUNNING_REWARD_ALPHA) * running_reward
        )
        _, _, unfinished = unfinished_tasks(env)
        current_losses = ppo.get_last_loss_info() if buffer_size >= 2 else {}
        edge_stats = env.edge_cost_manager.get_stats()
        append_training_metrics(
            output_dir / "logs" / "training_iterations.csv",
            {
                "iteration": iteration,
                "sim_hours": env.current_time / 3600,
                "wall_seconds": time.time() - start_time,
                "iteration_seconds": iteration_time,
                "reward": iteration_reward,
                "completed": len(env.completed_tasks),
                "total_unfinished": len(unfinished),
                "assignments": num_assignments,
                "ppo_updated": buffer_size >= 2,
                "buffer_size": buffer_size,
                **{
                    key: current_losses.get(key)
                    for key in (
                        "total_loss",
                        "actor_loss",
                        "critic_loss",
                        "entropy_loss",
                        "grad_norm",
                    )
                },
                "edge_records": edge_stats["total_records"],
                "edge_train_steps": edge_stats["total_train_steps"],
                "edge_nll": edge_stats["avg_recent_loss"],
            },
        )
        if iteration_completion_times:
            completion_time_history.extend(iteration_completion_times)

        should_switch_config = False

        if use_curriculum and current_config_idx < len(curriculum_configs) - 1:
            if curriculum_schedule == "fixed":
                if iterations_on_current_config >= config_switch_interval:
                    should_switch_config = True

            elif curriculum_schedule == "adaptive":
                if len(config_rewards) >= ADAPTIVE_REWARD_WINDOW:
                    recent_avg = np.mean(config_rewards[-ADAPTIVE_REWARD_WINDOW:])
                    if recent_avg >= performance_threshold:
                        should_switch_config = True

            elif curriculum_schedule == "random":
                if (
                    iterations_on_current_config >= RANDOM_SWITCH_MIN_ITERATIONS
                    and np.random.random() < RANDOM_SWITCH_PROBABILITY
                ):
                    should_switch_config = True

        if should_switch_config:
            current_config_idx += 1
            logger.info(f"\n{'=' * 80}")
            logger.info(
                f"CURRICULUM ADVANCE: Moving to config {current_config_idx + 1}/{len(curriculum_configs)}"
            )
            logger.info(
                f"  Previous config avg reward: {np.mean(config_rewards[-ADAPTIVE_REWARD_WINDOW:]):.2f}"
            )
            logger.info(f"{'=' * 80}\n")

            env, current_config_desc = create_env_with_config(current_config_idx)
            new_dims = policy_input_dims(env)
            if new_dims != input_dims:
                raise ValueError(
                    f"Curriculum config {current_config_desc} needs policy inputs {new_dims}, "
                    f"but the policy was built for {input_dims}"
                )
            ppo.bind_environment(env.task_creation_actor, env.edge_cost_manager)
            analytics.sku_logger = env.sku_logger
            # Task ids restart in the new environment, so old open assignments would match new tasks.
            open_assignments.clear()
            closed_buffer.clear()
            state_dict = env.reset()

            config_rewards = []
            iterations_on_current_config = 0

        # A skipped update leaves the previous losses in place, so only fresh ones are shown.
        if current_losses:
            robot_states_str = " | ".join(
                f"R{r.robot_id}:{'CHARGING' if s.is_charging else ('ROUTING_TO_CHARGE' if r.robot_id in env._robots_routing_to_charge else 'AVAIL' if s.active_task_id is None else 'BUSY')} bat={s.battery_level:.3f}"
                for r, s in zip(env.robots, env.robot_simulators)
            )
            logger.info(
                f"[ITER {iteration}] Reward={iteration_reward:.2f} | "
                f"Actor={current_losses.get('actor_loss', 0):.4f} | "
                f"Clip={current_losses.get('clip_fraction', 0):.4f} | "
                f"GradNorm={current_losses.get('grad_norm', 0):.2f} | "
                f"Buf={buffer_size} | "
                f"Assigned={num_assignments} Pending={len(env.pending_tasks)} | "
                f"{robot_states_str}"
            )

        task_logger.log_running_summary(iteration)

        if iteration % log_interval == 0:
            avg_reward = np.mean(iteration_rewards[-log_interval:])
            loss_info = current_losses

            logger.info(
                f"\nIteration {iteration}/{max_training_iterations} ({100 * iteration / max_training_iterations:.1f}%)"
            )
            if iteration <= warmup_iters:
                logger.info(f"  Warmup: active ({iteration}/{warmup_iters})")
            logger.info(f"  Buffer size (actions): {buffer_size}")
            if use_curriculum:
                logger.info(
                    f"  Config: {current_config_idx + 1}/{len(curriculum_configs)} - {current_config_desc}"
                )
                logger.info(f"  Iterations on config: {iterations_on_current_config}")
            logger.info(f"  Iteration Reward: {iteration_reward:.2f}")
            logger.info(f"  Avg Reward ({log_interval} iters): {avg_reward:.2f}")
            logger.info(f"  Running Reward: {running_reward:.2f}")
            logger.info(f"  Tasks Assigned: {num_assignments}")
            logger.info(f"  Total Timesteps: {total_timesteps}")
            logger.info(f"  Simulation Time: {env.current_time / 3600:.2f} hours")
            logger.info(
                f"  Pending: {len(env.pending_tasks)} | Completed: {len(env.completed_tasks)}"
            )
            logger.info(f"  Iteration Time: {iteration_time:.2f}s")
            logger.info(f"  CPU Time: {cpu_time_delta:.2f}s | CPU Util (proc): {cpu_util:.1f}%")
            if iteration_completion_times:
                avg_iter_completion = float(np.mean(iteration_completion_times))
                logger.info(f"  Avg Completion Time (iter): {avg_iter_completion / 60:.2f} min")
            if completion_time_history:
                avg_completion = float(np.mean(completion_time_history))
                logger.info(f"  Avg Completion Time (rolling): {avg_completion / 60:.2f} min")

            idle_reasons = []
            for robot, simulator in zip(env.robots, env.robot_simulators):
                if robot.num_queued_tasks == 0:
                    continue
                if simulator.path_queue or simulator.current_target_node is not None:
                    continue
                current_task = robot.current_task
                if not current_task:
                    continue
                cur_task_id = current_task.task_id
                pickup_done = robot.is_pickup_complete(cur_task_id)
                idle_reasons.append(
                    f"R{robot.robot_id} leg={getattr(current_task, 'leg_type', None)} "
                    f"task={cur_task_id} pickup_done={pickup_done} "
                    f"cur_node={robot.current_node_index} target={simulator.current_target_node} "
                    f"pathq={len(simulator.path_queue)} q={robot.num_queued_tasks} ov={len(robot.overflow_queue)}"
                )
            if idle_reasons:
                logger.info("  Idle Diagnostics:")
                for line in idle_reasons[:10]:
                    logger.info(f"    {line}")

            if loss_info:
                logger.info(
                    f"  Loss - Total: {loss_info.get('total_loss', 0):.4f} | Actor: {loss_info.get('actor_loss', 0):.4f} | Critic: {loss_info.get('critic_loss', 0):.4f} | Ranking: {loss_info.get('ranking_loss', 0):.4f}"
                )
                clip_val = loss_info.get("clip_fraction", 0)
                grad_val = loss_info.get("grad_norm", 0)
                clip_str = f"{clip_val:.4f}" if isinstance(clip_val, (int, float)) else "N/A"
                grad_str = f"{grad_val:.4f}" if isinstance(grad_val, (int, float)) else "N/A"
                logger.info(f"  PPO Clip Fraction: {clip_str} | Grad Norm: {grad_str}")
                if "entropy_loss" in loss_info:
                    logger.info(f"  Entropy Loss: {loss_info.get('entropy_loss', 0):.4f}")
                if "clip_fraction" in loss_info:
                    clip_fraction_history.append(loss_info.get("clip_fraction", 0))
                if "grad_norm" in loss_info:
                    grad_norm_history.append(loss_info.get("grad_norm", 0))
                if "entropy_loss" in loss_info:
                    entropy_history.append(loss_info.get("entropy_loss", 0))

                # Log policy learning state (weight stats, frozen params, learning signals)
                try:
                    policy_inspector.log_learning_state(logger, loss_info, iteration)
                except Exception as e:
                    logger.warning(f"  Policy inspection failed: {e}")

                if clip_fraction_history:
                    clip_mean = float(np.mean(clip_fraction_history))
                    if clip_mean < CLIP_FRACTION_LOW:
                        logger.warning(
                            f"  Warning: clip_fraction mean very low ({clip_mean:.3f}) - policy update may be too small."
                        )
                    elif clip_mean > CLIP_FRACTION_HIGH:
                        logger.warning(
                            f"  Warning: clip_fraction mean high ({clip_mean:.3f}) - policy updates may be too large."
                        )

                if grad_norm_history:
                    grad_mean = float(np.mean(grad_norm_history))
                    if grad_mean < GRAD_NORM_LOW:
                        logger.warning(
                            f"  Warning: grad_norm mean very low ({grad_mean:.6f}) - possible vanishing gradients."
                        )
                    elif grad_mean > GRAD_NORM_HIGH:
                        logger.warning(
                            f"  Warning: grad_norm mean high ({grad_mean:.3f}) - possible exploding gradients."
                        )

                if entropy_history:
                    ent_mean = float(np.mean(entropy_history))
                    if ent_mean > ENTROPY_LOSS_NEAR_ZERO:
                        logger.warning(
                            f"  Warning: entropy loss near zero ({ent_mean:.4f}) - policy may be over-confident."
                        )

            if hasattr(env, "edge_cost_manager"):
                ec = env.edge_cost_manager.get_stats()
                model_status = "learned" if ec["using_learned_model"] else "heuristic"
                logger.info(
                    f"  EdgeCost [{model_status}]: "
                    f"buffer={ec['buffer_size']} "
                    f"records={ec['total_records']} "
                    f"train_steps={ec['total_train_steps']} "
                    f"nll_loss={ec['avg_recent_loss']:.4f}"
                )
                if not ec["using_learned_model"] and ec["buffer_size"] > 0:
                    needed = ec["min_train_samples"]
                    pct = 100.0 * ec["buffer_size"] / needed
                    logger.info(
                        f"  EdgeCost warmup: {ec['buffer_size']}/{needed} records ({pct:.0f}%)"
                    )

            if iteration % (log_interval * 10) == 0:
                log_gpu_memory(logger)

            task_logger.log_iteration_summary(iteration)

            logger.info("-" * 80)

        if iteration % SNAPSHOT_INTERVAL == 0:
            analytics.increment_iteration()
            snapshot_dir = output_dir / f"metrics_snapshot_iter{iteration}"
            task_logger.plot_metrics(snapshot_dir)
            logger.info(f"Metrics snapshot saved to iter {iteration}")

            analytics.plot_snapshot(final=False)
            analytics.save_metrics_json()
            logger.info(f"Analytics snapshot saved to iter {iteration}")

        if args.eval_interval > 0 and iteration % args.eval_interval == 0:
            # Building eval environments draws from the global generators, so they are restored after.
            with preserve_rng_state():
                eval_rows = []
                for seed in args.eval_seeds:
                    # Policy side runs the full learned system, including the trained edge-cost model (read-only).
                    policy_env, _ = create_env_with_config(
                        current_config_idx, for_eval=True, edge_cost_manager=env.edge_cost_manager
                    )
                    policy_metrics = run_evaluation(
                        policy_env,
                        args.eval_steps,
                        seed,
                        ppo,
                        max_assignments_per_step,
                        timesteps_per_decision,
                        reward_clip,
                        reward_scale,
                        use_baseline=False,
                    )
                    baseline_env, _ = create_env_with_config(current_config_idx, for_eval=True)
                    baseline_metrics = run_evaluation(
                        baseline_env,
                        args.eval_steps,
                        seed,
                        ppo,
                        max_assignments_per_step,
                        timesteps_per_decision,
                        reward_clip,
                        reward_scale,
                        use_baseline=True,
                    )
                    eval_rows.append((seed, policy_metrics, baseline_metrics))
                log_eval_comparison(
                    eval_rows, iteration, output_dir / "logs" / "eval_comparison.csv", logger
                )

        if iteration % save_interval == 0:
            save_path = checkpoint_dir / f"gapo_iter{iteration}.pth"
            ppo.save(str(save_path))
            logger.info(f"Model saved to {save_path}")

    total_time = time.time() - start_time

    logger.info("\n" + "=" * 80)
    logger.info("Training Completed!")
    logger.info("=" * 80)
    logger.info(f"Total Training Time: {total_time / 3600:.2f} hours")
    logger.info(f"Total Timesteps: {total_timesteps}")
    logger.info(f"Avg Iteration Reward: {np.mean(iteration_rewards):.2f}")
    logger.info(f"Final Running Reward: {running_reward:.2f}")
    logger.info(f"Final Simulation Time: {env.current_time / 3600:.2f} hours")
    logger.info(f"Total Completed Tasks: {len(env.completed_tasks)}")
    logger.info("=" * 80)

    final_model_path = checkpoint_dir / "gapo_final.pth"
    ppo.save(str(final_model_path))
    logger.info(f"\nFinal model saved to {final_model_path}")

    metrics_path = checkpoint_dir / "training_metrics.npz"
    np.savez(
        metrics_path,
        iteration_rewards=np.array(iteration_rewards),
        running_reward=running_reward,
        total_timesteps=total_timesteps,
    )
    logger.info(f"Training metrics saved to {metrics_path}")

    final_metrics_dir = output_dir / "metrics_final"
    task_logger.plot_metrics(final_metrics_dir)
    logger.info(f"Final metrics plots saved to {final_metrics_dir}")

    analytics.increment_iteration()
    analytics.plot_snapshot(final=True)
    analytics.save_metrics_json()
    logger.info(f"Final analytics plots saved to {analytics.output_dir / 'plots_final'}")
    logger.info(f"Analytics metrics saved to {analytics.output_dir}")


if __name__ == "__main__":
    main()
