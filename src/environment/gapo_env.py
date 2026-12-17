import logging
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ..multi_agent_ppo.learned_edge_cost import EdgeCostManager
from ..multi_agent_ppo.task_creation_actor import TaskCreationActor
from ..reliability.emergency_events import EmergencyEventManager
from ..reliability.equipment_traffic import EquipmentTrafficManager
from ..reliability.telemetry_effects import TelemetryEffectsManager
from ..utils.fleet_event_logger import FleetEventLogger
from ..utils.sku_logger import SKULogger
from .graph.graph_state import GraphState
from .graph.node import SKUInventory
from .graph_helpers import dijkstra_shortest_path
from .robot.robot_simulator import EdgeTraversalRecord, RobotSimulator
from .robot.robot_state import RobotState, create_default_robot
from .state_layout import (
    DAY_OF_WEEK,
    MISSING_ID,
    ROBOT_FEATURE_NAMES,
    ROBOT_NODE_SLOTS,
    TASK_FEATURE_NAMES,
    TASK_NODE_SLOTS,
    TIME_OF_DAY,
    TIME_TO_STOCKOUT_H,
    reversed_edge_columns,
)
from .tasks.task_generator import (
    DEFAULT_MIN_REPLENISHMENT_DEADLINE_S,
    _compute_sku_rate,
    generate_inventory_tasks,
    generate_random_ad_hoc_tasks,
    update_inventory_levels,
)
from .tasks.task_state import Task

logger = logging.getLogger(__name__)


class GAPOTaskAssignmentEnv:
    def __init__(
        self,
        num_robots: int = 1,
        num_nodes: int = 3,
        max_episode_time: float = 28800.0,
        timestep_seconds: float = 1.0,
        stochastic_tasks_per_hour: float = 0.0,
        max_stochastic_tasks_per_hour: int = 2,
        initial_stochastic_tasks: int = 0,
        use_task_creation_actor: bool = True,
        device: str = "cpu",
        robot_max_capacity: int = 12,
        fleet_event_logger: Optional["FleetEventLogger"] = None,
        log_dir: Optional[str] = None,
        edge_cost_manager: Optional["EdgeCostManager"] = None,
    ):
        super(GAPOTaskAssignmentEnv, self).__init__()

        self.num_robots = num_robots
        self.num_nodes = num_nodes
        self.robot_max_capacity = robot_max_capacity
        self.max_episode_time = max_episode_time
        self.timestep_seconds = timestep_seconds
        self.fleet_event_logger = fleet_event_logger
        self.sku_logger = SKULogger(log_dir) if log_dir is not None else None
        self.graph_state: GraphState | None = None
        self._custom_graph_state: GraphState | None = None
        self.robots: list[RobotState] = []
        self.robot_simulators: list[RobotSimulator | None] = []
        self.next_task_id = 1

        self.pending_tasks: list[Task] = []
        self.completed_tasks: list[Task] = []

        self.current_time = 0.0
        self.last_inventory_check = 0.0
        self.inventory_check_interval = 10.0
        self.stochastic_tasks_per_hour = max(0.0, float(stochastic_tasks_per_hour))
        self.max_stochastic_tasks_per_hour = max(0, int(max_stochastic_tasks_per_hour))
        self.initial_stochastic_tasks = max(0, int(initial_stochastic_tasks))
        self._stochastic_task_timestamps: list[float] = []

        self.episode_stockouts = 0
        self.cumulative_reward = 0.0
        self.episode_collisions = 0
        self.last_collision_count = 0
        # Populated by _compute_timestep_reward; consumed by step()'s info dict and run_training.py.
        self._last_per_task_credits: Dict[int, float] = {}
        # Keyed by (task_id, leg_type) because pickup and dropoff legs share task_id
        # after the leg-ID collapse. Without the composite key they would stomp each other.
        self._last_completed_leg_credits: Dict[Tuple[int, str], float] = {}
        # Battery level snapshotted when each leg starts navigating, keyed by (task_id, leg_type)
        # for the same reason. Used to compute per-leg distance and energy at completion.
        self._task_battery_snapshots: Dict[Tuple[int, str], float] = {}
        # Items actually loaded per task, which can be fewer than num_items when the robot is full.
        self._loaded_items: Dict[int, int] = {}
        self.BATTERY_CAPACITY_WH = 500.0

        self.task_creation_actor: TaskCreationActor | None
        if use_task_creation_actor:
            self.task_creation_actor = TaskCreationActor(device=device)
        else:
            self.task_creation_actor = None

        self.learn_edge_costs = True  # eval turns this off so rollouts never train the cost model
        self.demand_rng = np.random.RandomState(
            np.random.randint(2**31 - 1)
        )  # stochastic task stream
        self.edge_cost_manager = edge_cost_manager or EdgeCostManager(
            hidden_dim=64,
            lr=1e-3,
            risk_sensitivity=0.5,
            min_train_samples=100,
            train_interval_records=50,
            train_steps_per_interval=10,
        )

        self._offline_robots: set = set()
        self._robots_routing_to_charge: set = set()
        self.battery_safety_margin = 1.5
        self.battery_reserve = 0.20  # fixed floor on top of the trip-to-hub estimate
        self.battery_critical_threshold = 0.10
        self.battery_critical_task_penalty = 1.0
        self.battery_rescue_penalty = 10.0  # charged to each task held by a robot that died flat
        self.battery_rescue_delay_s = 900.0  # staff response time to carry a dead robot to a hub
        self._rescue_due: dict[int, float] = {}  # robot_id -> sim time its manual rescue completes
        self._pending_task_credits: dict[int, float] = {}  # task_id -> credit, emitted this step
        self._released_task_ids: list[int] = []  # tasks handed back to pending this step
        self.episode_rescues = 0
        self.emergency_tasks: list = []

        # ILC schedule-aware reward shaping; no-ops when school_schedule is absent.
        self.proactive_restock_lead_time_s = 900.0
        self.break_movement_penalty = 0.1
        self.episode_break_stockouts = 0

        self.telemetry_noise_manager = TelemetryEffectsManager(enable=True, graph_bounds=None)
        self.emergency_event_manager = EmergencyEventManager(enable=True)
        self.equipment_traffic_manager = EquipmentTrafficManager(enable=True)
        self.robot_reset_times: list[float] = []
        self.graph_bounds: tuple[float, float, float, float] | None = None

    @property
    def _active_graph(self) -> GraphState:
        if self.graph_state is None:
            raise RuntimeError("Load a graph and reset the environment before stepping")
        return self.graph_state

    def reset(self):
        if hasattr(self, "_custom_graph_state") and self._custom_graph_state is not None:
            # Reuse the same graph_state object so inventory persists across episodes.
            self.graph_state = self._custom_graph_state

            # Graph object is reused, so occupancy must be cleared explicitly —
            # otherwise stale robot IDs from the previous episode corrupt the
            # occupancy_count node feature fed to the GNN.
            for edge in self._active_graph.edges:
                edge.active_robot_ids = []
                edge.active_robot_progress.clear()
            for node in self._active_graph.nodes:
                node.current_robot_ids = []
        else:
            raise RuntimeError(
                "No config loaded. Call create_env_from_config_file() before reset()."
            )

        self.emergency_event_manager.reset(self._active_graph)
        self.equipment_traffic_manager.reset(self._active_graph)

        if self.graph_state and self._active_graph.nodes:
            x_coords = [node.x for node in self._active_graph.nodes]
            y_coords = [node.y for node in self._active_graph.nodes]
            padding = 5.0
            self.graph_bounds = (
                min(x_coords) - padding,
                max(x_coords) + padding,
                min(y_coords) - padding,
                max(y_coords) + padding,
            )
            self.telemetry_noise_manager.graph_bounds = self.graph_bounds

        schedule = getattr(self.graph_state, "school_schedule", None)
        if schedule:
            self.proactive_restock_lead_time_s = float(
                schedule.get("proactive_restock_lead_time_s", self.proactive_restock_lead_time_s)
            )
        self.episode_break_stockouts = 0

        # Zero the clock first because the robot and telemetry resets below read it.
        self.current_time = 0.0
        self.robots = []
        self.robot_simulators = []
        self._offline_robots.clear()
        self._robots_routing_to_charge.clear()
        self._rescue_due.clear()
        self._pending_task_credits.clear()
        self._released_task_ids = []
        self.episode_rescues = 0
        self.robot_reset_times = [self.current_time] * self.num_robots
        for i in range(self.num_robots):
            self.telemetry_noise_manager.reset_robot(i, current_time=self.current_time)

        initial_nodes = self._active_graph.robot_initial_nodes
        for i in range(self.num_robots):
            initial_node = (
                initial_nodes[i % len(initial_nodes)]
                if initial_nodes
                else np.random.randint(0, self.num_nodes)
            )

            simulator = RobotSimulator(
                i, self.graph_state, initial_node, max_capacity=self.robot_max_capacity
            )
            self.robot_simulators.append(simulator)

            robot_state = create_default_robot(i, max_capacity=self.robot_max_capacity)
            telemetry = simulator.get_telemetry()
            telemetry.timestamp = self.current_time
            robot_state.update_telemetry(telemetry)
            self.robots.append(robot_state)

        self.pending_tasks = []
        self.completed_tasks = []
        self.emergency_tasks = []
        self.next_task_id = 1
        self.last_inventory_check = 0.0
        self._task_battery_snapshots.clear()
        self._loaded_items.clear()
        self._active_graph.current_time = self.current_time
        self._stochastic_task_timestamps = []

        new_tasks, self.next_task_id = generate_inventory_tasks(
            self.graph_state, self.current_time, self.next_task_id, existing_task_keys=set()
        )
        for task in new_tasks:
            task.source = "deterministic"
        self.pending_tasks.extend(new_tasks)

        if self.initial_stochastic_tasks > 0:
            initial_budget = self._remaining_stochastic_task_budget()
            initial_count = min(self.initial_stochastic_tasks, initial_budget)
            created = 0
            for _ in range(initial_count):
                new_task = None
                if self.task_creation_actor is not None:
                    new_task, self.next_task_id = self.task_creation_actor.create_task(
                        graph_state=self.graph_state,
                        pending_tasks=self.pending_tasks,
                        robots=self.robots,
                        current_time=self.current_time,
                        next_task_id=self.next_task_id,
                        training=False,
                    )
                if new_task is not None:
                    new_task.source = "factoriser"
                    self.pending_tasks.append(new_task)
                    created += 1
                else:
                    # Fallback when no SKU candidate exists: random hospital ad-hoc/returns/emergency task.
                    ad_hoc, self.next_task_id = generate_random_ad_hoc_tasks(
                        self.graph_state,
                        self.current_time,
                        1,
                        self.next_task_id,
                        rng=self.demand_rng,
                    )
                    if ad_hoc:
                        ad_hoc[0].source = "random_adhoc_fallback"
                        self.pending_tasks.extend(ad_hoc)
                        created += len(ad_hoc)
            if created > 0:
                self._record_stochastic_tasks(created)

        self.episode_stockouts = 0
        self.cumulative_reward = 0.0
        self.episode_collisions = 0
        self.last_collision_count = 0
        return self._get_state_dict()

    def step(self, dt: float | None = None):
        if dt is None:
            dt = self.timestep_seconds
        self._released_task_ids = []

        time_delta_hours = dt / 3600.0
        self._active_graph.current_time = self.current_time
        self._update_inventory(time_delta_hours)

        if self.current_time - self.last_inventory_check >= self.inventory_check_interval:
            covered = self._build_covered_replenishment_keys()
            new_tasks, self.next_task_id = generate_inventory_tasks(
                self.graph_state, self.current_time, self.next_task_id, existing_task_keys=covered
            )

            if new_tasks:
                for task in new_tasks:
                    task.source = "deterministic"
                self.pending_tasks.extend(new_tasks)

            self.last_inventory_check = self.current_time

        self._generate_stochastic_tasks(dt)

        self.emergency_event_manager.update(self._active_graph, self.current_time, dt)
        self.equipment_traffic_manager.update(self._active_graph, self.current_time, dt)

        self._update_edge_congestion()

        self._update_robot_positions(dt)

        completed_tasks = self._check_task_completions()

        reward = self._compute_timestep_reward(completed_tasks)
        # Rescue penalties and release closures ride the completion-credit channel so training closes the causal assignment slots.
        credits = self._last_per_task_credits
        for task_id, penalty in self._pending_task_credits.items():
            credits[task_id] = credits.get(task_id, 0.0) + penalty
            reward += penalty
        self._pending_task_credits.clear()
        self.cumulative_reward += reward

        self._update_edge_congestion()

        self._collect_traversal_records()

        self.current_time += dt

        done = self.current_time >= self.max_episode_time

        state_dict = self._get_state_dict()

        info = {
            "current_time": self.current_time,
            "pending_tasks": len(self.pending_tasks),
            "completed_tasks": len(completed_tasks),
            "total_robot_tasks": sum(r.num_queued_tasks for r in self.robots),
            "stockouts": sum(1 for n in self._active_graph.nodes if n.is_stockout),
            "collisions": self.last_collision_count,
            "cumulative_reward": self.cumulative_reward,
            "edge_cost_model": self.edge_cost_manager.get_stats(),
            # task_completion_credits is keyed by task_id (shared by pickup+dropoff legs),
            # which run_training.py uses to route reward back to the causal assignment slot.
            "task_completion_credits": self._last_per_task_credits,
            "completed_leg_credits": self._last_completed_leg_credits,
            # Ambient stats below are for monitoring only; not part of the reward.
            "episode_stockouts": self.episode_stockouts,
            "episode_collisions": self.episode_collisions,
            "episode_break_stockouts": self.episode_break_stockouts,
            "completed_task_legs": completed_tasks,
            "emergency_tasks": len(self.emergency_tasks),
            "episode_rescues": self.episode_rescues,
            # Credits for these close the old assignment only; the task was requeued, not delivered.
            "released_task_ids": list(self._released_task_ids),
            "offline_robots": list(self._offline_robots),
            "robots_charging": [
                rid
                for rid, robot in enumerate(self.robots)
                if robot.telemetry is not None and robot.telemetry.is_charging
            ],
        }

        return state_dict, reward, done, info

    def _update_inventory(self, time_delta_hours: float):
        """Hook for inventory update each step. Override in subclasses for real deployment."""
        update_inventory_levels(self.graph_state, time_delta_hours)
        if self.sku_logger is not None:
            self.sku_logger.maybe_snapshot(self.graph_state, self.current_time)

    def _prune_stochastic_task_history(self):
        cutoff = self.current_time - 3600.0
        self._stochastic_task_timestamps = [
            t for t in self._stochastic_task_timestamps if t >= cutoff
        ]

    def _remaining_stochastic_task_budget(self) -> int:
        self._prune_stochastic_task_history()
        return max(0, self.max_stochastic_tasks_per_hour - len(self._stochastic_task_timestamps))

    def _record_stochastic_tasks(self, count: int):
        if count <= 0:
            return
        self._stochastic_task_timestamps.extend([self.current_time] * count)
        self._prune_stochastic_task_history()

    def _generate_stochastic_tasks(self, dt: float):
        """Create a rate-limited, hourly-capped stochastic task, falling back to a random ad-hoc task."""
        remaining_budget = self._remaining_stochastic_task_budget()
        if remaining_budget <= 0 or self.stochastic_tasks_per_hour <= 0.0:
            return

        expected_events = self.stochastic_tasks_per_hour * max(float(dt), 0.0) / 3600.0
        p_create = min(max(expected_events, 0.0), 1.0)
        if self.demand_rng.random() >= p_create:
            return

        new_task = None
        if self.task_creation_actor is not None:
            new_task, self.next_task_id = self.task_creation_actor.create_task(
                graph_state=self.graph_state,
                pending_tasks=self.pending_tasks,
                robots=self.robots,
                current_time=self.current_time,
                next_task_id=self.next_task_id,
                training=False,
            )

        if new_task is not None:
            new_task.source = "factoriser"
            self.pending_tasks.append(new_task)
            self._record_stochastic_tasks(1)
            return

        ad_hoc, self.next_task_id = generate_random_ad_hoc_tasks(
            self.graph_state, self.current_time, 1, self.next_task_id, rng=self.demand_rng
        )
        if ad_hoc:
            ad_hoc[0].source = "random_adhoc_fallback"
            self.pending_tasks.extend(ad_hoc)
            self._record_stochastic_tasks(len(ad_hoc))

    def assign_task_to_robot(self, robot_id: int, task: Task) -> List[Task]:
        """Split a task into pickup+dropoff legs and queue them on robot_id; empty list if a gate rejects the assignment."""
        if robot_id < 0 or robot_id >= len(self.robots):
            return []

        if robot_id in self._offline_robots:
            return []

        if self._is_robot_charging(robot_id) or self._should_robot_charge(robot_id):
            return []

        robot = self.robots[robot_id]
        simulator = self.robot_simulators[robot_id]

        # Capacity is not gated here (avoids HOLD behavior); overflow handles the excess.
        was_idle = len(robot.task_queue) == 0
        assignment_stock_level = getattr(
            task, "current_sku_stock_level", getattr(task, "sku_stock_level", None)
        )
        task.sku_stock_level_at_assign = assignment_stock_level

        # Both legs reuse the parent's task_id; leg_type alone distinguishes them.
        pickup_task = Task(
            task_id=task.task_id,
            from_location_index=task.from_location_index,
            to_location_index=task.from_location_index,
            deadline=task.deadline,
            arrival_time=task.arrival_time,
            estimated_duration=task.estimated_duration,
            task_type=task.task_type,
            num_items=task.num_items,
            time_to_stockout=task.time_to_stockout,
            initial_time_to_stockout=task.initial_time_to_stockout,
            current_time_to_stockout=task.current_time_to_stockout,
            original_deadline=task.original_deadline,
            current_deadline=task.current_deadline,
            sku_id=task.sku_id,
            category_key=task.category_key,
            category_id=task.category_id,
            sku_stock_level=task.sku_stock_level,
            initial_sku_stock_level=task.initial_sku_stock_level,
            current_sku_stock_level=task.current_sku_stock_level,
            sku_stock_level_at_assign=assignment_stock_level,
            sku_max_level=task.sku_max_level,
            reorder_point=task.reorder_point,
            par_level=task.par_level,
            demand_location_index=task.demand_location_index,
            leg_type="pickup",
            learned_score=task.learned_score,
        )

        dropoff_task = Task(
            task_id=task.task_id,
            from_location_index=task.from_location_index,
            to_location_index=task.to_location_index,
            deadline=task.deadline,
            arrival_time=task.arrival_time,
            estimated_duration=task.estimated_duration,
            task_type=task.task_type,
            num_items=task.num_items,
            time_to_stockout=task.time_to_stockout,
            initial_time_to_stockout=task.initial_time_to_stockout,
            current_time_to_stockout=task.current_time_to_stockout,
            original_deadline=task.original_deadline,
            current_deadline=task.current_deadline,
            sku_id=task.sku_id,
            category_key=task.category_key,
            category_id=task.category_id,
            sku_stock_level=task.sku_stock_level,
            initial_sku_stock_level=task.initial_sku_stock_level,
            current_sku_stock_level=task.current_sku_stock_level,
            sku_stock_level_at_assign=assignment_stock_level,
            sku_max_level=task.sku_max_level,
            reorder_point=task.reorder_point,
            par_level=task.par_level,
            demand_location_index=task.demand_location_index,
            leg_type="dropoff",
            learned_score=task.learned_score,
        )

        robot.add_task(pickup_task)
        robot.add_task(dropoff_task)

        pickup_task.is_assigned = True
        pickup_task.assigned_robot_id = robot_id
        dropoff_task.is_assigned = True
        dropoff_task.assigned_robot_id = robot_id

        if task in self.pending_tasks:
            self.pending_tasks.remove(task)

        if was_idle:
            self._plan_path_for_robot(robot, pickup_task, simulator)

        return [pickup_task, dropoff_task]

    def _plan_path_for_robot(self, robot: RobotState, task: Task, simulator):
        """Run Dijkstra to task destination and set the resulting path on both robot and simulator."""
        if task.execution_start_time is None:
            task.execution_start_time = self.current_time

        start_node = robot.current_node_index
        if start_node is None:
            # Between nodes: snap to nearest node to plan from.
            if robot.telemetry is None:
                raise RuntimeError("Robot telemetry is required to plan a path")
            current_floor = self._active_graph.nodes[simulator.current_node_index].floor
            start_node = self._find_nearest_node(
                robot.telemetry.x, robot.telemetry.y, floor=current_floor
            )

        path, _ = dijkstra_shortest_path(
            start_node,
            task.to_location_index,
            self.graph_state,
            len(self._active_graph.nodes),
            edge_cost_manager=self.edge_cost_manager,
            all_robots=self.robots,
        )

        # Store planned route on task so logger can record it at completion.
        # Only set once — the idle check can re-call this after arrival (trivial path),
        # which would overwrite the actual route with a single-node path.
        if not task.planned_path:
            task.planned_path = list(path)
        # Snapshot battery at leg start so completion can compute distance/energy delta.
        # Guard against post-arrival idle-check re-calls overwriting the start value.
        if (task.task_id, task.leg_type) not in self._task_battery_snapshots:
            self._task_battery_snapshots[(task.task_id, task.leg_type)] = simulator.battery_level

        simulator.set_path(path, task.task_id, task.num_items)

        simulator.set_traversal_entry_time(self.current_time)

        if simulator.current_edge_index is not None:
            approaching = self._count_approaching_robots(
                simulator.current_edge_index, exclude_robot_id=robot.robot_id
            )
            simulator.set_traversal_approaching_count(approaching)

        robot.planned_path = path
        robot.target_node_index = task.to_location_index
        robot.travel_start_time = self.current_time

    def _require_simulator(self, robot_id: int) -> RobotSimulator:
        simulator = self.robot_simulators[robot_id]
        if simulator is None:
            raise RuntimeError("This operation requires a simulated robot")
        return simulator

    def _is_robot_charging(self, robot_id: int) -> bool:
        """Keep charge trips unavailable until docking and charging have finished."""
        simulator = self.robot_simulators[robot_id]
        return robot_id in self._robots_routing_to_charge or (
            simulator.is_charging if simulator is not None else self.robots[robot_id].is_charging
        )

    def _update_robot_positions(self, dt: float):
        """Move robots along their planned paths and apply telemetry noise each step."""
        for robot_id, due in list(self._rescue_due.items()):
            if self.current_time >= due:
                self._complete_rescue(robot_id)

        for robot, simulator in zip(self.robots, self.robot_simulators):
            if simulator is None:
                raise RuntimeError("This operation requires a simulated robot")
            telemetry = simulator.update(dt, self.current_time)
            telemetry.timestamp = self.current_time

            robot_id = simulator.robot_id
            # At a node, position is exactly known -- resync continuously so dead-reckoning
            # error doesn't accumulate while idle and only starts counting from departure.
            if simulator.current_edge_index is None:
                self.telemetry_noise_manager.mark_landmark(robot_id, self.current_time)
            num_nodes = len(self._active_graph.nodes) if self.graph_state else 0
            num_edges = len(self._active_graph.edges) if self.graph_state else 0
            noisy_telemetry = self.telemetry_noise_manager.apply_noise(
                telemetry,
                self.current_time,
                dt_seconds=dt,
                num_nodes=num_nodes,
                num_edges=num_edges,
            )

            if noisy_telemetry is not None:
                robot.update_telemetry(noisy_telemetry)

            if robot_id in self._offline_robots:
                continue
            at_hub = robot.current_node_index in self._get_hub_node_indices()
            if simulator.battery_level <= 0.0 and not simulator.is_charging and not at_hub:
                self._strand_robot(robot_id)
                continue

            # Idle time accumulates here; a fleet event fires once it crosses the 10s threshold.
            _velocity_threshold = 0.05
            # A lift ride has zero speed by design, so it is neither idle nor blocked.
            is_riding_lift = self._is_riding_lift(simulator.current_edge_index)
            if simulator.velocity_ms < _velocity_threshold and not is_riding_lift:
                robot.consecutive_idle_s += dt
                if robot.consecutive_idle_s >= 10.0 and not robot._stationary_event_fired:
                    robot._stationary_event_fired = True
                    if self.fleet_event_logger:
                        _rid = robot.robot_id
                        if simulator.is_charging:
                            _reason = "charging"
                        elif _rid in self._robots_routing_to_charge:
                            _reason = "routing_to_charge"
                        elif not robot.task_queue:
                            _reason = "no_task"
                        else:
                            _reason = "unknown"
                        self.fleet_event_logger.log_robot_stationary(
                            robot_id=_rid,
                            sim_time=self.current_time,
                            battery_level=simulator.battery_level,
                            duration_s=robot.consecutive_idle_s,
                            current_node=robot.current_node_index,
                            stoppage_reason=_reason,
                        )
            else:
                robot.consecutive_idle_s = 0.0
                robot._stationary_event_fired = False

            self._interrupt_mid_task_for_charging(simulator.robot_id, robot, simulator)

            # If robot is idle but has queued tasks, plan the next valid task (not mid charge trip: arrival must start charging)
            if (
                not simulator.path_queue
                and simulator.current_target_node is None
                and robot.current_task is not None
                and robot.robot_id not in self._robots_routing_to_charge
            ):
                _max_demotes = len(robot.task_queue)
                _demotes = 0
                while (
                    _demotes < _max_demotes
                    and robot.current_task
                    and robot.current_task.leg_type == "dropoff"
                    and not robot.is_pickup_complete(robot.current_task.task_id)
                ):
                    robot.demote_current_task()
                    _demotes += 1
                if robot.current_task and not (
                    robot.current_task.leg_type == "dropoff"
                    and not robot.is_pickup_complete(robot.current_task.task_id)
                ):
                    self._plan_path_for_robot(robot, robot.current_task, simulator)

            # Trigger charging trip when robot becomes idle and needs charging
            robot_id = robot.robot_id
            if (
                robot_id not in self._robots_routing_to_charge
                and robot_id not in self._offline_robots
                and simulator.is_charging is False
                and len(robot.task_queue) == 0
                and simulator.path_queue == []
                and simulator.current_target_node is None
                and self._should_robot_charge(robot_id)
            ):
                if self.fleet_event_logger:
                    hub_idx = self._nearest_hub_index(robot_id)
                    self.fleet_event_logger.log_charge_dispatch_idle(
                        robot_id=robot_id,
                        sim_time=self.current_time,
                        battery_level=simulator.battery_level,
                        current_node=robot.current_node_index,
                        hub_node=hub_idx,
                    )
                self._send_robot_to_charge(robot_id)

            # Charge trip stalled (path lost, or charge marker overwritten at a hub): dock or re-send.
            # A normal hub arrival keeps active_task_id == -1 and is docked by the arrival handler.
            elif (
                robot_id in self._robots_routing_to_charge
                and not simulator.is_charging
                and not simulator.path_queue
                and simulator.current_target_node is None
                and simulator.battery_level < 0.99
                and (not at_hub or simulator.active_task_id != -1)
            ):
                if self.fleet_event_logger:
                    self.fleet_event_logger.log_charge_stalled(
                        robot_id=robot_id,
                        sim_time=self.current_time,
                        battery_level=simulator.battery_level,
                        current_node=robot.current_node_index,
                        at_hub=at_hub,
                    )
                if at_hub:
                    simulator.active_task_id = -1
                else:
                    self._send_robot_to_charge(robot_id)

    def _check_task_completions(self) -> List[Task]:
        """Complete active legs only after physical arrival at their own destination."""
        completed_tasks = []

        for robot, simulator in zip(self.robots, self.robot_simulators):
            if simulator is None:
                raise RuntimeError("This operation requires a simulated robot")
            task = robot.current_task
            if (
                task is not None
                and robot.robot_id not in self._offline_robots
                and not self._is_robot_charging(robot.robot_id)
                # A previous leg's cached target is not proof of this leg's arrival.
                and simulator.current_node_index == task.to_location_index
                and simulator.current_edge_index is None
                and simulator.active_task_id == task.task_id
                and not simulator.path_queue
                and simulator.current_target_node is None
                and (task.leg_type != "dropoff" or robot.is_pickup_complete(task.task_id))
            ):
                # Refresh live demand-side stock at the exact event moment so downstream
                # logging can distinguish assignment-time stock from pickup/dropoff stock.
                if task.task_type == "replenishment" and task.sku_id and task.leg_type == "pickup":
                    self._refresh_task_inventory_context(task)
                    task.sku_stock_level_at_collection = task.current_sku_stock_level

                # Robots only hold pickup and dropoff legs, and a dropoff needs its pickup first.
                delivered_items = 0
                if task.leg_type == "pickup":
                    self._loaded_items[task.task_id] = simulator.load_items(task.num_items)
                    robot.mark_pickup_complete(task.task_id)
                else:
                    delivered_items = self._loaded_items.pop(task.task_id)
                    task.items_delivered = delivered_items
                if task.leg_type == "dropoff" and task.task_type == "replenishment":
                    to_node = self._active_graph.nodes[task.to_location_index]
                    if task.sku_id:
                        if task.sku_id in to_node.sku_inventory:
                            task.sku_stock_before_dropoff = float(
                                to_node.sku_inventory[task.sku_id]["stock"]
                            )
                        to_node.restock_sku(task.sku_id, delivered_items)
                        to_node.recalc_category_inventory()
                        to_node.stock_level = sum(
                            v.get("stock", 0.0) for v in to_node.sku_inventory.values()
                        )
                    else:
                        to_node.restock(delivered_items)

                    if task.sku_id:
                        self._refresh_task_inventory_context(task)
                        task.sku_stock_level_at_dropoff = task.current_sku_stock_level
                        if self.sku_logger is not None:
                            sku_data: SKUInventory = to_node.sku_inventory.get(task.sku_id, {})
                            self.sku_logger.log_restock(
                                node_idx=task.to_location_index,
                                node_tag=(
                                    getattr(to_node, "location_tag", None)
                                    or getattr(to_node, "department_tag", None)
                                    or f"node_{task.to_location_index}"
                                ),
                                floor=getattr(to_node, "floor", None),
                                sku_id=task.sku_id,
                                category=sku_data.get("category", ""),
                                stock_after=task.sku_stock_level_at_dropoff or 0.0,
                                max_stock=float(sku_data.get("max", 0.0)),
                                par=float(sku_data.get("par", 0.0)),
                                reorder=float(sku_data.get("reorder", 0.0)),
                                sim_time=self.current_time,
                            )

                if task.leg_type == "dropoff":
                    simulator.complete_task(delivered_items)
                    robot.mark_dropoff_complete(task.task_id)

                if not getattr(task, "planned_path", None) and robot.planned_path:
                    task.planned_path = list(robot.planned_path)

                task.distance_traveled = self._path_distance_m(task.planned_path or [])
                battery_start = self._task_battery_snapshots.pop(
                    (task.task_id, task.leg_type), simulator.battery_level
                )
                battery_delta = max(0.0, battery_start - simulator.battery_level)
                task.energy_consumed_wh = battery_delta * self.BATTERY_CAPACITY_WH

                completed_task = robot.complete_current_task()
                if completed_task:
                    # Both pickup and dropoff legs earn reward credit.
                    completed_tasks.append(completed_task)
                    # Episode history tracks only dropoffs (one entry per parent task).
                    if completed_task.leg_type == "dropoff":
                        self.completed_tasks.append(completed_task)

                if robot.current_task and robot.robot_id not in self._robots_routing_to_charge:
                    _max_demotes = len(robot.task_queue)
                    _demotes = 0
                    while (
                        _demotes < _max_demotes
                        and robot.current_task
                        and robot.current_task.leg_type == "dropoff"
                        and not robot.is_pickup_complete(robot.current_task.task_id)
                    ):
                        robot.demote_current_task()
                        _demotes += 1
                    if robot.current_task and not (
                        robot.current_task.leg_type == "dropoff"
                        and not robot.is_pickup_complete(robot.current_task.task_id)
                    ):
                        self._plan_path_for_robot(robot, robot.current_task, simulator)

            # Handle charging completion — runs BEFORE arrival so arrival cannot
            # restart charging on the same step that charging finishes.
            # A full battery alone ends the charge trip, wherever the robot is, so the flag can't outlive it.
            robot_id = robot.robot_id
            if (
                simulator.is_charging is False
                and robot_id in self._robots_routing_to_charge
                and simulator.battery_level >= 0.99
            ):
                if self.fleet_event_logger:
                    self.fleet_event_logger.log_charge_complete(
                        robot_id=robot_id,
                        sim_time=self.current_time,
                        battery_level=simulator.battery_level,
                        hub_node=robot.current_node_index,
                    )
                self._robots_routing_to_charge.discard(robot_id)
                if robot.current_task is not None:
                    self._plan_path_for_robot(robot, robot.current_task, simulator)

            # Handle charging arrival — runs AFTER completion so a robot that
            # just finished charging is already removed from _robots_routing_to_charge
            # and won't be restarted here.
            if (
                robot_id in self._robots_routing_to_charge
                and simulator.active_task_id == -1
                and robot.current_node_index is not None
            ):
                node = self._active_graph.nodes[robot.current_node_index]
                if node.node_type in ("hub", "storage") and not simulator.is_charging:
                    simulator.start_charging()
                    if self.fleet_event_logger:
                        self.fleet_event_logger.log_charge_start(
                            robot_id=robot_id,
                            sim_time=self.current_time,
                            battery_level=simulator.battery_level,
                            hub_node=robot.current_node_index,
                        )

        return completed_tasks

    def _break_state(self):
        """Return (is_break, secs_to_next_break) from the school schedule, or (False, inf) if absent."""
        schedule = getattr(self.graph_state, "school_schedule", None)
        if not schedule:
            return False, float("inf")
        periods = schedule.get("periods", [])
        break_set = set(schedule.get("break_periods", []))
        if not periods:
            return False, float("inf")

        # Anchor simulation clock to first period's wall-clock start (e.g. 08:30 = 8.5h)
        first_start = periods[0]["start_time"]
        hh, mm = first_start.split(":")
        episode_start_h = int(hh) + int(mm) / 60.0
        t_sim = self.current_time % 86400  # seconds within the current simulated day

        is_break = False
        secs_to_next = float("inf")

        for period in periods:
            s_hh, s_mm = period["start_time"].split(":")
            e_hh, e_mm = period["end_time"].split(":")
            p_start_s = (int(s_hh) + int(s_mm) / 60.0 - episode_start_h) * 3600.0
            p_end_s = (int(e_hh) + int(e_mm) / 60.0 - episode_start_h) * 3600.0

            if p_start_s <= t_sim < p_end_s and period["name"] in break_set:
                is_break = True
                secs_to_next = 0.0
            elif p_start_s > t_sim and period["name"] in break_set:
                secs_to_next = min(secs_to_next, p_start_s - t_sim)

        return is_break, secs_to_next

    def _compute_timestep_reward(self, completed_tasks: List[Task]) -> float:
        """Sum per-task completion rewards; ambient stats are tracked separately and excluded from the reward."""
        self._last_per_task_credits = {}
        self._last_completed_leg_credits = {}
        total_reward = 0.0

        for task in completed_tasks:
            task_reward = 0.0

            assigned_robot_id = getattr(task, "assigned_robot_id", None)
            robot = None
            if assigned_robot_id is not None:
                for r in self.robots:
                    if r.robot_id == assigned_robot_id:
                        robot = r
                        break

            # An empty delivery moved nothing, so it earns no completion reward.
            delivered_something = task.items_delivered > 0

            # Reward is proportional to pre-delivery stock ratio: higher when the drop
            # arrives proactively (before the shelf is nearly empty).
            if (
                task.task_type == "replenishment"
                and task.leg_type == "dropoff"
                and delivered_something
            ):
                to_node = self._active_graph.nodes[task.to_location_index]
                if task.sku_id is not None and task.sku_stock_before_dropoff is not None:
                    sku_data = to_node.sku_inventory[task.sku_id]
                    pre_ratio = task.sku_stock_before_dropoff / max(float(sku_data["max"]), 1.0)
                else:
                    pre_ratio = 0.0
                task_reward += 10.0 * pre_ratio

                # ILC bonus for landing in the proactive window before a break, to shape
                # "restock before breaks, not during them". No-op without school_schedule.
                is_break, secs_to_break = self._break_state()
                if not is_break and 0 < secs_to_break <= self.proactive_restock_lead_time_s:
                    task_reward += 8.0

            if task.task_type == "ad_hoc" and task.leg_type == "dropoff" and delivered_something:
                task_reward += 1.0

            # Rewards carrying more per trip across the fleet (consolidation incentive).
            if task.leg_type == "pickup" and robot:
                load_ratio = robot.effective_load / max(robot.max_capacity, 1.0)
                task_reward += 0.5 * load_ratio

            # Encourages efficient batching (more items per trip).
            if task.leg_type == "dropoff" and robot:
                load_ratio = robot.current_load / max(robot.max_capacity, 1.0)
                task_reward += 2.0 * load_ratio

            if task.leg_type == "dropoff" and robot:
                battery = robot.telemetry.battery_level if robot.telemetry is not None else 1.0
                if battery < self.battery_critical_threshold:
                    task_reward -= self.battery_critical_task_penalty

            self._last_completed_leg_credits[(task.task_id, task.leg_type)] = task_reward
            if task.leg_type == "dropoff":
                self._last_per_task_credits[task.task_id] = task_reward
            total_reward += task_reward

        # Ambient stats below are for monitoring only and are not included in the reward.
        stockout_count = 0
        for node in self._active_graph.nodes:
            if not node.sku_inventory or not node.consumption_enabled:
                continue
            for sku_data in node.sku_inventory.values():
                if float(sku_data.get("stock", 0.0)) <= 0:
                    stockout_count += 1
        self.episode_stockouts = stockout_count

        # Robots at the same node or riding a lift share coordinates without meeting in a corridor.
        collision_distance_m = 0.5
        collision_count = 0
        for i, ri in enumerate(self.robots):
            if not ri.telemetry or not self._is_on_corridor_edge(ri.telemetry.current_edge_index):
                continue
            for rj in self.robots[i + 1 :]:
                if (
                    not rj.telemetry
                    or rj.telemetry.current_edge_index != ri.telemetry.current_edge_index
                ):
                    continue
                dx = ri.telemetry.x - rj.telemetry.x
                dy = ri.telemetry.y - rj.telemetry.y
                if (dx * dx + dy * dy) ** 0.5 < collision_distance_m:
                    collision_count += 1
        self.episode_collisions += collision_count
        self.last_collision_count = collision_count

        # ILC metric only (not reward): SKU stockouts occurring during break periods.
        is_break_now, _ = self._break_state()
        if is_break_now:
            self.episode_break_stockouts += stockout_count

        # Penalises traversal during a break to shape "stay stationary during
        # congested breaks" behaviour. No-op when school_schedule is absent.
        if is_break_now:
            for rid in range(len(self.robots)):
                if rid in self._offline_robots:
                    continue
                simulator = self.robot_simulators[rid]
                telemetry = self.robots[rid].telemetry
                if simulator is not None:
                    edge_index = simulator.current_edge_index
                elif telemetry is not None:
                    edge_index = telemetry.current_edge_index
                else:
                    edge_index = None
                if edge_index is not None:
                    total_reward -= self.break_movement_penalty

        return total_reward

    def _is_riding_lift(self, edge_index: int | None) -> bool:
        """Return whether an edge index names a lift the robot is currently riding."""
        return edge_index is not None and self._active_graph.edges[edge_index].is_lift()

    def _is_on_corridor_edge(self, edge_index: int | None) -> bool:
        """Return whether an edge index names a walked corridor rather than a node or a lift."""
        return edge_index is not None and not self._active_graph.edges[edge_index].is_lift()

    def refresh_task_inventory_contexts(self) -> None:
        """Refresh live inventory-derived fields on pending/queued replenishment tasks; creation-time fields are kept for audit."""
        for task in self.pending_tasks:
            self._refresh_task_inventory_context(task)

        for robot in self.robots:
            for task in robot.task_queue:
                self._refresh_task_inventory_context(task)
            for task in robot.overflow_queue:
                self._refresh_task_inventory_context(task)

    def _refresh_task_inventory_context(self, task: Task) -> None:
        if task.task_type != "replenishment" or not task.sku_id:
            return
        if self.graph_state is None or not getattr(self.graph_state, "nodes", None):
            return

        demand_idx = getattr(task, "demand_location_index", None)
        if demand_idx is None:
            demand_idx = task.to_location_index
        if demand_idx is None or demand_idx < 0 or demand_idx >= len(self._active_graph.nodes):
            return

        node = self._active_graph.nodes[demand_idx]
        sku_inventory = getattr(node, "sku_inventory", None) or {}
        sku_data = sku_inventory.get(task.sku_id)
        if sku_data is None:
            return

        stock = float(sku_data.get("stock", task.get_current_sku_stock_level()))
        max_level = float(sku_data.get("max", task.sku_max_level))
        reorder = float(sku_data.get("reorder", task.reorder_point))
        par_level = float(sku_data.get("par", task.par_level))

        rate = _compute_sku_rate(node, task.sku_id, self.graph_state, self.current_time)
        current_tts = (stock / rate) if rate > 0 else float("inf")
        current_deadline = self.current_time + max(
            current_tts * 3600.0,
            DEFAULT_MIN_REPLENISHMENT_DEADLINE_S,
        )

        task.current_time_to_stockout = current_tts
        task.current_deadline = current_deadline
        task.current_sku_stock_level = stock
        task.sku_max_level = max_level
        task.reorder_point = reorder
        task.par_level = par_level
        task.demand_location_index = demand_idx

    def get_robot_availability_mask(self, task: Task | None = None) -> np.ndarray:
        """Exclude offline robots, charge trips, docking and batteries needing a recharge."""
        mask = np.ones(len(self.robots), dtype=bool)
        for rid in range(len(self.robots)):
            if (
                rid in self._offline_robots
                or self._is_robot_charging(rid)
                or self._should_robot_charge(rid)
            ):
                mask[rid] = False
        return mask

    def _get_state_dict(self) -> Dict[str, np.ndarray]:
        """Build the graph-structured state dict (tasks, nodes, edges, robots, queue) consumed by GAPO."""
        self.refresh_task_inventory_contexts()

        if self.pending_tasks:
            current_task = self.pending_tasks[0]
            task_features = current_task.get_features(self.current_time)
            task_node_ids = current_task.get_node_ids()
            task_category_id = np.array(current_task.get_category_index(), dtype=np.int64)
        else:
            task_features = np.zeros(len(TASK_FEATURE_NAMES), dtype=np.float32)
            task_node_ids = np.full(TASK_NODE_SLOTS, MISSING_ID, dtype=np.int64)
            task_category_id = np.array(MISSING_ID, dtype=np.int64)

        try:
            if getattr(self.graph_state, "category_order", None):
                node_continuous, node_categorical = (
                    self._active_graph.get_node_features_with_category_stats()
                )

                node_sku_features, node_sku_mask = self._active_graph.get_node_sku_features()
            else:
                node_continuous, node_categorical = self._active_graph.get_node_features_complete()

                node_sku_features, node_sku_mask = (None, None)
        except Exception:
            import traceback

            traceback.print_exc()
            raise

        # Pad to [node_type, department, shift, day_type]; -1 department means unknown.
        if node_categorical.shape[1] != 4:
            num_nodes = node_continuous.shape[0]
            padded = np.zeros((num_nodes, 4), dtype=np.int64)
            padded[:, 1] = -1
            cols = min(node_categorical.shape[1], 4)
            padded[:, :cols] = node_categorical[:, :cols].astype(np.int64)
            node_categorical = padded

        edge_features_orig, edge_node_indices_orig = self._active_graph.get_edge_features_complete()

        # edge_index (built below) adds a reverse copy of each edge, with its direction columns swapped.
        edge_features = np.vstack(
            [edge_features_orig, edge_features_orig[:, list(reversed_edge_columns())]]
        )
        edge_node_indices = np.vstack([edge_node_indices_orig, edge_node_indices_orig[:, [1, 0]]])

        edge_index = self._build_edge_index()

        robot_feature_array, robot_node_ids, robot_position_array = self._robot_state_arrays()

        if self.pending_tasks:
            num_pending = len(self.pending_tasks)
            stockouts = [
                TIME_TO_STOCKOUT_H.encode(t.get_current_time_to_stockout())
                for t in self.pending_tasks
            ]
            mean_time_to_stockout = float(np.mean([value for value, _ in stockouts]))
            frac_stockout_inf = float(np.mean([is_inf for _, is_inf in stockouts]))
            num_urgent = sum(
                1 for t in self.pending_tasks if t.get_current_time_to_stockout() < 1.0
            )
            oldest_age = max([t.get_age(self.current_time) for t in self.pending_tasks])
            num_near_deadline = sum(
                1 for t in self.pending_tasks if t.get_time_to_deadline(self.current_time) < 300
            )
        else:
            num_pending = 0
            mean_time_to_stockout = 0.0
            frac_stockout_inf = 0.0
            num_urgent = 0
            oldest_age = 0.0
            num_near_deadline = 0

        main_pickups = 0
        main_dropoffs = 0
        overflow_pickups = 0
        overflow_dropoffs = 0
        total_free_slots = 0
        total_overflow = 0

        for robot in self.robots:
            total_free_slots += max(0, robot.max_capacity - robot.current_load)
            total_overflow += len(robot.overflow_queue)
            for t in robot.task_queue:
                if getattr(t, "leg_type", "full") == "pickup":
                    main_pickups += 1
                elif getattr(t, "leg_type", "full") == "dropoff":
                    main_dropoffs += 1
            for t in robot.overflow_queue:
                if getattr(t, "leg_type", "full") == "pickup":
                    overflow_pickups += 1
                elif getattr(t, "leg_type", "full") == "dropoff":
                    overflow_dropoffs += 1

        avg_free_slots = total_free_slots / max(len(self.robots), 1)
        avg_overflow = total_overflow / max(len(self.robots), 1)

        time_sin, time_cos = TIME_OF_DAY.encode(self.current_time)
        day_sin, day_cos = DAY_OF_WEEK.encode(self.current_time)

        moving_count = sum(1 for r in self.robots if r.telemetry and r.telemetry.is_moving)
        fleet_busy_ratio = moving_count / max(len(self.robots), 1)

        queue_features = np.array(
            [
                float(num_pending),
                mean_time_to_stockout,
                frac_stockout_inf,
                float(num_urgent),
                oldest_age,
                float(num_near_deadline),
                float(main_pickups),
                float(main_dropoffs),
                float(overflow_pickups),
                float(overflow_dropoffs),
                float(avg_free_slots),
                float(avg_overflow),
                time_sin,
                time_cos,
                day_sin,
                day_cos,
                float(fleet_busy_ratio),
                float(len(self.robots)),
            ],
            dtype=np.float32,
        )

        assert node_categorical.ndim == 2, (
            f"node_categorical must be 2D, got shape {node_categorical.shape}"
        )
        assert node_categorical.shape[1] == 4, (
            f"node_categorical must have 4 columns, got shape {node_categorical.shape}"
        )

        return {
            "task_features": task_features,
            "task_node_ids": task_node_ids,
            "task_category_id": task_category_id,
            "node_continuous": node_continuous,
            "node_categorical": node_categorical,
            "node_sku_features": node_sku_features,
            "node_sku_mask": node_sku_mask,
            "edge_features": edge_features,
            "edge_node_indices": edge_node_indices,
            "edge_index": edge_index,
            "robot_features": robot_feature_array,
            "robot_node_ids": robot_node_ids,
            "robot_positions": robot_position_array,
            "queue_features": queue_features,
        }

    def _robot_state_arrays(
        self,
    ) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.float32]]:
        """Build per-robot continuous features, route node ids and proximity-graph positions."""
        features = np.zeros((len(self.robots), len(ROBOT_FEATURE_NAMES)), dtype=np.float32)
        node_ids = np.full((len(self.robots), ROBOT_NODE_SLOTS), MISSING_ID, dtype=np.int64)
        positions = np.zeros((len(self.robots), 2), dtype=np.float32)

        for i, (robot, simulator) in enumerate(zip(self.robots, self.robot_simulators)):
            telemetry = robot.telemetry
            if telemetry is None:
                continue
            remaining_path = telemetry.remaining_path or []
            has_path = telemetry.current_edge_index is not None or bool(remaining_path)
            current_node, target_node = self._robot_route_nodes(robot, simulator)
            features[i] = [
                1.0,
                telemetry.velocity_ms,
                telemetry.battery_level,
                float(telemetry.is_moving),
                float(telemetry.is_on_edge),
                telemetry.edge_progress,
                telemetry.eta_to_next_node,
                float(robot.num_queued_tasks),
                float(robot.effective_load),
                float(np.sin(telemetry.heading)),
                float(np.cos(telemetry.heading)),
                float(telemetry.is_available),
                float(has_path),
                float(len(remaining_path)),
                # is_moving comes from the drive state, so simulated speed dropouts cannot flip it.
                float(
                    has_path
                    and not telemetry.is_moving
                    and not self._is_riding_lift(telemetry.current_edge_index)
                ),
                telemetry.position_confidence,
            ]
            node_ids[i] = [
                MISSING_ID if current_node is None else current_node,
                MISSING_ID if target_node is None else target_node,
            ]
            positions[i] = [telemetry.x, telemetry.y]

        return features, node_ids, positions

    def _path_distance_m(self, path: list) -> float:
        """Sum edge distances along a planned path (list of node indices)."""
        if not path or len(path) < 2:
            return 0.0
        nodes = self._active_graph.nodes
        # Paths use edges in either direction, so both orientations are looked up.
        edge_lookup: dict[tuple[str, str], float] = {}
        for e in self._active_graph.edges:
            edge_lookup[(e.from_node, e.to_node)] = e.distance_m
            edge_lookup[(e.to_node, e.from_node)] = e.distance_m
        total = 0.0
        for from_idx, to_idx in zip(path, path[1:]):
            key = (nodes[from_idx].node_id, nodes[to_idx].node_id)
            if key not in edge_lookup:
                raise ValueError(f"Path step {key} has no edge in the graph")
            total += edge_lookup[key]
        return total

    def _build_edge_index(self) -> np.ndarray:
        """Build the [2, num_edges] edge connectivity matrix for GNN message passing."""
        edge_index = []

        for edge in self._active_graph.edges:
            from_idx = self._find_node_index(edge.from_node)
            to_idx = self._find_node_index(edge.to_node)

            if from_idx is not None and to_idx is not None:
                edge_index.append([from_idx, to_idx])

        if edge_index:
            # Forward then reverse block, matching edge_features in _get_state_dict().
            forward_edges = np.array(edge_index, dtype=np.int64)
            return np.vstack([forward_edges, forward_edges[:, ::-1]]).T
        else:
            # Empty graph: self-loops avoid a degenerate GNN input.
            return np.array([[i, i] for i in range(self.num_nodes)], dtype=np.int64).T

    def _find_node_index(self, node_id: str) -> Optional[int]:
        for i, node in enumerate(self._active_graph.nodes):
            if node.node_id == node_id:
                return i
        return None

    def _update_edge_congestion(self):
        for edge in self._active_graph.edges:
            edge.active_robot_ids.clear()
            edge.active_robot_progress.clear()
            edge.approaching_robot_count = 0

        # Clear node occupancy so it is rebuilt fresh each step.
        # node.add_robot / remove_robot are never called incrementally, so we
        # reconstruct from telemetry here — the same pattern used for edges above.
        for node in self._active_graph.nodes:
            node.current_robot_ids.clear()

        for robot, simulator in zip(self.robots, self.robot_simulators):
            if not robot.telemetry:
                continue
            if robot.telemetry.is_on_edge:
                edge_idx = robot.telemetry.current_edge_index
                if edge_idx is not None and 0 <= edge_idx < len(self._active_graph.edges):
                    edge = self._active_graph.edges[edge_idx]
                    edge.active_robot_ids.append(robot.robot_id)
                    current_node, target_node = self._robot_route_nodes(robot, simulator)
                    edge.active_robot_progress[robot.robot_id] = (
                        robot.telemetry.edge_progress,
                        current_node,
                        target_node,
                    )
            else:
                node_idx = robot.telemetry.current_node_index
                if node_idx is not None and 0 <= node_idx < len(self._active_graph.nodes):
                    self._active_graph.nodes[node_idx].add_robot(robot.robot_id)

        for edge_idx, edge in enumerate(self._active_graph.edges):
            edge.approaching_robot_count = self._count_approaching_robots(edge_idx)

    def _robot_route_nodes(
        self, robot: RobotState, simulator: RobotSimulator | None
    ) -> tuple[int | None, int | None]:
        """Return the node a robot last left or sits at and the node it is heading to."""
        if simulator is not None:
            return simulator.current_node_index, simulator.current_target_node
        telemetry = robot.telemetry
        if telemetry is None:
            return None, None
        target = telemetry.remaining_path[0] if telemetry.remaining_path else None
        return telemetry.current_node_index, target

    def _find_nearest_node(self, x, y, floor: int | None = None):
        """Nearest node to (x, y), restricted to `floor` when given to avoid cross-floor snaps."""
        min_dist = float("inf")
        nearest_idx = 0

        for i, node in enumerate(self._active_graph.nodes):
            if floor is not None and node.floor != floor:
                continue
            dist = np.sqrt((node.x - x) ** 2 + (node.y - y) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        return nearest_idx

    def _collect_traversal_records(self):
        all_records: list[EdgeTraversalRecord] = []
        for simulator in self.robot_simulators:
            if simulator is None:
                continue
            records = simulator.get_and_clear_traversal_records()
            all_records.extend(records)

        if all_records and self.learn_edge_costs:
            self.edge_cost_manager.add_traversal_records(all_records)

    def _build_covered_replenishment_keys(self) -> set:
        """Return (sku_id, dest_node_idx) keys already covered by a pending or in-flight replenishment task."""
        keys = set()

        for task in self.pending_tasks:
            if task.task_type == "replenishment":
                keys.add((task.sku_id, task.to_location_index))

        # task_id is shared by both legs after the leg-ID collapse, so this map groups
        # pickup+dropoff by parent to recover the destination even from the pickup leg alone.
        parent_to_destination: dict[int, tuple[str | None, int | None]] = {}

        for robot in self.robots:
            for task in robot.task_queue:
                if task.task_type == "replenishment":
                    parent_id = task.task_id
                    leg_type = getattr(task, "leg_type", "full")
                    if leg_type == "dropoff":
                        parent_to_destination[parent_id] = (task.sku_id, task.to_location_index)
                    elif parent_id not in parent_to_destination:
                        # Pickup leg seen first: placeholder, overwritten if its dropoff leg is found.
                        parent_to_destination[parent_id] = (task.sku_id, None)

            for task in robot.overflow_queue:
                if task.task_type == "replenishment":
                    parent_id = task.task_id
                    leg_type = getattr(task, "leg_type", "full")
                    if leg_type == "dropoff":
                        parent_to_destination[parent_id] = (task.sku_id, task.to_location_index)
                    elif parent_id not in parent_to_destination:
                        parent_to_destination[parent_id] = (task.sku_id, None)

        for sku_id, dest_idx in parent_to_destination.values():
            if dest_idx is not None:
                keys.add((sku_id, dest_idx))

        # Unsplit tasks (leg_type='full') are not covered by the parent-destination map above.
        for robot in self.robots:
            for task in robot.task_queue:
                if task.task_type == "replenishment":
                    if getattr(task, "leg_type", "full") == "full":
                        keys.add((task.sku_id, task.to_location_index))
            for task in robot.overflow_queue:
                if task.task_type == "replenishment":
                    if getattr(task, "leg_type", "full") == "full":
                        keys.add((task.sku_id, task.to_location_index))

        return keys

    def _count_approaching_robots(self, edge_index: int, exclude_robot_id: int = -1) -> int:
        """Count robots with the given edge in their planned path but not currently on it."""
        if edge_index is None or not (0 <= edge_index < len(self._active_graph.edges)):
            return 0
        edge = self._active_graph.edges[edge_index]
        count = 0
        for robot in self.robots:
            if robot.robot_id == exclude_robot_id:
                continue
            path = getattr(robot, "planned_path", None)
            if not path or len(path) < 2:
                continue
            for i in range(len(path) - 1):
                from_id = self._active_graph.nodes[path[i]].node_id
                to_id = self._active_graph.nodes[path[i + 1]].node_id
                if (edge.from_node == from_id and edge.to_node == to_id) or (
                    edge.from_node == to_id and edge.to_node == from_id
                ):
                    count += 1
                    break
        return count

    def _get_hub_node_indices(self) -> list:
        """Get indices of all charge-point nodes in the graph."""
        # 'storage' counts as a charge point too: in small pilots (e.g. ILC) the storage
        # room doubles as the charge station and there is no standalone hub node.
        return [
            i for i, n in enumerate(self._active_graph.nodes) if n.node_type in ("hub", "storage")
        ]

    def _should_robot_charge(self, robot_id: int) -> bool:
        """Check if robot battery is at or below what's needed to reach the nearest hub, with a safety margin."""
        if robot_id in self._offline_robots:
            return False
        simulator = self._require_simulator(robot_id)
        robot = self.robots[robot_id]
        hub_indices = self._get_hub_node_indices()
        if not hub_indices:
            return False

        from .graph_helpers import estimate_energy_distances

        min_dist = (
            0.0
            if robot.current_node_index in hub_indices
            else min(
                estimate_energy_distances(
                    robot,
                    hub_indices,
                    self.graph_state,
                    current_target_node=simulator.current_target_node,
                )
            )
        )
        battery_needed = (
            self.battery_reserve
            + min_dist * simulator.battery_drain_rate * self.battery_safety_margin
        )
        return simulator.battery_level <= battery_needed

    def _interrupt_mid_task_for_charging(self, robot_id: int, robot, simulator) -> bool:
        """Override a mid-task robot's path with a charge trip if its battery is too low; queued tasks auto-resume after."""
        if robot_id in self._offline_robots:
            return False
        if robot_id in self._robots_routing_to_charge:
            return False
        if simulator.is_charging:
            return False
        # Only active real tasks (active_task_id == -1 means already on a charge run)
        if simulator.active_task_id is None or simulator.active_task_id == -1:
            return False
        if not self._should_robot_charge(robot_id):
            return False

        # Don't interrupt if robot just arrived at its task destination — the completion
        # check hasn't run yet. Let it complete first; idle charge logic fires after.
        if (
            robot.current_task is not None
            and robot.current_node_index is not None
            and robot.current_node_index == robot.target_node_index
            and not simulator.path_queue
            and simulator.current_target_node is None
        ):
            return False

        # Interrupt: _send_robot_to_charge overwrites simulator path_queue and
        # sets active_task_id = -1. Tasks stay in robot.task_queue so they
        # auto-resume once the charge trip completes.
        robot = self.robots[robot_id]
        simulator = self._require_simulator(robot_id)
        if self.fleet_event_logger:
            hub_idx = self._nearest_hub_index(robot_id)
            queued_ids = [t.task_id for t in robot.task_queue]
            self.fleet_event_logger.log_charge_interrupt(
                robot_id=robot_id,
                sim_time=self.current_time,
                battery_level=simulator.battery_level,
                interrupted_task_id=simulator.active_task_id,
                queued_task_ids=queued_ids,
                current_node=robot.current_node_index,
                hub_node=hub_idx,
            )
        self._send_robot_to_charge(robot_id)
        return True

    def _nearest_hub_index(self, robot_id: int) -> int:
        robot = self.robots[robot_id]
        hub_indices = self._get_hub_node_indices()
        from .graph_helpers import estimate_energy_distances

        distances = estimate_energy_distances(
            robot,
            hub_indices,
            self.graph_state,
            current_target_node=self._require_simulator(robot_id).current_target_node,
        )
        return hub_indices[min(range(len(hub_indices)), key=distances.__getitem__)]

    def _send_robot_to_charge(self, robot_id: int):
        simulator = self._require_simulator(robot_id)
        hub_idx = self._nearest_hub_index(robot_id)
        self._release_unstarted_tasks(self.robots[robot_id])

        mid_edge = (
            simulator.current_edge_index is not None and simulator.current_target_node is not None
        )
        # Mid-edge: finish the current edge and route on from the node ahead, rather than restarting it.
        start_node = simulator.current_target_node if mid_edge else simulator.current_node_index
        assert start_node is not None
        path, _ = dijkstra_shortest_path(
            start_node,
            hub_idx,
            self.graph_state,
            len(self._active_graph.nodes),
            edge_cost_manager=self.edge_cost_manager,
            all_robots=self.robots,
        )
        if mid_edge:
            simulator.path_queue = path[1:]
            simulator.active_task_id = -1
        else:
            simulator.set_path(path, task_id=-1, num_items=0)
        self._robots_routing_to_charge.add(robot_id)

    def mark_robot_offline(self, robot_id: int):
        """Mark robot as manually powered off, routing in-transit tasks to emergency_tasks and the rest back to pending."""
        if robot_id < 0 or robot_id >= len(self.robots):
            return
        robot = self.robots[robot_id]
        simulator = self.robot_simulators[robot_id]

        requeued_ids = self._release_unstarted_tasks(robot)
        # Whatever is left has items on board, which go down with the robot.
        emergency_ids = []
        for task in robot.task_queue + robot.overflow_queue:
            if task.task_id in emergency_ids:
                continue
            task.task_type = "emergency_manual"
            self.emergency_tasks.append(task)
            emergency_ids.append(task.task_id)
            lost_items = self._loaded_items.pop(task.task_id)
            if simulator is not None:
                simulator.complete_task(lost_items)

        if self.fleet_event_logger:
            self.fleet_event_logger.log_robot_offline(
                robot_id=robot_id,
                sim_time=self.current_time,
                battery_level=simulator.battery_level
                if simulator is not None
                else robot.battery_level,
                current_node=robot.current_node_index,
                requeued_task_ids=requeued_ids,
                emergency_task_ids=emergency_ids,
            )

        robot.task_queue.clear()
        robot.overflow_queue.clear()
        robot.picked_up_task_ids.clear()
        robot.planned_path.clear()
        robot.target_node_index = None

        if simulator is not None:
            simulator.path_queue.clear()
            simulator.current_target_node = None
            simulator.velocity_ms = 0.0
            simulator.active_task_id = None
            simulator.is_charging = False

        self._offline_robots.add(robot_id)
        self._robots_routing_to_charge.discard(robot_id)

    def seed_exogenous(self, seed: int):
        """Pin demand and corridor events to a seed so paired runs face the same world whatever the robots do."""
        self.demand_rng = np.random.RandomState(seed)
        self.emergency_event_manager.rng = random.Random(seed + 1)
        self.equipment_traffic_manager.rng = random.Random(seed + 2)
        self.telemetry_noise_manager.rng = np.random.RandomState(seed + 3)

    def bring_robot_online(self, robot_id: int):
        self._offline_robots.discard(robot_id)

    def _release_unstarted_tasks(self, robot: RobotState) -> List[int]:
        """Return tasks the robot hasn't picked up to pending (one entry per parent); items already on board stay with it."""
        in_transit = robot.picked_up_task_ids
        # One entry per parent: the dropoff leg carries the full from->to route, the pickup leg doesn't.
        parents: dict[int, Task] = {}
        for task in robot.task_queue + robot.overflow_queue:
            if task.task_id in in_transit:
                continue
            if task.task_id not in parents or task.leg_type == "dropoff":
                parents[task.task_id] = task

        if not parents:
            return []
        robot.task_queue[:] = [t for t in robot.task_queue if t.task_id in in_transit]
        robot.overflow_queue[:] = [t for t in robot.overflow_queue if t.task_id in in_transit]
        # The old target may belong to a released task; leaving it would let completion fire on the wrong leg.
        robot.target_node_index = None
        robot.planned_path = []
        for parent_id, task in parents.items():
            task.leg_type = "full"
            task.is_assigned = False
            task.assigned_robot_id = None
            self.pending_tasks.insert(0, task)
            # Closes the original assignment's training slot; setdefault keeps any rescue penalty already set.
            self._pending_task_credits.setdefault(parent_id, 0.0)
        self._released_task_ids.extend(parents)
        return list(parents)

    def _strand_robot(self, robot_id: int):
        """Battery hit zero away from a hub: take the robot offline, penalise the work it held, and schedule a manual rescue."""
        robot = self.robots[robot_id]
        for task in robot.task_queue + robot.overflow_queue:
            self._pending_task_credits[task.task_id] = -self.battery_rescue_penalty
        self.mark_robot_offline(robot_id)
        self._rescue_due[robot_id] = self.current_time + self.battery_rescue_delay_s
        self.episode_rescues += 1

    def _complete_rescue(self, robot_id: int):
        """Staff carry the dead robot to the nearest hub and dock it; it rejoins the fleet while charging."""
        simulator = self._require_simulator(robot_id)
        hub_idx = self._nearest_hub_index(robot_id)
        hub = self._active_graph.nodes[hub_idx]
        simulator.current_node_index = hub_idx
        simulator.current_edge_index = None
        simulator.edge_progress = 0.0
        simulator.x, simulator.y = hub.x, hub.y
        simulator.set_path([hub_idx], task_id=-1, num_items=0)
        simulator.start_charging()
        self._robots_routing_to_charge.add(robot_id)
        self.bring_robot_online(robot_id)
        del self._rescue_due[robot_id]
