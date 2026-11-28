from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..graph import edge as edge_module
from ..state_layout import EDGE_COST_FEATURE_NAMES
from .robot_telemetry import RobotTelemetry


@dataclass
class EdgeTraversalRecord:
    edge_index: int
    robot_id: int

    # Timing
    entry_time: float = 0.0
    exit_time: float = 0.0

    # Static edge properties (captured at entry)
    distance_m: float = 0.0
    corridor_width: float = 1.9
    max_v_ms: float = 1.0

    # Congestion snapshot at entry
    num_robots_on_edge: int = 0
    same_direction_count: int = 0
    opposite_direction_count: int = 0
    clutter_level: float = 0.0
    approaching_robot_count: int = 0
    from_node_occupancy: int = 0
    to_node_occupancy: int = 0
    equipment_equivalents: float = 0.0
    emergency_active: bool = False
    has_patient_bed: bool = False

    # Time feature
    time_of_day: float = 0.0  # Normalized 0-1

    is_lift: bool = False
    floor_delta: int = 0
    expected_duration_s: float = 0.0  # lift edges only

    # Accumulated during traversal
    stop_count: int = 0  # Number of times velocity dropped to ~0
    velocity_samples: list = field(default_factory=list)  # For variance calculation

    @property
    def actual_traversal_time(self) -> float:
        return self.exit_time - self.entry_time

    @property
    def base_traversal_time(self) -> float:
        if self.is_lift:
            return self.expected_duration_s
        if self.max_v_ms <= 0:
            return 0.0
        return self.distance_m / min(self.max_v_ms, 0.5)

    @property
    def delay_factor(self) -> float:
        base = self.base_traversal_time
        if base <= 0:
            return 1.0
        return self.actual_traversal_time / base

    @property
    def velocity_variance(self) -> float:
        if len(self.velocity_samples) < 2:
            return 0.0
        return float(np.var(self.velocity_samples))

    @property
    def avg_velocity_ratio(self) -> float:
        if not self.velocity_samples or self.max_v_ms <= 0:
            return 1.0
        return float(np.mean(self.velocity_samples)) / self.max_v_ms

    def to_feature_vector(self) -> np.ndarray:
        """Return the learned edge cost input row, ordered as EDGE_COST_FEATURE_NAMES."""
        vector = np.array(
            [
                self.distance_m,
                self.corridor_width,
                self.num_robots_on_edge,
                self.clutter_level,
                self.approaching_robot_count,
                self.from_node_occupancy,
                self.to_node_occupancy,
                self.time_of_day,
                float(self.is_lift),
                self.floor_delta,
                self.equipment_equivalents
                if edge_module.INCLUDE_EQUIPMENT_EMERGENCY_FEATURES
                else 0.0,
                float(self.emergency_active)
                if edge_module.INCLUDE_EQUIPMENT_EMERGENCY_FEATURES
                else 0.0,
                float(self.has_patient_bed),
                self.base_traversal_time,
            ],
            dtype=np.float32,
        )
        if vector.shape != (len(EDGE_COST_FEATURE_NAMES),):
            raise ValueError("Traversal features no longer match EDGE_COST_FEATURE_NAMES")
        return vector


class RobotSimulator:
    def __init__(self, robot_id: int, graph_state, initial_node_index: int, max_capacity: int = 12):
        self.robot_id = robot_id
        self.graph_state = graph_state
        self.max_capacity = max_capacity

        # ===== PHYSICAL STATE =====
        initial_node = graph_state.get_node_by_index(initial_node_index)
        self.x = initial_node.x
        self.y = initial_node.y
        self.heading = 0.0
        self.velocity_ms = 0.0
        self.prev_velocity_ms = 0.0  # For stop detection
        self.max_velocity_ms = 0.5  # From spec: 1 m/s

        # ===== GRAPH POSITION =====
        self.current_node_index = initial_node_index
        self.current_edge_index: int | None = None
        self.edge_progress = 0.0

        # ===== MOTION PLANNING =====
        self.path_queue: list[int] = []  # List of node indices to visit
        self.current_target_node: int | None = None

        # ===== RESOURCES =====
        self.battery_level = 1.0  # Start at 100%
        self.max_battery = 1.0
        self.battery_drain_rate = 0.001  # per meter traveled
        self.current_capacity = 0

        # ===== CHARGING =====
        self.is_charging = False
        self.charging_rate = 0.001  # battery per second while docked

        # ===== TASK TRACKING =====
        self.active_task_id: int | None = None

        # ===== TRAVERSAL TRACKING (for edge cost model) =====
        self.traversal_records: List[EdgeTraversalRecord] = []
        self._current_traversal: Optional[EdgeTraversalRecord] = None

        # ===== LIFT TRANSIT (wait-for-lift + ride, not a distance/speed process) =====
        self._transit_remaining_s: float | None = None
        self._transit_total_s: float = 0.0

        # ===== MOVEMENT FAILURES (per-robot hardware faults, independent of congestion) =====
        self._stuck_remaining_s: float = 0.0

    def set_path(self, path: List[int], task_id: int, num_items: int):
        if len(path) > 1:
            # Queue holds the nodes after the current target; _arrive_at_node pops the next one on arrival.
            self.path_queue = path[2:]
            self.current_target_node = path[1]
            self.active_task_id = task_id

            # Start moving toward first target
            self._start_edge_traversal(self.current_node_index, self.current_target_node)
        else:
            # No movement needed; clear any stale path/target
            self.path_queue = []
            self.current_target_node = None
            self.current_edge_index = None
            self.edge_progress = 0.0
            self.velocity_ms = 0.0
            self.active_task_id = task_id

    def _start_edge_traversal(self, from_node_idx: int, to_node_idx: int):
        self.current_node_index = from_node_idx
        self.current_edge_index = self._find_edge_index(from_node_idx, to_node_idx)
        if self.current_edge_index is None:
            # Invalid edge; reset path state to allow replanning
            self.path_queue = []
            self.current_target_node = None
            self.edge_progress = 0.0
            self.velocity_ms = 0.0
            return
        self.edge_progress = 0.0
        self.velocity_ms = self.max_velocity_ms

        # Calculate heading
        from_node = self.graph_state.get_node_by_index(from_node_idx)
        to_node = self.graph_state.get_node_by_index(to_node_idx)
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        self.heading = np.arctan2(dy, dx)

        # Start tracking traversal for edge cost model
        edge = self.graph_state.edges[self.current_edge_index]

        if edge.is_lift():
            self._transit_total_s = edge.sample_transit_duration_s()
            self._transit_remaining_s = self._transit_total_s
            self.velocity_ms = 0.0
        else:
            self._transit_remaining_s = None

        # Count directional robots on edge
        same_dir = 0
        opposite_dir = 0
        for rid, (prog, fidx, tidx) in edge.active_robot_progress.items():
            if rid == self.robot_id:
                continue
            if fidx == from_node_idx and tidx == to_node_idx:
                same_dir += 1
            else:
                opposite_dir += 1

        # Count approaching robots (have this edge in planned path but not on it yet)
        approaching = 0
        # This will be set by the environment via set_traversal_context()

        # Node occupancy at endpoints
        from_node_occ = len(getattr(from_node, "current_robot_ids", []))
        to_node_occ = len(getattr(to_node, "current_robot_ids", []))

        self._current_traversal = EdgeTraversalRecord(
            edge_index=self.current_edge_index,
            robot_id=self.robot_id,
            entry_time=0.0,  # Set by environment via set_traversal_entry_time()
            distance_m=edge.distance_m,
            corridor_width=edge.corridor_width,
            max_v_ms=edge.max_v_ms,
            num_robots_on_edge=len(edge.active_robot_ids),
            same_direction_count=same_dir,
            opposite_direction_count=opposite_dir,
            clutter_level=edge.clutter_level,
            approaching_robot_count=approaching,
            from_node_occupancy=from_node_occ,
            to_node_occupancy=to_node_occ,
            equipment_equivalents=edge.equipment_equivalents(),
            emergency_active=edge.emergency_active,
            has_patient_bed=edge.has_patient_bed,
            is_lift=edge.is_lift(),
            floor_delta=edge.floor_delta,
            expected_duration_s=edge.expected_transit_duration_s() if edge.is_lift() else 0.0,
        )

    def update(self, time_delta: float, start_time: float) -> RobotTelemetry:
        """Advance the robot by time_delta seconds, carrying leftover travel onto the next edge."""
        if self.is_charging:
            self.battery_level = min(1.0, self.battery_level + self.charging_rate * time_delta)
            if self.battery_level >= 1.0:
                self.stop_charging()
            return self.get_telemetry()

        elapsed = 0.0
        failures_applied = False
        while elapsed < time_delta:
            # Node 0 is a valid target, so compare to None rather than relying on truthiness.
            if not self.path_queue and self.current_target_node is None:
                self.velocity_ms = 0.0
                break
            if self.current_edge_index is None or not (
                0 <= self.current_edge_index < len(self.graph_state.edges)
            ):
                break
            remaining = time_delta - elapsed
            if self._transit_remaining_s is not None:
                elapsed += self._advance_lift_transit(remaining, start_time + elapsed)
                continue
            # Faults are drawn once per update so their rates stay per second of simulated time.
            used = self._advance_on_edge(remaining, start_time + elapsed, not failures_applied)
            failures_applied = True
            if used is None:
                break
            elapsed += used

        return self.get_telemetry()

    def _advance_on_edge(self, remaining: float, now: float, apply_failures: bool) -> float | None:
        """Move along the current edge, returning the time used on arrival or None if the step ends."""
        edge = self.graph_state.edges[self.current_edge_index]
        self.velocity_ms = min(self.max_velocity_ms, edge.effective_speed())
        if apply_failures:
            self._apply_movement_failures(remaining)
        if self.velocity_ms <= 0.0:
            self._record_velocity_sample()
            return None

        # Enforce no overlap: maintain headway on the same edge and direction.
        headway_m = 0.5
        max_progress = 1.0
        for robot_id, (progress, from_idx, to_idx) in edge.active_robot_progress.items():
            if robot_id == self.robot_id:
                continue
            if (
                from_idx == self.current_node_index
                and to_idx == self.current_target_node
                and progress > self.edge_progress
            ):
                max_progress = min(max_progress, progress - (headway_m / edge.distance_m))
        max_progress = max(max_progress, self.edge_progress)

        time_to_limit = (max_progress - self.edge_progress) * edge.distance_m / self.velocity_ms
        reaches_node = max_progress >= 1.0 and time_to_limit <= remaining
        time_used = time_to_limit if reaches_node else remaining
        new_progress = min(
            max_progress, self.edge_progress + self.velocity_ms * time_used / edge.distance_m
        )
        distance_traveled = (new_progress - self.edge_progress) * edge.distance_m
        self.edge_progress = 1.0 if reaches_node else new_progress

        self._record_velocity_sample()
        self.battery_level = max(
            0.0, self.battery_level - self.battery_drain_rate * distance_traveled
        )

        from_node = self.graph_state.get_node_by_index(self.current_node_index)
        to_node = self.graph_state.get_node_by_index(self.current_target_node)
        self.x = from_node.x + (to_node.x - from_node.x) * self.edge_progress
        self.y = from_node.y + (to_node.y - from_node.y) * self.edge_progress

        if not reaches_node:
            return None
        if self.current_target_node is None:
            raise RuntimeError("An active edge requires a target node")
        self._arrive_at_node(self.current_target_node, now + time_used)
        return time_used

    def _record_velocity_sample(self) -> None:
        """Track velocity and stops for the edge cost model."""
        if self._current_traversal is not None:
            self._current_traversal.velocity_samples.append(self.velocity_ms)
            if self.prev_velocity_ms > 0.05 and self.velocity_ms < 0.05:
                self._current_traversal.stop_count += 1
        self.prev_velocity_ms = self.velocity_ms

    def _advance_lift_transit(self, remaining: float, now: float) -> float:
        """Advance a lift ride by elapsed time, not distance, and return the time used."""
        if self._transit_remaining_s is None:
            raise RuntimeError("A lift ride requires a transit time")
        time_used = min(remaining, self._transit_remaining_s)
        self._transit_remaining_s -= time_used
        self.edge_progress = (
            1.0 - self._transit_remaining_s / self._transit_total_s
            if self._transit_total_s > 0
            else 1.0
        )
        self.velocity_ms = 0.0

        if self._transit_remaining_s <= 0.0:
            if self.current_target_node is None:
                raise RuntimeError("An active edge requires a target node")
            self._arrive_at_node(self.current_target_node, now + time_used)
            return time_used
        return remaining

    _STUCK_TRIGGER_RATE_PER_S = 0.0005
    _STUCK_DURATION_RANGE_S = (5.0, 20.0)
    _SLIP_TRIGGER_PROB = 0.01
    _SLIP_FACTOR = 0.8

    def _apply_movement_failures(self, time_delta: float) -> None:
        """Per-robot hardware faults (not congestion) layered on top of effective_speed()."""
        if self._stuck_remaining_s > 0:
            self._stuck_remaining_s = max(0.0, self._stuck_remaining_s - time_delta)
            self.velocity_ms = 0.0
            return

        if (
            self.velocity_ms > 0
            and np.random.random() < self._STUCK_TRIGGER_RATE_PER_S * time_delta
        ):
            self._stuck_remaining_s = float(np.random.uniform(*self._STUCK_DURATION_RANGE_S))
            self.velocity_ms = 0.0
            return

        if np.random.random() < self._SLIP_TRIGGER_PROB:
            self.velocity_ms *= self._SLIP_FACTOR

    def _arrive_at_node(self, node_idx: int, arrival_time: float) -> None:
        if self._current_traversal is not None:
            self._current_traversal.exit_time = arrival_time
            self.traversal_records.append(self._current_traversal)
            self._current_traversal = None

        # Update position to exact node coordinates
        node = self.graph_state.get_node_by_index(node_idx)
        self.x = node.x
        self.y = node.y

        # Clear edge state
        self.current_node_index = node_idx
        self.current_edge_index = None
        self.edge_progress = 0.0

        # Check if more path segments remain
        if self.path_queue:
            next_node = self.path_queue.pop(0)
            self.current_target_node = next_node
            self._start_edge_traversal(node_idx, next_node)
            self.set_traversal_entry_time(arrival_time)
        else:
            # Reached final destination
            self.current_target_node = None
            self.velocity_ms = 0.0
            # Note: active_task_id and capacity cleared by environment when task completes

    def complete_task(self, num_items: int):
        self.current_capacity -= num_items
        self.current_capacity = max(0, self.current_capacity)
        self.active_task_id = None

    def load_items(self, num_items: int) -> int:
        """Load up to num_items within capacity and return how many were loaded."""
        loaded = min(num_items, self.max_capacity - self.current_capacity)
        self.current_capacity += loaded
        return loaded

    def start_charging(self):
        self.is_charging = True
        self.velocity_ms = 0.0

    def stop_charging(self):
        self.is_charging = False

    def get_telemetry(self) -> RobotTelemetry:
        # Calculate ETA to next node
        eta = 0.0
        if self.current_edge_index is not None and 0 <= self.current_edge_index < len(
            self.graph_state.edges
        ):
            edge = self.graph_state.edges[self.current_edge_index]
            remaining_distance = edge.distance_m * (1.0 - self.edge_progress)
            eta = remaining_distance / self.velocity_ms if self.velocity_ms > 0 else 0.0

        # Determine availability
        is_available = (
            not self.path_queue
            and self.current_target_node is None
            and self.current_capacity == 0
            and not self.is_charging
        )

        return RobotTelemetry(
            timestamp=0.0,  # Will be set by environment
            robot_id=self.robot_id,
            x=self.x,
            y=self.y,
            heading=self.heading,
            current_node_index=self.current_node_index if self.current_edge_index is None else None,
            current_edge_index=self.current_edge_index,
            edge_progress=self.edge_progress,
            velocity_ms=self.velocity_ms,
            is_moving=self.velocity_ms > 0.01,
            battery_level=self.battery_level,
            current_capacity=self.current_capacity,
            is_available=is_available,
            active_task_id=self.active_task_id,
            remaining_path=self.path_queue.copy(),
            eta_to_next_node=eta,
            is_charging=self.is_charging,
        )

    def set_traversal_entry_time(self, time: float):
        if self._current_traversal is not None:
            self._current_traversal.entry_time = time
            self._current_traversal.time_of_day = (time % 86400.0) / 86400.0

    def set_traversal_approaching_count(self, count: int):
        if self._current_traversal is not None:
            self._current_traversal.approaching_robot_count = count

    def get_and_clear_traversal_records(self) -> List[EdgeTraversalRecord]:
        records = self.traversal_records
        self.traversal_records = []
        return records

    def _find_edge_index(self, from_idx: int, to_idx: int) -> Optional[int]:
        from_node = self.graph_state.get_node_by_index(from_idx)
        to_node = self.graph_state.get_node_by_index(to_idx)

        fallback: Optional[int] = None
        for i, edge in enumerate(self.graph_state.edges):
            if (edge.from_node == from_node.node_id and edge.to_node == to_node.node_id) or (
                edge.from_node == to_node.node_id and edge.to_node == from_node.node_id
            ):
                if edge.is_robot_accessible():
                    return i
                if fallback is None:
                    fallback = i
        return fallback

    def _find_nearest_node(self, x: float, y: float) -> int:
        min_dist = float("inf")
        nearest_idx = 0

        for i, node in enumerate(self.graph_state.nodes):
            dist = np.sqrt((node.x - x) ** 2 + (node.y - y) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        return nearest_idx
