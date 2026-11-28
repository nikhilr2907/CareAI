from dataclasses import dataclass
from typing import NotRequired, Optional, TypedDict


class TelemetryPayload(TypedDict):
    timestamp: float
    robot_id: int
    x: float
    y: float
    heading: float
    velocity_ms: float
    is_moving: bool
    battery_level: float
    current_capacity: int
    is_available: bool
    current_node_index: NotRequired[int | None]
    current_edge_index: NotRequired[int | None]
    active_task_id: NotRequired[int | None]
    remaining_path: NotRequired[list[int]]
    edge_progress: NotRequired[float]
    eta_to_next_node: NotRequired[float]
    is_charging: NotRequired[bool]
    needs_charging: NotRequired[bool]
    position_confidence: NotRequired[float]


@dataclass
class RobotTelemetry:
    timestamp: float  # When this telemetry was captured (Unix time or sim time)
    robot_id: int

    # ===== POSITION DATA =====
    x: float  # Current X coordinate (meters)
    y: float  # Current Y coordinate (meters)
    heading: float  # Direction in radians (0 = East, π/2 = North)

    # ===== GRAPH-AWARE POSITION =====
    current_node_index: Optional[int]  # Node index if at a node, None if on edge
    current_edge_index: Optional[int]  # Edge index if on edge, None if at node
    edge_progress: float  # 0.0-1.0 if on edge, 0.0 if at node

    # ===== MOTION DATA =====
    velocity_ms: float  # Current speed in m/s
    is_moving: bool  # Whether robot is actively moving

    # ===== OPERATIONAL STATE =====
    battery_level: float  # 0.0-1.0 (0% to 100%)
    current_capacity: int  # Number of items currently loaded
    is_available: bool  # Ready for new task assignment

    # ===== TASK EXECUTION STATE =====
    active_task_id: Optional[int]  # Currently executing task ID
    remaining_path: list[int]  # List of node indices still to visit
    eta_to_next_node: float  # Estimated seconds to next waypoint

    # ===== CHARGING STATE (with defaults) =====
    is_charging: bool = False  # Robot is docked and charging
    needs_charging: bool = False  # Dynamic threshold crossed, return to hub needed
    position_confidence: float = 1.0  # 1.0 at a known landmark, decays with time since the last one

    @property
    def is_on_edge(self) -> bool:
        """Check if robot is traveling along an edge."""
        return self.current_edge_index is not None
