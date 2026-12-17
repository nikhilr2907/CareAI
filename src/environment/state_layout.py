import math
from dataclasses import dataclass

MISSING_ID = -1

# Position in this tuple is the node type id fed to the node type embedding.
NODE_TYPES: tuple[str, ...] = ("storage", "corridor", "recovery", "hub")

TASK_FEATURE_NAMES: tuple[str, ...] = (
    "estimated_duration_s",
    "age_s",
    "time_to_deadline_s",
    "deadline_is_inf",
    "num_items",
    "time_to_stockout_h",
    "stockout_is_inf",
    "is_replenishment",
    "is_returns",
    "is_ad_hoc",
    "is_emergency",
    "stock_ratio",
    "reorder_ratio",
)

ROBOT_FEATURE_NAMES: tuple[str, ...] = (
    "has_telemetry",
    "velocity_ms",
    "battery_level",
    "is_moving",
    "is_on_edge",
    "edge_progress",
    "eta_to_next_node_s",
    "num_queued_tasks",
    "effective_load",
    "heading_sin",
    "heading_cos",
    "is_available",
    "has_path",
    "remaining_path_len",
    "is_blocked",
    "position_confidence",
)

QUEUE_FEATURE_NAMES: tuple[str, ...] = (
    "num_pending",
    "mean_time_to_stockout_h",
    "frac_stockout_inf",
    "num_urgent",
    "oldest_age_s",
    "num_near_deadline",
    "main_pickups",
    "main_dropoffs",
    "overflow_pickups",
    "overflow_dropoffs",
    "avg_free_slots",
    "avg_overflow",
    "time_sin",
    "time_cos",
    "day_sin",
    "day_cos",
    "fleet_busy_ratio",
    "num_robots",
)

NODE_BASE_FEATURE_NAMES: tuple[str, ...] = (
    "center_x",
    "center_y",
    "width",
    "height",
    "area",
    "stock_level",
    "consumption_rate",
    "time_to_stockout_h",
    "served_beds",
    "floor",
    "num_locations",
    "num_shelves",
    "num_skus",
    "num_categories",
    "consumption_enabled",
)

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "distance_m",
    "corridor_width",
    "max_v_ms",
    "entry_x",
    "entry_y",
    "exit_x",
    "exit_y",
    "clutter_level",
    "num_active_robots",
    "has_patient_bed",
    "current_weight",
    "base_cost_s",
    "floor_delta",
    "mode_none",
    "mode_walk",
    "mode_lift",
    "mode_stairs",
    "same_direction_robots",
    "opposite_direction_robots",
    "approaching_robots",
    "congestion_factor",
    "corridor_capacity",
    "is_congested",
)


def feature_indices(names: tuple[str, ...], wanted: tuple[str, ...]) -> tuple[int, ...]:
    """Return the column positions of the wanted feature names, raising if any is unknown."""
    return tuple(names.index(name) for name in wanted)


# Learned edge cost inputs: distance first and the free-flow baseline last bracket the congestion
# features the model encodes.
EDGE_COST_FEATURE_NAMES: tuple[str, ...] = (
    "distance_m",
    "corridor_width",
    "num_robots_on_edge",
    "clutter_level",
    "approaching_robots",
    "from_node_occupancy",
    "to_node_occupancy",
    "time_of_day",
    "is_lift",
    "floor_delta",
    "equipment_equivalents",
    "emergency_active",
    "has_patient_bed",
    "base_traversal_time_s",
)

# Per-SKU statistics that follow the category one-hot in each node SKU feature row.
SKU_STAT_FEATURE_NAMES: tuple[str, ...] = (
    "stock_ratio",
    "reorder_ratio",
    "par_ratio",
    "max_ratio",
    "demand_mean",
    "demand_dispersion_k",
    "intraday_peak",
    "intraday_offpeak",
    "weekday_std",
    "area_multiplier",
)


# Edge columns that describe the direction of travel and swap when an edge is walked backwards.
EDGE_DIRECTION_PAIRS: tuple[tuple[str, str], ...] = (
    ("entry_x", "exit_x"),
    ("entry_y", "exit_y"),
    ("same_direction_robots", "opposite_direction_robots"),
)


def reversed_edge_columns() -> tuple[int, ...]:
    """Return the column order that turns a forward edge feature row into its reverse."""
    order = list(range(len(EDGE_FEATURE_NAMES)))
    for first, second in EDGE_DIRECTION_PAIRS:
        i, j = feature_indices(EDGE_FEATURE_NAMES, (first, second))
        order[i], order[j] = j, i
    return tuple(order)


# Pickup node then drop node, gathered from the GNN node embeddings.
TASK_NODE_SLOTS = 2
# Current node then target node, gathered from the GNN node embeddings.
ROBOT_NODE_SLOTS = 2

INTEGER_STATE_KEYS: frozenset[str] = frozenset(
    {
        "node_categorical",
        "edge_index",
        "edge_node_indices",
        "task_node_ids",
        "task_category_id",
        "robot_node_ids",
    }
)


@dataclass(frozen=True)
class CappedFeature:
    """Encodes an unbounded quantity as a value clipped to the cap plus an is-infinite flag."""

    cap: float

    def encode(self, value: float) -> tuple[float, float]:
        """Return the clipped value and 1.0 when the raw value was infinite, else 0.0."""
        if math.isnan(value):
            raise ValueError("CappedFeature received NaN")
        return max(-self.cap, min(value, self.cap)), float(math.isinf(value))


@dataclass(frozen=True)
class CyclicFeature:
    """Encodes a periodic quantity as a point on the unit circle so the period wraps smoothly."""

    period: float

    def encode(self, value: float) -> tuple[float, float]:
        """Return the sine and cosine of the value's phase within the period."""
        phase = 2.0 * math.pi * (value % self.period) / self.period
        return math.sin(phase), math.cos(phase)


SECONDS_PER_DAY = 86400.0
TIME_TO_STOCKOUT_H = CappedFeature(cap=999.0)
TIME_TO_DEADLINE_S = CappedFeature(cap=7.0 * SECONDS_PER_DAY)
TIME_OF_DAY = CyclicFeature(period=SECONDS_PER_DAY)
DAY_OF_WEEK = CyclicFeature(period=7.0 * SECONDS_PER_DAY)
