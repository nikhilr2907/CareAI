import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "configs"))
sys.path.insert(0, str(ROOT))

DEPARTMENTS = (
    ("emergency_obs", "imaging", "outpatients", "diagnostics"),
    ("emergency_obs", "imaging", "outpatients", "diagnostics"),
    ("emergency_obs", "imaging", "outpatients", "diagnostics"),
    ("general_med", "surgical", "surgical", "icu_hdu"),
    ("icu_hdu",) * 4,
    ("general_med",) * 4,
    ("paediatrics", "icu_hdu", "maternity", "maternity"),
    ("paediatrics",) * 4,
    ("maternity", "gynaecology", "neonatal", "maternity"),
    ("renal",) * 4,
    ("vascular", "surgical", "orthopaedics", "orthopaedics"),
    ("neuro", "general_med", "general_med", "general_med"),
    ("trauma", "neuro", "trauma", "neuro"),
    ("general_med", "respiratory", "infection", "general_med"),
    ("elderly", "elderly", "rehabilitation", "general_med"),
)
LOOP_POSITIONS = ((0, 0), (40, 0), (80, 0), (120, 0), (120, 80), (80, 80), (40, 80), (0, 80))


def build_topology():
    """Build directed floor circuits and three independent direct-link lift cores."""
    nodes: list[dict] = []
    edges: list[dict] = []
    cores: dict[str, list[int]] = {core: [] for core in "ABC"}

    def add_node(floor, kind, name, position, tag="buffer", beds=0, zone="A", **extra):
        index = len(nodes)
        nodes.append(
            {
                "id": index,
                "type": kind,
                "name": f"F{floor:02d} {name}",
                "floor": floor,
                "pos": [position[0] + floor * 200, position[1]],
                "size": [6.0, 6.0],
                "department_tag": tag,
                "served_beds": beds,
                "acuity_multiplier": 1.0,
                "zone": zone,
                **extra,
            }
        )
        return index

    def add_edge(start, end, mode="corridor", bidirectional=False):
        source, target = nodes[start], nodes[end]
        delta = abs(source["floor"] - target["floor"])
        edge = {
            "edge_id": f"RL_E{len(edges):04d}",
            "from": start,
            "to": end,
            "mode": mode,
            "bidirectional": bidirectional,
            "floor_delta": delta,
            "distance_m": round(
                4.0 * delta if delta else math.dist(source["pos"], target["pos"]), 3
            ),
            "robot_restricted": False,
            "constraints": "",
        }
        if mode == "service_lift":
            edge["travel_time_model"] = (
                "lift_wait_min~LogNormal(mu=0.4,sigma=0.35); ride_s=4*floor_delta+15"
            )
        edges.append(edge)

    for floor, departments in enumerate(DEPARTMENTS):
        loop = [
            add_node(floor, "corridor", f"Loop {i}", pos, zone="ABC"[i % 3])
            for i, pos in enumerate(LOOP_POSITIONS)
        ]
        for index, start in enumerate(loop):
            add_edge(start, loop[(index + 1) % len(loop)])
        for core, entry, exit_index, position in (
            ("A", 0, 7, (-15, 40)),
            ("B", 2, 5, (80, 40)),
            ("C", 3, 4, (135, 40)),
        ):
            lift = add_node(
                floor,
                "corridor",
                f"Service lift {core}",
                position,
                zone=core,
                service_lift_core=core,
            )
            cores[core].append(lift)
            add_edge(loop[entry], lift)
            add_edge(lift, loop[exit_index])
        zone = "ABC"[floor // 5]
        hub = add_node(floor, "hub", f"Zone {zone} robot hub", (20, 30), zone=zone)
        store = add_node(floor, "storage", "Consumables stores", (20, 50), "Stores", zone=zone)
        for node, entry, exit_index in ((hub, 0, 1), (store, 6, 7)):
            add_edge(loop[entry], node)
            add_edge(node, loop[exit_index])
        for index, tag in enumerate(departments):
            beds = (
                10
                if tag in {"emergency_obs", "imaging", "outpatients", "diagnostics"}
                else 12
                if tag in {"icu_hdu", "neonatal"}
                else 24
            )
            ward = add_node(
                floor,
                "recovery",
                f"{tag.replace('_', ' ').title()} supply point {index + 1}",
                (15 + index * 30, -20 if index < 2 else 100),
                tag,
                beds,
                zone="ABC"[index % 3],
            )
            entry = index * 2
            add_edge(loop[entry], ward)
            add_edge(ward, loop[(entry + 1) % 8])
    for landings in cores.values():
        for index, start in enumerate(landings):
            for end in landings[index + 1 :]:
                add_edge(start, end, "service_lift", True)
    return nodes, edges


def build_config():
    """Assemble component models without modifying helper files."""
    from royal_london_robots import build_robot_metadata
    from royal_london_skus import build_sku_model
    from royal_london_traffic import TRAFFIC_METADATA, apply_edge_traffic

    nodes, edges = build_topology()
    sku_model = build_sku_model(nodes)
    apply_edge_traffic(nodes, edges)
    counts = Counter(node["type"] for node in nodes)
    metadata = {
        "version": "3.0_royal_london_inspired_synthetic",
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_storage": counts["storage"],
        "num_recovery": counts["recovery"],
        "num_hubs": counts["hub"],
        "num_corridors": counts["corridor"],
        "floors": list(range(15)),
        "service_lift_cores": 3,
        "provenance": {
            "geometry": "Entirely synthetic; not an exact replica or surveyed floor plan.",
            "demand": "Synthetic demand-equivalent served_beds, consumables and stock; no current bed capacity claim.",
            "sources": [
                {
                    "url": "https://www.bartshealth.nhs.uk/the-royal-london/",
                    "use": "Department-role inspiration on floors 3,4,6-14; four supply points per floor are synthetic.",
                },
                {
                    "url": "https://www.hok.com/projects/view/royal-london-hospital/",
                    "use": "Historical architectural context only; design capacity is not current operational capacity.",
                },
            ],
        },
        "topology_assumptions": {
            "floors": "0-14 scenario only; source-listed floor 15 ITU omitted. Floors 0-2 and 5 department allocation is synthetic. Floor 13 uses broad medicine/respiratory/infection labels rather than exact source ward names; no replica claim.",
            "geometry": "Floor tiles offset 200m in x for 2D separation; lift distance uses assumed 4m floor height, not tile separation.",
            "routing": "One directed eight-node loop per floor; each supply point, hub, store and lift has distinct entry and exit neighbors. No duplicate unordered endpoint pairs.",
            "lifts": "Three assumed cores serve every modeled floor via direct bidirectional links: one wait and one ride per chosen link. No shared cabin capacity, scheduling, contention or intermediate-stop model.",
            "lift_timing": "Synthetic lognormal wait in minutes with mu=0.4,sigma=0.35; ride seconds=4*floor_delta+15.",
        },
        "limitations": [
            "Loader randomizes initial patient-bed flags and clutter; configuration does not fix these states. Seed runtime separately.",
            "Ten robots are a planning baseline, with no optimality or throughput sufficiency claim.",
            "Capacity-based trip estimates exclude empty returns, partial loads, handling time and lift contention.",
        ],
        "traffic_model": TRAFFIC_METADATA,
        **sku_model.pop("metadata", {}),
        **build_robot_metadata(nodes),
    }
    daily = metadata["synthetic_demand"]["expected_packs_per_day"]
    capacity = metadata["robot_max_capacity"]
    metadata["transport_load_estimate"] = {
        "expected_transport_packs_per_day": daily,
        "mean_transport_packs_per_hour": daily / 24,
        "full_capacity_loaded_trips_per_hour_lower_bound": daily / 24 / capacity,
        "capacity_units_per_trip": capacity,
        "interpretation": "Abstract transport packs, not individual clinical items. Fluid lower bound assuming full loads and consumption_scale=1; excludes return legs and operational overhead. Not proof ten robots suffice or are optimal.",
    }
    return {
        "name": "royal_london_inspired_large_synthetic",
        "metadata": metadata,
        "nodes": nodes,
        "edges": [[edge["from"], edge["to"]] for edge in edges],
        "edges_detailed": edges,
        **sku_model,
    }


def validate(config):
    """Reject invalid geometry and rates, then validate runtime robot routing."""
    from src.environment.graph.config_loader import _load_v3_config
    from src.environment.graph.edge import GraphEdge
    from src.environment.graph_helpers import validate_connectivity
    from src.utils.training_utils import _build_graph_state

    nodes, edges = config["nodes"], config["edges_detailed"]
    if not nodes or [node["id"] for node in nodes] != list(range(len(nodes))):
        raise ValueError("Node IDs must be contiguous integer list indices")
    positions = set()
    for node in nodes:
        position, size = node["pos"], node["size"]
        if len(position) != 2 or len(size) != 2:
            raise ValueError(f"Node {node['id']} needs two-dimensional geometry")
        if not all(math.isfinite(value) for value in (*position, *size)) or min(size) <= 0:
            raise ValueError(f"Node {node['id']} has invalid geometry")
        if tuple(position) in positions:
            raise ValueError(f"Node {node['id']} duplicates endpoint geometry")
        positions.add(tuple(position))
    pairs = set()
    for edge in edges:
        endpoints = (edge["from"], edge["to"])
        if any(type(index) is not int or not 0 <= index < len(nodes) for index in endpoints):
            raise ValueError(f"Edge {edge['edge_id']} has invalid node indices")
        pair = frozenset(endpoints)
        if len(pair) != 2 or pair in pairs:
            raise ValueError(f"Edge {edge['edge_id']} has self, duplicate or reverse endpoints")
        pairs.add(pair)
        for key in ("distance_m", "corridor_width"):
            if not math.isfinite(edge[key]) or edge[key] <= 0:
                raise ValueError(f"Edge {edge['edge_id']} has invalid {key}")
        rates = edge["equipment_base_rate"]
        if set(rates) != set(GraphEdge._EQUIPMENT_SPECS):
            raise ValueError(f"Edge {edge['edge_id']} must specify all eight equipment categories")
        if any(
            not math.isfinite(rate) or rate < 0
            for rate in (*rates.values(), edge["emergency_rate_per_hour"])
        ):
            raise ValueError(f"Edge {edge['edge_id']} has negative or nonfinite traffic rates")
    starts = config["metadata"]["robot_initial_nodes"]
    if len(starts) != 10 or any(
        type(index) is not int or not 0 <= index < len(nodes) or nodes[index]["type"] != "hub"
        for index in starts
    ):
        raise ValueError("Ten robot starts must reference valid hub indices")
    loaded_nodes, edge_pairs, metadata = _load_v3_config(config)
    validate_connectivity(_build_graph_state(loaded_nodes, edge_pairs, metadata))


def main():
    """Write the owned scenario JSON beside the component helpers."""
    config = build_config()
    validate(config)
    output = ROOT / "configs" / "royal_london_inspired_large.json"
    output.write_text(json.dumps(config, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote {output}: {len(config['nodes'])} nodes, {len(config['edges_detailed'])} edges")


if __name__ == "__main__":
    main()
