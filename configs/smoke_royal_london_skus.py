"""Measure unique replenishment arrivals without robots or inventory deliveries."""

import argparse
import json
from pathlib import Path

from configs.royal_london_skus import build_sku_model
from src.environment.graph.config_loader import _load_v3_config
from src.environment.graph.graph_state import GraphState
from src.environment.tasks.task_generator import generate_inventory_tasks, update_inventory_levels


def rollout(raw: dict, start_hour: int) -> dict:
    """Run real loader, consumption and task generation with pending-key deduplication."""
    nodes, _, meta = _load_v3_config(raw)
    graph = GraphState(
        nodes=nodes,
        sku_database=meta["sku_database"],
        demand_profiles=meta["demand_profiles"],
        category_order=meta["category_order"],
    )
    pending, hourly = set(), [0] * 9
    packs = 0
    for minute in range(481):
        graph.current_time = start_hour * 3600 + minute * 60
        tasks, _ = generate_inventory_tasks(graph, graph.current_time, existing_task_keys=pending)
        hourly[0 if minute == 0 else (minute - 1) // 60 + 1] += len(tasks)
        packs += sum(task.num_items for task in tasks)
        pending.update((task.sku_id, task.to_location_index) for task in tasks)
        if minute < 480:
            update_inventory_levels(graph, 1 / 60)
    return {
        "start_hour": start_hour,
        "initial": hourly[0],
        "new_tasks_by_hour": hourly[1:],
        "unique_8h": len(pending),
        "requested_packs": packs,
    }


def main() -> None:
    """Use supplied topology nodes or an explicitly synthetic 24-ward fixture."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", type=Path)
    args = parser.parse_args()
    if args.config:
        raw = json.loads(args.config.read_text())
        fixture = str(args.config)
    else:
        tags = ["general", "icu_hdu", "surgical", "respiratory", "emergency_obs", "medical_high"]
        raw = {
            "nodes": [{"id": 0, "type": "storage", "pos": [0, 0], "size": [5, 5]}]
            + [
                {
                    "id": index + 1,
                    "type": "recovery",
                    "pos": [10, 0],
                    "size": [5, 5],
                    "served_beds": 24,
                    "department_tag": tags[index % len(tags)],
                }
                for index in range(24)
            ]
        }
        fixture = (
            "Synthetic 24 wards x 24 beds; six department tags; no routes for demand-only test"
        )
    sections = build_sku_model(raw["nodes"])
    raw.update({key: value for key, value in sections.items() if key != "metadata"})
    raw.setdefault("metadata", {}).update(sections["metadata"])
    print(
        json.dumps(
            {
                "fixture": fixture,
                "packs_per_day": sections["metadata"]["synthetic_demand"]["expected_packs_per_day"],
                "rollouts": [rollout(raw, hour) for hour in (0, 8)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
