import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent.parent / "configs" / "small_demo_hospital.json"

# node index -> (id, type, name, pos, size, floor, department_tag, served_beds)
NODES = [
    (0, "storage", "Central Stores", (5.0, 5.0), (6.0, 5.0), 0, None, 0),
    (1, "hub", "Hub Ground", (15.0, 5.0), (3.0, 3.0), 0, None, 0),
    (2, "recovery", "General Ward 1", (5.0, 5.0), (8.0, 6.0), 1, "general_ward", 20),
    (3, "recovery", "General Ward 2", (15.0, 5.0), (8.0, 6.0), 1, "general_ward", 20),
    (4, "recovery", "ICU", (25.0, 5.0), (6.0, 6.0), 1, "icu", 10),
    (5, "hub", "Hub Floor 1", (35.0, 5.0), (3.0, 3.0), 1, None, 0),
    (6, "recovery", "Maternity Ward", (5.0, 5.0), (8.0, 6.0), 2, "maternity", 15),
    (7, "recovery", "Theatre", (15.0, 5.0), (6.0, 6.0), 2, "theatre", 8),
    (8, "hub", "Hub Floor 2", (25.0, 5.0), (3.0, 3.0), 2, None, 0),
]

# (edge_id, from, to, mode, floor_delta, bidirectional, robot_restricted, corridor_width,
#  distance_m, equipment_base_rate, emergency_rate_per_hour)
EDGES = [
    ("E1", 0, 1, None, 0, True, False, 2.4, 12.0, {"pallet_jack": 4.0, "linen_cart": 2.0}, 0.001),
    ("E2", 1, 5, "lift", 1, True, False, 2.0, 18.0, {}, 0.0),
    ("E3", 0, 5, "service_lift", 1, True, False, 1.8, 20.0, {"pallet_jack": 2.0}, 0.0),
    ("E4", 5, 2, None, 0, True, False, 1.9, 10.0, {"meal_trolley": 0.5}, 0.01),
    ("E5", 2, 3, None, 0, False, False, 1.9, 9.0, {"meal_trolley": 0.5}, 0.01),
    ("E6", 3, 4, None, 0, True, False, 1.9, 8.0, {"drug_trolley": 3.0}, 0.03),
    ("E7", 4, 5, None, 0, True, False, 1.9, 9.0, {"drug_trolley": 3.0}, 0.03),
    ("E8", 5, 8, "lift", 1, True, False, 2.0, 18.0, {}, 0.0),
    ("E9", 4, 8, "service_lift", 1, True, False, 1.8, 20.0, {}, 0.0),
    ("E10", 8, 6, None, 0, True, False, 1.9, 10.0, {"meal_trolley": 0.4, "wheelchair": 1.0}, 0.02),
    ("E11", 8, 7, None, 0, True, True, 1.9, 8.0, {}, 0.0),
    ("E12", 6, 7, None, 0, True, False, 1.9, 9.0, {}, 0.005),
]

# department_tag -> {category: SKU count}
DEPARTMENT_CATEGORIES = {
    "general_ward": {"general_supplies": 6, "wound_care": 4, "ppe": 4},
    "icu": {"ppe": 8, "iv_therapy": 6},
    "maternity": {"maternity_consumables": 6, "general_supplies": 4},
    "theatre": {"general_supplies": 2, "wound_care": 2, "ppe": 2},
}


def build_config() -> dict:
    item_database: dict = {}
    locations: list = []
    shelves: list = []
    nodes_json: list = []

    for idx, node_type, name, pos, size, floor, dept_tag, served_beds in NODES:
        location_ids: list[str] = []
        categories_json: dict = {}

        if dept_tag and dept_tag in DEPARTMENT_CATEGORIES:
            loc_id = f"LOC_{idx}"
            locations.append(
                {
                    "location_id": loc_id,
                    "department_tag": dept_tag,
                    "storage_tier": "point_of_use",
                    "demand_context": {"served_beds": served_beds, "department_tag": dept_tag},
                    "has_storage": True,
                }
            )
            location_ids.append(loc_id)

            sku_bins: list[dict] = []
            for category, num_skus in DEPARTMENT_CATEGORIES[dept_tag].items():
                stock_total = 0.0
                max_total = 0.0
                for _ in range(num_skus):
                    sku_id = f"SKU{len(item_database) + 1:08d}"
                    item_database[sku_id] = {
                        "name": f"Synthetic {category} transport pack {sku_id}",
                        "category": category,
                        "unit": "abstract_transport_pack",
                        "consumption_model": {
                            "base_context": {"per": "10_beds", "baseline_department_tag": dept_tag},
                            "daily_distribution": {"mean": 12.0},
                            "intraday_profile": {
                                "00:00-06:00": 0.25,
                                "06:00-12:00": 0.25,
                                "12:00-18:00": 0.25,
                                "18:00-24:00": 0.25,
                            },
                        },
                    }
                    par, max_units = 8.0, 12.0
                    phase_minutes = 0 if not sku_bins else 5 + 2 * len(item_database)
                    hourly_rate = 12.0 * served_beds / 10 / 24
                    reorder = max(0.2, 3.0 - hourly_rate * phase_minutes / 60)
                    sku_bins.append(
                        {
                            "sku_id": sku_id,
                            "par_level_units": par,
                            "reorder_point_units": reorder,
                            "max_units": max_units,
                            "area_sku_multiplier": 1.0,
                        }
                    )
                    stock_total += 3.0
                    max_total += max_units
                categories_json[category] = {
                    "stock_level": stock_total,
                    "max_stock": max_total,
                    "num_distinct_skus": num_skus,
                }

            if sku_bins:
                shelves.append({"location_id": loc_id, "sku_bins": sku_bins})

        nodes_json.append(
            {
                "id": idx,
                "type": node_type,
                "name": name,
                "pos": list(pos),
                "size": list(size),
                "floor": floor,
                "inventory": {"categories": categories_json},
                "operational_locations": {"location_ids": location_ids, "shelf_ids": []},
            }
        )

    store = nodes_json[0]
    store["operational_locations"] = {"location_ids": ["LOC_0"], "shelf_ids": ["SH_0"]}
    locations.append(
        {
            "location_id": "LOC_0",
            "department_tag": "Stores",
            "storage_tier": "central_store",
            "has_storage": True,
        }
    )
    store_bins = []
    for sku_id, item in item_database.items():
        category = store["inventory"]["categories"].setdefault(
            item["category"], {"stock_level": 0, "max_stock": 0, "num_distinct_skus": 0}
        )
        category["stock_level"] += 200
        category["max_stock"] += 240
        category["num_distinct_skus"] += 1
        store_bins.append(
            {
                "sku_id": sku_id,
                "par_level_units": 200,
                "reorder_point_units": 50,
                "max_units": 240,
                "area_sku_multiplier": 1.0,
            }
        )
    shelves.append({"shelf_id": "SH_0", "location_id": "LOC_0", "sku_bins": store_bins})

    edges_json = []
    edge_pairs = []
    for (
        edge_id,
        frm,
        to,
        mode,
        floor_delta,
        bidi,
        restricted,
        width,
        dist,
        equip_rate,
        emer_rate,
    ) in EDGES:
        edge_pairs.append([frm, to])
        detail = {
            "edge_id": edge_id,
            "from": frm,
            "to": to,
            "distance_m": dist,
            "corridor_width": width,
            "bidirectional": bidi,
            "robot_restricted": restricted,
            "floor_delta": floor_delta,
            "equipment_base_rate": equip_rate,
            "emergency_rate_per_hour": emer_rate,
            "constraints": "",
        }
        if mode is not None:
            detail["mode"] = mode
        if mode in ("lift", "elevator", "service_lift"):
            detail["travel_time_model"] = (
                "lift_wait_min~LogNormal(mu=1.6,sigma=0.5); ride_s=25*floor_delta+15"
            )
        edges_json.append(detail)

    department_category_multipliers = {
        dept: {cat: 1.0 for cat in cats} for dept, cats in DEPARTMENT_CATEGORIES.items() if cats
    }
    for cats in department_category_multipliers.values():
        cats["*"] = 1.0

    return {
        "name": "Small Demo Hospital",
        "metadata": {
            "version": "3.0-small-demo",
            "num_robots": 3,
            "robot_max_capacity": 12,
            "robot_initial_nodes": [1, 5, 8],
            "synthetic_assumptions": {
                "scope": "Synthetic geometry, consumables, stock and demand; no measured hospital data.",
                "units": "Abstract transport packs occupying one robot capacity unit, not individual clinical items.",
                "demand": "12 packs per SKU per 10 demand-equivalent beds per day; uniform intraday weights; consumption_scale=1.",
                "beds": "Positive clinical served_beds are synthetic demand equivalents; theatre uses eight equivalents.",
                "inventory": "Each clinical SKU starts at 3, par 8, maximum 12. First SKU per clinical node starts at reorder; others cross at 5+2*SKU ordinal minutes, floored reorder 0.2.",
                "transport": "Par <= 8 and max <= 12 bound generated replenishment quantities within capacity 12. Central stores carry every clinical SKU at 200 packs.",
                "traffic": "Original topology, lift timings and traffic overrides retained; omitted equipment categories inherit runtime defaults.",
            },
            "demand_profiles": {"department_category_multipliers": department_category_multipliers},
        },
        "nodes": nodes_json,
        "edges": edge_pairs,
        "edges_detailed": edges_json,
        "item_database": item_database,
        "locations": locations,
        "shelves": shelves,
    }


def main() -> None:
    config = build_config()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(config, indent=2))
    print(f"Wrote {OUT_PATH} ({len(config['nodes'])} nodes, {len(config['edges_detailed'])} edges)")


if __name__ == "__main__":
    main()
