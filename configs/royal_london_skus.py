"""Synthetic transport-pack demand; no actual NHS purchasing or patient records."""

from math import ceil

CATEGORIES = {
    "ppe": (
        "Nitrile gloves small",
        "Nitrile gloves medium",
        "Nitrile gloves large",
        "Disposable aprons",
        "Procedure masks",
        "Eye protection",
        "Isolation gowns",
        "Sterile gloves",
    ),
    "iv_therapy": (
        "Peripheral cannulas",
        "IV giving sets",
        "Extension lines",
        "Needle-free connectors",
        "Saline flush packs",
        "Syringe packs",
        "Drawing-up needles",
        "Cannula dressings",
    ),
    "wound_care": (
        "Gauze swabs",
        "Foam dressings",
        "Film dressings",
        "Adhesive dressings",
        "Bandage rolls",
        "Dressing packs",
        "Medical tape",
        "Absorbent pads",
    ),
    "monitoring": (
        "ECG electrodes",
        "Probe covers",
        "Temperature covers",
        "Disposable cuffs",
        "Glucose test strips",
        "Lancet packs",
        "ECG paper",
        "Skin preparation wipes",
    ),
    "specimen": (
        "Blood collection tubes",
        "Urine containers",
        "Specimen bags",
        "Swab kits",
        "Blood culture kits",
        "Stool containers",
        "Collection holders",
        "Specimen labels",
    ),
    "waste_sharps": (
        "Sharps containers",
        "Clinical waste bags",
        "Domestic waste bags",
        "Cytotoxic waste bags",
        "Absorbent spill packs",
        "Vomit bowls",
        "Disposable kidney dishes",
        "Disposal ties",
    ),
    "continence": (
        "Urinary catheters",
        "Drainage bags",
        "Catheter fixation straps",
        "Continence pads",
        "Bed protection pads",
        "Washing wipes",
        "Catheter insertion packs",
        "Urine measuring jugs",
    ),
    "airway_oxygen": (
        "Nasal cannulas",
        "Oxygen masks",
        "Oxygen tubing",
        "Nebuliser kits",
        "Suction catheters",
        "Suction liners",
        "Humidifier chambers",
        "Airway filters",
    ),
}

_CATEGORY_DAILY = (2.4, 1.6, 1.2, 0.8, 0.8, 1.0, 1.0, 0.8)
_SKU_SHARES = (0.23, 0.19, 0.16, 0.13, 0.10, 0.08, 0.06, 0.05)
_DEPARTMENT_FACTORS = {
    "general": {},
    "general_med": {},
    "medical_high": {"iv_therapy": 1.3, "monitoring": 1.25},
    "surgical": {"wound_care": 1.5, "iv_therapy": 1.2},
    "icu_hdu": {"airway_oxygen": 1.9, "monitoring": 1.7, "iv_therapy": 1.5, "ppe": 1.3},
    "respiratory": {"airway_oxygen": 1.6, "ppe": 1.2},
    "emergency_obs": {"iv_therapy": 1.3, "monitoring": 1.3, "specimen": 1.2},
    "neuro": {"monitoring": 1.2, "continence": 1.2},
    "oncology": {"iv_therapy": 1.4, "specimen": 1.3, "ppe": 1.2},
    "paediatric": {"monitoring": 1.2, "airway_oxygen": 1.2},
    "paediatrics": {"monitoring": 1.2, "airway_oxygen": 1.2},
    "maternity": {"wound_care": 1.3, "continence": 1.3},
    "renal": {"iv_therapy": 1.2, "monitoring": 1.1, "specimen": 1.15},
    "neonatal": {"monitoring": 1.25, "airway_oxygen": 1.2, "ppe": 1.1},
    "infection": {"ppe": 1.25, "specimen": 1.2, "waste_sharps": 1.15},
    "elderly": {"continence": 1.25, "wound_care": 1.1, "monitoring": 1.1},
    "trauma": {"wound_care": 1.25, "iv_therapy": 1.2, "monitoring": 1.15},
    "vascular": {"wound_care": 1.25, "iv_therapy": 1.1, "monitoring": 1.1},
    "orthopaedics": {"wound_care": 1.25, "continence": 1.1},
    "gynaecology": {"wound_care": 1.2, "iv_therapy": 1.1, "specimen": 1.1},
    "rehabilitation": {"continence": 1.2, "iv_therapy": 0.8, "airway_oxygen": 0.8},
    "imaging": {"iv_therapy": 1.1, "continence": 0.8, "wound_care": 0.8},
    "outpatients": {"iv_therapy": 0.8, "continence": 0.8, "airway_oxygen": 0.8},
    "diagnostics": {"specimen": 1.2, "monitoring": 1.1, "continence": 0.8},
}


def _initial_category_fill(
    bins: list[dict], daily_rates: list[float], ordinal: int, category_index: int
) -> float:
    """Stagger the earliest SKU reorder using a synthetic midnight stock age."""
    if ordinal % 6 == 0 and category_index == 0:
        fraction = -0.0001
    else:
        hours = 0.25 + ((ordinal * 37 + category_index * 23) % 193) / 192 * 23.75
        fraction = sum(
            max(0, min(6, hours - start)) / 6 * weight
            for start, weight in zip((0, 6, 12, 18), (0.12, 0.32, 0.34, 0.22))
        )
    return max(
        (entry["reorder_point_units"] + daily * fraction) / entry["par_level_units"]
        for entry, daily in zip(bins, daily_rates)
    )


def build_sku_model(nodes: list[dict]) -> dict:
    """Mutate clinical/store inventories and return v3 sections with separate metadata."""
    clinical = [node for node in nodes if node["type"] in ("ward", "recovery")]
    stores = [node for node in nodes if node["type"] == "storage"]
    if clinical and not stores:
        raise ValueError("Clinical demand requires at least one storage node")
    multipliers = {
        tag: {category: factors.get(category, 1.0) for category in CATEGORIES}
        for tag, factors in _DEPARTMENT_FACTORS.items()
    }
    database = {}
    for (category, names), daily in zip(CATEGORIES.items(), _CATEGORY_DAILY):
        for index, (name, share) in enumerate(zip(names, _SKU_SHARES)):
            sku_id = f"RL_{category.upper()}_{index + 1:02d}"
            database[sku_id] = {
                "name": name,
                "category": category,
                "unit": "abstract_transport_pack",
                "transport_units_per_pack": 1,
                "consumption_model": {
                    "base_context": {"baseline_department_tag": "general", "served_beds": 10},
                    "daily_distribution": {"mean": round(daily * share, 6)},
                    "intraday_profile": {
                        "00:00-06:00": 0.12,
                        "06:00-12:00": 0.32,
                        "12:00-18:00": 0.34,
                        "18:00-24:00": 0.22,
                    },
                    "weekday_multiplier": {
                        day: 1.0 for day in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
                    },
                },
            }

    daily_by_node = {}
    for node in clinical:
        tag = node.get("department_tag", "general")
        multipliers.setdefault(tag, {category: 1.0 for category in CATEGORIES})
        beds = int(node.get("served_beds", 24))
        acuity = float(node.get("acuity_multiplier", 1.0))
        if beds <= 0 or not 0 < acuity <= 5:
            raise ValueError(
                "Clinical served_beds must be positive; acuity_multiplier must be in (0, 5]"
            )
        daily_by_node[str(node["id"])] = sum(
            item["consumption_model"]["daily_distribution"]["mean"]
            * beds
            / 10
            * multipliers[tag][item["category"]]
            * acuity
            for item in database.values()
        )

    total_daily = sum(daily_by_node.values())
    locations, shelves = [], []
    for ordinal, node in enumerate(clinical + stores):
        store = node["type"] == "storage"
        tag = "Stores" if store else node.get("department_tag", "general")
        beds = 0 if store else int(node.get("served_beds", 24))
        acuity = 1.0 if store else float(node.get("acuity_multiplier", 1.0))
        location_id = f"RL_LOC_{node['id']}"
        locations.append(
            {
                "location_id": location_id,
                "node_id": node["id"],
                "department_tag": tag,
                "storage_tier": "central_store" if store else "point_of_use",
                "has_storage": True,
                "demand_context": {"served_beds": beds, "department_tag": tag},
            }
        )
        categories, shelf_ids = {}, []
        for category_index, category in enumerate(CATEGORIES):
            shelf_id = f"{location_id}_SH_{category_index + 1:02d}"
            shelf_ids.append(shelf_id)
            bins, daily_rates = [], []
            for sku_id, item in database.items():
                if item["category"] != category:
                    continue
                mean = item["consumption_model"]["daily_distribution"]["mean"]
                daily = mean * beds / 10 * multipliers.get(tag, {}).get(category, 1.0) * acuity
                daily_rates.append(daily)
                if store:
                    par = float(max(48, ceil(total_daily * mean / sum(_CATEGORY_DAILY) * 14)))
                    reorder = par * 0.3
                else:
                    reorder = round(max(0.3, daily * 0.75), 4)
                    par = round(reorder + min(8.0, max(1.5, daily * 2)), 4)
                bins.append(
                    {
                        "sku_id": sku_id,
                        "par_level_units": par,
                        "reorder_point_units": reorder,
                        "max_units": round(par * 1.25, 4),
                        "area_sku_multiplier": acuity,
                    }
                )
            fill = (
                1.0 if store else _initial_category_fill(bins, daily_rates, ordinal, category_index)
            )
            categories[category] = {
                "stock_level": sum(entry["par_level_units"] for entry in bins) * fill,
                "max_stock": sum(entry["max_units"] for entry in bins),
                "num_distinct_skus": len(bins),
            }
            shelves.append({"shelf_id": shelf_id, "location_id": location_id, "sku_bins": bins})
        node["inventory"] = {"categories": categories}
        node["operational_locations"] = {"location_ids": [location_id], "shelf_ids": shelf_ids}

    return {
        "item_database": database,
        "locations": locations,
        "shelves": shelves,
        "metadata": {
            "demand_profiles": {"department_category_multipliers": multipliers},
            "synthetic_demand": {
                "input_contract": "Clinical type ward/recovery, store type storage; department_tag defaults general, served_beds defaults 24, acuity_multiplier defaults 1. Unknown department tags use neutral category multipliers. Merge returned metadata separately.",
                "sources": [
                    {
                        "url": "https://www.supplychain.nhs.uk/categories/medical-and-surgical-consumables/",
                        "supports": "Examples of consumable families only; no demand quantities, pack sizes or Royal London stock policies.",
                    },
                    {
                        "url": "https://www.supplychain.nhs.uk/categories/rehabilitation-and-community/",
                        "supports": "Continence and urology product families only.",
                    },
                ],
                "provenance": "Synthetic scenario assumptions; not actual NHS records or measured Royal London demand.",
                "department_factor_assumption": "Category multipliers are cautious scenario assumptions, not measured specialty consumption: additional topology tags use 0.8-1.25 factors; established ICU/surgical factors remain unchanged. Paediatric and paediatrics are equivalent. General/general_med use neutral baseline; unknown tags default neutral. Bed-equivalent activity does not represent actual outpatient beds or neonatal pack sizes.",
                "unit_definition": "One abstract transport pack occupies one robot capacity unit; capacity 12 carries 12 packs, not 12 gloves. Pack contents and physical dimensions are unspecified.",
                "baseline_packs_per_10_beds_day": sum(_CATEGORY_DAILY),
                "expected_packs_per_day_by_node": daily_by_node,
                "expected_packs_per_day": total_daily,
                "calculation": "sum(SKU daily mean * served_beds/10 * department_category_multiplier * acuity_multiplier); intraday weights sum to one; consumption_scale=1",
                "initial_stock_assumption": "Synthetic midnight shift snapshot: earliest SKU per category reaches reorder at a deterministic phase between 0.25 and 24 hours; category 0 in every sixth clinical node is marginally below reorder at startup. Category stock remains proportional to SKU par as required by loader. Other SKUs cross later; phases are not measured NHS stock ages. Starting at another clock hour changes arrival timing. Stores start at par.",
                "limitations": "Bed equivalents and pack demand are assumed. All wards share the catalogue; no prescriptions, cold chain, expiries or sterile segregation. First storage supplies all tasks; store stock is not a procurement model. Fractional consumption and integer task amounts approximate pack handling.",
            },
        },
    }
