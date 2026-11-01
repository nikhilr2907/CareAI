"""Apply synthetic equipment and emergency traffic to generated hospital edges."""

TRAFFIC_METADATA = {
    "evidence": {
        "source_urls": [
            "https://www.england.nhs.uk/publication/"
            "designing-stairways-lifts-and-corridors-in-healthcare-buildings-hbn-00-04/"
        ],
        "scope": "HBN 00-04 provides general circulation and lift design guidance.",
        "limitations": "No measured Royal London widths or event rates established here.",
    },
    "synthetic_assumptions": {
        "widths": "Profile widths are assumptions, not measured or section-derived dimensions.",
        "equipment_rates": "Arrivals/hour/edge before manager time multipliers; totals scale with topology.",
        "emergency_rate_per_hour": 0.5,
        "nominal_emergency_events_per_8_hours": 4.0,
        "nominal_emergency_events_per_day": 12.0,
        "emergency_limitations": "Assumed hazard, not observed; active-edge suppression reduces totals; lift-only total is zero.",
        "clearance": "Widths allow for random passing beds; equipment may still cause slowdowns.",
    },
    "simulator_limitations": {
        "clock": "Episodes start at midnight; config metadata cannot shift the clock.",
        "time_profiles": "Initially meals/linen are 0.1x and cleaning about 1.82x; eight hours covers overnight and morning rounds.",
        "people_count": "Metadata is not loaded into GraphEdge or dynamically simulated.",
    },
    "integration": "Call after topology; from/to are node indices; serialize edges as edges_detailed and copy this metadata into config metadata.",
}


HOSPITAL_EMERGENCY_RATE_PER_HOUR = 0.5

EQUIPMENT_CATEGORIES = (
    "drug_trolley",
    "wheelchair",
    "cleaning_cart",
    "linen_cart",
    "meal_trolley",
    "imaging_unit",
    "pallet_jack",
    "bariatric_bed",
)

# Same category order as above; cautious synthetic rates, not daily averages.
_PROFILES = {
    "general": (2.6, (0.12, 0.12, 0.03, 0.03, 0.02, 0.005, 0.0, 0.002), 1.0),
    "ward": (2.8, (0.25, 0.20, 0.04, 0.08, 0.05, 0.01, 0.0, 0.004), 2.0),
    "acute": (3.0, (0.30, 0.20, 0.04, 0.05, 0.01, 0.04, 0.0, 0.005), 4.0),
    "imaging": (2.8, (0.10, 0.30, 0.03, 0.02, 0.0, 0.04, 0.0, 0.003), 2.0),
    "service": (3.0, (0.05, 0.02, 0.05, 0.12, 0.08, 0.0, 0.08, 0.0), 0.2),
    "public": (2.8, (0.02, 0.25, 0.04, 0.01, 0.0, 0.0, 0.0, 0.0), 0.5),
}


def _description(record: dict) -> str:
    metadata = record.get("metadata") or {}
    fields = ("name", "type", "department_tag", "department", "routing_role", "mode")
    return (
        " ".join(str(source.get(key, "")) for source in (record, metadata) for key in fields)
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def _profile(description: str) -> str:
    groups = (
        ("acute", ("icu", "critical", "emergency", "trauma", "theatre", "theater")),
        ("imaging", ("imaging", "radiology", "diagnostic")),
        ("service", ("storage", "stores", "logistics", "service", "loading", "kitchen", "laundry")),
        ("ward", ("ward", "maternity", "inpatient", "paediatric", "pediatric")),
        ("public", ("public", "outpatient", "reception", "entrance", "lobby")),
    )
    return next(
        (name for name, words in groups if any(word in description for word in words)), "general"
    )


def apply_edge_traffic(nodes: list[dict], edges: list[dict]) -> None:
    """Mutate only loader-supported width, equipment rates, and emergency rates."""
    weights = []
    for edge in edges:
        endpoints = (nodes[edge["from"]], nodes[edge["to"]])
        description = " ".join(_description(record) for record in (edge, *endpoints))
        width, rates, weight = _PROFILES[_profile(description)]
        if edge.get("mode") in ("lift", "elevator", "service_lift"):
            width, rates, weight = 2.6, (0.0,) * len(EQUIPMENT_CATEGORIES), 0.0
        edge["corridor_width"] = width
        edge["equipment_base_rate"] = dict(zip(EQUIPMENT_CATEGORIES, rates))
        weights.append(weight)

    total_weight = sum(weights)
    for edge, weight in zip(edges, weights):
        edge["emergency_rate_per_hour"] = (
            HOSPITAL_EMERGENCY_RATE_PER_HOUR * weight / total_weight if total_weight else 0.0
        )
