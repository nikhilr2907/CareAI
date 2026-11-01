"""Baseline fleet metadata using the existing loader's operational keys."""

import re


def build_robot_metadata(nodes: list[dict]) -> dict:
    """Return baseline fleet metadata using hub indices into nodes."""
    fleet_size = 10
    hubs = [index for index, node in enumerate(nodes) if node.get("type") == "hub"]
    if not hubs:
        raise ValueError("Robot staging requires at least one node with type='hub'")

    zones: dict[str, list[int]] = {}
    for index in hubs:
        node = nodes[index]
        zone = str(node.get("zone") or "").strip().casefold()
        if not zone:
            match = re.search(r"\bzone[\s_-]+([a-z0-9]+)\b", str(node.get("name", "")), re.I)
            zone = match.group(1).casefold() if match else ""
        zone = re.sub(r"^zone[\s_-]+", "", zone)
        zones.setdefault(zone, []).append(index)

    if "" not in zones and len(zones) == 3:
        groups = [zones[zone] for zone in sorted(zones)]
        placement = "4/3/3 across three labeled zones; hubs rotate within each zone."
    elif len(hubs) == 3:
        groups = [[index] for index in hubs]
        placement = "4/3/3 across three hubs, assumed to represent separate staging zones."
    else:
        groups = [hubs]
        placement = "Round-robin across available hubs; three-zone coverage is unverified."

    initial_nodes = []
    for robot in range(fleet_size):
        group = groups[robot % len(groups)]
        initial_nodes.append(group[(robot // len(groups)) % len(group)])

    return {
        "num_robots": fleet_size,
        "robot_max_capacity": 12,
        "robot_initial_nodes": initial_nodes,
        "robot_sources": {
            "controller_limits": {
                "url": "https://control.ros.org/jazzy/doc/ros2_controllers/diff_drive_controller/doc/userdoc.html",
                "fact": "ROS 2 diff_drive_controller exposes linear.x.max_velocity.",
                "scope": "Controller reference only; installed hardware/controller is unverified.",
            },
        },
        "robot_assumptions": {
            "fleet": "Ten identical robots are a planning baseline, not an optimized fleet size.",
            "capacity": "12 transport units per robot; real payload compatibility needs hardware validation.",
            "speed": (
                "Hard maximum 0.5 m/s, enforced by RobotSimulator.max_velocity_ms; "
                "metadata does not configure speed. Real robot controllers must enforce the same limit."
            ),
            "placement": placement,
            "zone_selection": "Use zone labels or Zone A / zone_1 name tokens; indices are list positions, not IDs.",
            "fleet_overrides": "Runtime robot counts cycle robot_initial_nodes by modulo indexing.",
            "scope": "Documentary assumptions only; no battery or charging configuration is implied.",
        },
    }
