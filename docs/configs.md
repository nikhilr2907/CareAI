# Configs

A config is a JSON file that describes one hospital. It sets out the locations, the routes between them, the supplies each ward holds, how fast those supplies are used and the robot fleet. Configs live in `configs/` and are kept outside version control.

```mermaid
flowchart LR
    NODES[nodes] --> GRAPH[Hospital graph]
    EDGES[edges_detailed] --> GRAPH
    SHELVES[shelves] --> STOCK[Stock per location]
    ITEMS[item_database] --> DEMAND[Demand per item]
    LOCS[locations] --> DEMAND
    META[metadata] --> FLEET[Robot fleet]
```

## Sections

| Section | Contents |
| --- | --- |
| `name` | The hospital's name |
| `metadata` | Fleet size, robot capacity, robot start locations and demand multipliers |
| `nodes` | Locations with an id, type, name, position, size and floor |
| `edges` | Pairs of connected node ids |
| `edges_detailed` | Each route's length, width, direction, floor change, restrictions and background traffic |
| `locations` | Operational locations with their department and the beds they serve |
| `shelves` | The SKU bins at each location, with par level, reorder point and maximum |
| `item_database` | Every SKU with its category and consumption model |

## Nodes

Each node has a `type`. `storage` nodes are where supplies come from and double as charging points. `hub` nodes are charging stations. Other types, such as wards and corridor junctions, can hold shelves. `pos` is in metres and `floor` places the node on a level.

## Routes

Each entry in `edges_detailed` describes one route.

| Field | Meaning |
| --- | --- |
| `from`, `to` | The node ids it joins |
| `distance_m` | Length in metres |
| `corridor_width` | Width in metres, which sets how much traffic it can hold |
| `bidirectional` | Whether robots can travel both ways |
| `robot_restricted` | Robots may not use it |
| `floor_delta` | Floors crossed, used for lifts |
| `equipment_base_rate` | Background equipment traffic per hour, such as linen carts |
| `emergency_rate_per_hour` | How often an emergency blocks the corridor |

## Stock and demand

`shelves` lists the bins at each location. A bin's stock starts at its maximum. A task is created when it falls to `reorder_point_units` and refills it to `par_level_units`.

An item's consumption model gives a mean daily demand per number of beds and an intraday profile that spreads that demand across the day. The location's served beds and department, and the multipliers in `metadata.demand_profiles`, scale it for each ward.

## The fleet

| Field | Meaning |
| --- | --- |
| `metadata.num_robots` | Number of robots, which `--num-robots` can override |
| `metadata.robot_max_capacity` | Items each robot can carry |
| `metadata.robot_initial_nodes` | Where each robot starts |

## Example configs

| Config | Size | Use |
| --- | --- | --- |
| `small_demo_hospital.json` | 9 nodes, 3 robots | Quick runs and smoke tests |
| `revised_hospital_config_v3.json` | A mid-size hospital | Does not load at present, because its storage floor is reached only by lift and robots are not allowed on lift routes |
| `royal_london_inspired_large.json` | 255 nodes, 10 robots, many floors | Large-scale experiments, slow to simulate |

## Generating configs

`scripts/generate_small_hospital_config.py` writes the small demo hospital. `scripts/generate_royal_london_config.py` builds the large hospital from the robot, SKU and traffic definitions in the `configs/royal_london_*.py` modules, which must be present locally.

## Validation

The loader checks that every location robots must reach is connected by routes robots can use. A config that leaves a location unreachable is rejected when it loads.
