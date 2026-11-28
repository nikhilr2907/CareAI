# Environments

CareRobotics models a hospital on `main` and the ILC pilot site on `pilot_trial`. Each branch has its own config loader, graph features and demand model. Shared policy and training changes are mirrored across the two worktrees.

| | Hospital (`main`) | ILC pilot (`pilot_trial`) |
| --- | --- | --- |
| Example config | `configs/revised_hospital_config_v3.json` | `configs/ilc_pilot_v1_care_robotics.json` |
| Example layout | 12 nodes, 3 storage and 9 recovery wards | 3 nodes, 1 storage and 2 shelves |
| Example stock | 132 SKUs | 4 SKUs |
| Example fleet | 5 robots, capacity 12 | 1 robot, capacity 2 |
| Demand | Intraday profile, weekday, served beds and department multipliers | School periods, weekdays and node foot traffic |
| Task types | Replenishment, ad hoc, returns and emergency | Replenishment |
| Continuous task values and flags | 13 columns | 13 columns |
| Robot values and flags | 16 columns | 15 columns |
| Queue summary | 18 columns | 18 columns |
| Edge values and flags | 24 columns, including one-hot travel mode | 16 columns |

Task endpoint ids, robot route node ids and category ids are separate integer arrays. Both layouts use cyclic time-of-day and day-of-week inputs. See [Core interface](core-interface.md) for the observation contract and input encodings.

## Hospital configs

The hospital loader accepts the v3 format used by `revised_hospital_config_v3.json` and the smaller `small_demo_hospital.json`.

- `nodes` describes operational locations, served beds and departments.
- `shelves` defines per-SKU stock, par and reorder levels.
- `item_database` supplies SKU demand models.
- `metadata.demand_profiles` supplies department and category demand multipliers.

The fleet comes from `metadata.num_robots` and `metadata.robot_max_capacity`. The loader also supports older hospital formats, whose demand metadata may be less complete.

## ILC configs

The pilot loader accepts ILC configs such as `ilc_pilot_v1_care_robotics.json`. It rejects hospital configs.

- `school_schedule` defines operating days, periods and breaks.
- `sku_database` supplies daily demand and period profiles.
- Each node's `foot_traffic_weight` scales its demand.
- `metadata.num_robots` and `metadata.robot_max_capacity` define the fleet.

ILC demand can be sparse. A short smoke run on its normal starting inventory may finish without an assignment or PPO update.

The policy, task creation actor, task scorer, learned edge costs, charging and logging are used in both layouts. Additional hospital simulation effects are described in [Reliability](reliability.md).
