# Reliability

Simulation includes sensor and movement imperfections so the policy sees more than ideal robot state. These effects are distinct from the config's stock consumption and the congestion caused by other traffic.

```mermaid
flowchart LR
    SIM[Robot motion] --> NOISE[Telemetry effects]
    NOISE --> OBS[Policy observation]
```

## Telemetry

`TelemetryEffectsManager`, in `src/reliability/telemetry_effects.py`, perturbs reported position, heading and velocity. On the hospital branch, each robot has drift rates and a smaller accumulated random component. Arrival at a known node resynchronises drift and restores position confidence. While travelling, confidence decays with time since the last landmark.

Reported velocity can drop to zero or receive measurement noise. The manager clips coordinates to graph bounds and clears out-of-range node and edge indices. These changes affect observations. Movement faults in the simulator affect actual progress.

The ILC branch uses a simpler telemetry model with drift scaled by elapsed time and no position-confidence feature. Its robot observation therefore has one fewer column.

## Hospital simulation effects

`RobotSimulator` can temporarily stick or slip. Congestion and headway constraints also limit motion. The environment can route a low-battery robot to charge and schedule manual rescue after its battery is exhausted.

`EquipmentTrafficManager` models equipment entering and leaving corridors. `EmergencyEventManager` creates temporary emergency traffic. Their event streams can be seeded independently for evaluation.

The hospital experiment runner provides `--telemetry-noise disabled` and `--movement-failures disabled` for controlled comparisons. Normal training and simulated deployment enable these effects by default.

## Real robots

`GAPOTaskAssignmentEnvReal` reads telemetry from the robot backend rather than applying simulated telemetry noise or motion. It receives task completion and failure events through the ROS bridge.

Real traversal recording is currently unimplemented. The noise model and simulator battery constants are assumptions that still need hardware calibration. See [ROS bridge](ros-bridge.md) for the connection and message contract.
