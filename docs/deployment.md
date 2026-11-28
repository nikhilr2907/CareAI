# Deployment

A trained policy can run in two places. In the simulator, it drives simulated robots with a live view. On real robots, it sends routes through a ROS bridge and reads back telemetry. The policy is the same in both cases. Only the source of robot motion changes.

```mermaid
flowchart LR
    POL[GAPO policy] --> ENV[Environment]
    ENV --> SIM[Robot simulator]
    ENV --> REAL[Robot backend]
    REAL <-->|WebSocket| BRIDGE[ROS bridge on the robot]
    BRIDGE --> NAV[Nav2 navigation]
```

## In the simulator

```bash
python run_deployment.py --config configs/small_demo_hospital.json --use-trained --checkpoint <path to .pth>
```

| Option | Meaning |
| --- | --- |
| `--use-trained` | Use the policy in `--checkpoint`. Without it, a heuristic assigns tasks |
| `--time-scale` | Simulated seconds per real second |
| `--max-runtime` | Stop after this many seconds |
| `--headless` | Run without the Pygame window |
| `--twin` | Publish state to the browser 3D view, served on `--twin-port` plus one |

## On real robots

```bash
python run_real_deployment.py --config <hospital config> --use-trained --checkpoint <path to .pth> --bridge-url ws://<robot address>:8765
```

`GAPOTaskAssignmentEnvReal` in `src/environment/gapo_env_real.py` replaces the simulated parts of the environment with real ones and keeps everything else.

| Part | Simulation | Real robots |
| --- | --- | --- |
| Stock levels | Fall by the demand model | Read from the bridge's inventory feed |
| Robot motion | `RobotSimulator` | Telemetry from the robot |
| Task completion | Arrival at the drop node | Completion events from the bridge |
| Routes | Followed by the simulator | Sent to the robot as waypoints |
| Charging decisions | Simulated battery | Reported battery level |

The bridge address can also come from the `ROS_BRIDGE_URL` environment variable. `run_training_real.py` trains while connected to real robots in the same way.

## The robot backend

`RobotBackend` in `src/deployment/robot_backend.py` is the interface between the environment and wherever robots actually move. It provides telemetry, sends route commands and reports finished and failed tasks. `ROSBridgeRobotBackend` implements it over the ROS bridge. It reconnects with increasing delays if the connection drops.

Start the backend and wait for telemetry from every robot before resetting the environment. A missing reading raises `TelemetryUnavailableError`.

## The ROS bridge

The bridge is a ROS 2 node that runs on the robot's computer. It is the only part of the system that speaks ROS. It reads odometry, inventory and battery topics, drives Nav2's `navigate_through_poses` action and exposes all of this on a WebSocket at `ws://<host>:8765/ws`. The bridge package itself is not in this repository.

```mermaid
sequenceDiagram
    participant Env as Environment
    participant Bridge as ROS bridge
    participant Nav2
    Env->>Bridge: task_command with waypoints
    Bridge->>Nav2: navigation goal
    Nav2-->>Bridge: progress and result
    Bridge-->>Env: task_status completed or failed
```

Messages are JSON with a `message_type` field.

| Message | Direction | Content |
| --- | --- | --- |
| `system_state` | From the robot | Robot position, speed, battery and load, plus inventory at every location |
| `robot_state` | From the robot | Robot position, speed, battery and load |
| `task_status` | From the robot | Progress of the current task: in progress, completed, failed or cancelled |
| `emergency_stop` | From the robot | CareRobotics shuts down immediately when this is active |
| `task_command` | To the robot | A task id, robot id and list of waypoints |
| `task_cancel` | To the robot | Cancel the given task |

`RobotBridgeWebSocketClient` holds the connection and `RobotBridgeTaskDispatcher` turns a planned route of node ids into waypoints. Both are in `src/deployment/`.

## Current limits

- All robots share one bridge address, and the bridge runs one navigation goal at a time. Use one robot until each has its own endpoint.
- Real traversals are not recorded, so the learned travel costs do not improve from real journeys.
- Telemetry noise, battery and speed constants in the simulator are estimates that have not been calibrated on hardware.
- Shutting down on an emergency stop does not itself stop the robot's motors.
