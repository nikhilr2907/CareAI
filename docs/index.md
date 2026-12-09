# Overview

CareRobotics decides which robot restocks which ward. Wards use supplies over the day. When a shelf runs low, a restocking task appears. A fleet of robots must pick items up from storage and deliver them before the shelf runs out.

Choosing well is hard. Robots differ in where they are, how much they carry, how much battery they have and how much work they already hold. Corridors get congested and lifts make robots wait. A learned policy weighs all of this and assigns each task to the robot most likely to serve it well.

## The main parts

```mermaid
flowchart LR
    CFG[Hospital config] --> GRAPH[Hospital graph]
    GRAPH --> ENV[Environment]
    ENV -->|observation| POL[GAPO policy]
    POL -->|robot choice| ENV
    ENV -->|reward| PPO[PPO trainer]
    PPO -->|updated weights| POL
```

- **Hospital config.** A JSON file describing locations, corridors, stock and demand. See [Configs](configs.md).
- **Hospital graph.** The config turned into nodes, which are locations, and edges, which are corridors and lifts. See [Simulator](simulator.md).
- **Environment.** `GAPOTaskAssignmentEnv` in `src/environment/gapo_env.py`. It moves time forward, uses up stock, creates tasks, moves robots and scores what happened.
- **GAPO policy.** A graph neural network with attention, in `src/multi_agent_ppo/`. It reads the environment's observation and scores every robot for the current task. See [Policy and training](policy-and-training.md).
- **Training Module.** `run_training.py` collects decisions and their outcomes, then improves the policy with proximal policy optimisation.

## One decision, step by step

```mermaid
sequenceDiagram
    participant Env as Environment
    participant Pol as Policy
    Env->>Env: shelf falls below its reorder point, task created
    Env->>Pol: observation of tasks, robots and the hospital
    Pol->>Env: chosen robot
    Env->>Env: robot plans a route, picks up, delivers
    Env->>Env: reward when the delivery lands
```

Time moves in steps of 10 simulated seconds. In each step the environment offers pending tasks to the policy one at a time, then advances the clock.

## Simulation and real robots

The same environment interface serves both. In simulation, robot motion comes from `RobotSimulator`. On real robots, `GAPOTaskAssignmentEnvReal` reads telemetry and sends routes through a ROS bridge instead. The policy cannot tell which one it is driving. See [Deployment](deployment.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/environment/` | Environment, hospital graph, robot simulator and task generation |
| `src/multi_agent_ppo/` | Policy network, PPO and the learned edge cost model |
| `src/reliability/` | Telemetry noise, equipment traffic and emergency events |
| `src/deployment/` | Robot backends and the ROS bridge client |
| `src/utils/` | Training helpers, evaluation metrics and loggers |
| `src/analytics/` | Run analytics collection |
| `scripts/` | Experiments, demos and config generators |
| `run_training.py` | Train in simulation |
| `run_deployment.py` | Run a policy in the simulator with a live view |
| `run_real_deployment.py` | Run a policy on real robots |
| `run_training_real.py` | Train while connected to real robots |
