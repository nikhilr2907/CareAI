<p align="center"><img src="assets/logo.png" alt="CareRobotics logo" width="120"></p>

# CareRobotics

CareRobotics builds logistics robots for hospitals. This repository holds the the code for the orchestration system.


```mermaid
flowchart LR
    H[Hospital simulator] -->|tasks and robot state| P[GAPO policy]
    P -->|which robot gets the task| H
    H -->|reward| T[PPO trainer]
    T -->|better policy| P
```


## Documentation

- [Overview](docs/index.md) explains how the parts fit together.
- [Getting started](docs/getting-started.md) covers installation, training and running a policy.
- [Simulator](docs/simulator.md) describes the hospital model.
- [Policy and training](docs/policy-and-training.md) explains what the policy sees and how it learns.
- [Configs](docs/configs.md) describes a hospital config.
- [Deployment](docs/deployment.md) covers running in simulation and on real robots.

Website: <https://www.thecarerobotics.com/>
