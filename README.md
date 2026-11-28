<p align="center"><img src="assets/logo.png" alt="CareRobotics logo" width="120"></p>

# CareRobotics

CareRobotics builds robots that restock hospital wards. This repository holds the software that decides which robot does which job.

A simulated hospital produces restocking tasks as wards use up supplies. A learned policy, GAPO, picks a robot for each task. The policy is trained with reinforcement learning in simulation and can then drive real robots through a ROS bridge.

```mermaid
flowchart LR
    H[Hospital simulator] -->|tasks and robot state| P[GAPO policy]
    P -->|which robot gets the task| H
    H -->|reward| T[PPO trainer]
    T -->|better policy| P
```

## Quick start

```bash
pip install -r requirements.txt
python run_training.py --config configs/small_demo_hospital.json --iterations 50
python run_deployment.py --config configs/small_demo_hospital.json --use-trained --checkpoint <path to .pth>
```

Hospital configs are kept outside version control. Place them in `configs/` before running.

## Documentation

- [Overview](docs/index.md) explains how the parts fit together.
- [Getting started](docs/getting-started.md) covers installation, training and running a policy.
- [Simulator](docs/simulator.md) describes the hospital model.
- [Policy and training](docs/policy-and-training.md) explains what the policy sees and how it learns.
- [Configs](docs/configs.md) describes a hospital config.
- [Deployment](docs/deployment.md) covers running in simulation and on real robots.

Website: <https://www.thecarerobotics.com/>
