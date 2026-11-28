<p align="center"><img src="assets/logo.png" alt="CareRobotics logo" width="120"></p>

# CareRobotics

CareRobotics simulates supply robots and trains GAPO, a reinforcement learning policy that assigns pending tasks to robots. Stock consumption creates replenishment requests. Robots collect supplies and deliver them along a graph. The policy also ranks tasks, and a separate task creation actor can request proactive replenishment.

The `main` branch models a hospital. The `pilot_trial` branch, in `../pilot_trial`, models the ILC pilot site. Their config loaders, graph features and demand models reflect those layouts.

## Run

Use Python 3.13 and install the dependencies in an activated environment:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Run a short simulation on this branch:

```bash
python run_training.py --config configs/small_demo_hospital.json \
    --iterations 2 --rollout-steps 256 --seed 17 \
    --stochastic-tasks-per-hour 0 --eval-interval 0
```

The ILC worktree uses `configs/ilc_pilot_v1_care_robotics.json`.

New models use Fourier input features. Pass `--input-encoding standard` to use the same typed observations without Fourier expansion. Checkpoints store the encoding and the `typed-v1` input schema. Deployment restores the saved encoding. Earlier checkpoints require retraining, and a checkpoint must match its layout and model dimensions.

Run a saved policy in simulation:

```bash
python run_deployment.py --config configs/small_demo_hospital.json \
    --use-trained --checkpoint PATH_TO_CHECKPOINT --headless --max-runtime 60
```

Training writes checkpoints, logs and plots under `outputs/`. Use `--help` for runner options.

## Check changes

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pre_commit run --all-files
```

Verify behaviour with smoke runs. There is no maintained test suite. Mirror shared changes to both branches and run `python tools/branch_audit.py main pilot_trial`. Follow [AGENTS.md](AGENTS.md) for review, commit and deletion rules.

See [getting started](docs/getting-started.md), [the environment contract](docs/core-interface.md), [policy and training](docs/policy-and-training.md) and [the ROS bridge](docs/ros-bridge.md). The [development guide](docs/development.md) describes checks and documentation builds.
