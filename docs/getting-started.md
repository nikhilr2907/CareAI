# Getting started

This page takes you from a fresh checkout to a trained policy running in the simulator.

## Install

CareRobotics needs Python 3.13, PyTorch and PyTorch Geometric.

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
pre-commit install
```

The second line installs Ruff, mypy and pre-commit, which every commit must pass.

## Add a config

Hospital configs are not stored in the repository. Copy them into `configs/`. The small demo hospital, `configs/small_demo_hospital.json`, is the quickest to run. See [Configs](configs.md) for what a config contains and how to generate one.

## Train

```bash
python run_training.py --config configs/small_demo_hospital.json --iterations 200 --seed 17
```

Each iteration runs the simulator for a number of steps, collects the policy's decisions and their rewards, then updates the policy. Results go to `outputs/<run name>/`, including checkpoints, logs and analytics.

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--iterations` | 10000 | Number of collect and update cycles |
| `--rollout-steps` | 1000 | Simulator steps per iteration, each 10 simulated seconds |
| `--lr` | 0.0003 | Learning rate |
| `--hidden-dim` | 64 | Width of the policy network |
| `--input-encoding` | `fourier` | `fourier` or `standard`, see [Policy and training](policy-and-training.md) |
| `--warmup-iters` | 50 | Early iterations that mix in a nearest robot heuristic |
| `--stochastic-tasks-per-hour` | 2.0 | Rate of random ad hoc tasks on top of restocking |
| `--eval-interval` | 200 | Iterations between evaluation runs, 0 to disable |
| `--checkpoint` | none | Start from a saved policy |
| `--seed` | none | Random seed |
| `--device` | `auto` | `cpu`, `cuda` or `auto` |

Run `python run_training.py --help` for the full list.

## Watch a policy

```bash
python run_deployment.py --config configs/small_demo_hospital.json --use-trained --checkpoint outputs/<run>/checkpoints/<file>.pth
```

This runs the simulator in real time with a Pygame view of the hospital and the robots. Add `--headless` to run without the window, or `--time-scale 10` to run ten times faster. Without `--use-trained`, robots are assigned by a simple heuristic, which is useful as a comparison.

## Run experiments

`scripts/run_experiment.py` trains and evaluates one setting with fixed seeds. `scripts/run_experiments.sh` runs a batch of them and `scripts/summarize_experiments.py` collects the results into a table. `scripts/run_demo.py` records a demo run of a trained policy or of the heuristic baseline.

## Check your changes

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
```

There is no test suite. After a change, run a short training to confirm nothing breaks:

```bash
python run_training.py --config configs/small_demo_hospital.json --iterations 2 --rollout-steps 256 --stochastic-tasks-per-hour 0 --eval-interval 0
```

Coding and documentation rules are in `AGENTS.md`.
