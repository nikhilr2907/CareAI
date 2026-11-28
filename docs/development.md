# Development

Read the repository's `AGENTS.md` before changing code. Shared changes go to both `main` and the `../pilot_trial` worktree. Preserve each layout's config and graph layer.

## Set up

Use Python 3.13 in the project environment:

```bash
python -m pip install -r requirements-dev.txt -r docs/requirements.txt
python -m pre_commit install
```

Hooks use the active Python environment.

## Verify a change

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pre_commit run --all-files
python -m mkdocs build --strict
```

Use `python -m ruff format .` to apply formatting. The convention hook rejects module docstrings and multiline method docstrings. Run `scripts/check_conventions.py` with changed Python paths when checking files directly.

There is no maintained test suite. Verify behaviour with a short simulation:

```bash
python run_training.py --config configs/small_demo_hospital.json \
    --iterations 2 --rollout-steps 256 --seed 17 \
    --stochastic-tasks-per-hour 0 --eval-interval 0
```

On `pilot_trial`, use `configs/ilc_pilot_v1_care_robotics.json`. Its normal inventory can produce no assignments in a short run, so check whether PPO ran before treating the smoke as a policy-update check.

## Type coverage

Mypy checks function bodies throughout `src`, `scripts` and the runners. Selected modules have stricter annotation and container checks, including the typed observation layout. Extend strict checks module by module as code is cleaned.

## Integrate the branches

Run `python tools/branch_audit.py main pilot_trial` after mirroring a change. That tool compares committed revisions, so also inspect the uncommitted diffs when work has not been committed.

Review changes and run checks on both layouts. Commit only when requested. Propose file deletions as a path and a reason, and wait for approval. Back up untracked files outside the repository before an approved deletion.
