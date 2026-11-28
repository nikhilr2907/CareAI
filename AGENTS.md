# Agent Guidelines

These rules apply to every person and agent working in this repository.

## Project

CareRobotics simulates hospital supply robots and trains a GAPO reinforcement learning policy that decides which robot serves each task.

Two branches share all code except the layout layer.

- `main` models the hospital.
- `pilot_trial` models the ILC pilot site and lives in the worktree at `../pilot_trial`, next to this repository.

## Round 1 Scope

Round 1 produces a clean, correct and documented codebase.

- Fix bugs in the simulator, environment and training loop.
- Remove dead code, stale scripts, stale docs and old notes.
- Remove the debiasing loss and domain randomisation.
- Keep the task creation actor and the task ranking scorer for now.
- Do not redesign the reward, the decision process or the action head. That is round 2.

## Working Rules

- Make one logical change per commit with a conventional prefix such as `fix:`, `refactor:` or `docs:`.
- State in each commit message what was wrong, the evidence and any change in behaviour.
- Apply every change to both branches in the same sitting and check them with `tools/branch_audit.py`.
- Confirm a bug in the code, with a file and line reference, before fixing it.
- After a change, pre-commit must pass and a short smoke run on `configs/small_demo_hospital.json` must complete.
- There is no test suite by design. Verify with smoke runs.
- Do not write tests or new Markdown documents unless the user asks for them.
- Flag any change to results, features, checkpoint format or config schema in the commit message.
- Commit only when the user asks.
- Never attribute work to Claude or any AI tool. No co-author lines, trailers or generated-by notes in commits, pull requests or files.

## Deletion Policy

- Agents propose deletions and never delete on their own.
- Every proposed deletion lists the path and a one line reason, and the user approves the list.
- Untracked files are zipped to a backup outside the repository before deletion, because git cannot restore them.
- `tools/branch_audit.py`, `configs/` and the `../pilot_trial` worktree are protected.
- `notes/audit_2026-11/` is kept for reference only. Re-verify anything taken from it against the current code.

## Code Standards

### Style and tooling

- Follow PEP 8 strictly.
- `ruff format`, `ruff check` and `mypy` must pass with no errors.
- Line length is 100 characters.

### Typing

- Annotate every function, method, argument and return value.
- Do not use `Any`, explicitly or implicitly.
- Do not use untyped containers such as bare `dict` or `list[dict]`. Use dataclasses, `TypedDict` or precise generics.
- Do not use `# type: ignore` unless it names the error code and gives a reason.

### Docstrings and comments

- Do not write module docstrings.
- Class and function docstrings are a single line that says what the code does.
- Comments are a single line and explain why, not what.
- Do not write multi line comments, comment blocks or commented out code.

### Design

- Write object oriented code. Each class has one clear responsibility.
- Use dataclasses for plain data and classes for behaviour.
- Avoid global mutable state.
- Prefer composition to deep inheritance.
- Keep it simple. Add an abstraction only when it removes real duplication or complexity.
- Use descriptive names, early returns and named constants instead of magic numbers.
- Fail loudly. No bare `except`, no silent fallbacks and no hidden default values that mask bugs.
- Validate data at system boundaries such as config loading and robot telemetry.
- Log with the module logger, never with `print`.
- Remove unused imports, parameters, flags and branches rather than leaving them in place.

### Tooling targets

The current tooling is looser than these standards. Tighten it module by module.

- Extend `ruff` rules to `E`, `W`, `F`, `I`, `N`, `UP`, `B`, `SIM`, `ANN` (including `ANN401`, which bans `Any`) and `RUF`.
- Move `mypy` to `strict = true` with `disallow_any_explicit = true`.
- A module joins the strict list once it is clean, and never leaves it.

## Documentation Style

- Use British English.
- Do not use em dashes or semicolons.
- Explain the idea first, at a high level, in short and plain sentences. Add detail only after the concept is clear.
- Use simple schematic diagrams, in Mermaid or plain text, with one idea per diagram.
- Docs describe the code as it is now. Delete or rewrite anything that describes removed or unimplemented features.
- Update the relevant doc in the same commit as the behaviour change.
