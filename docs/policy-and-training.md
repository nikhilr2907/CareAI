# Policy and training

GAPO, short for graph attention policy optimisation, is the policy that assigns tasks. Each time a task needs a robot, it reads the state of the hospital and gives every robot a score. During training it samples a robot from those scores so it keeps exploring. During evaluation it picks the highest score.

## What the policy sees

The environment builds an observation, a dictionary of arrays, before each decision. It has four parts.

| Part | What it describes |
| --- | --- |
| Task | The task being assigned: how long it should take, how long it has waited, time to its deadline, items to carry, how soon the shelf runs out, stock levels and task type |
| Robots | Each robot: battery, speed, load, queued work, whether it is moving, available or blocked, and where it is and is heading |
| Queue | The backlog as a whole: pending and urgent tasks, oldest wait, fleet load, time of day and day of week |
| Hospital | Every location and corridor: stock, demand, congestion, width, length, lifts and traffic |

The column order of every array is defined in `src/environment/state_layout.py`.

## How the inputs are encoded

Raw values come in very different units, such as seconds, metres, ratios and yes or no flags. They are prepared in three ways before the network uses them.

```mermaid
flowchart LR
    RAW[Raw observation] --> IDS[Identifiers become embeddings]
    RAW --> NORM[Numbers are normalised]
    NORM --> FOURIER[Fourier features magnify small differences]
    IDS --> NET[Policy network]
    FOURIER --> NET
```

- **Identifiers become embeddings.** A location number or category number means nothing as a quantity. Instead, the policy looks up what it has learned about that location from the graph network, and keeps a learned vector for each category. Missing values get their own learned vector.
- **Numbers are normalised.** Each number is compressed with a signed logarithm, then standardised using running statistics, so no single feature dominates. Extreme values are compressed smoothly rather than cut off, so a task due in 2 minutes still looks different from one due in 5. Infinite values, such as a shelf that never runs out, are capped and paired with a flag. Each feature's spread has a floor, so a value that has never changed does not explode when it first does.
- **Fourier features magnify small differences.** Each normalised number is also passed through sine and cosine waves at five frequencies. Fast waves turn small changes into large ones, so the network can tell 30 minutes of slack from 33.
- **Encoded values pass through unchanged.** Flags, one-hot values and sine and cosine pairs, such as time of day, are already on a good scale. They skip both normalisation and the Fourier features. For locations and corridors, the expanded features are projected back to their original width so the graph network stays the same size.

`--input-encoding fourier` is the default. `--input-encoding standard` keeps the embeddings and normalisation but skips the Fourier features. The choice is saved in each checkpoint and restored when it is loaded.

## The network

```mermaid
flowchart LR
    G[Graph encoder] --> A[Attention]
    F[Fleet encoder] --> A
    T[Task encoder] --> A
    A --> S[Score per robot]
    G --> V[Critic value]
    F --> V
    T --> V
```

- **Graph encoder.** Two graph attention layers read the hospital graph and produce an embedding for every location.
- **Fleet encoder.** A graph network over robots that are close to each other, so each robot knows about its neighbours.
- **Task encoder.** Combines the task's numbers with the embeddings of its category and its pickup and drop locations.
- **Attention.** Relates the task to locations and to robots, then scores each robot.
- **Critic.** Estimates how good the current situation is. It is used during training only.

Robots that are offline or need to charge are masked out, so they can never be chosen. The policy lives in `src/multi_agent_ppo/gapo_policy.py` and its encoders in `gapo_gnn_encoders.py` and `gapo_attention.py`.

## Ordering tasks

A separate task scorer ranks pending tasks, which decides the order they are offered to the policy, and orders each robot's queued work. It is trained with a ranking loss that pushes task scores to follow the advantages of the decisions made for them.

## Training with PPO

Training alternates between collecting experience and improving the policy.

```mermaid
flowchart LR
    ROLL[Run the simulator and record decisions] --> CREDIT[Attach each task's reward to its decision]
    CREDIT --> ADV[Estimate advantages]
    ADV --> UPDATE[PPO update]
    UPDATE --> ROLL
```

1. **Collect.** The simulator runs for `--rollout-steps` steps. Every assignment is recorded with the observation, the chosen robot and its probability.
2. **Credit.** When a task is delivered, its reward is written back to the decision that assigned it. Tasks still in progress at the end of a collection carry over and are trained on once they finish.
3. **Advantages.** Generalised advantage estimation, with discount 0.99 and lambda 0.95, measures how much better each decision turned out than the critic expected. Each decision stores the state that followed it, so its estimate does not depend on unrelated neighbouring decisions.
4. **Update.** Four epochs of clipped PPO, with clip 0.2, a critic loss weighted by 0.5, an entropy bonus and the task ranking loss.

For the first `--warmup-iters` iterations, a nearest robot heuristic makes most of the choices, so the policy starts from sensible behaviour. Evaluation runs every `--eval-interval` iterations on separate seeds and compares the policy with a heuristic baseline.

## Learned travel costs

`EdgeCostManager` in `src/multi_agent_ppo/learned_edge_cost.py` learns how long each corridor really takes. Every robot traversal is recorded with its conditions, such as congestion, time of day and nearby robots. A small network predicts the ratio of actual to expected travel time, trained separately from PPO. Route planning then uses these learned costs.

## Checkpoints

Checkpoints are saved to `outputs/<run>/checkpoints/` every `--save-interval` iterations. A checkpoint holds the policy, optimiser state, input encoding and the learned edge cost model. A checkpoint can only be loaded into a hospital with the same model dimensions, which come from the config's locations, categories and fleet size.
