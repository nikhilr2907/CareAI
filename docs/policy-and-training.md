# Policy and training

GAPO, short for graph attention policy optimisation, scores available robots against the selected pending task. The environment supplies the observation described in [Core interface](core-interface.md). The controller samples a robot during training or chooses the highest score during evaluation.

## Encoding an observation

Node and category identifiers enter through embeddings. Continuous values and missing-value flags have separate columns. Task endpoints and robot route nodes use embeddings gathered from the graph encoder.

The feature normaliser applies symlog, running standardisation and smooth compression of extreme values. Its statistics stay fixed during each PPO update. Fourier encoding adds sine and cosine features after normalisation. Node and edge expansions are projected back to their original widths before graph processing. Discrete flags and existing cyclic time features skip Fourier expansion.

```mermaid
flowchart LR
    RAW[Typed observation] --> NORM[Feature normalisation]
    NORM --> FOURIER[Optional Fourier features]
    FOURIER --> ENCODERS[Graph, fleet and task encoders]
    ENCODERS --> ATT[Attention and robot scores]
```

The graph encoder represents the layout and corridor state. The fleet encoder represents robots and their neighbours. The task encoder combines task values, category and endpoint embeddings. Attention relates the task to nodes and robots before the robot scorer produces one score per robot.

Availability masks exclude offline robots and robots that need to charge. A robot can queue further work, so queue capacity is also handled by the environment's assignment and overflow logic.

## Choosing a path

Dijkstra plans routes using edge weights. `EdgeCostManager`, in `src/multi_agent_ppo/learned_edge_cost.py`, learns travel-time multipliers from traversal records. It trains with a Gaussian negative log likelihood loss against the ratio of actual to base travel time. Risk sensitivity can increase the cost of an uncertain edge.

This supervised update has its own optimiser and schedule. Simulation collects traversal records. The real environment currently leaves traversal collection unimplemented, so it does not learn routing costs from physical journeys.

## Creating and ranking tasks

Inventory rules create replenishment requests when stock reaches its reorder point. `TaskCreationActor`, in `src/multi_agent_ppo/task_creation_actor.py`, can also propose replenishment before that point. A Bayesian factoriser shortlists candidates, then a scorer selects a task.

The policy's separate task scorer ranks pending tasks and queued work using task, graph and fleet context. Its auxiliary loss compares assignment decisions by their advantages and encourages the corresponding task scores to follow that order. It ranks tasks rather than robots.

## Training

```mermaid
flowchart LR
    DECISION[Assignment decisions and completion credits] --> MEMORY[Memory buffer]
    MEMORY --> GAE[Advantage estimation]
    GAE --> PPO[Clipped PPO update]
    PPO --> POLICY[Policy weights]
```

The PPO objective combines a clipped actor loss, a weighted critic loss, an entropy term and the task ranking loss. The task creation actor trains separately from completion credits. Its KL term regularises the Bayesian factoriser against its prior. The PPO objective has no KL penalty against the previous policy.

Simulation training stores post-decision states so carried-over and filtered decisions bootstrap from their own next states. Real training currently has separate assignment bookkeeping, so changes to the simulation loop also need to be checked in `run_training_real.py`.

## Checkpoints

New training runs use `--input-encoding fourier`. Use `--input-encoding standard` to disable Fourier expansion while keeping typed observations. Checkpoints record `input_encoding` and the `typed-v1` input schema. Runners restore the saved encoding and reject a conflicting request. Checkpoints from before typed inputs require retraining.

A saved model must match the graph vocabulary and model dimensions of the loaded layout. Continue with [Reliability](reliability.md) for the simulation effects used during training.
