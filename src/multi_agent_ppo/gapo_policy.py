from functools import partial
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .debiasing import ComprehensiveDebiasing
from .gapo_attention import GAPOAttentionModule
from .gapo_gnn_encoders import (
    DEFAULT_INPUT_ENCODING,
    NODE_CATEGORY_PASSTHROUGH_FEATURES,
    QUEUE_PASSTHROUGH_FEATURES,
    FeatureNormalizer,
    GraphEncoder,
    InputEncoding,
    InputExpanderFactory,
    RobotFleetEncoder,
    TaskEncoder,
    TaskInputEncoder,
)

StateTensors = Dict[str, torch.Tensor]


class TaskInputs(NamedTuple):
    """Typed inputs for a set of tasks: continuous features, endpoint node ids and category ids."""

    features: torch.Tensor
    node_ids: torch.Tensor
    category_ids: torch.Tensor


class PolicyContext(NamedTuple):
    """Graph and fleet encodings of one state, shared by every task scored against it."""

    node_embeddings: torch.Tensor
    graph_embedding: torch.Tensor
    fleet_embedding: torch.Tensor


class ActionEvaluation(NamedTuple):
    """Per-sample PPO quantities plus the context tensors reused by the ranking loss."""

    log_probs: torch.Tensor
    values: torch.Tensor
    entropies: torch.Tensor
    logits: torch.Tensor
    graph_embeddings: torch.Tensor
    fleet_embeddings: torch.Tensor
    task_vectors: torch.Tensor


class _EncodedBatch(NamedTuple):
    """Encoder outputs for a batch of states before the attention and critic heads."""

    node_embeddings: torch.Tensor
    graph_embedding: torch.Tensor
    robot_embeddings: torch.Tensor
    fleet_embedding: torch.Tensor
    task_vectors: torch.Tensor
    task_embedding: torch.Tensor


class GAPOPolicyNetwork(nn.Module):
    def __init__(
        self,
        node_continuous_dim: int,
        num_node_types: int,
        num_departments: int,
        num_shift_periods: int,
        num_day_types: int,
        edge_feat_dim: int,
        node_type_embedding_dim: int,
        department_embedding_dim: int,
        shift_embedding_dim: int,
        day_type_embedding_dim: int,
        robot_feat_dim: int,
        task_feat_dim: int,
        queue_feat_dim: int,
        num_categories: int,
        category_embedding_dim: int = 8,
        sku_feat_dim: Optional[int] = None,
        sku_embed_dim: int = 16,
        hidden_dim: int = 64,
        num_attention_heads: int = 4,
        use_debiasing: bool = True,
        lambda_state_delta: float = 0.1,
        lambda_consistency: float = 0.05,
        input_encoding: InputEncoding = DEFAULT_INPUT_ENCODING,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.use_debiasing = use_debiasing
        self.sku_embed_dim = sku_embed_dim
        self.sku_feat_dim = sku_feat_dim
        self.max_graph_batch_size = 32

        self.graph_encoder = GraphEncoder(
            node_continuous_dim=node_continuous_dim,
            num_node_types=num_node_types,
            num_departments=num_departments,
            num_shift_periods=num_shift_periods,
            num_day_types=num_day_types,
            edge_feat_dim=edge_feat_dim,
            hidden_dim=hidden_dim,
            node_type_embedding_dim=node_type_embedding_dim,
            department_embedding_dim=department_embedding_dim,
            shift_embedding_dim=shift_embedding_dim,
            day_type_embedding_dim=day_type_embedding_dim,
            input_encoding=input_encoding,
            node_passthrough=NODE_CATEGORY_PASSTHROUGH_FEATURES if sku_feat_dim is not None else (),
        )

        self.robot_encoder = RobotFleetEncoder(robot_feat_dim, hidden_dim, input_encoding)

        self.task_input_encoder = TaskInputEncoder(
            task_feat_dim, num_categories, category_embedding_dim, hidden_dim, input_encoding
        )
        task_input_dim = self.task_input_encoder.output_dim
        self.task_encoder = TaskEncoder(task_input_dim, hidden_dim)

        self.sku_encoder = None
        if sku_feat_dim is not None:
            self.sku_encoder = nn.Sequential(
                nn.Linear(sku_feat_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, sku_embed_dim)
            )

        # Scores tasks for queue prioritization using typed task vector + graph + fleet context
        scorer_input_dim = task_input_dim + hidden_dim * 2
        self.task_scorer = nn.Sequential(
            nn.LayerNorm(scorer_input_dim),
            nn.Linear(scorer_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.queue_input_norm = FeatureNormalizer(queue_feat_dim)
        self.queue_input_expand, queue_input_dim = InputExpanderFactory.build(
            input_encoding, queue_feat_dim, QUEUE_PASSTHROUGH_FEATURES
        )

        self.attention_module = GAPOAttentionModule(hidden_dim, num_attention_heads, hidden_dim * 2)

        self.critic = nn.Sequential(
            nn.Linear(hidden_dim * 3 + queue_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.debiaser: ComprehensiveDebiasing | None
        if use_debiasing:
            self.debiaser = ComprehensiveDebiasing(
                lambda_state_delta=lambda_state_delta, lambda_consistency=lambda_consistency
            )
        else:
            self.debiaser = None

        # Episode tracking for de-biasing
        self.episode_actions: list[int] = []
        self.episode_task_features: list[torch.Tensor] = []

    def _pool_sku_embeddings(self, node_sku_features, node_sku_mask):
        if self.sku_encoder is None or node_sku_features is None:
            return None
        num_nodes, num_skus, _ = node_sku_features.shape
        feats = node_sku_features.view(num_nodes * num_skus, -1)
        embeds = self.sku_encoder(feats).view(num_nodes, num_skus, self.sku_embed_dim)

        if node_sku_mask is None:
            weights = torch.ones((num_nodes, num_skus), device=embeds.device)
        else:
            weights = node_sku_mask.float()

        if self.sku_feat_dim is not None and self.sku_feat_dim > 0:
            cat_len = max(self.sku_feat_dim - 10, 0)
            if cat_len < self.sku_feat_dim:
                stock_ratio = node_sku_features[:, :, cat_len]
                weights = weights * (1.0 - stock_ratio).clamp(min=0.0)

        weights_sum = weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
        weights = weights / weights_sum
        pooled = (embeds * weights.unsqueeze(-1)).sum(dim=1)
        return pooled

    def forward(
        self,
        state_dict: StateTensors,
        robot_availability_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return robot logits [R] and state value [1] for a single state."""
        action_logits, state_value, _, _, _ = self._forward_batched(
            [state_dict], [robot_availability_mask]
        )
        return action_logits.squeeze(0), state_value.squeeze(0)

    def encode_context(self, state_dict: StateTensors) -> PolicyContext:
        """Encode one state's graph and fleet so its tasks can be scored."""
        encoded = self._encode([state_dict])
        return PolicyContext(
            encoded.node_embeddings[0], encoded.graph_embedding[0], encoded.fleet_embedding[0]
        )

    def score_tasks(self, task_inputs: TaskInputs, context: PolicyContext) -> torch.Tensor:
        """Score tasks for prioritization against one encoded state."""
        num_tasks = task_inputs.features.shape[0]
        task_vectors = self.task_input_encoder(
            task_inputs.features,
            task_inputs.node_ids,
            task_inputs.category_ids,
            context.node_embeddings.unsqueeze(0).expand(num_tasks, -1, -1),
        )
        return self.score_task_vectors(
            task_vectors,
            context.graph_embedding.unsqueeze(0).expand(num_tasks, -1),
            context.fleet_embedding.unsqueeze(0).expand(num_tasks, -1),
        )

    def score_task_vectors(
        self,
        task_vectors: torch.Tensor,
        graph_embeddings: torch.Tensor,
        fleet_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Score [T, D] typed task vectors against their [T, H] graph and fleet context."""
        scorer_input = torch.cat([task_vectors, graph_embeddings, fleet_embeddings], dim=-1)
        return self.task_scorer(scorer_input).squeeze(-1)

    def select_action(
        self,
        state_dict: StateTensors,
        robot_availability_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[int, torch.Tensor, List[float], float]:
        """Select an action (sampled or argmax) using the current policy."""
        with torch.no_grad():
            action_logits, _ = self.forward(
                state_dict, robot_availability_mask=robot_availability_mask
            )

        if robot_availability_mask is not None:
            if not robot_availability_mask.any():
                robot_availability_mask = torch.ones_like(robot_availability_mask, dtype=torch.bool)
            action_logits = action_logits.masked_fill(~robot_availability_mask, float("-inf"))

        action_probs = F.softmax(action_logits, dim=-1)

        if deterministic:
            action = int(torch.argmax(action_probs).item())
        else:
            dist = torch.distributions.Categorical(action_probs)
            action = int(dist.sample().item())

        # Compute log probability and entropy on GPU before transfer
        log_prob = F.log_softmax(action_logits, dim=-1)[action]
        entropy = float(-torch.sum(action_probs * torch.log(action_probs + 1e-8)).item())

        return action, log_prob, action_probs.cpu().tolist(), entropy

    def evaluate_actions(
        self,
        state_dicts: List[StateTensors],
        actions: torch.Tensor,
        robot_masks: Optional[List[torch.Tensor | None]] = None,
    ) -> ActionEvaluation:
        """Bound graph batches while retaining the full PPO objective and sample order."""
        if len(state_dicts) <= self.max_graph_batch_size:
            return self._evaluate_actions_batch(state_dicts, actions, robot_masks)

        chunks: list[ActionEvaluation] = []
        for start in range(0, len(state_dicts), self.max_graph_batch_size):
            stop = start + self.max_graph_batch_size
            evaluate_chunk = partial(
                self._evaluate_actions_batch,
                state_dicts[start:stop],
                robot_masks=robot_masks[start:stop] if robot_masks is not None else None,
            )
            # Recompute activations in backward rather than holding every graph's intermediates.
            if torch.is_grad_enabled():
                result = checkpoint(evaluate_chunk, actions[start:stop], use_reentrant=False)
            else:
                result = evaluate_chunk(actions[start:stop])
            chunks.append(result)

        return ActionEvaluation(*(torch.cat(parts) for parts in zip(*chunks)))

    def _evaluate_actions_batch(
        self,
        state_dicts: List[StateTensors],
        actions: torch.Tensor,
        robot_masks: Optional[List[torch.Tensor | None]] = None,
    ) -> ActionEvaluation:
        """Evaluate actions (log-probs, value, entropy, raw logits, context tensors) for a PPO update."""
        batch_size = len(state_dicts)
        device = actions.device
        if batch_size == 0:
            empty = torch.tensor([], device=device)
            empty2d = torch.zeros(0, self.hidden_dim, device=device)
            empty_tasks = torch.zeros(0, self.task_input_encoder.output_dim, device=device)
            return ActionEvaluation(empty, empty, empty, empty, empty2d, empty2d, empty_tasks)

        raw_action_logits, state_values, graph_emb_batch, fleet_emb_batch, task_vectors = (
            self._forward_batched(state_dicts, robot_masks)
        )

        mask_list = []
        num_robots = raw_action_logits.shape[1]
        if robot_masks is not None:
            for mask in robot_masks:
                if mask is None or not mask.any():
                    mask_list.append(
                        torch.ones(num_robots, dtype=torch.bool, device=actions.device)
                    )
                else:
                    mask_list.append(mask.to(actions.device))
        else:
            mask_list = [
                torch.ones(num_robots, dtype=torch.bool, device=actions.device)
                for _ in range(batch_size)
            ]

        mask_tensor = torch.stack(mask_list, dim=0)
        action_logits = raw_action_logits.masked_fill(~mask_tensor, float("-inf"))

        action_probs = F.softmax(action_logits, dim=-1)
        log_probs = F.log_softmax(action_logits, dim=-1).gather(1, actions.view(-1, 1)).squeeze(1)

        entropies = -(action_probs * torch.log(action_probs + 1e-8)).sum(dim=-1)

        # Raw (pre-mask) logits are returned for de-biasing so gradient flows cleanly.
        return ActionEvaluation(
            log_probs,
            state_values.squeeze(-1),
            entropies,
            raw_action_logits,
            graph_emb_batch,
            fleet_emb_batch,
            task_vectors,
        )

    def _stack(self, state_dicts: List[StateTensors], key: str) -> torch.Tensor:
        """Stack one state key across the batch onto the policy device."""
        device = next(self.parameters()).device
        return torch.stack([sd[key] for sd in state_dicts], dim=0).to(device)

    def _encode(self, state_dicts: List[StateTensors]) -> _EncodedBatch:
        """Run the graph, robot and task encoders over a batch of states."""
        batch_size = len(state_dicts)
        device = next(self.parameters()).device

        # Assumes all samples in the batch share the same node/edge/robot counts
        num_nodes = state_dicts[0]["node_continuous"].shape[0]
        num_edges = state_dicts[0]["edge_features"].shape[0]

        node_continuous = self._stack(state_dicts, "node_continuous")
        node_categorical = self._stack(state_dicts, "node_categorical")
        edge_features = self._stack(state_dicts, "edge_features")
        edge_node_indices = self._stack(state_dicts, "edge_node_indices")
        edge_index = self._stack(state_dicts, "edge_index")

        if (
            "node_sku_features" in state_dicts[0]
            and state_dicts[0]["node_sku_features"] is not None
        ):
            sku_feats = self._stack(state_dicts, "node_sku_features")
            sku_mask = None
            if state_dicts[0].get("node_sku_mask") is not None:
                sku_mask = self._stack(state_dicts, "node_sku_mask")
            pooled_list = []
            for i in range(batch_size):
                pooled = self._pool_sku_embeddings(
                    sku_feats[i], sku_mask[i] if sku_mask is not None else None
                )
                pooled_list.append(pooled)
            pooled = torch.stack(pooled_list, dim=0)
            node_continuous = torch.cat([node_continuous, pooled], dim=-1)

        # Build batched graph inputs via disjoint union
        node_offsets = (torch.arange(batch_size, device=device) * num_nodes).view(-1, 1, 1)

        if edge_node_indices.numel() > 0:
            max_before = edge_node_indices.max().item()
            min_before = edge_node_indices.min().item()
            if max_before >= num_nodes or min_before < 0:
                raise ValueError(
                    f"Invalid edge_node_indices BEFORE batching: range [{min_before}, {max_before}] "
                    f"but should be in [0, {num_nodes}). Check state_dict construction."
                )

        edge_node_indices = (edge_node_indices + node_offsets).view(-1, 2)

        if edge_node_indices.numel() > 0:
            max_after = edge_node_indices.max().item()
            expected_max = batch_size * num_nodes - 1
            if max_after > expected_max:
                raise ValueError(
                    f"Invalid edge_node_indices AFTER batching: max={max_after} "
                    f"but should be <= {expected_max} (batch_size={batch_size}, num_nodes={num_nodes})"
                )

        edge_index = edge_index + node_offsets.view(-1, 1, 1)
        edge_index = edge_index.permute(1, 0, 2).reshape(2, -1)

        node_continuous = node_continuous.view(batch_size * num_nodes, -1)
        node_categorical = node_categorical.view(batch_size * num_nodes, -1)
        edge_features = edge_features.view(batch_size * num_edges, -1)

        node_embeddings, _, _ = self.graph_encoder(
            node_continuous, node_categorical, edge_features, edge_node_indices, edge_index
        )
        node_embeddings = node_embeddings.view(batch_size, num_nodes, self.hidden_dim)
        graph_embedding = torch.mean(node_embeddings, dim=1)

        # Robot and task encoders read node embeddings at their route and endpoint nodes.
        robot_embeddings, fleet_embedding = self.robot_encoder(
            self._stack(state_dicts, "robot_features"),
            self._stack(state_dicts, "robot_node_ids"),
            node_embeddings,
            self._stack(state_dicts, "robot_positions"),
        )
        task_vectors = self.task_input_encoder(
            self._stack(state_dicts, "task_features"),
            self._stack(state_dicts, "task_node_ids"),
            self._stack(state_dicts, "task_category_id"),
            node_embeddings,
        )
        task_embedding = self.task_encoder(task_vectors)

        return _EncodedBatch(
            node_embeddings,
            graph_embedding,
            robot_embeddings,
            fleet_embedding,
            task_vectors,
            task_embedding,
        )

    def _forward_batched(
        self,
        state_dicts: List[StateTensors],
        robot_masks: Optional[List[torch.Tensor | None]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched forward pass returning logits, values, graph, fleet and typed task vectors."""
        device = next(self.parameters()).device
        num_robots = state_dicts[0]["robot_features"].shape[0]
        encoded = self._encode(state_dicts)

        mask_tensor = None
        if robot_masks is not None and any(mask is not None for mask in robot_masks):
            mask_tensor = torch.stack(
                [
                    torch.ones(num_robots, dtype=torch.bool, device=device)
                    if mask is None
                    else mask.to(device)
                    for mask in robot_masks
                ],
                dim=0,
            )

        action_logits, _ = self.attention_module(
            encoded.task_embedding, encoded.robot_embeddings, encoded.node_embeddings, mask_tensor
        )

        queue_features_normed = self.queue_input_expand(
            self.queue_input_norm(self._stack(state_dicts, "queue_features"))
        )
        global_state = torch.cat(
            [
                encoded.graph_embedding,
                encoded.fleet_embedding,
                encoded.task_embedding,
                queue_features_normed,
            ],
            dim=-1,
        )

        state_value = self.critic(global_state)

        return (
            action_logits,
            state_value,
            encoded.graph_embedding,
            encoded.fleet_embedding,
            encoded.task_vectors,
        )

    def compute_debias_loss(
        self, fresh_logits: Optional[List[torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Dict]:
        """Compute de-biasing loss from the current episode."""
        logits_to_use = fresh_logits
        if self.debiaser is None or logits_to_use is None or len(logits_to_use) < 2:
            return torch.tensor(0.0), {}

        # Cap sequence length to avoid O(T^2) memory/time blowup in debiasing similarity computation.
        _MAX_DEBIAS_SEQ = 256
        task_features = self.episode_task_features
        if len(logits_to_use) > _MAX_DEBIAS_SEQ:
            # Take a uniform stride subsample so the full rollout is represented
            step = len(logits_to_use) // _MAX_DEBIAS_SEQ
            indices = list(range(0, len(logits_to_use), step))[:_MAX_DEBIAS_SEQ]
            logits_to_use = [logits_to_use[i] for i in indices]
            if task_features and len(task_features) > _MAX_DEBIAS_SEQ:
                task_features = [task_features[i] for i in indices]

        debias_loss, breakdown = self.debiaser.compute_total_debias_loss(
            state_sequence=task_features,  # task features as state proxy
            action_sequence=self.episode_actions,
            action_logits_sequence=logits_to_use,
            task_features_sequence=task_features,
        )

        return debias_loss, breakdown

    def reset_episode_tracking(self):
        """Reset episode tracking for de-biasing."""
        self.episode_actions = []
        self.episode_task_features = []

    def record_action(self, action: int):
        """Record action for de-biasing."""
        if self.training and self.use_debiasing:
            self.episode_actions.append(action)
