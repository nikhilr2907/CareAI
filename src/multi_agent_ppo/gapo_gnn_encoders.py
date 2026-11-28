import math
from collections.abc import Sequence
from typing import Literal, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv

from ..environment.state_layout import (
    EDGE_FEATURE_NAMES,
    MISSING_ID,
    NODE_BASE_FEATURE_NAMES,
    QUEUE_FEATURE_NAMES,
    ROBOT_FEATURE_NAMES,
    ROBOT_NODE_SLOTS,
    TASK_FEATURE_NAMES,
    TASK_NODE_SLOTS,
    feature_indices,
)

# Floors the standardising spread so a feature seen at one value cannot explode when it first moves.
MIN_FEATURE_STD = 0.1


class FeatureNormalizer(nn.Module):
    """Standardise symlog inputs, compress extremes and pass already encoded columns through."""

    mean: torch.Tensor
    var: torch.Tensor
    count: torch.Tensor
    passthrough_mask: torch.Tensor

    def __init__(self, num_features: int, passthrough: Sequence[int], clip: float = 10.0) -> None:
        super().__init__()
        invalid = [i for i in passthrough if not 0 <= i < num_features]
        if invalid:
            raise ValueError(f"passthrough indices {invalid} out of range for {num_features}")
        self.clip = clip
        self.collecting = False
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("var", torch.ones(num_features))
        self.register_buffer("count", torch.zeros(()))
        mask = torch.zeros(num_features, dtype=torch.bool)
        mask[list(passthrough)] = True
        # Non-persistent: fixed by the constructor, so checkpoints carry no extra keys.
        self.register_buffer("passthrough_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return normalised continuous columns alongside untouched flag and cyclic columns."""
        # Symlog compresses mixed physical scales (seconds, metres, ratios) before standardising.
        compressed = torch.sign(x) * torch.log1p(x.abs())
        if self.collecting:
            self._update(compressed.detach().reshape(-1, x.shape[-1]))
        std = torch.sqrt(self.var).clamp_min(MIN_FEATURE_STD)
        z = (compressed - self.mean) / std
        # Asinh keeps urgent deadlines distinct even far outside the collected distribution.
        normalised = self.clip * torch.asinh(z / self.clip)
        return torch.where(self.passthrough_mask, x, normalised)

    @torch.no_grad()
    def _update(self, batch: torch.Tensor) -> None:
        """Merge a batch into the running mean/variance (parallel Welford)."""
        n = batch.shape[0]
        total = self.count + n
        delta = batch.mean(0) - self.mean
        new_var = (
            self.var * self.count
            + batch.var(0, unbiased=False) * n
            + delta.pow(2) * self.count * n / total
        ) / total
        self.mean.add_(delta * n / total)
        self.var.copy_(new_var)
        self.count.copy_(total)


InputEncoding = Literal["standard", "fourier"]
INPUT_ENCODINGS: tuple[InputEncoding, ...] = ("standard", "fourier")
DEFAULT_INPUT_ENCODING: InputEncoding = "fourier"

# Octave spacing captures both broad variation and small differences after normalisation.
FOURIER_FREQUENCIES: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0)

# Flags, one-hot columns and sine/cosine pairs are already well scaled and skip both steps.
TASK_PASSTHROUGH_FEATURES = feature_indices(
    TASK_FEATURE_NAMES,
    (
        "deadline_is_inf",
        "stockout_is_inf",
        "is_replenishment",
        "is_returns",
        "is_ad_hoc",
        "is_emergency",
    ),
)
QUEUE_PASSTHROUGH_FEATURES = feature_indices(
    QUEUE_FEATURE_NAMES, ("time_sin", "time_cos", "day_sin", "day_cos")
)
ROBOT_PASSTHROUGH_FEATURES = feature_indices(
    ROBOT_FEATURE_NAMES,
    (
        "has_telemetry",
        "is_moving",
        "is_on_edge",
        "heading_sin",
        "heading_cos",
        "is_available",
        "has_path",
        "is_blocked",
    ),
)
NODE_CATEGORY_PASSTHROUGH_FEATURES = feature_indices(
    NODE_BASE_FEATURE_NAMES, ("consumption_enabled",)
)
EDGE_PASSTHROUGH_FEATURES = feature_indices(
    EDGE_FEATURE_NAMES,
    ("has_patient_bed", "mode_none", "mode_walk", "mode_lift", "mode_stairs", "is_congested"),
)


class FourierFeatureEncoder(nn.Module):
    """Appends fixed multi-frequency sin/cos of standardised continuous features to the features."""

    continuous_index: torch.Tensor
    angular_frequencies: torch.Tensor

    def __init__(
        self,
        num_features: int,
        passthrough: Sequence[int],
        frequencies: Sequence[float] = FOURIER_FREQUENCIES,
    ) -> None:
        super().__init__()
        invalid = [i for i in passthrough if not 0 <= i < num_features]
        if invalid:
            raise ValueError(f"passthrough indices {invalid} out of range for {num_features}")
        skipped = set(passthrough)
        continuous = [i for i in range(num_features) if i not in skipped]
        # Non-persistent: both are fixed by the constructor, so checkpoints carry no extra keys.
        self.register_buffer(
            "continuous_index", torch.tensor(continuous, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "angular_frequencies",
            2.0 * math.pi * torch.tensor(frequencies, dtype=torch.float32),
            persistent=False,
        )
        self.output_dim = num_features + 2 * len(continuous) * len(frequencies)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [x, sin(2 pi f_k x_c), cos(2 pi f_k x_c)] over continuous features x_c."""
        phase = x.index_select(-1, self.continuous_index).unsqueeze(-1) * self.angular_frequencies
        return torch.cat([x, torch.sin(phase).flatten(-2), torch.cos(phase).flatten(-2)], dim=-1)


class InputExpanderFactory:
    """Builds the post-normaliser input expansion for a chosen encoding."""

    @staticmethod
    def build(
        encoding: InputEncoding,
        num_features: int,
        passthrough: Sequence[int],
        project_back: bool = False,
    ) -> tuple[nn.Module, int]:
        """Build an input expansion and report its width, with optional projection."""
        InputExpanderFactory.parse(encoding)
        if encoding == "standard":
            return nn.Identity(), num_features
        encoder = FourierFeatureEncoder(num_features, passthrough)
        if project_back:
            # Projection keeps the graph layers at their original widths.
            return nn.Sequential(encoder, nn.Linear(encoder.output_dim, num_features)), num_features
        return encoder, encoder.output_dim

    @staticmethod
    def parse(value: object) -> InputEncoding:
        """Validate an encoding name read from a checkpoint or CLI."""
        if value not in INPUT_ENCODINGS:
            raise ValueError(f"Unknown input encoding {value!r}, expected one of {INPUT_ENCODINGS}")
        return cast(InputEncoding, value)


class GraphEncoder(nn.Module):
    def __init__(
        self,
        node_continuous_dim: int = 8,
        num_node_types: int = 4,
        num_departments: int = 10,
        num_shift_periods: int = 4,
        num_day_types: int = 2,
        edge_feat_dim: int = 24,
        hidden_dim: int = 64,
        node_type_embedding_dim: int = 8,
        department_embedding_dim: int = 16,
        shift_embedding_dim: int = 4,
        day_type_embedding_dim: int = 4,
        input_encoding: InputEncoding = DEFAULT_INPUT_ENCODING,
        node_passthrough: Sequence[int] = (),
    ) -> None:
        """Initialise graph layers and categorical embeddings for the hospital layout."""
        super().__init__()

        self.hidden_dim = hidden_dim
        self.node_type_embedding_dim = node_type_embedding_dim
        self.department_embedding_dim = department_embedding_dim
        self.shift_embedding_dim = shift_embedding_dim
        self.day_type_embedding_dim = day_type_embedding_dim

        self.node_input_norm = FeatureNormalizer(node_continuous_dim, node_passthrough)
        self.edge_input_norm = FeatureNormalizer(edge_feat_dim, EDGE_PASSTHROUGH_FEATURES)
        self.node_input_expand, _ = InputExpanderFactory.build(
            input_encoding, node_continuous_dim, node_passthrough, project_back=True
        )
        self.edge_input_expand, _ = InputExpanderFactory.build(
            input_encoding, edge_feat_dim, EDGE_PASSTHROUGH_FEATURES, project_back=True
        )

        self.node_type_embedding = nn.Embedding(num_node_types, node_type_embedding_dim)
        self.department_embedding = nn.Embedding(
            num_departments + 1, department_embedding_dim
        )  # +1 for -1 (unknown)
        self.shift_embedding = nn.Embedding(
            num_shift_periods + 1, shift_embedding_dim
        )  # +1 for outside-schedule slot
        self.day_type_embedding = nn.Embedding(num_day_types, day_type_embedding_dim)

        total_embedding_dim = (
            node_type_embedding_dim
            + department_embedding_dim
            + shift_embedding_dim
            + day_type_embedding_dim
        )

        # node_continuous_dim must already include any SKU/category expansion done upstream.
        node_input_dim = node_continuous_dim + total_embedding_dim

        self.gat1 = GATConv(
            in_channels=node_input_dim,
            out_channels=hidden_dim // 4,
            heads=4,
            concat=True,
            edge_dim=edge_feat_dim,
        )

        augmented_edge_dim = edge_feat_dim + hidden_dim + hidden_dim

        # PASS 2: refine nodes with augmented edge features
        self.gat2 = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=1,
            concat=False,
            edge_dim=augmented_edge_dim,
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(augmented_edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(
        self,
        node_continuous: torch.Tensor,
        node_categorical: torch.Tensor,
        edge_features: torch.Tensor,
        edge_node_indices: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode nodes twice, adding their endpoint embeddings to edges between passes."""
        node_continuous = self.node_input_expand(self.node_input_norm(node_continuous))
        edge_features = self.edge_input_expand(self.edge_input_norm(edge_features))

        node_type_embeds = self.node_type_embedding(node_categorical[:, 0])

        # Department -1 (unknown) maps to the last embedding index
        dept_ids = node_categorical[:, 1].clone()
        dept_ids[dept_ids == -1] = self.department_embedding.num_embeddings - 1
        dept_embeds = self.department_embedding(dept_ids)

        # Shift period: negative ids (outside any period) map to the last embedding index
        shift_ids = node_categorical[:, 2].clone()
        shift_ids[shift_ids < 0] = self.shift_embedding.num_embeddings - 1
        shift_embeds = self.shift_embedding(shift_ids)
        day_type_embeds = self.day_type_embedding(node_categorical[:, 3])

        node_features = torch.cat(
            [node_continuous, node_type_embeds, dept_embeds, shift_embeds, day_type_embeds], dim=-1
        )

        if edge_node_indices.dim() != 2:
            raise ValueError(f"edge_node_indices must be 2D, got {edge_node_indices.shape}")

        if edge_node_indices.shape[1] != 2:
            raise ValueError(
                f"edge_node_indices must be [num_edges, 2], got {edge_node_indices.shape}"
            )

        if edge_index is None:
            raise ValueError("edge_index must be provided for GNN message passing")

        if edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must be [2, num_edges], got {edge_index.shape}")

        # PASS 1: initial node encoding
        x = self.gat1(node_features, edge_index, edge_attr=edge_features)
        x = F.elu(x)
        node_embeddings_pass1 = x

        num_nodes_total = node_embeddings_pass1.shape[0]
        if edge_node_indices.numel() > 0:
            max_idx = edge_node_indices.max().item()
            min_idx = edge_node_indices.min().item()
            if max_idx >= num_nodes_total or min_idx < 0:
                raise IndexError(
                    f"edge_node_indices out of bounds: range [{min_idx}, {max_idx}] "
                    f"but node_embeddings has only {num_nodes_total} nodes. "
                    f"edge_node_indices shape: {edge_node_indices.shape}, "
                    f"node_embeddings shape: {node_embeddings_pass1.shape}"
                )

        from_node_embeds = node_embeddings_pass1[edge_node_indices[:, 0]]
        to_node_embeds = node_embeddings_pass1[edge_node_indices[:, 1]]

        augmented_edge_features = torch.cat(
            [edge_features, from_node_embeds, to_node_embeds], dim=-1
        )

        # PASS 2: refine nodes with augmented edges
        node_embeddings = self.gat2(
            node_embeddings_pass1, edge_index, edge_attr=augmented_edge_features
        )

        edge_embeddings = self.edge_encoder(augmented_edge_features)

        # Incoming edge embeddings let nodes reflect corridor traversal costs.
        num_nodes_final = node_embeddings.shape[0]
        edge_to_node = edge_node_indices[:, 1]
        edge_dim = edge_embeddings.shape[1]
        node_edge_agg = torch.zeros(
            num_nodes_final, edge_dim, device=edge_embeddings.device, dtype=edge_embeddings.dtype
        )
        edge_counts = torch.zeros(
            num_nodes_final, 1, device=edge_embeddings.device, dtype=edge_embeddings.dtype
        )
        idx = edge_to_node.unsqueeze(1).expand(-1, edge_dim)
        node_edge_agg.scatter_add_(0, idx, edge_embeddings)
        edge_counts.scatter_add_(
            0,
            edge_to_node.unsqueeze(1),
            torch.ones(
                edge_embeddings.shape[0],
                1,
                device=edge_embeddings.device,
                dtype=edge_embeddings.dtype,
            ),
        )
        node_edge_agg = node_edge_agg / edge_counts.clamp(min=1.0)
        node_embeddings = node_embeddings + node_edge_agg

        graph_embedding = torch.mean(node_embeddings, dim=0)

        return node_embeddings, edge_embeddings, graph_embedding


class NodeEmbeddingGather(nn.Module):
    """Looks up per-sample node embeddings by node id, using a learned vector for missing ids."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.missing_embedding = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, node_embeddings: torch.Tensor, node_ids: torch.Tensor) -> torch.Tensor:
        """Map [B, N, H] embeddings and [B, ..., K] ids to [B, ..., K * H] concatenated vectors."""
        batch_size, num_nodes, hidden_dim = node_embeddings.shape
        flat_ids = node_ids.reshape(batch_size, -1)
        if bool(((flat_ids < MISSING_ID) | (flat_ids >= num_nodes)).any()):
            raise IndexError(f"node id out of range for {num_nodes} nodes")
        present = flat_ids != MISSING_ID
        index = flat_ids.clamp(min=0).unsqueeze(-1).expand(-1, -1, hidden_dim)
        gathered = torch.gather(node_embeddings, 1, index)
        gathered = torch.where(present.unsqueeze(-1), gathered, self.missing_embedding)
        return gathered.reshape(*node_ids.shape[:-1], node_ids.shape[-1] * hidden_dim)


class UnknownSlotEmbedding(nn.Module):
    """Embeds category ids, routing MISSING_ID to one extra unknown slot and rejecting bad ids."""

    def __init__(self, num_known: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_known = num_known
        self.embedding = nn.Embedding(num_known + 1, embedding_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Return embeddings with the last slot standing for MISSING_ID."""
        missing = ids == MISSING_ID
        invalid = ~missing & ((ids < 0) | (ids >= self.num_known))
        if bool(invalid.any()):
            bad = sorted(set(ids[invalid].tolist()))
            raise ValueError(f"Category ids {bad} are outside [0, {self.num_known})")
        return self.embedding(torch.where(missing, torch.full_like(ids, self.num_known), ids))


class RobotFleetEncoder(nn.Module):
    """Encodes the robot fleet using a dynamic proximity graph."""

    def __init__(
        self,
        robot_feat_dim: int,
        hidden_dim: int,
        input_encoding: InputEncoding = DEFAULT_INPUT_ENCODING,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.robot_input_norm = FeatureNormalizer(robot_feat_dim, ROBOT_PASSTHROUGH_FEATURES)
        self.robot_input_expand, robot_input_dim = InputExpanderFactory.build(
            input_encoding, robot_feat_dim, ROBOT_PASSTHROUGH_FEATURES
        )
        self.node_gather = NodeEmbeddingGather(hidden_dim)

        input_dim = robot_input_dim + ROBOT_NODE_SLOTS * hidden_dim
        # SAGEConv supports the variable number of robots across episodes
        self.sage1 = SAGEConv(in_channels=input_dim, out_channels=hidden_dim, aggr="mean")
        self.sage2 = SAGEConv(in_channels=hidden_dim, out_channels=hidden_dim, aggr="mean")

    def forward(
        self,
        robot_features: torch.Tensor,
        robot_node_ids: torch.Tensor,
        node_embeddings: torch.Tensor,
        robot_positions: torch.Tensor,
        proximity_threshold: float = 10.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, R, F] robots with their route node embeddings over a proximity graph."""
        batch_size, num_robots, _ = robot_features.shape
        robot_inputs = torch.cat(
            [
                self.robot_input_expand(self.robot_input_norm(robot_features)),
                self.node_gather(node_embeddings, robot_node_ids),
            ],
            dim=-1,
        )
        flat_inputs = robot_inputs.view(batch_size * num_robots, -1)
        edge_index = self._proximity_edges(robot_positions, proximity_threshold)

        x = F.relu(self.sage1(flat_inputs, edge_index))
        robot_embeddings = self.sage2(x, edge_index).view(batch_size, num_robots, self.hidden_dim)
        return robot_embeddings, robot_embeddings.mean(dim=1)

    def _proximity_edges(self, robot_positions: torch.Tensor, threshold: float) -> torch.Tensor:
        """Build bidirectional edges between robots closer than threshold, offset per sample."""
        num_robots = robot_positions.shape[1]
        dist_matrix = torch.cdist(robot_positions, robot_positions)
        row, col = torch.triu_indices(num_robots, num_robots, offset=1, device=dist_matrix.device)
        batch_idx, pair_idx = (dist_matrix[:, row, col] < threshold).nonzero(as_tuple=True)
        src = row[pair_idx] + batch_idx * num_robots
        dst = col[pair_idx] + batch_idx * num_robots
        return torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)


class TaskInputEncoder(nn.Module):
    """Combine continuous task features with category and endpoint embeddings."""

    def __init__(
        self,
        task_feat_dim: int,
        num_categories: int,
        category_embedding_dim: int,
        hidden_dim: int,
        input_encoding: InputEncoding = DEFAULT_INPUT_ENCODING,
    ) -> None:
        super().__init__()
        self.input_norm = FeatureNormalizer(task_feat_dim, TASK_PASSTHROUGH_FEATURES)
        self.input_expand, task_input_dim = InputExpanderFactory.build(
            input_encoding, task_feat_dim, TASK_PASSTHROUGH_FEATURES
        )
        self.category_embedding = UnknownSlotEmbedding(num_categories, category_embedding_dim)
        self.node_gather = NodeEmbeddingGather(hidden_dim)
        self.output_dim = task_input_dim + category_embedding_dim + TASK_NODE_SLOTS * hidden_dim

    def forward(
        self,
        task_features: torch.Tensor,
        task_node_ids: torch.Tensor,
        task_category_ids: torch.Tensor,
        node_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Map [B, F] features, [B, 2] node ids, [B] categories and [B, N, H] nodes to [B, D]."""
        return torch.cat(
            [
                self.input_expand(self.input_norm(task_features)),
                self.category_embedding(task_category_ids),
                self.node_gather(node_embeddings, task_node_ids),
            ],
            dim=-1,
        )


class TaskEncoder(nn.Module):
    """Encodes typed task vectors into embedding space."""

    def __init__(self, task_input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(task_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, task_vectors: torch.Tensor) -> torch.Tensor:
        """Return one embedding per typed task vector."""
        return self.encoder(task_vectors)
