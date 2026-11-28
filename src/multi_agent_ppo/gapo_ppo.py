import logging
from typing import Any, Dict, List, Optional, Tuple, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .gapo_gnn_encoders import FeatureNormalizer
from .gapo_policy import GAPOPolicyNetwork
from .task_creation_actor import TaskCreationActor


class Memory:
    def __init__(self):
        self.state_dicts = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.robot_masks = []
        # Per entry: None bootstraps from the next entry; a state dict bootstraps from V(state) and breaks the λ-chain.
        self.bootstrap_states = []
        # step_assignment_groups: lists of memory indices for assignments made in the same step
        self.step_assignment_groups = []

    def clear_memory(self):
        del self.state_dicts[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.robot_masks[:]
        del self.bootstrap_states[:]
        del self.step_assignment_groups[:]


class GAPOPPO:
    def __init__(
        self,
        node_continuous_dim=8,
        num_node_types=4,
        num_departments=10,
        num_shift_periods=4,
        num_day_types=2,
        edge_feat_dim=21,
        node_type_embedding_dim=8,
        department_embedding_dim=16,
        shift_embedding_dim=4,
        day_type_embedding_dim=4,
        robot_feat_dim=20,
        task_feat_dim=15,
        queue_feat_dim=16,
        sku_feat_dim=None,
        sku_embed_dim=16,
        hidden_dim=64,
        num_attention_heads=4,
        lr=0.0003,
        actor_lr: Optional[float] = None,
        critic_lr: Optional[float] = None,
        gamma=0.99,
        K_epochs=4,
        eps_clip=0.2,
        use_debiasing=True,
        lambda_debias=0.1,
        lambda_gae=0.95,
        critic_coef: float = 0.5,
        entropy_coef: float = 0.01,
        min_adv_std: float = 1e-3,
        normalize_returns=True,
        ranking_max_pairs_per_group: int = 64,
        ranking_min_adv_gap: float = 1e-4,
        lambda_ranking: float = 0.05,
        task_creation_actor: Optional[TaskCreationActor] = None,
        lr_creation: float = 3e-4,
        lambda_creation_scorer: float = 1.0,
        lambda_creation_factorizer: float = 0.1,
        lambda_creation_kl: float = 0.01,
        edge_cost_manager: Optional[Any] = None,
        device="cpu",
        logger: Optional[logging.Logger] = None,
    ):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.lambda_gae = lambda_gae
        self.use_debiasing = use_debiasing
        self.normalize_returns = normalize_returns
        self.device = torch.device(device)
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.critic_coef = critic_coef
        self.entropy_coef = entropy_coef
        self.min_adv_std = min_adv_std
        self.ranking_max_pairs_per_group = int(max(1, ranking_max_pairs_per_group))
        self.ranking_min_adv_gap = float(max(0.0, ranking_min_adv_gap))
        self.lambda_ranking = float(lambda_ranking)

        self.policy = GAPOPolicyNetwork(
            node_continuous_dim=node_continuous_dim,
            num_node_types=num_node_types,
            num_departments=num_departments,
            num_shift_periods=num_shift_periods,
            num_day_types=num_day_types,
            edge_feat_dim=edge_feat_dim,
            node_type_embedding_dim=node_type_embedding_dim,
            department_embedding_dim=department_embedding_dim,
            shift_embedding_dim=shift_embedding_dim,
            day_type_embedding_dim=day_type_embedding_dim,
            robot_feat_dim=robot_feat_dim,
            task_feat_dim=task_feat_dim,
            queue_feat_dim=queue_feat_dim,
            sku_feat_dim=sku_feat_dim,
            sku_embed_dim=sku_embed_dim,
            hidden_dim=hidden_dim,
            num_attention_heads=num_attention_heads,
            use_debiasing=use_debiasing,
            lambda_state_delta=lambda_debias,
        ).to(self.device)

        # policy_old provides the fixed reference for the PPO probability ratio
        self.policy_old = GAPOPolicyNetwork(
            node_continuous_dim=node_continuous_dim,
            num_node_types=num_node_types,
            num_departments=num_departments,
            num_shift_periods=num_shift_periods,
            num_day_types=num_day_types,
            edge_feat_dim=edge_feat_dim,
            node_type_embedding_dim=node_type_embedding_dim,
            department_embedding_dim=department_embedding_dim,
            shift_embedding_dim=shift_embedding_dim,
            day_type_embedding_dim=day_type_embedding_dim,
            robot_feat_dim=robot_feat_dim,
            task_feat_dim=task_feat_dim,
            queue_feat_dim=queue_feat_dim,
            sku_feat_dim=sku_feat_dim,
            sku_embed_dim=sku_embed_dim,
            hidden_dim=hidden_dim,
            num_attention_heads=num_attention_heads,
            use_debiasing=False,  # Don't need debiasing in old policy
        ).to(self.device)

        self.policy_old.load_state_dict(self.policy.state_dict())
        # policy_old is used exclusively for rollout inference — eval mode disables any remaining dropout (e.g. critic head).
        self.policy_old.eval()

        # torch.compile: dynamic=True avoids recompiling for variable node/edge/robot counts; reduce-overhead speeds up policy_old inference.
        if torch.cuda.is_available():
            self.policy_old = cast(
                GAPOPolicyNetwork,
                torch.compile(self.policy_old, mode="reduce-overhead", dynamic=True),
            )
            setattr(
                self.policy,
                "_forward_batched",
                torch.compile(self.policy._forward_batched, dynamic=True),
            )

        self.MseLoss = nn.MSELoss()

        actor_lr = actor_lr if actor_lr is not None else lr
        critic_lr = critic_lr if critic_lr is not None else lr
        actor_params = []
        critic_params = []
        for name, param in self.policy.named_parameters():
            if "critic" in name:
                critic_params.append(param)
            else:
                actor_params.append(param)
        self.optimizer = optim.Adam(
            [
                {"params": actor_params, "lr": actor_lr},
                {"params": critic_params, "lr": critic_lr},
            ]
        )

        # Task creation actor (#7/#8) — separate optimizer, separate loss signal
        self.task_creation_actor = task_creation_actor
        self.lambda_creation_scorer = lambda_creation_scorer
        self.lambda_creation_factorizer = lambda_creation_factorizer
        self.lambda_creation_kl = lambda_creation_kl
        self.edge_cost_manager = edge_cost_manager
        self.creation_optimizer: optim.Adam | None
        if task_creation_actor is not None:
            self.creation_optimizer = optim.Adam(task_creation_actor.parameters(), lr=lr_creation)
        else:
            self.creation_optimizer = None

    def select_action(
        self,
        state_dict: Dict[str, np.ndarray],
        memory: Memory,
        robot_mask: np.ndarray | None = None,
    ) -> tuple[int, list[float], float]:
        """Select an action using the current policy and record the experience into memory."""
        state_dict_tensor = self._state_dict_to_tensor(state_dict)

        if robot_mask is not None:
            robot_mask_tensor = torch.tensor(robot_mask, dtype=torch.bool).to(self.device)
        else:
            robot_mask_tensor = None

        with torch.no_grad():
            action, log_prob, action_probs, entropy = self.policy_old.select_action(
                state_dict_tensor, robot_mask_tensor
            )

        memory.state_dicts.append(state_dict)
        memory.actions.append(action)
        memory.logprobs.append(log_prob.item())
        memory.robot_masks.append(robot_mask)

        self.policy.record_action(action)

        return action, action_probs, entropy

    def select_action_no_store(
        self, state_dict: Dict[str, np.ndarray], robot_mask: np.ndarray | None = None
    ) -> tuple[int, float, list[float], float]:
        """Select a stochastic action without writing to a Memory buffer, for callers that may reject the assignment before committing it."""
        state_dict_tensor = self._state_dict_to_tensor(state_dict)
        if robot_mask is not None:
            robot_mask_tensor = torch.tensor(robot_mask, dtype=torch.bool).to(self.device)
        else:
            robot_mask_tensor = None

        with torch.no_grad():
            action, log_prob, action_probs, entropy = self.policy_old.select_action(
                state_dict_tensor, robot_mask_tensor
            )

        return action, log_prob.item(), action_probs, entropy

    def select_action_greedy(
        self, state_dict: Dict[str, np.ndarray], robot_mask: np.ndarray | None = None
    ) -> tuple[int, list[float], float]:
        """Select an action greedily (for deployment/evaluation)."""
        state_dict_tensor = self._state_dict_to_tensor(state_dict)

        if robot_mask is not None:
            robot_mask_tensor = torch.tensor(robot_mask, dtype=torch.bool).to(self.device)
        else:
            robot_mask_tensor = None

        with torch.no_grad():
            action, _, action_probs, entropy = self.policy.select_action(
                state_dict_tensor, robot_mask_tensor, deterministic=True
            )

        return action, action_probs, entropy

    def score_and_rank_tasks(
        self,
        pending_tasks,
        state_dict: Dict[str, np.ndarray],
        current_time: float,
        temperature: float = 1.0,
    ) -> List:
        """Score and rank pending tasks using the context-aware scorer with stochastic sampling."""
        if not pending_tasks or len(pending_tasks) <= 1:
            return pending_tasks

        task_features = np.stack([t.get_features(current_time) for t in pending_tasks])
        task_features_tensor = torch.tensor(task_features, dtype=torch.float32).to(self.device)
        state_tensor = self._state_dict_to_tensor(state_dict)

        with torch.no_grad():
            graph_embedding, fleet_embedding = self.policy.encode_context(state_tensor)
            base_scores = self.policy.score_tasks(
                task_features_tensor, graph_embedding, fleet_embedding
            )
            if temperature > 0:
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(base_scores).clamp(min=1e-8)))
                noisy_scores = base_scores + temperature * gumbel_noise
                _, indices = noisy_scores.sort(descending=True)
            else:
                _, indices = base_scores.sort(descending=True)

        indices_np = indices.detach().cpu().numpy()
        ranked = [pending_tasks[i] for i in indices_np]

        base_scores_np = base_scores.detach().cpu().numpy()
        for rank, task_idx in enumerate(indices_np):
            task = pending_tasks[task_idx]
            task.queue_position = rank
            task.learned_score = float(base_scores_np[task_idx])

        return ranked

    def compute_ranking_loss(
        self,
        memory: "Memory",
        state_dict_tensors: List[Dict[str, torch.Tensor]],
        advantages: torch.Tensor,
        context_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Compute a margin ranking loss so tasks that led to higher advantages receive higher scores."""
        total_loss = torch.tensor(0.0, device=self.device)
        num_pairs = 0

        # Prefer same-step groups; fall back to one cross-rollout group when none exist (e.g. single-robot settings).
        all_indices = list(range(min(len(advantages), len(state_dict_tensors))))
        if memory.step_assignment_groups:
            groups = [
                [idx for idx in g if 0 <= idx < len(advantages) and idx < len(state_dict_tensors)]
                for g in memory.step_assignment_groups
            ]
            has_same_step_pairs = any(len(g) >= 2 for g in groups)
        else:
            groups = []
            has_same_step_pairs = False

        if not has_same_step_pairs and len(all_indices) >= 2:
            # TEMPORARY single-robot fallback: noisier cross-rollout pairs beat no gradient; remove once multi-robot forms same-step pairs.
            groups = [all_indices]

        for group_indices in groups:
            if len(group_indices) < 2:
                continue

            group_scores = []
            group_advs = []
            for idx in group_indices:
                sd = state_dict_tensors[idx]
                if context_cache is not None and idx in context_cache:
                    graph_emb, fleet_emb = context_cache[idx]
                else:
                    graph_emb, fleet_emb = self.policy.encode_context(sd)
                score = self.policy.score_tasks(
                    sd["task_features"].unsqueeze(0), graph_emb, fleet_emb
                ).squeeze(0)
                group_scores.append(score)
                group_advs.append(advantages[idx])

            scores = torch.stack(group_scores, dim=0)
            advs = torch.stack(group_advs, dim=0)

            pair_indices = self._sample_group_pairs(
                group_size=len(group_indices), max_pairs=self.ranking_max_pairs_per_group
            )
            for i, j in pair_indices:
                adv_delta = advs[i] - advs[j]
                if torch.abs(adv_delta).item() <= self.ranking_min_adv_gap:
                    continue
                target = torch.sign(adv_delta).view(1)
                margin_loss = F.margin_ranking_loss(
                    scores[i].view(1), scores[j].view(1), target, margin=0.1
                )
                total_loss = total_loss + margin_loss
                num_pairs += 1

        if num_pairs == 0:
            return torch.tensor(0.0, device=self.device)
        return total_loss / num_pairs

    def _sample_group_pairs(self, group_size: int, max_pairs: int) -> List[Tuple[int, int]]:
        """Enumerate or subsample pair indices for one assignment group."""
        if group_size < 2:
            return []

        all_pairs = [(i, j) for i in range(group_size) for j in range(i + 1, group_size)]
        if len(all_pairs) <= max_pairs:
            return all_pairs

        perm = torch.randperm(len(all_pairs), device=self.device)[:max_pairs].tolist()
        return [all_pairs[k] for k in perm]

    def update_task_creation_actor(self) -> torch.Tensor:
        """Train the task creation actor on completion credits accumulated since the last call, using its own optimizer."""
        if self.task_creation_actor is None or self.creation_optimizer is None:
            return torch.tensor(0.0, device=self.device)

        loss = self.task_creation_actor.compute_creation_loss(
            scorer_loss_coef=self.lambda_creation_scorer,
            factorizer_loss_coef=self.lambda_creation_factorizer,
            kl_coef=self.lambda_creation_kl,
        )

        if loss.requires_grad:
            self.creation_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.task_creation_actor.parameters()), 0.5)
            self.creation_optimizer.step()

        return loss

    def update(self, memory: Memory, next_state_dict: Dict[str, np.ndarray] | None = None):
        """Update the policy using PPO with GAE advantages."""
        # Ensure policy is in train mode for gradient updates; policy_old stays in eval.
        self.policy.train()

        old_actions = torch.tensor(memory.actions, dtype=torch.long).to(self.device)
        old_logprobs = torch.tensor(memory.logprobs, dtype=torch.float32).to(self.device)
        rewards_tensor = torch.tensor(memory.rewards, dtype=torch.float32).to(self.device)

        state_dict_tensors = [self._state_dict_to_tensor(sd) for sd in memory.state_dicts]

        # Backfill episode_task_features for de-biasing (not filled during rollout since policy_old is used).
        if self.use_debiasing:
            self.policy.episode_task_features = [
                sd["task_features"].detach() for sd in state_dict_tensors
            ]

        robot_mask_tensors: list[torch.Tensor | None] = []
        for mask in memory.robot_masks:
            if mask is not None:
                robot_mask_tensors.append(torch.tensor(mask, dtype=torch.bool).to(self.device))
            else:
                robot_mask_tensors.append(None)

        with torch.no_grad():
            _, values, _, _, _, _ = self.policy.evaluate_actions(
                state_dict_tensors, old_actions, robot_mask_tensors
            )
            values = values.squeeze(-1)
            next_values, chain_mask = self._bootstrap_values(
                memory, values, next_state_dict, robot_mask_tensors
            )

        # GAE advantages on raw reward scale; critic trains on raw returns, actor sees normalized advantages.
        raw_advantages = self._compute_gae(
            rewards_tensor, values, next_values, chain_mask, memory.is_terminals
        )

        returns = (raw_advantages + values).detach()  # discounted return targets for critic

        # Normalize advantages for actor only; skip scaling when adv_std is below threshold (no reward signal).
        adv_std = raw_advantages.std()
        if adv_std > self.min_adv_std:
            advantages = (raw_advantages - raw_advantages.mean()) / (adv_std + 1e-7)
        else:
            advantages = (
                raw_advantages - raw_advantages.mean()
            )  # mean-center only; scaling would amplify noise

        self.logger.info(f"  Starting PPO update ({self.K_epochs} epochs)...")

        for epoch in range(self.K_epochs):
            # raw_logits are gradient-connected for de-biasing; embeddings reused by compute_ranking_loss.
            logprobs, state_values, dist_entropy, raw_logits, graph_emb_batch, fleet_emb_batch = (
                self.policy.evaluate_actions(state_dict_tensors, old_actions, robot_mask_tensors)
            )

            state_values = state_values.squeeze(-1).clone()

            # Context cache maps memory index → (graph_emb, fleet_emb) to skip redundant GNN passes in ranking loss.
            context_cache = {
                i: (graph_emb_batch[i], fleet_emb_batch[i]) for i in range(graph_emb_batch.shape[0])
            }

            ratios = torch.exp(logprobs - old_logprobs.detach())
            clip_fraction = (torch.abs(ratios - 1.0) > self.eps_clip).float().mean()

            surr1 = ratios * advantages
            clipped_ratios = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip)
            surr2 = clipped_ratios * advantages

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = 0.5 * self.MseLoss(state_values, returns)
            entropy_loss = -self.entropy_coef * dist_entropy.mean()

            # De-biasing loss — pass live logits so gradients reach GNN encoders
            if self.use_debiasing:
                fresh_logits_list = list(raw_logits.unbind(0))
                debias_loss, debias_breakdown = self.policy.compute_debias_loss(
                    fresh_logits=fresh_logits_list
                )
            else:
                debias_loss = torch.tensor(0.0, device=logprobs.device, dtype=logprobs.dtype)
                debias_breakdown = {}

            # Ranking loss for task scorer (#6) — uses cached embeddings
            ranking_loss = self.compute_ranking_loss(
                memory, state_dict_tensors, advantages, context_cache=context_cache
            )

            # Combined loss: actor + critic + entropy + ranking (critic weighted lower to prevent dominance)
            actor_combined = actor_loss + entropy_loss + (self.lambda_ranking * ranking_loss)
            critic_scaled = self.critic_coef * critic_loss
            loss = actor_combined + critic_scaled + debias_loss

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(list(self.policy.parameters()), 0.5)
            self.optimizer.step()

            self.logger.info(
                f"    Epoch {epoch + 1}/{self.K_epochs}: "
                f"Loss={loss.item():.4f} | "
                f"Actor={actor_loss.item():.4f} | "
                f"Critic={critic_loss.item():.4f} | "
                f"Entropy={entropy_loss.item():.4f} | "
                f"Ranking={ranking_loss.item():.4f}"
                + (f" | Debias={debias_loss.item():.4f}" if self.use_debiasing else "")
            )

            if epoch == 0:
                self.last_loss_info = {
                    "total_loss": loss.item(),
                    "actor_loss": actor_loss.item(),
                    "critic_loss": critic_loss.item(),
                    "entropy_loss": entropy_loss.item(),
                    "ranking_loss": ranking_loss.item(),
                    "debias_loss": debias_loss.item() if self.use_debiasing else 0.0,
                    "clip_fraction": clip_fraction.item(),
                    "grad_norm": float(grad_norm),
                    # Advantage diagnostics: low adv_std means sparse/no rewards this rollout
                    "adv_std_raw": float(adv_std.item()),
                    "returns_mean": float(returns.mean().item()),
                    "returns_std": float(returns.std().item()),
                    **debias_breakdown,
                }

        self.logger.info("  PPO update completed.")

        creation_loss = self.update_task_creation_actor()
        if creation_loss.item() != 0.0:
            self.logger.info(f"  Creation actor loss: {creation_loss.item():.4f}")
        self.last_loss_info["creation_loss"] = creation_loss.item()

        # Refresh input stats after optimising so rollout (policy_old) and next update see identical normalisation.
        self._update_input_stats(state_dict_tensors, old_actions, robot_mask_tensors)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.policy_old.eval()

        self.policy.reset_episode_tracking()

    def _update_input_stats(
        self,
        state_dict_tensors: List[Dict[str, torch.Tensor]],
        actions: torch.Tensor,
        robot_mask_tensors: List[torch.Tensor | None],
    ) -> None:
        """Run one no-grad forward pass with every FeatureNormalizer collecting running stats."""
        normalizers = [m for m in self.policy.modules() if isinstance(m, FeatureNormalizer)]
        for norm in normalizers:
            norm.collecting = True
        try:
            with torch.no_grad():
                self.policy.evaluate_actions(state_dict_tensors, actions, robot_mask_tensors)
        finally:
            for norm in normalizers:
                norm.collecting = False

    def _bootstrap_values(
        self,
        memory: Memory,
        values: torch.Tensor,
        next_state_dict: Dict[str, np.ndarray] | None,
        robot_mask_tensors: List[torch.Tensor | None],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return per-entry bootstrap values and λ-chain masks from memory.bootstrap_states."""
        T = len(values)
        boot = memory.bootstrap_states or [None] * T
        if len(boot) != T:
            raise ValueError(f"bootstrap_states has {len(boot)} entries, expected {T}")

        # An entry with no stored state that is last in the buffer bootstraps from the rollout end.
        bootstrap_from = {}
        for t, state in enumerate(boot):
            if state is not None:
                bootstrap_from[t] = state
            elif t == T - 1:
                bootstrap_from[t] = next_state_dict

        cut = list(bootstrap_from)
        next_values = torch.cat([values[1:], values.new_zeros(1)])
        next_values[cut] = 0.0  # rollout end with no next_state_dict keeps the old zero bootstrap
        chain_mask = torch.ones(T, dtype=torch.float32, device=self.device)
        chain_mask[cut] = 0.0

        explicit = {t: s for t, s in bootstrap_from.items() if s is not None}
        if explicit:
            idx = list(explicit)
            _, boot_values, _, _, _, _ = self.policy.evaluate_actions(
                [self._state_dict_to_tensor(s) for s in explicit.values()],
                torch.zeros(len(idx), dtype=torch.long, device=self.device),
                [robot_mask_tensors[t] for t in idx],
            )
            next_values[idx] = boot_values.squeeze(-1)

        return next_values, chain_mask

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        chain_mask: torch.Tensor,
        is_terminals: List[bool],
    ) -> torch.Tensor:
        """Compute Generalized Advantage Estimation (GAE) advantages via a reverse scan over TD-error deltas."""
        T = len(rewards)

        # Terminals cut both the bootstrap and the λ-chain; chain_mask cuts only the chain.
        not_terminal = (~torch.tensor(is_terminals, dtype=torch.bool, device=self.device)).float()
        deltas = rewards + self.gamma * not_terminal * next_values - values
        chain = (chain_mask * not_terminal).tolist()

        # Each term depends on the next, so this reverse scan can't be parallelised without a parallel-scan algorithm.
        advantages = torch.zeros(T, dtype=torch.float32, device=self.device)
        gae = 0.0
        coeff = self.gamma * self.lambda_gae
        for t in reversed(range(T)):
            gae = deltas[t].item() + coeff * chain[t] * gae
            advantages[t] = gae

        return advantages

    def _state_dict_to_tensor(self, state_dict: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        """Convert numpy state dict to tensor dict, clamping extreme values."""
        tensor_dict = {}
        int64_keys = {"node_categorical", "edge_index", "edge_node_indices"}

        for key, value in state_dict.items():
            if isinstance(value, np.ndarray):
                if key in int64_keys:
                    tensor_dict[key] = torch.tensor(value, dtype=torch.int64).to(self.device)
                else:
                    value = np.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
                    tensor_dict[key] = torch.tensor(value, dtype=torch.float32).to(self.device)
            else:
                tensor_dict[key] = value

        return tensor_dict

    def save(self, filepath: str, edge_cost_manager: Optional[Any] = None):
        """Save all trainable system components available to PPO."""
        edge_cost_manager = edge_cost_manager or self.edge_cost_manager
        payload = {
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.task_creation_actor is not None:
            payload["task_creation_actor_state_dict"] = self.task_creation_actor.state_dict()
            payload["task_creation_actor_meta"] = {
                "reward_baseline": getattr(self.task_creation_actor, "_reward_baseline", 0.0),
                "baseline_alpha": getattr(self.task_creation_actor, "_baseline_alpha", 0.05),
            }
            if self.creation_optimizer is not None:
                payload["creation_optimizer_state_dict"] = self.creation_optimizer.state_dict()
        if edge_cost_manager is not None and hasattr(edge_cost_manager, "state_dict"):
            payload["edge_cost_manager_state_dict"] = edge_cost_manager.state_dict()
        torch.save(payload, filepath)

    def load(self, filepath: str, edge_cost_manager: Optional[Any] = None):
        """Load checkpoint, accepting older policy-only checkpoints."""
        edge_cost_manager = edge_cost_manager or self.edge_cost_manager
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.policy_old.load_state_dict(checkpoint["policy_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.task_creation_actor is not None and "task_creation_actor_state_dict" in checkpoint:
            self.task_creation_actor.load_state_dict(checkpoint["task_creation_actor_state_dict"])
            meta = checkpoint.get("task_creation_actor_meta", {})
            self.task_creation_actor._reward_baseline = meta.get("reward_baseline", 0.0)
            self.task_creation_actor._baseline_alpha = meta.get(
                "baseline_alpha",
                getattr(self.task_creation_actor, "_baseline_alpha", 0.05),
            )
        elif self.task_creation_actor is not None:
            self.logger.warning(
                "Checkpoint has no task_creation_actor_state_dict; actor left at initialization"
            )

        if self.creation_optimizer is not None and "creation_optimizer_state_dict" in checkpoint:
            self.creation_optimizer.load_state_dict(checkpoint["creation_optimizer_state_dict"])

        if edge_cost_manager is not None and "edge_cost_manager_state_dict" in checkpoint:
            edge_cost_manager.load_state_dict(checkpoint["edge_cost_manager_state_dict"])

    def get_last_loss_info(self) -> Dict:
        """Get last training loss breakdown."""
        return getattr(self, "last_loss_info", {})
