from typing import Dict

import numpy as np


class PolicyInspector:
    """Summarise policy weight statistics and flag stalled learning."""

    def __init__(self, policy):
        self.policy = policy

    def get_weight_stats(self) -> Dict:
        stats = {}
        for name, param in self.policy.named_parameters():
            if param.requires_grad:
                w = param.data.cpu().numpy()
                stats[name] = {
                    "shape": tuple(w.shape),
                    "mean": float(np.mean(w)),
                    "std": float(np.std(w)),
                    "min": float(np.min(w)),
                    "max": float(np.max(w)),
                    "norm": float(np.linalg.norm(w)),
                    "dead_ratio": float(np.mean(w == 0)),  # Frozen/dead weights
                }
        return stats

    def log_learning_state(self, logger, loss_info: Dict, iteration: int):
        weight_stats = self.get_weight_stats()

        frozen_params = sum(1 for name, stats in weight_stats.items() if stats["dead_ratio"] > 0.5)
        total_params = len(weight_stats)

        avg_norm = np.mean([stats["norm"] for stats in weight_stats.values()])
        avg_mean = np.mean([abs(stats["mean"]) for stats in weight_stats.values()])

        actor_loss = loss_info.get("actor_loss", 0)
        critic_loss = loss_info.get("critic_loss", 0)
        grad_norm = loss_info.get("grad_norm", 0)

        logger.info(
            f"[POLICY STATE iter={iteration}] "
            f"Weights: norm={avg_norm:.3f} mean={avg_mean:.3f} frozen={frozen_params}/{total_params} | "
            f"Loss: actor={actor_loss:.4f} critic={critic_loss:.2f} | "
            f"Grad: norm={grad_norm:.2f}"
        )

        if frozen_params > total_params * 0.5:
            logger.warning(
                f"  [WARNING] Many frozen weights ({frozen_params}/{total_params}) - learning has stalled!"
            )

        if grad_norm > 10:
            logger.warning(
                f"  [WARNING] High gradient norm ({grad_norm:.2f}); inspect training stability."
            )

        if actor_loss == 0.0:
            logger.warning("  [WARNING] Zero actor loss - policy not receiving advantage signal!")

        if critic_loss > 100:
            logger.warning(
                f"  [WARNING] High critic loss ({critic_loss:.2f}) - value function unstable!"
            )
