"""Losses for per-user node-score: BCE, Pairwise ranking (BPR), a softmax over the nodes and a multinomial logit."""

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
import torch.nn.functional as F

from activitygraphs.config import LossConfig
from activitygraphs.datasets.batch import UserBatch


class LossFn(Protocol):
    """Signature of a loss function over a batch's logits."""

    def __call__(
        self, logits: torch.Tensor, batch: UserBatch, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return the scalar loss for ``logits`` against the labels in ``batch``."""


@dataclass(frozen=True)
class Loss:
    """A loss function with the validation metric and direction that checkpointing monitors."""

    name: str
    loss_fn: LossFn
    monitor: str
    monitor_mode: Literal["min", "max"]


def build_loss(cfg: LossConfig, max_recall_k: int) -> Loss:
    """Build the loss selected by ``cfg.type``, over the ``[num_users, num_nodes]`` grid of a ``UserBatch``."""
    if cfg.type == "bce":
        return _build_bce_loss()
    if cfg.type == "bpr":
        return _build_bpr_loss(cfg, max_recall_k)
    if cfg.type == "softmax":
        return _build_softmax_loss(max_recall_k)
    if cfg.type == "multinomial":
        return _build_multinomial_loss(max_recall_k)

    raise ValueError(f"Unknown loss type {cfg.type}")


def _build_bce_loss() -> Loss:
    return Loss(name="bce", loss_fn=_bce_loss, monitor="val_bce", monitor_mode="min")


def _bce_loss(
    logits: torch.Tensor,
    batch: UserBatch,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Standard BCE loss with logits, over the ``[num_users, num_nodes]`` grid of scores."""
    return F.binary_cross_entropy_with_logits(logits, batch.visited.float())


def _build_bpr_loss(cfg: LossConfig, max_recall_k: int) -> Loss:
    def _uniform_bpr_loss(
        logits: torch.Tensor, batch: UserBatch, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        return _bpr_loss(logits, batch.visited, cfg.n_pairs, generator=generator)

    def _hard_neg_bpr_loss(
        logits: torch.Tensor, batch: UserBatch, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        near_home = batch.home_hops <= cfg.is_near_threshold
        return _bpr_loss(logits, batch.visited, cfg.n_pairs, near_home, generator)

    def _rank_bpr_loss(
        logits: torch.Tensor, batch: UserBatch, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        pos_mask = batch.visited > 0.5
        neg_weight = _rank_negative_weight(logits, ~pos_mask, cfg.rank_scale, cfg.uniform_share)
        return _dense_bpr_loss(logits, pos_mask.float(), neg_weight, cfg.n_pairs, generator)

    loss_fns = {"uniform": _uniform_bpr_loss, "hard": _hard_neg_bpr_loss, "rank": _rank_bpr_loss}
    return Loss(
        name="bpr", loss_fn=loss_fns[cfg.neg_sampler], monitor=f"val_avg_recall@{max_recall_k}", monitor_mode="max"
    )


def _build_softmax_loss(max_recall_k: int) -> Loss:
    return Loss(name="softmax", loss_fn=_softmax_loss, monitor=f"val_avg_recall@{max_recall_k}", monitor_mode="max")


def _softmax_loss(
    logits: torch.Tensor,
    batch: UserBatch,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean negative log-probability of each visited node, in a softmax over that node and the user's unvisited nodes.

    Args:
        logits: Score of every node for every user, ``[num_users, num_nodes]``.
        batch: The batch whose visits label ``logits``.
        generator: Unused, as the loss draws no sample.

    Returns:
        Scalar loss, the mean over every visited node of every user. A batch without a visit gives a zero still
        attached to ``logits``.
    """
    pos_mask = batch.visited > 0.5
    if not pos_mask.any():
        return logits.sum() * 0.0

    neg_logits = logits.masked_fill(pos_mask, float("-inf"))
    neg_logsumexp = torch.logsumexp(neg_logits, dim=1, keepdim=True)
    log_probs = logits - torch.logaddexp(logits, neg_logsumexp)

    return -log_probs[pos_mask].mean()


def _build_multinomial_loss(max_recall_k: int) -> Loss:
    return Loss(
        name="multinomial", loss_fn=_multinomial_loss, monitor=f"val_avg_recall@{max_recall_k}", monitor_mode="max"
    )


def _multinomial_loss(
    logits: torch.Tensor,
    batch: UserBatch,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean negative log-probability of each visited node other than home, in a softmax over every node but home.

    Each visit is one choice among all the nodes of the user other than home, the other visited nodes included.

    Args:
        logits: Score of every node for every user, ``[num_users, num_nodes]``.
        batch: The batch whose visits and home nodes label ``logits``.
        generator: Unused, as the loss draws no sample.

    Returns:
        Scalar loss, the mean over every visited node other than home of every user. A batch without such a visit
        gives a zero still attached to ``logits``.
    """
    is_home = batch.is_home.bool()
    pos_mask = (batch.visited > 0.5) & ~is_home
    if not pos_mask.any():
        return logits.sum() * 0.0

    away_logits = logits.masked_fill(is_home, float("-inf"))
    log_probs = torch.log_softmax(away_logits, dim=1)

    return -log_probs[pos_mask].mean()


def _bpr_loss(
    scores: torch.Tensor,
    y: torch.Tensor,
    n_pairs: int,
    neg_restrict: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean BPR loss over ``n_pairs`` sampled (v+, v-) pairs per user, over a grid of per-user scores.

    Args:
        scores: Score of every node for every user, ``[num_users, num_nodes]``.
        y: Visit labels aligned with ``scores``.
        n_pairs: Pairs drawn per user.
        neg_restrict: Boolean mask aligned with ``scores`` of the nodes a negative may be drawn from, e.g. near home
            for hard negatives. A user whose restricted pool is empty draws from every unvisited node.
        generator: Generator of the pair sampling.

    Returns:
        Scalar loss. Users with no positives are dropped.
    """
    pos_mask = y > 0.5
    neg_mask = ~pos_mask
    if neg_restrict is not None:
        neg_mask = _restrict_negatives(neg_mask, neg_restrict)

    return _dense_bpr_loss(scores, pos_mask.float(), neg_mask.float(), n_pairs, generator)


def _restrict_negatives(neg_mask: torch.Tensor, neg_restrict: torch.Tensor) -> torch.Tensor:
    """Return the ``[B, N]`` mask ``neg_mask`` restricted to ``neg_restrict``.

    A user whose restricted pool is empty keeps every node of ``neg_mask``.
    """
    restricted = neg_mask & neg_restrict
    empty = ~restricted.any(dim=1, keepdim=True)

    return torch.where(empty, neg_mask, restricted)


def _rank_negative_weight(
    scores: torch.Tensor, neg_mask: torch.Tensor, rank_scale: float, uniform_share: float
) -> torch.Tensor:
    """Weight of drawing each unvisited node as a negative, by the rank of its score among the user's unvisited nodes.

    Args:
        scores: Score of every node for every user, ``[num_users, num_nodes]``.
        neg_mask: Boolean mask aligned with ``scores`` of the nodes a negative may be drawn from.
        rank_scale: The rest of the weight goes to the node at rank ``r`` among the nodes of ``neg_mask``, from 0 for
            the highest score, in proportion to ``exp(-r / rank_scale)``.
        uniform_share: Share of the weight spread evenly over the nodes of ``neg_mask``, from 0 to 1.

    Returns:
        Tensor of non-negative weights aligned with ``scores``, with no gradient. Each row with a node in ``neg_mask``
        sums to 1, and every other row is zero.
    """
    neg_scores = scores.detach().masked_fill(~neg_mask, float("-inf"))
    order = neg_scores.argsort(dim=1, descending=True)
    positions = torch.arange(scores.shape[1], device=scores.device).expand_as(order)
    ranks = torch.empty_like(order).scatter_(1, order, positions)

    neg_weight = neg_mask.float()
    rank_weight = torch.exp(-ranks.float() / rank_scale) * neg_weight
    rank_weight = rank_weight / rank_weight.sum(dim=1, keepdim=True).clamp_min(1e-12)
    uniform_weight = neg_weight / neg_weight.sum(dim=1, keepdim=True).clamp_min(1.0)

    return uniform_share * uniform_weight + (1.0 - uniform_share) * rank_weight


def _dense_bpr_loss(
    scores: torch.Tensor,
    pos_weight: torch.Tensor,
    neg_weight: torch.Tensor,
    n_pairs: int = 128,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Mean BPR loss over ``n_pairs`` (positive, negative) pairs sampled per row of a dense score matrix.

    Args:
        scores: Candidate scores, ``[n_rows, n_candidates]``.
        pos_weight: Non-negative weight of drawing each candidate as the positive of its row, ``[n_rows,
            n_candidates]``; a zero excludes the candidate.
        neg_weight: The same for the negative of the pair.
        n_pairs: Pairs drawn per row, so rows are weighted equally regardless of how many positives they hold.
        generator: Generator of the pair sampling.

    Returns:
        Scalar loss. Rows without both a positive and a negative are dropped; when no row has both, the loss is zero
        and still attached to ``scores``.
    """
    has_pairs = (pos_weight > 0).any(dim=1) & (neg_weight > 0).any(dim=1)
    if not has_pairs.any():
        return scores.sum() * 0.0  # keep Autodiff graph connected, zero-out loss

    row_scores = scores[has_pairs]
    pos_idx = torch.multinomial(pos_weight[has_pairs], n_pairs, replacement=True, generator=generator)
    neg_idx = torch.multinomial(neg_weight[has_pairs], n_pairs, replacement=True, generator=generator)

    diff = row_scores.gather(1, pos_idx) - row_scores.gather(1, neg_idx)  # [n_rows_with_pairs, n_pairs]
    return -F.logsigmoid(diff).mean()
