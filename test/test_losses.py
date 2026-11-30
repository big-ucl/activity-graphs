from types import SimpleNamespace
from typing import cast

import pytest
import torch

from activitygraphs.config import LossConfig
from activitygraphs.datasets.batch import UserBatch
from activitygraphs.training.losses import (
    _bpr_loss,
    _dense_bpr_loss,
    _multinomial_loss,
    _rank_negative_weight,
    _softmax_loss,
    build_loss,
)


def test_bpr_zero_when_perfectly_ranked():
    # one user, positives all score far above negatives -> loss ~ 0
    scores = torch.tensor([[10.0, 10.0, -10.0, -10.0]])
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert _bpr_loss(scores, y, n_pairs=64).item() < 1e-3


def test_bpr_large_when_inverted():
    scores = torch.tensor([[-10.0, -10.0, 10.0, 10.0]])
    y = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert _bpr_loss(scores, y, n_pairs=64).item() > 5.0


def test_bpr_invariant_to_per_user_constant():
    # the defining property (and why calibration is lost): adding c to a user's scores
    # leaves the loss unchanged
    scores = torch.randn(1, 8)
    y = (torch.rand(1, 8) > 0.5).float()
    y[0, 0] = 1
    y[0, 1] = 0
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    a = _bpr_loss(scores, y, n_pairs=32, generator=g1)
    b = _bpr_loss(scores + 3.7, y, n_pairs=32, generator=g2)
    torch.testing.assert_close(a, b)


def test_bpr_skips_users_without_positives():
    # user 1 has no positives -> contributes nothing, no crash
    scores = torch.randn(2, 4)
    y = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    assert _bpr_loss(scores, y, n_pairs=16).isfinite()


def test_hard_negatives_are_drawn_near_home_only():
    """With every far node scored above the positive, only the near negatives keep the hard loss small."""
    scores = torch.tensor([[5.0, 0.0, 10.0, 10.0]])
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    near_home = torch.tensor([[True, True, False, False]])

    assert _bpr_loss(scores, y, n_pairs=64, neg_restrict=near_home).item() < 0.01
    assert _bpr_loss(scores, y, n_pairs=64).item() > 1.0


def test_hard_negatives_fall_back_to_every_unvisited_node_when_none_is_near():
    scores = torch.tensor([[5.0, 0.0, 10.0, 10.0]])
    y = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    nowhere = torch.zeros(1, 4, dtype=torch.bool)

    restricted = _bpr_loss(scores, y, n_pairs=64, neg_restrict=nowhere, generator=torch.Generator().manual_seed(0))
    unrestricted = _bpr_loss(scores, y, n_pairs=64, generator=torch.Generator().manual_seed(0))

    torch.testing.assert_close(restricted, unrestricted)


def test_bpr_selects_checkpoints_on_the_average_recall_at_the_budget():
    loss = build_loss(LossConfig(type="bpr"), max_recall_k=50)
    assert (loss.monitor, loss.monitor_mode) == ("val_avg_recall@50", "max")


def test_softmax_selects_checkpoints_on_the_average_recall_at_the_budget():
    loss = build_loss(LossConfig(type="softmax"), max_recall_k=50)
    assert (loss.monitor, loss.monitor_mode) == ("val_avg_recall@50", "max")


def _visits_batch(visited: torch.Tensor) -> UserBatch:
    return cast(UserBatch, SimpleNamespace(visited=visited))


class TestSoftmaxLoss:
    def test_each_visit_competes_with_the_unvisited_nodes_alone(self):
        logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
        visited = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

        loss = _softmax_loss(logits, _visits_batch(visited))
        neg_logsumexp = torch.logsumexp(torch.tensor([0.0, -1.0]), dim=0)
        expected = -torch.stack([
            2.0 - torch.logaddexp(torch.tensor(2.0), neg_logsumexp),
            1.0 - torch.logaddexp(torch.tensor(1.0), neg_logsumexp),
        ]).mean()

        assert loss == pytest.approx(float(expected), abs=1e-6)

    def test_it_is_invariant_to_a_per_user_constant(self):
        logits = torch.randn(2, 6)
        visited = torch.tensor([[1.0, 0, 0, 1, 0, 0], [0, 1.0, 0, 0, 0, 0]])

        shifted = logits + torch.tensor([[3.7], [-2.0]])

        torch.testing.assert_close(
            _softmax_loss(logits, _visits_batch(visited)), _softmax_loss(shifted, _visits_batch(visited))
        )

    def test_a_batch_without_a_visit_gives_a_zero_attached_to_the_logits(self):
        logits = torch.zeros(2, 3, requires_grad=True)
        loss = _softmax_loss(logits, _visits_batch(torch.zeros(2, 3)))

        assert float(loss.detach()) == 0.0
        assert loss.requires_grad


def test_multinomial_selects_checkpoints_on_the_average_recall_at_the_budget():
    loss = build_loss(LossConfig(type="multinomial"), max_recall_k=50)
    assert (loss.monitor, loss.monitor_mode) == ("val_avg_recall@50", "max")


def _home_visits_batch(visited: torch.Tensor, home_node: torch.Tensor) -> UserBatch:
    is_home = torch.nn.functional.one_hot(home_node, visited.shape[1]).bool()
    return cast(UserBatch, SimpleNamespace(visited=visited, is_home=is_home))


class TestMultinomialLoss:
    def test_each_away_visit_competes_with_every_node_but_home(self):
        logits = torch.tensor([[5.0, 2.0, 1.0, 0.0, -1.0]])
        visited = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])

        loss = _multinomial_loss(logits, _home_visits_batch(visited, torch.tensor([0])))
        log_probs = torch.log_softmax(torch.tensor([2.0, 1.0, 0.0, -1.0]), dim=0)
        expected = -log_probs[:2].mean()

        assert loss == pytest.approx(float(expected), abs=1e-6)

    def test_it_ignores_the_score_of_home(self):
        logits = torch.randn(2, 5)
        visited = torch.tensor([[1.0, 0, 1, 0, 0], [0, 1.0, 1, 0, 1]])
        batch = _home_visits_batch(visited, torch.tensor([0, 1]))

        raised_home = logits.clone()
        raised_home[0, 0] += 10.0
        raised_home[1, 1] -= 10.0

        torch.testing.assert_close(_multinomial_loss(logits, batch), _multinomial_loss(raised_home, batch))

    def test_it_is_invariant_to_a_per_user_constant(self):
        logits = torch.randn(2, 6)
        visited = torch.tensor([[1.0, 0, 0, 1, 0, 0], [0, 1.0, 0, 0, 1, 0]])
        batch = _home_visits_batch(visited, torch.tensor([0, 1]))

        shifted = logits + torch.tensor([[3.7], [-2.0]])

        torch.testing.assert_close(_multinomial_loss(logits, batch), _multinomial_loss(shifted, batch))

    def test_a_batch_with_home_visits_alone_gives_a_zero_attached_to_the_logits(self):
        logits = torch.zeros(2, 3, requires_grad=True)
        visited = torch.tensor([[1.0, 0, 0], [0, 0, 1.0]])
        loss = _multinomial_loss(logits, _home_visits_batch(visited, torch.tensor([0, 2])))

        assert float(loss.detach()) == 0.0
        assert loss.requires_grad


class TestRankNegativeWeight:
    def test_the_weight_falls_with_the_rank_among_the_unvisited_nodes(self):
        scores = torch.tensor([[9.0, 1.0, 3.0, 2.0, 5.0]])
        neg_mask = torch.tensor([[False, True, True, True, True]])

        weight = _rank_negative_weight(scores, neg_mask, rank_scale=1.0, uniform_share=0.0)
        rank_weight = torch.exp(-torch.tensor([3.0, 1.0, 2.0, 0.0]))

        torch.testing.assert_close(weight[0, 1:], rank_weight / rank_weight.sum())
        assert weight[0, 0] == 0.0

    def test_a_uniform_share_of_one_is_uniform_over_the_unvisited_nodes(self):
        scores = torch.randn(2, 4)
        neg_mask = torch.tensor([[True, True, False, True], [True, False, False, False]])

        weight = _rank_negative_weight(scores, neg_mask, rank_scale=50.0, uniform_share=1.0)

        torch.testing.assert_close(weight, neg_mask.float() / neg_mask.sum(dim=1, keepdim=True))

    def test_every_row_with_an_unvisited_node_sums_to_one(self):
        scores = torch.randn(3, 6)
        neg_mask = torch.rand(3, 6) > 0.3
        neg_mask[0] = False
        neg_mask[1, 0] = True

        weight = _rank_negative_weight(scores, neg_mask, rank_scale=2.0, uniform_share=0.5)
        row_sums = weight.sum(dim=1)

        assert row_sums[0] == 0.0
        torch.testing.assert_close(row_sums[1:], torch.ones(2))

    def test_the_weight_carries_no_gradient(self):
        scores = torch.randn(1, 4, requires_grad=True)
        weight = _rank_negative_weight(scores, torch.ones(1, 4, dtype=torch.bool), rank_scale=2.0, uniform_share=0.5)

        assert not weight.requires_grad


def test_rank_bpr_draws_mostly_the_highest_scored_negatives():
    """With every weight on rank 0, the loss is that of the positive against the highest-scored unvisited node."""
    logits = torch.tensor([[1.0, 4.0, 0.0, -3.0]])
    visited = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    loss = build_loss(LossConfig(type="bpr", neg_sampler="rank", rank_scale=1e-3, uniform_share=0.0), max_recall_k=3)

    value = loss.loss_fn(logits, _visits_batch(visited), torch.Generator().manual_seed(0))

    assert value == pytest.approx(float(-torch.nn.functional.logsigmoid(torch.tensor(-3.0))), abs=1e-5)


def test_bce_selects_checkpoints_on_the_validation_bce():
    loss = build_loss(LossConfig(type="bce"), max_recall_k=50)
    assert (loss.monitor, loss.monitor_mode) == ("val_bce", "min")


class TestDenseBPRLoss:
    def test_it_scores_the_sampled_pairs(self):
        scores = torch.tensor([[3.0, 1.0], [0.5, 2.0]])
        pos_weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        neg_weight = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

        loss = _dense_bpr_loss(scores, pos_weight, neg_weight, n_pairs=4)
        expected = -torch.nn.functional.logsigmoid(torch.tensor([2.0, 1.5])).mean()

        assert loss == pytest.approx(float(expected), abs=1e-6)

    def test_a_row_without_a_negative_is_dropped(self):
        scores = torch.tensor([[3.0, 1.0], [0.5, 2.0]])
        pos_weight = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
        neg_weight = torch.tensor([[0.0, 0.0], [1.0, 0.0]])

        loss = _dense_bpr_loss(scores, pos_weight, neg_weight, n_pairs=4)
        expected = -torch.nn.functional.logsigmoid(torch.tensor(1.5))

        assert loss == pytest.approx(float(expected), abs=1e-6)

    def test_no_row_with_both_gives_a_zero_attached_to_the_scores(self):
        scores = torch.zeros(2, 2, requires_grad=True)
        loss = _dense_bpr_loss(scores, torch.zeros(2, 2), torch.ones(2, 2), n_pairs=4)

        assert float(loss.detach()) == 0.0
        assert loss.requires_grad

    def test_a_zero_weight_candidate_is_never_drawn(self):
        scores = torch.tensor([[0.0, 0.0, 100.0]])
        pos_weight = torch.tensor([[1.0, 0.0, 0.0]])
        neg_weight = torch.tensor([[0.0, 1.0, 0.0]])

        loss = _dense_bpr_loss(scores, pos_weight, neg_weight, n_pairs=64)

        assert loss == pytest.approx(float(-torch.nn.functional.logsigmoid(torch.tensor(0.0))), abs=1e-6)
