"""The anchors of each user: the anchor tensor, the join with the zones, the model features and the anchor gravity."""

import dataclasses
from types import SimpleNamespace

import polars as pl
import pytest
import torch
from graphs import edgeless_locations, make_users

from activitygraphs.datasets import UserBatch
from activitygraphs.datasets.batch import UserRows
from activitygraphs.models.baselines import AnchorGravityBaseline
from activitygraphs.models.features import DETOUR_SCALE_M, AnchorPairs
from activitygraphs.schema import TensorSchema
from activitygraphs.surveys.demographics import OWN_ANCHOR_KINDS
from activitygraphs.tensors.build import _build_anchor_nodes

NUM_NODES = 4
LINE_M = torch.tensor([[abs(i - j) * 1000.0 for j in range(NUM_NODES)] for i in range(NUM_NODES)])
"""Four zones on a line, 1 km apart."""

NO_TRAVEL_TIMES = TensorSchema("travel_times", ())


def line_batch(anchor_nodes: list[list[int]]) -> UserBatch:
    """Return a batch of users living in zone 0 of the line, with the given anchor node of each kind of ``ANCHOR_KINDS``."""
    num_users = len(anchor_nodes)
    rows = UserRows(
        user_idx=torch.arange(num_users),
        home_node=torch.zeros(num_users, dtype=torch.long),
        visited=torch.zeros(num_users, NUM_NODES),
        attributes=torch.zeros(num_users, 0),
        attributes_cat=torch.zeros(num_users, 0, dtype=torch.long),
        anchor_nodes=torch.tensor(anchor_nodes),
        anchor_status=torch.zeros(num_users, 0, dtype=torch.long),
        household=torch.zeros(num_users, 0),
        household_visits=torch.zeros(num_users, NUM_NODES),
    )

    return UserBatch.join(rows, edgeless_locations(NUM_NODES, LINE_M))


def anchor_columns(batch: UserBatch) -> torch.Tensor:
    """Return the ``AnchorPairs`` columns of ``batch`` for the own anchors, ``[num_users, num_nodes, num_kinds, 3]``."""
    columns = AnchorPairs(OWN_ANCHOR_KINDS, NO_TRAVEL_TIMES)(edgeless_locations(NUM_NODES, LINE_M), batch)
    return columns.reshape(batch.num_users, NUM_NODES, len(OWN_ANCHOR_KINDS), 3)


class TestJoin:
    def test_a_user_without_an_anchor_gets_zero_distances(self):
        batch = line_batch([[-1, -1, -1, -1]])

        assert not batch.has_anchor.any()
        assert (batch.anchor_distance_m == 0).all()
        assert (batch.anchor_distance == 0).all()

    def test_the_distances_from_an_anchor_are_its_row_of_the_distance_matrix(self):
        batch = line_batch([[2, -1, -1, -1]])

        torch.testing.assert_close(batch.anchor_distance_m[0, 0], LINE_M[2])
        assert (batch.anchor_distance_m[0, 1] == 0).all()


class TestAnchorPairs:
    def test_every_column_is_zero_for_a_user_without_anchors(self):
        assert (anchor_columns(line_batch([[-1, -1, -1, -1]])) == 0).all()

    def test_the_anchor_node_is_flagged_once(self):
        columns = anchor_columns(line_batch([[2, -1, -1, -1]]))

        assert columns[0, :, 0, 0].tolist() == [0.0, 0.0, 1.0, 0.0]

    def test_the_zones_on_the_way_to_the_anchor_have_no_detour(self):
        columns = anchor_columns(line_batch([[3, -1, -1, -1]]))

        assert (columns[0, :, 0, 2] == 0).all()

    def test_the_detour_is_the_extra_distance_of_stopping_at_the_node(self):
        columns = anchor_columns(line_batch([[1, -1, -1, -1]]))

        expected_m = torch.tensor([0.0, 0.0, 2000.0, 4000.0])
        torch.testing.assert_close(columns[0, :, 0, 2], expected_m / DETOUR_SCALE_M)

    def test_each_kind_fills_its_own_columns(self):
        columns = anchor_columns(line_batch([[-1, 2, -1, -1]]))

        assert (columns[0, :, 0] == 0).all()
        assert columns[0, :, 1, 0].tolist() == [0.0, 0.0, 1.0, 0.0]


class TestAnchorNodes:
    @staticmethod
    def survey(anchors: list[tuple[str, str, str]]) -> SimpleNamespace:
        return SimpleNamespace(
            locations_df=pl.DataFrame({"loc_id": ["a", "b", "c"]}),
            user_ids=pl.Series("user_id", ["u0", "u1", "u2"]),
            anchor_locations=pl.DataFrame(anchors, schema=["user_id", "kind", "loc_id"], orient="row"),
        )

    @staticmethod
    def anchor_nodes(survey: SimpleNamespace) -> torch.Tensor:
        """Return the anchor nodes of ``survey``, every user living in zone ``a`` of three zones on a line."""
        home_node = torch.zeros(len(survey.user_ids), dtype=torch.long)
        return _build_anchor_nodes(survey, home_node, LINE_M[:3, :3])  # type: ignore[arg-type]

    def test_each_kind_has_its_column_and_a_missing_anchor_is_minus_one(self):
        survey = self.survey([("u0", "work", "b"), ("u2", "study", "c"), ("u2", "work", "a")])

        assert self.anchor_nodes(survey).tolist() == [[1, -1, -1, -1], [-1, -1, -1, -1], [0, 2, -1, -1]]

    def test_an_anchor_outside_the_zones_is_left_out(self):
        survey = self.survey([("u0", "work", "z")])

        assert self.anchor_nodes(survey).tolist() == [[-1, -1, -1, -1]] * 3

    def test_two_anchors_of_one_kind_raise(self):
        survey = self.survey([("u0", "work", "a"), ("u0", "work", "b")])

        with pytest.raises(ValueError, match="more than one anchor"):
            self.anchor_nodes(survey)

    def test_the_household_anchor_nearest_to_home_is_kept(self):
        survey = self.survey([
            ("u0", "household_work", "c"),
            ("u0", "household_work", "b"),
            ("u1", "household_study", "c"),
            ("u1", "household_work", "z"),
        ])

        assert self.anchor_nodes(survey).tolist() == [[-1, -1, 1, -1], [-1, -1, -1, 2], [-1, -1, -1, -1]]

    def test_household_anchors_at_the_same_distance_keep_the_lowest_node(self):
        survey = self.survey([("u0", "household_work", "c"), ("u0", "household_work", "a")])
        home_node = torch.ones(3, dtype=torch.long)

        anchor_nodes = _build_anchor_nodes(survey, home_node, LINE_M[:3, :3])  # type: ignore[arg-type]

        assert anchor_nodes[0].tolist() == [-1, -1, 0, -1]


class TestAnchorGravity:
    def test_learns_that_users_visit_their_work_anchor(self):
        num_nodes, num_users = 6, 300
        generator = torch.Generator().manual_seed(0)
        distance_m = torch.tensor([[abs(i - j) * 1000.0 for j in range(num_nodes)] for i in range(num_nodes)])
        home_node = torch.randint(0, num_nodes, (num_users,), generator=generator)
        work_node = (home_node + torch.randint(1, num_nodes, (num_users,), generator=generator)) % num_nodes
        visited = torch.zeros(num_users, num_nodes)
        visited[torch.arange(num_users), work_node] = 1.0

        users = make_users(visited, home_node)
        no_anchor = torch.full((num_users,), -1)
        anchor_nodes = torch.stack([work_node, no_anchor, no_anchor, no_anchor], dim=1)
        users = dataclasses.replace(users, anchor_nodes=anchor_nodes)
        locations = edgeless_locations(num_nodes, distance_m)

        gravity = AnchorGravityBaseline(max_users=num_users).fit(users, users, locations)

        assert gravity.fitted_params()["gamma_work"] > 1.0

    def test_fewer_visits_of_users_with_an_anchor_do_not_fit_a_detour_decay(self):
        side, num_users = 6, 4000
        generator = torch.Generator().manual_seed(0)
        grid = torch.arange(side, dtype=torch.float)
        xy = torch.cartesian_prod(grid, grid) * 1000.0
        distance_m = torch.cdist(xy, xy)
        num_nodes = side * side
        home_node = torch.randint(0, num_nodes, (num_users,), generator=generator)
        work_node = torch.randint(0, num_nodes, (num_users,), generator=generator)
        has_work = torch.rand(num_users, generator=generator) < 0.5

        utility = -distance_m[home_node] / 1000.0
        utility[torch.arange(num_users), home_node] = -torch.inf
        num_visits = torch.where(has_work, 1, 3)
        visited = torch.zeros(num_users, num_nodes)
        for user in range(num_users):
            probs = utility[user].softmax(-1)
            visit_idx = torch.multinomial(probs, int(num_visits[user]), generator=generator)
            visited[user, visit_idx] = 1.0

        users = make_users(visited, home_node)
        anchor_nodes = torch.stack([torch.where(has_work, work_node, -1), torch.full((num_users,), -1)], dim=1)
        users = dataclasses.replace(users, anchor_nodes=anchor_nodes)
        locations = edgeless_locations(num_nodes, distance_m)

        params = AnchorGravityBaseline(max_users=num_users).fit(users, users, locations).fitted_params()

        assert params["alpha_work"] < 0.0
        assert abs(params["delta_log_work"]) < 0.3
