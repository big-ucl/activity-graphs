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
from activitygraphs.surveys.demographics import ANCHOR_KINDS
from activitygraphs.tensors.build import _build_anchor_nodes

NUM_NODES = 4
LINE_M = torch.tensor([[abs(i - j) * 1000.0 for j in range(NUM_NODES)] for i in range(NUM_NODES)])
"""Four zones on a line, 1 km apart."""

NO_TRAVEL_TIMES = TensorSchema("travel_times", ())


def line_batch(anchor_nodes: list[list[int]]) -> UserBatch:
    """Return a batch of users living in zone 0 of the line, with the given work and study anchor nodes."""
    num_users = len(anchor_nodes)
    rows = UserRows(
        user_idx=torch.arange(num_users),
        home_node=torch.zeros(num_users, dtype=torch.long),
        visited=torch.zeros(num_users, NUM_NODES),
        attributes=torch.zeros(num_users, 0),
        attributes_cat=torch.zeros(num_users, 0, dtype=torch.long),
        anchor_nodes=torch.tensor(anchor_nodes),
        anchor_status=torch.zeros(num_users, 0, dtype=torch.long),
    )

    return UserBatch.join(rows, edgeless_locations(NUM_NODES, LINE_M))


def anchor_columns(batch: UserBatch) -> torch.Tensor:
    """Return the ``AnchorPairs`` columns of ``batch``, ``[num_users, num_nodes, num_kinds, 3]``."""
    columns = AnchorPairs(len(ANCHOR_KINDS), NO_TRAVEL_TIMES)(edgeless_locations(NUM_NODES, LINE_M), batch)
    return columns.reshape(batch.num_users, NUM_NODES, len(ANCHOR_KINDS), 3)


class TestJoin:
    def test_a_user_without_an_anchor_gets_zero_distances(self):
        batch = line_batch([[-1, -1]])

        assert not batch.has_anchor.any()
        assert (batch.anchor_distance_m == 0).all()
        assert (batch.anchor_distance == 0).all()

    def test_the_distances_from_an_anchor_are_its_row_of_the_distance_matrix(self):
        batch = line_batch([[2, -1]])

        torch.testing.assert_close(batch.anchor_distance_m[0, 0], LINE_M[2])
        assert (batch.anchor_distance_m[0, 1] == 0).all()


class TestAnchorPairs:
    def test_every_column_is_zero_for_a_user_without_anchors(self):
        assert (anchor_columns(line_batch([[-1, -1]])) == 0).all()

    def test_the_anchor_node_is_flagged_once(self):
        columns = anchor_columns(line_batch([[2, -1]]))

        assert columns[0, :, 0, 0].tolist() == [0.0, 0.0, 1.0, 0.0]

    def test_the_zones_on_the_way_to_the_anchor_have_no_detour(self):
        columns = anchor_columns(line_batch([[3, -1]]))

        assert (columns[0, :, 0, 2] == 0).all()

    def test_the_detour_is_the_extra_distance_of_stopping_at_the_node(self):
        columns = anchor_columns(line_batch([[1, -1]]))

        expected_m = torch.tensor([0.0, 0.0, 2000.0, 4000.0])
        torch.testing.assert_close(columns[0, :, 0, 2], expected_m / DETOUR_SCALE_M)

    def test_each_kind_fills_its_own_columns(self):
        columns = anchor_columns(line_batch([[-1, 2]]))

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

    def test_each_kind_has_its_column_and_a_missing_anchor_is_minus_one(self):
        survey = self.survey([("u0", "work", "b"), ("u2", "study", "c"), ("u2", "work", "a")])

        anchor_nodes = _build_anchor_nodes(survey)  # type: ignore[arg-type]

        assert anchor_nodes.tolist() == [[1, -1], [-1, -1], [0, 2]]

    def test_an_anchor_outside_the_zones_is_left_out(self):
        survey = self.survey([("u0", "work", "z")])

        assert _build_anchor_nodes(survey).tolist() == [[-1, -1]] * 3  # type: ignore[arg-type]

    def test_two_anchors_of_one_kind_raise(self):
        survey = self.survey([("u0", "work", "a"), ("u0", "work", "b")])

        with pytest.raises(ValueError, match="more than one anchor"):
            _build_anchor_nodes(survey)  # type: ignore[arg-type]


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
        no_study = torch.full((num_users,), -1)
        users = dataclasses.replace(users, anchor_nodes=torch.stack([work_node, no_study], dim=1))
        locations = edgeless_locations(num_nodes, distance_m)

        gravity = AnchorGravityBaseline(max_users=num_users).fit(users, users, locations)

        assert gravity.fitted_params()["gamma_work"] > 1.0
