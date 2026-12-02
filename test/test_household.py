"""The household of each user: the composition counts, the anchors of the other members, and the model inputs."""

import dataclasses

import polars as pl
import pytest
import torch
from graphs import join_users
from test_input_snapshot import HOME_PE, build_scaled_survey, build_survey, build_users, build_zones

from activitygraphs.config import read_config
from activitygraphs.datasets import Locations, Users
from activitygraphs.models.architectures import build_scorer
from activitygraphs.models.features import InputFeatures, build_feature_encoder
from activitygraphs.models.logit import DestinationLogit
from activitygraphs.schema import DatasetSchema
from activitygraphs.surveys.base import household_anchor_lists, user_anchor_locations
from activitygraphs.surveys.demographics import (
    HOUSEHOLD_ANCHOR_KINDS,
    HOUSEHOLD_SCHEMA,
    OWN_ANCHOR_KINDS,
    anchor_kind_idx,
    household_counts,
)
from activitygraphs.utils import get_project_root

HOUSEHOLD_KIND_IDX = anchor_kind_idx(HOUSEHOLD_ANCHOR_KINDS)
OWN_KIND_IDX = anchor_kind_idx(OWN_ANCHOR_KINDS)
NO_EDGES = InputFeatures(use_contiguity_edges=False, use_rail_edges=False)
MODEL_FEATURES = {"mlp": NO_EDGES, "two_tower": NO_EDGES, "logit": InputFeatures()}
"""The input features of each model of the household experiment, with the household on."""


def persons(rows: list[tuple[str, str, str | None, str | None]]) -> pl.DataFrame:
    """Return persons from (``user_id``, ``hh_id``, ``work_loc_id``, ``study_loc_id``) rows."""
    return pl.DataFrame(rows, schema=["user_id", "hh_id", "work_loc_id", "study_loc_id"], orient="row").cast(pl.String)


def without_household_anchors(users: Users) -> Users:
    """Return ``users`` with no anchor of any kind of ``HOUSEHOLD_ANCHOR_KINDS``."""
    anchor_nodes = users.anchor_nodes.clone()
    anchor_nodes[:, HOUSEHOLD_KIND_IDX] = -1

    return dataclasses.replace(users, anchor_nodes=anchor_nodes)


class TestHouseholdCounts:
    def test_counts_the_workers_and_the_students_of_every_member(self):
        persons_df = pl.DataFrame({
            "hh_id": ["h0", "h0", "h0", "h1"],
            "employment_status": ["full_time", "self_employed", "not_employed", None],
            "student_status": ["part_time", "not_student", "full_time", None],
        })

        counts = household_counts(persons_df).sort("hh_id")

        assert counts["hh_num_workers"].to_list() == [2, 0]
        assert counts["hh_num_students"].to_list() == [2, 0]
        assert set(HOUSEHOLD_SCHEMA.names) <= set(counts.columns)


class TestHouseholdAnchorLists:
    def test_each_person_gets_the_distinct_anchors_of_the_other_members(self):
        persons_df = persons([
            ("u0", "h0", "a", None),
            ("u1", "h0", "b", "c"),
            ("u2", "h0", "b", None),
            ("u3", "h1", "a", "c"),
        ])

        lists = household_anchor_lists(persons_df)

        assert lists["user_id"].to_list() == ["u0", "u1", "u2", "u3"]
        assert lists["household_work_loc_ids"].to_list() == [["b"], ["a", "b"], ["a", "b"], []]
        assert lists["household_study_loc_ids"].to_list() == [["c"], [], ["c"], []]

    def test_the_household_anchors_become_rows_of_their_own_kinds(self):
        users_df = persons([("u0", "h0", "a", None), ("u1", "h0", None, "c")])
        users_df = users_df.join(household_anchor_lists(users_df), on="user_id", maintain_order="left")

        anchors = user_anchor_locations(users_df).sort("user_id", "kind")

        assert anchors.rows() == [
            ("u0", "household_study", "c"),
            ("u0", "work", "a"),
            ("u1", "household_work", "a"),
            ("u1", "study", "c"),
        ]


class TestSurveyTensors:
    def test_the_household_tensor_holds_the_counts_of_each_user(self, tmp_path):
        _, users, schema = build_survey("cmap", tmp_path)
        survey_users = build_users(build_zones()["loc_id"].tolist()).sort("user_id")

        expected = torch.tensor(survey_users.select(HOUSEHOLD_SCHEMA.names).to_numpy(), dtype=torch.float32)
        assert schema.household == HOUSEHOLD_SCHEMA
        torch.testing.assert_close(users.household, expected)

    def test_the_household_anchor_of_a_user_is_the_own_anchor_of_the_other_member(self, tmp_path):
        _, users, _ = build_survey("cmap", tmp_path)
        group_ids = users.group_ids
        partner_idx = torch.tensor([
            int(((group_ids == group_ids[user]) & (torch.arange(users.num_users) != user)).nonzero())
            for user in range(users.num_users)
        ])

        own_nodes = users.anchor_nodes[partner_idx][:, OWN_KIND_IDX]

        assert (users.anchor_nodes[:, HOUSEHOLD_KIND_IDX] >= 0).any()
        torch.testing.assert_close(users.anchor_nodes[:, HOUSEHOLD_KIND_IDX], own_nodes, rtol=0, atol=0)


class TestFeatures:
    @pytest.fixture
    def survey(self, tmp_path) -> tuple[Locations, Users, DatasetSchema]:
        locations, users, schema, _ = build_scaled_survey("cmap", tmp_path)
        return locations, users, schema

    def test_the_flag_adds_the_composition_and_the_relation_to_each_household_anchor(self, survey):
        locations, users, schema = survey
        batch = join_users(locations, users)
        without = build_feature_encoder(InputFeatures(use_household=False), locations, schema, HOME_PE)
        with_household = build_feature_encoder(InputFeatures(), locations, schema, HOME_PE)

        width = with_household.out_dim - without.out_dim
        x = with_household(locations, batch)

        pair_width = len(HOUSEHOLD_ANCHOR_KINDS) * (3 + schema.travel_times.width)
        assert width == schema.household.width + pair_width
        household_columns = x[..., without.out_dim : without.out_dim + schema.household.width]
        torch.testing.assert_close(household_columns, batch.household.unsqueeze(1).expand_as(household_columns))

    def test_only_the_flag_reads_the_household_anchors(self, survey):
        locations, users, schema = survey
        batch = join_users(locations, users)
        alone_batch = join_users(locations, without_household_anchors(users))

        for features in [InputFeatures(use_household=False), InputFeatures()]:
            encoder = build_feature_encoder(features, locations, schema, HOME_PE)
            is_same = torch.equal(encoder(locations, batch), encoder(locations, alone_batch))
            assert is_same != features.use_household


class TestModels:
    @pytest.fixture(scope="class")
    def models(self):
        return read_config(get_project_root(), verbose=False).models

    @pytest.mark.parametrize("model_key", ["mlp", "two_tower", "logit"])
    def test_a_model_with_the_household_scores_every_node(self, models, model_key, tmp_path):
        locations, users, schema, _ = build_scaled_survey("cmap", tmp_path)
        features = MODEL_FEATURES[model_key]
        scorer = build_scorer(models[model_key], features, locations, schema, HOME_PE).eval()

        with torch.no_grad():
            out = scorer(locations, join_users(locations, users))

        assert out.shape == (users.num_users, locations.num_nodes)
        assert torch.isfinite(out).all()

    @pytest.mark.parametrize("model_key", ["mlp", "two_tower"])
    def test_the_household_anchors_change_the_scores_of_a_network(self, models, model_key, tmp_path):
        locations, users, schema, _ = build_scaled_survey("cmap", tmp_path)
        features = MODEL_FEATURES[model_key]
        torch.manual_seed(0)
        scorer = build_scorer(models[model_key], features, locations, schema, HOME_PE).eval()

        with torch.no_grad():
            together = scorer(locations, join_users(locations, users))
            alone = scorer(locations, join_users(locations, without_household_anchors(users)))

        assert not torch.allclose(together, alone)

    def test_the_logit_crosses_the_household_composition_with_every_term(self, models, tmp_path):
        locations, _, schema, _ = build_scaled_survey("cmap", tmp_path)
        without = build_scorer(models.logit, InputFeatures(use_household=False), locations, schema, HOME_PE)
        logit = build_scorer(models.logit, InputFeatures(), locations, schema, HOME_PE)
        assert isinstance(without, DestinationLogit)
        assert isinstance(logit, DestinationLogit)
        assert without.interaction_coefs is not None
        assert logit.interaction_coefs is not None

        pair_width = len(HOUSEHOLD_ANCHOR_KINDS) * (3 + schema.travel_times.width)
        assert logit.terms.out_dim == without.terms.out_dim + pair_width
        assert logit.interaction_coefs.shape[0] == without.interaction_coefs.shape[0] + schema.household.width
