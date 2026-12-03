"""The visits of the earlier members of each user's household: the draw of the members, the input and the joint score."""

import dataclasses
import math
from collections import Counter

import polars as pl
import pytest
import torch
from graphs import edgeless_locations, join_users, make_users
from test_input_snapshot import HOME_PE, build_scaled_survey, cache_survey_tensors
from torch.utils.data import DataLoader

from activitygraphs.analysis import household_log_score, paired_comparison_of_arms
from activitygraphs.base import HOUSEHOLD_COLUMN, PER_USER_STAGE
from activitygraphs.config import read_config
from activitygraphs.datasets import HouseholdSplit, UserBatch, UserDataset, Users, datamodule
from activitygraphs.experiments.variants import Variant
from activitygraphs.models.architectures import build_scorer
from activitygraphs.models.features import HouseholdVisits, InputFeatures, build_feature_encoder
from activitygraphs.models.logit import DestinationLogit
from activitygraphs.tensors import tensors_path
from activitygraphs.utils import get_project_root

NUM_NODES = 6
GROUP_IDS = [0, 0, 0, 1, 2, 2]
"""A household of three users, a user alone, and a household of two."""

NO_EDGES = {"use_contiguity_edges": False, "use_rail_edges": False}
MODEL_FEATURES = {
    "mlp": InputFeatures(use_household_visits=True),
    "two_tower": InputFeatures(use_household_visits=True, **NO_EDGES),
    "logit": InputFeatures(use_household_visits=True),
}
"""The input features of each model of the household joint experiment, with the visits of the earlier members on."""


def household_users() -> Users:
    """Return the users of ``GROUP_IDS``, user ``u`` visiting node ``u`` alone, every user living in node 5."""
    num_users = len(GROUP_IDS)
    visited = torch.zeros(num_users, NUM_NODES)
    visited[torch.arange(num_users), torch.arange(num_users)] = 1.0
    home_node = torch.full((num_users,), NUM_NODES - 1)
    users = make_users(visited, home_node)

    return dataclasses.replace(users, group_ids=torch.tensor(GROUP_IDS))


def visited_users(visits: torch.Tensor) -> set[int]:
    """Return the users whose own node is counted in ``visits``, a row of ``household_visits``."""
    return set(visits.nonzero().squeeze(-1).tolist())


class TestEarlierMembers:
    def test_the_fixed_order_counts_the_members_with_a_lower_dataset_index(self):
        dataset = UserDataset(household_users(), [5, 2, 0, 3, 1, 4], random_member_order=False)
        earlier = {int(dataset.user_idx[i]): visited_users(dataset.household_visits(i)) for i in range(len(dataset))}

        assert earlier == {0: set(), 1: {0}, 2: {0, 1}, 3: set(), 4: set(), 5: {4}}

    def test_the_earlier_members_are_drawn_from_the_members_in_the_split(self):
        dataset = UserDataset(household_users(), [2, 1], random_member_order=False)

        assert visited_users(dataset.household_visits(0)) == {1}
        assert visited_users(dataset.household_visits(1)) == set()

    def test_the_fixed_order_gives_the_same_counts_on_every_read(self):
        dataset = UserDataset(household_users(), list(range(len(GROUP_IDS))), random_member_order=False)

        torch.testing.assert_close(dataset.household_visits(2), dataset.household_visits(2), rtol=0, atol=0)

    @pytest.mark.parametrize("random_member_order", [False, True])
    def test_a_user_alone_in_the_household_gets_zeros(self, random_member_order):
        dataset = UserDataset(household_users(), list(range(len(GROUP_IDS))), random_member_order)

        for _ in range(20):
            torch.testing.assert_close(dataset.household_visits(3), torch.zeros(NUM_NODES), rtol=0, atol=0)

    def test_the_random_order_never_counts_the_users_own_visits(self):
        dataset = UserDataset(household_users(), list(range(len(GROUP_IDS))), random_member_order=True)
        torch.manual_seed(0)

        for _ in range(200):
            for position in range(len(dataset)):
                assert dataset.household_visits(position)[position] == 0

    def test_the_random_order_draws_the_earlier_members_as_a_uniform_order_of_the_household(self):
        dataset = UserDataset(household_users(), list(range(len(GROUP_IDS))), random_member_order=True)
        num_draws = 12_000
        torch.manual_seed(0)

        draws = Counter(frozenset(visited_users(dataset.household_visits(1))) for _ in range(num_draws))

        expected = {frozenset(): 1 / 3, frozenset({0}): 1 / 6, frozenset({2}): 1 / 6, frozenset({0, 2}): 1 / 3}
        assert set(draws) == set(expected)
        for members, share in expected.items():
            assert draws[members] / num_draws == pytest.approx(share, abs=0.02)

    def test_the_random_order_changes_between_reads(self):
        dataset = UserDataset(household_users(), list(range(len(GROUP_IDS))), random_member_order=True)
        torch.manual_seed(0)

        draws = {frozenset(visited_users(dataset.household_visits(1))) for _ in range(50)}

        assert len(draws) > 1

    def test_the_counts_add_the_visits_of_every_earlier_member(self):
        users = household_users()
        visited = users.visited.clone()
        visited[:3, 4] = 1.0
        dataset = UserDataset(dataclasses.replace(users, visited=visited), [0, 1, 2], random_member_order=False)

        assert dataset.household_visits(2).tolist() == [1.0, 1.0, 0.0, 0.0, 2.0, 0.0]

    def test_a_joined_batch_carries_the_counts_of_each_user(self):
        dataset = UserDataset(household_users(), [5, 2, 0, 3, 1, 4], random_member_order=False)
        rows = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        batch = UserBatch.join(rows, edgeless_locations(NUM_NODES))

        expected = torch.stack([dataset.household_visits(i) for i in range(len(dataset))])
        torch.testing.assert_close(batch.household_visits, expected, rtol=0, atol=0)

    def test_training_draws_the_order_at_random_and_evaluation_reads_it_fixed(self, compose_config, tmp_path):
        cfg = compose_config("data=cmap")
        cache_survey_tensors("cmap", tensors_path(cfg.data, tmp_path))
        split = HouseholdSplit(val_size=0.25, test_size=0.25)
        datamodule._prepare_splits(cfg, split, seed=42, project_root=tmp_path)

        _, _, train, val, test = datamodule._read_splits(cfg, split, 42, None, 1.0, False, tmp_path)
        home_coverage = datamodule._compute_home_coverage(train, test)

        assert train.random_member_order
        assert not val.random_member_order
        assert not test.random_member_order
        assert home_coverage[HOUSEHOLD_COLUMN].to_list() == test.users.group_ids.tolist()


class TestFeature:
    @pytest.fixture
    def survey(self, tmp_path):
        locations, users, schema, _ = build_scaled_survey("cmap", tmp_path)
        return locations, users, schema

    def test_the_flag_appends_the_counts_of_the_earlier_members(self, survey):
        locations, users, schema = survey
        batch = join_users(locations, users)
        without = build_feature_encoder(InputFeatures(), locations, schema, HOME_PE)
        with_visits = build_feature_encoder(InputFeatures(use_household_visits=True), locations, schema, HOME_PE)

        x = with_visits(locations, batch)

        assert with_visits.out_dim == without.out_dim + HouseholdVisits.out_dim
        assert batch.household_visits.sum() > 0
        torch.testing.assert_close(x[..., -1], batch.household_visits, rtol=0, atol=0)

    @pytest.mark.parametrize("use_household_visits", [False, True])
    def test_only_the_flag_reads_the_counts(self, survey, use_household_visits):
        locations, users, schema = survey
        batch = join_users(locations, users)
        no_visits_batch = dataclasses.replace(batch, household_visits=torch.zeros_like(batch.household_visits))
        features = InputFeatures(use_household_visits=use_household_visits)
        torch.manual_seed(0)
        encoder = build_feature_encoder(features, locations, schema, HOME_PE)

        is_same = torch.equal(encoder(locations, batch), encoder(locations, no_visits_batch))

        assert is_same != use_household_visits

    def test_the_flag_is_off_by_default_and_names_its_variant(self):
        models = read_config(get_project_root(), verbose=False).models

        assert not InputFeatures().use_household_visits
        assert Variant(models.mlp, InputFeatures(use_household_visits=True)).name == "MLP-hhvis"


class TestModels:
    @pytest.fixture(scope="class")
    def models(self):
        return read_config(get_project_root(), verbose=False).models

    @pytest.mark.parametrize("model_key", ["mlp", "two_tower", "logit"])
    def test_a_model_with_the_counts_scores_every_node(self, models, model_key, tmp_path):
        locations, users, schema, _ = build_scaled_survey("cmap", tmp_path)
        scorer = build_scorer(models[model_key], MODEL_FEATURES[model_key], locations, schema, HOME_PE).eval()

        with torch.no_grad():
            out = scorer(locations, join_users(locations, users))

        assert out.shape == (users.num_users, locations.num_nodes)
        assert torch.isfinite(out).all()

    @pytest.mark.parametrize("model_key", ["mlp", "two_tower"])
    def test_the_counts_change_the_scores_of_a_network(self, models, model_key, tmp_path):
        locations, users, schema, _ = build_scaled_survey("cmap", tmp_path)
        torch.manual_seed(0)
        scorer = build_scorer(models[model_key], MODEL_FEATURES[model_key], locations, schema, HOME_PE).eval()
        batch = join_users(locations, users)
        no_visits_batch = dataclasses.replace(batch, household_visits=torch.zeros_like(batch.household_visits))

        with torch.no_grad():
            together = scorer(locations, batch)
            alone = scorer(locations, no_visits_batch)

        assert not torch.allclose(together, alone)

    def test_the_logit_crosses_the_counts_with_every_user_attribute(self, models, tmp_path):
        locations, _, schema, _ = build_scaled_survey("cmap", tmp_path)
        without = build_scorer(models.logit, InputFeatures(), locations, schema, HOME_PE)
        logit = build_scorer(models.logit, MODEL_FEATURES["logit"], locations, schema, HOME_PE)
        assert isinstance(without, DestinationLogit)
        assert isinstance(logit, DestinationLogit)
        assert without.interaction_coefs is not None
        assert logit.interaction_coefs is not None

        assert logit.terms.out_dim == without.terms.out_dim + HouseholdVisits.out_dim
        assert logit.interaction_coefs.shape == (without.interaction_coefs.shape[0], logit.terms.out_dim)


def household_results() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the per-user results and the score vectors of models ``M`` and ``M-hhvis`` over three nodes.

    Users 0 and 1 form household 10, and user 2 is alone in household 11. Every user lives in node 2.
    """
    per_user_rows = []
    score_rows = []
    user_scores = {
        "M": [[0.0, 0.0, 9.0], [0.0, 0.0, 9.0], [math.log(3.0), 0.0, 9.0]],
        "M-hhvis": [[0.0, 0.0, 9.0], [math.log(3.0), 0.0, 9.0], [math.log(3.0), 0.0, 9.0]],
    }
    positives = [[0], [0, 1], [0]]
    for name, scores in user_scores.items():
        for user_idx, (group_id, user_positives, user_score) in enumerate(
            zip([10, 10, 11], positives, scores, strict=True)
        ):
            per_user_rows.append({
                "name": name,
                "stage": PER_USER_STAGE,
                "seed": 42,
                "user_idx": user_idx,
                "home_node": 2,
                "pos_node": user_positives,
                HOUSEHOLD_COLUMN: group_id,
            })
            score_rows.append({"name": name, "seed": 42, "user_idx": user_idx, "scores": user_score})

    return pl.DataFrame(per_user_rows), pl.DataFrame(score_rows)


class TestHouseholdLogScore:
    def test_sums_the_log_probabilities_of_every_visit_of_every_member(self):
        per_user, scores = household_results()

        household_scores = household_log_score(per_user, scores).filter(pl.col("name") == "M")

        assert household_scores[HOUSEHOLD_COLUMN].to_list() == [10, 11]
        assert household_scores["log_score"].to_list() == pytest.approx([3 * math.log(1 / 2), math.log(3 / 4)])

    def test_the_arms_are_compared_household_by_household(self):
        per_user, scores = household_results()
        household_scores = household_log_score(per_user, scores)

        comparison = paired_comparison_of_arms(household_scores, "hhvis", "log_score", HOUSEHOLD_COLUMN, n_bootstrap=50)

        row = comparison.to_dicts()[0]
        assert comparison.height == 1
        assert (row["reference"], row["name"], row["n_users"]) == ("M", "M-hhvis", 2)
        gain = math.log(3 / 4) + math.log(1 / 4) - 2 * math.log(1 / 2)
        assert row["mean_diff"] == pytest.approx(gain / 2)

    def test_no_arm_gives_an_empty_comparison(self):
        per_user, scores = household_results()
        household_scores = household_log_score(per_user, scores).filter(pl.col("name") == "M")

        assert paired_comparison_of_arms(household_scores, "hhvis", "log_score", HOUSEHOLD_COLUMN).is_empty()
