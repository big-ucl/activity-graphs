"""Unit tests for the destination choice logit."""

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from encoders import continuous_schema
from graphs import chain_edge_index, join_users, make_users
from graphs import make_locations as make_graph_locations

from activitygraphs.config import HomePEConfig
from activitygraphs.datasets.batch import UserBatch
from activitygraphs.datasets.locations import Locations
from activitygraphs.experiments.variants import Variant, with_overrides
from activitygraphs.graph.travel_times import TRAVEL_TIME_SCHEMA
from activitygraphs.models.architectures import build_scorer
from activitygraphs.models.features import (
    AccessFeatures,
    AnchorPairs,
    FeatureEncoder,
    HomeTravelTimes,
    InputFeatures,
    LocationFeatures,
)
from activitygraphs.models.logit import (
    DISTANCE_SCALE_M,
    AttributeDummies,
    CompositeSize,
    DestinationLogit,
    TannerDistance,
)
from activitygraphs.schema import ColumnKind, ColumnSpec, DatasetSchema, EdgeKind, TensorSchema
from activitygraphs.surveys.demographics import ANCHOR_KINDS, ANCHOR_STATUS_SCHEMA, DEMOGRAPHICS_SCHEMA
from activitygraphs.tensors import USER_NODE_SCHEMA
from activitygraphs.tensors.bundles import OPPORTUNITY_COLUMNS

NUM_NODES = 4
HOME_PE = HomePEConfig(bins=8, max_hops=40)
DEFAULT_FEATURES = InputFeatures()


def attribute_schema() -> TensorSchema:
    """One numeric attribute, then a categorical attribute with two categories, codes 1 and 2."""
    columns = (
        ColumnSpec("num_adults", ColumnKind.CONTINUOUS),
        ColumnSpec("employment", ColumnKind.CATEGORICAL, ("full_time", "part_time")),
    )
    return TensorSchema("user_attributes", columns)


def make_locations(x: torch.Tensor, opportunities: torch.Tensor) -> Locations:
    return cast(Locations, SimpleNamespace(x=x, opportunities=opportunities))


def make_batch(attributes: torch.Tensor, attributes_cat: torch.Tensor) -> UserBatch:
    num_users = attributes.shape[0]
    batch = SimpleNamespace(
        num_users=num_users,
        num_nodes=NUM_NODES,
        attributes=attributes,
        attributes_cat=attributes_cat,
    )
    return cast(UserBatch, batch)


def make_logit(with_attributes: bool) -> DestinationLogit:
    terms = FeatureEncoder([LocationFeatures(continuous_schema("locations", 2))])
    schema = attribute_schema()
    attributes = AttributeDummies(schema, schema.names) if with_attributes else None
    return DestinationLogit(terms, None, attributes, None, CompositeSize(2))


def survey_schema() -> DatasetSchema:
    """The schema of a survey with the demographics, the travel times and the anchors of TTS."""
    return DatasetSchema(
        locations=continuous_schema("locations", 5),
        access=continuous_schema("access", 4),
        edges={
            EdgeKind.CONTIGUITY: continuous_schema("contiguity_edges", 1),
            EdgeKind.RAIL: continuous_schema("rail_edges", 2),
        },
        user_nodes=USER_NODE_SCHEMA,
        user_attributes=DEMOGRAPHICS_SCHEMA,
        anchor_status=ANCHOR_STATUS_SCHEMA,
        household=TensorSchema("household", ()),
        distances=continuous_schema("distances", 1),
        travel_times=TRAVEL_TIME_SCHEMA,
        targets=continuous_schema("targets", 1),
    )


def survey_batch(attributes_cat: torch.Tensor) -> tuple[Locations, UserBatch]:
    """Six nodes on a chain and one user per row of ``attributes_cat``, each living at node 0 with no anchor."""
    generator = torch.Generator().manual_seed(0)
    schema = survey_schema()
    num_nodes, num_users = 6, attributes_cat.shape[0]
    x = torch.rand(num_nodes, schema.locations.width, generator=generator)
    distance_m = torch.rand(num_nodes, num_nodes, generator=generator) * 20_000.0
    travel_times = torch.rand(num_nodes, num_nodes, schema.travel_times.width, generator=generator)
    access = torch.rand(num_nodes, schema.access.width, generator=generator)
    edge_index = chain_edge_index(num_nodes)
    locations = make_graph_locations(x, edge_index, distance_m=distance_m, access=access, travel_times_min=travel_times)
    visited = torch.zeros(num_users, num_nodes)
    home_node = torch.zeros(num_users, dtype=torch.long)
    attributes = torch.rand(num_users, schema.user_attributes.numeric.width, generator=generator)
    users = make_users(visited, home_node, attributes, attributes_cat)

    return locations, join_users(locations, users)


def build_logit(model, features: InputFeatures = DEFAULT_FEATURES) -> DestinationLogit:
    """Build the logit of ``model`` for ``features`` over ``survey_schema()``."""
    attributes_cat = torch.ones(1, DEMOGRAPHICS_SCHEMA.categorical.width, dtype=torch.long)
    locations, _ = survey_batch(attributes_cat)
    scorer = build_scorer(model, features, locations, survey_schema(), HOME_PE)
    return cast(DestinationLogit, scorer)


def num_dummies(names: list[str]) -> int:
    """Number of dummies of the categorical attributes ``names`` of ``DEMOGRAPHICS_SCHEMA``."""
    columns = DEMOGRAPHICS_SCHEMA.categorical.columns
    return sum(column.cardinality - 1 for column in columns if column.name in names)


@pytest.fixture(scope="module")
def logit_config(compose_config):
    return compose_config().models.logit


@pytest.fixture(scope="module")
def simple_config(logit_config):
    return with_overrides(logit_config, {"specification": "simple"})


class TestAttributeDummies:
    def test_gives_a_dummy_per_category_with_the_last_as_the_reference(self):
        schema = attribute_schema()
        dummies = AttributeDummies(schema, schema.names)
        x_num = torch.tensor([[1.5], [2.0], [0.0]])
        x_cat = torch.tensor([[0], [1], [2]])
        x_num = torch.tensor([[1.5], [2.0], [0.0]])
        x_cat = torch.tensor([[0], [1], [2]])

        encoded = dummies(x_num, x_cat)

        assert dummies.out_dim == 3
        torch.testing.assert_close(encoded, torch.tensor([[1.5, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))

    def test_encodes_the_named_attributes_alone(self):
        dummies = AttributeDummies(attribute_schema(), ["employment"])
        x_num = torch.tensor([[1.5], [2.0], [0.0]])
        x_cat = torch.tensor([[0], [1], [2]])

        encoded = dummies(x_num, x_cat)

        assert dummies.out_dim == 2
        torch.testing.assert_close(encoded, torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]))

    def test_a_name_outside_the_schema_raises(self):
        with pytest.raises(KeyError, match="income"):
            AttributeDummies(attribute_schema(), ["income"])


class TestCompositeSize:
    def test_is_the_log_of_one_plus_the_weighted_sum_of_the_opportunities(self):
        size = CompositeSize(2)
        with torch.no_grad():
            size.log_weights.fill_(math.log(3.0))
        opportunities = torch.tensor([[10.0, 1.0], [0.0, 0.0]])

        torch.testing.assert_close(size(opportunities), torch.tensor([math.log(14.0), 0.0]))


class TestTannerDistance:
    def test_gives_the_log_and_the_ratio_of_the_distance_to_the_scale(self):
        batch = cast(UserBatch, SimpleNamespace(home_distance_m=torch.tensor([[0.0, DISTANCE_SCALE_M]])))

        terms = TannerDistance()(cast(Locations, None), batch)

        torch.testing.assert_close(terms[0, 1], torch.tensor([0.0, 1.0]))
        assert torch.isfinite(terms).all()


class TestDestinationLogit:
    def test_starts_at_the_log_size_of_each_node(self):
        logit = make_logit(with_attributes=True)
        opportunities = torch.tensor([[1.0, 2.0], [0.0, 0.0], [5.0, 4.0], [9.0, 0.0]])
        locations = make_locations(torch.randn(NUM_NODES, 2), opportunities)
        batch = make_batch(torch.zeros(2, 1), torch.zeros(2, 1, dtype=torch.long))

        utility = logit(locations, batch)

        expected = torch.log1p(opportunities.sum(-1)).expand(2, -1)
        torch.testing.assert_close(utility, expected)

    def test_an_attribute_shifts_the_coefficient_of_each_term(self):
        logit = make_logit(with_attributes=True)
        x = torch.randn(NUM_NODES, 2)
        locations = make_locations(x, torch.zeros(NUM_NODES, 2))
        batch = make_batch(torch.zeros(2, 1), torch.tensor([[2], [1]]))
        assert logit.interaction_coefs is not None
        with torch.no_grad():
            logit.term_coefs.copy_(torch.tensor([1.0, 0.0]))
            logit.interaction_coefs[2] = torch.tensor([0.0, 0.5])

        utility = logit(locations, batch)

        torch.testing.assert_close(utility[0], x[:, 0])
        torch.testing.assert_close(utility[1], x[:, 0] + 0.5 * x[:, 1])

    def test_without_attributes_every_user_gets_the_same_utility(self):
        logit = make_logit(with_attributes=False)
        locations = make_locations(torch.randn(NUM_NODES, 2), torch.rand(NUM_NODES, 2))
        batch = make_batch(torch.randn(2, 1), torch.tensor([[1], [2]]))
        with torch.no_grad():
            logit.term_coefs.normal_()

        utility = logit(locations, batch)

        assert logit.attribute_coefs is None
        torch.testing.assert_close(utility[0], utility[1])


class TestFullLogit:
    def test_is_the_default_specification(self, logit_config):
        assert logit_config.specification == "full"
        assert Variant(logit_config).name == "Logit"

    def test_crosses_every_term_with_every_attribute(self, logit_config):
        attribute_schema = DEMOGRAPHICS_SCHEMA
        logit = build_logit(logit_config)

        source_types = [type(source) for source in logit.terms.sources]
        num_attributes = attribute_schema.numeric.width + num_dummies(attribute_schema.names)
        expected_types = [LocationFeatures, AccessFeatures, TannerDistance, HomeTravelTimes, AnchorPairs, AnchorPairs]
        assert source_types == expected_types
        assert logit.common_terms is None
        assert logit.interaction_coefs is not None
        assert logit.interaction_coefs.shape == (num_attributes, logit.terms.out_dim)

    def test_keeps_its_parameters(self, logit_config):
        logit = build_logit(logit_config)

        assert set(logit.state_dict()) == {
            "intercept",
            "term_coefs",
            "size_scale",
            "attribute_coefs",
            "interaction_coefs",
            "size.log_weights",
        }


class TestSimpleLogit:
    def test_is_named_by_its_specification(self, simple_config):
        no_anchors = InputFeatures(use_anchors=False)

        assert Variant(simple_config).name == "Logit-simple"
        assert Variant(simple_config, no_anchors).name == "Logit-simple-noanc"

    def test_counts_its_coefficients_from_the_schema(self, simple_config):
        travel_times_width = TRAVEL_TIME_SCHEMA.width
        logit = build_logit(simple_config)

        num_attributes = num_dummies(simple_config.distance_attributes)
        num_tanner_terms = TannerDistance.out_dim
        num_anchor_terms = len(ANCHOR_KINDS) * (3 + travel_times_width)
        num_common_terms = travel_times_width + num_anchor_terms
        num_size_coefs = len(OPPORTUNITY_COLUMNS)
        num_attribute_coefs = num_attributes * (1 + num_tanner_terms)
        expected = 1 + num_tanner_terms + num_common_terms + num_size_coefs + num_attribute_coefs
        num_coefs = sum(parameter.numel() for parameter in logit.parameters())
        assert num_coefs == expected

    def test_crosses_the_listed_attributes_with_the_distance_terms_alone(self, simple_config):
        logit = build_logit(simple_config)

        assert logit.common_terms is not None
        assert logit.interaction_coefs is not None
        common_source_types = [type(source) for source in logit.common_terms.sources]
        num_attributes = num_dummies(simple_config.distance_attributes)
        assert [type(source) for source in logit.terms.sources] == [TannerDistance]
        assert common_source_types == [HomeTravelTimes, AnchorPairs, AnchorPairs]
        assert logit.interaction_coefs.shape == (num_attributes, TannerDistance.out_dim)

    def test_an_attribute_left_off_the_list_leaves_the_utility_unchanged(self, simple_config):
        logit = build_logit(simple_config)
        with torch.no_grad():
            for parameter in logit.parameters():
                parameter.normal_()
        categorical_schema = DEMOGRAPHICS_SCHEMA.categorical
        employment_idx = categorical_schema.index_of("employment_status")
        income_idx = categorical_schema.index_of("income_quartile")
        attributes_cat = torch.ones(3, categorical_schema.width, dtype=torch.long)
        attributes_cat[1, employment_idx] = 2
        attributes_cat[2, income_idx] = 2
        locations, batch = survey_batch(attributes_cat)

        utility = logit(locations, batch)

        relative_utility = utility - utility[:, :1]
        torch.testing.assert_close(relative_utility[1], relative_utility[0])
        assert not torch.allclose(relative_utility[2], relative_utility[0])

    def test_scores_every_node_of_every_user(self, simple_config):
        attributes_cat = torch.ones(2, DEMOGRAPHICS_SCHEMA.categorical.width, dtype=torch.long)
        locations, batch = survey_batch(attributes_cat)
        logit = build_logit(simple_config)

        assert logit(locations, batch).shape == (batch.num_users, batch.num_nodes)

    def test_without_travel_times_anchors_or_household_has_no_common_term(self, simple_config):
        features = InputFeatures(use_tt=False, use_anchors=False, use_household=False)

        assert build_logit(simple_config, features).common_terms is None

    @pytest.mark.parametrize("flag", ["use_access", "use_dist", "use_rwpe"])
    def test_refuses_a_flag_it_does_not_read(self, simple_config, flag):
        with pytest.raises(ValueError, match=flag):
            build_logit(simple_config, InputFeatures(**{flag: False}))

    def test_an_attribute_outside_the_schema_raises(self, simple_config):
        unknown_attribute = with_overrides(simple_config, {"distance_attributes": ["income_decile"]})

        with pytest.raises(KeyError, match="income_decile"):
            build_logit(unknown_attribute)
