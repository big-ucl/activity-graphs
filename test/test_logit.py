"""Unit tests for the destination choice logit."""

import math
from types import SimpleNamespace
from typing import cast

import torch
from encoders import continuous_schema

from activitygraphs.datasets.batch import UserBatch
from activitygraphs.datasets.locations import Locations
from activitygraphs.models.features import FeatureEncoder, LocationFeatures
from activitygraphs.models.logit import (
    DISTANCE_SCALE_M,
    AttributeDummies,
    CompositeSize,
    DestinationLogit,
    TannerDistance,
)
from activitygraphs.schema import ColumnKind, ColumnSpec, TensorSchema

NUM_NODES = 4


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
    attributes = AttributeDummies(attribute_schema()) if with_attributes else None
    return DestinationLogit(terms, attributes, None, CompositeSize(2))


class TestAttributeDummies:
    def test_gives_a_dummy_per_category_with_the_last_as_the_reference(self):
        dummies = AttributeDummies(attribute_schema())
        x_num = torch.tensor([[1.5], [2.0], [0.0]])
        x_cat = torch.tensor([[0], [1], [2]])

        encoded = dummies(x_num, x_cat)

        assert dummies.out_dim == 3
        torch.testing.assert_close(encoded, torch.tensor([[1.5, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 0.0]]))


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
