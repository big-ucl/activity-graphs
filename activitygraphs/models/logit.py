"""The destination choice logit: a utility linear in its coefficients, each term crossed with every user attribute."""

import torch
import torch.nn.functional as F
from torch import Tensor

from activitygraphs.datasets.batch import UserBatch
from activitygraphs.datasets.locations import Locations
from activitygraphs.models.baselines.gravity import MIN_DISTANCE_M
from activitygraphs.models.features import FeatureEncoder, FeatureSource
from activitygraphs.models.scorers import Scorer
from activitygraphs.schema import TensorSchema

DISTANCE_SCALE_M = 10_000.0
"""Distance in metres by which ``TannerDistance`` divides the distance from home."""


class TannerDistance(FeatureSource):
    """Encodes the distance from home to each node as the two terms of a Tanner deterrence, ``log(r)`` then ``r``.

    ``r`` is the distance in metres, clamped below at ``MIN_DISTANCE_M``, divided by ``DISTANCE_SCALE_M``.
    """

    out_dim = 2

    def forward(self, locations: Locations, batch: UserBatch) -> Tensor:
        """Return the Tanner terms of each node for every user, ``[num_users, num_nodes, 2]``."""
        relative_distance = batch.home_distance_m.float().clamp(min=MIN_DISTANCE_M) / DISTANCE_SCALE_M
        return torch.stack([relative_distance.log(), relative_distance], dim=-1)


class AttributeDummies(torch.nn.Module):
    """Encodes the user attributes as a logit reads them: the numeric attributes, then one dummy per category.

    Each categorical attribute gets a dummy for every code but its last, which is the reference. Code 0, a missing
    answer, has a dummy of its own.

    Args:
        schema: Schema of the user attributes.

    Attributes:
        out_dim: Width of the encoding.
    """

    def __init__(self, schema: TensorSchema):
        super().__init__()
        self.cardinalities = [spec.cardinality for spec in schema.categorical.columns]
        self.out_dim = schema.numeric.width + sum(cardinality - 1 for cardinality in self.cardinalities)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        """Return the encoded attributes of each user, ``[num_users, out_dim]``.

        Args:
            x_num: Numeric attributes, ``[num_users, n_numeric]``.
            x_cat: Codes of the categorical attributes, int64, ``[num_users, n_categorical]``.
        """
        encoded = [x_num]
        for column, cardinality in enumerate(self.cardinalities):
            one_hot = F.one_hot(x_cat[:, column], cardinality)[:, :-1]
            encoded.append(one_hot.to(x_num.dtype))

        return torch.cat(encoded, dim=-1)


class CompositeSize(torch.nn.Module):
    """The log size of each node, ``log(1 + sum_k exp(g_k) S_kn)``, over the opportunities ``S`` of the node.

    The weight ``g`` of the first opportunity column is fixed at 0, so the other weights are relative to it.

    Args:
        num_columns: Number of opportunity columns.

    Attributes:
        log_weights: ``g`` of every opportunity column but the first, ``[num_columns - 1]``.
    """

    def __init__(self, num_columns: int):
        super().__init__()
        self.log_weights = torch.nn.Parameter(torch.zeros(num_columns - 1))

    def forward(self, opportunities: Tensor) -> Tensor:
        """Return the log size of each node, ``[num_nodes]``.

        Args:
            opportunities: Unscaled count of each opportunity column at each node, ``[num_nodes, num_columns]``.
        """
        base_weight = torch.zeros(1, device=self.log_weights.device)
        weights = torch.cat([base_weight, self.log_weights]).exp()
        return torch.log1p(opportunities.float() @ weights)


class DestinationLogit(Scorer):
    """Destination choice logit over the nodes of each user, trained by ``RankingModule``.

    The utility of node ``n`` for user ``u`` is
    ``a + alpha . z_u + (beta + Gamma^T z_u) . f_un + phi * log_size_n``. ``f_un`` holds the terms of the node and of
    the pair, ``z_u`` the user attributes then the household composition, and ``log_size_n`` the composite size of the
    node. Every coefficient starts
    at zero but ``phi``, which starts at 1. The constant ``a`` and the main effects ``alpha`` of the attributes take
    the same value at every node of a user, so they matter to the BCE alone.

    Args:
        terms: Encodes the terms ``f_un`` of every (user, node) pair.
        attributes: Encodes the user attributes of ``z_u``. None leaves them out of ``z_u``.
        household: The schema of the household composition of ``z_u``, read as fed to the model. None leaves it out of
            ``z_u``.
        size: The composite size of each node.

    Attributes:
        intercept: ``a``.
        term_coefs: ``beta``, ``[num_terms]``.
        size_scale: ``phi``.
        attribute_coefs: ``alpha``, ``[num_attributes]``. None when ``z_u`` is empty.
        interaction_coefs: ``Gamma``, ``[num_attributes, num_terms]``. None when ``z_u`` is empty.
    """

    def __init__(
        self,
        terms: FeatureEncoder,
        attributes: AttributeDummies | None,
        household: TensorSchema | None,
        size: CompositeSize,
    ):
        super().__init__()
        self.terms = terms
        self.attributes = attributes
        self.use_household = household is not None
        self.size = size

        attributes_dim = 0 if attributes is None else attributes.out_dim
        household_dim = 0 if household is None else household.width
        user_dim = attributes_dim + household_dim

        self.intercept = torch.nn.Parameter(torch.zeros(()))
        self.term_coefs = torch.nn.Parameter(torch.zeros(terms.out_dim))
        self.size_scale = torch.nn.Parameter(torch.ones(()))
        self.attribute_coefs: torch.nn.Parameter | None = None
        self.interaction_coefs: torch.nn.Parameter | None = None
        if attributes is not None or household is not None:
            self.attribute_coefs = torch.nn.Parameter(torch.zeros(user_dim))
            self.interaction_coefs = torch.nn.Parameter(torch.zeros(user_dim, terms.out_dim))

    def forward(self, locations: Locations, batch: UserBatch) -> Tensor:
        """Return the utility of every node for every user of ``batch``, ``[num_users, num_nodes]``."""
        terms = self.terms(locations, batch)
        term_coefs = self.term_coefs.expand(batch.num_users, -1)
        user_constant = self.intercept.expand(batch.num_users)

        if self.attribute_coefs is not None and self.interaction_coefs is not None:
            user_attributes = self._user_attributes(batch)
            term_coefs = term_coefs + user_attributes @ self.interaction_coefs
            user_constant = user_constant + user_attributes @ self.attribute_coefs

        term_utility = torch.einsum("unf,uf->un", terms, term_coefs)
        size_utility = self.size_scale * self.size(locations.opportunities)

        return term_utility + size_utility + user_constant.unsqueeze(-1)

    def _user_attributes(self, batch: UserBatch) -> Tensor:
        """Return ``z_u`` of each user, ``[num_users, num_attributes]``."""
        user_columns = []
        if self.attributes is not None:
            user_columns.append(self.attributes(batch.attributes, batch.attributes_cat))
        if self.use_household:
            user_columns.append(batch.household)

        return torch.cat(user_columns, dim=-1)
