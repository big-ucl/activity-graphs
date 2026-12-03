"""The architecture registry: maps the ``architecture`` key of a model config to the builder of its scorer."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch

from activitygraphs.config import (
    GATConfig,
    GPSConfig,
    HomePEConfig,
    HomeZoneMFConfig,
    LogitConfig,
    MLPConfig,
    ModelConfig,
    ResMLPConfig,
    TwoTowerConfig,
)
from activitygraphs.datasets.locations import Locations
from activitygraphs.models.baselines import HomeZoneMFBaseline
from activitygraphs.models.features import (
    AccessFeatures,
    AnchorPairs,
    EdgeEncoder,
    FeatureEncoder,
    FeatureSource,
    HomeAnchoredPE,
    HomeDistance,
    HomeTravelTimes,
    HouseholdVisits,
    InputFeatures,
    LocationFeatures,
    ProjectedLocationFeatures,
    build_edge_encoder,
    build_feature_encoder,
    build_node_feature_encoder,
)
from activitygraphs.models.logit import AttributeDummies, CompositeSize, DestinationLogit, TannerDistance
from activitygraphs.models.networks import GAT, GraphTransformer, NodeMLP, ResMLP
from activitygraphs.models.schema_encoder import SchemaEncoder
from activitygraphs.models.scorers import EncodedScorer, GraphScorer, NodeScorer, Scorer
from activitygraphs.models.two_tower import LocationBias, MLPBias, NodeBias, NodeTower, TwoTowerScorer, UserTower
from activitygraphs.schema import DatasetSchema, TensorSchema
from activitygraphs.surveys.demographics import HOUSEHOLD_ANCHOR_KINDS, OWN_ANCHOR_KINDS
from activitygraphs.tensors.bundles import OPPORTUNITY_COLUMNS

type ScorerBuilder = Callable[[ModelConfig, InputFeatures, Locations, DatasetSchema, HomePEConfig], Scorer]
type EncodedScorerBuilder = Callable[[FeatureEncoder, torch.nn.Module, EdgeEncoder], EncodedScorer]


@dataclass(frozen=True)
class NetworkSizes:
    """Input and output sizes of a network, set by the dataset and the variant's input features.

    Attributes:
        in_channels: Width of each node's feature vector.
        out_channels: Width of each node's output.
        edge_dim: Width of each edge's feature vector.
    """

    in_channels: int
    out_channels: int
    edge_dim: int


TWO_TOWER_BIASES = ("location", "embedding_mlp", "feature_mlp", "node")

LOGIT_UNREAD_FLAGS = frozenset({
    "use_home_pe",
    "use_rwpe",
    "use_network_hops",
    "use_home_features",
    "use_contiguity_edges",
    "use_rail_edges",
    "use_rail_pairs",
})
"""The ``InputFeatures`` flags that the destination choice logit does not read."""

SIMPLE_LOGIT_UNREAD_FLAGS = LOGIT_UNREAD_FLAGS | {"use_access"}
"""The ``InputFeatures`` flags that the ``simple`` specification of the destination choice logit does not read."""

LOGIT_SPECIFICATIONS = ("full", "simple")

NORMS: dict[str, Callable[[int], torch.nn.Module]] = {
    "layer_norm": torch.nn.LayerNorm,
    "batch_norm": torch.nn.BatchNorm1d,
}


def build_scorer(
    config: ModelConfig,
    features: InputFeatures,
    locations: Locations,
    schema: DatasetSchema,
    home_pe_cfg: HomePEConfig,
) -> Scorer:
    """Instantiate the scorer of the architecture ``config``, with the input ``features``.

    Args:
        config: The architecture, its optimiser settings and its hyperparameters, from ``cfg.models``.
        features: The input features the scorer is trained with.
        locations: The location graph the scorer is trained on.
        schema: The column schema of each tensor group.
        home_pe_cfg: Settings of the home-anchored positional encoding, read when ``features.use_home_pe`` is set.
    """
    build = _lookup_architecture(config)

    return build(config, features, locations, schema, home_pe_cfg)


def has_node_weights(config: ModelConfig) -> bool:
    """Return whether the scorer of ``config`` learns one weight per node, which ties it to the nodes it is trained on."""
    if config.architecture == "home_zone_mf":
        return True
    if config.architecture != "two_tower":
        return False

    two_tower = cast(TwoTowerConfig, config)

    return two_tower.bias == "node" or two_tower.node_embedding


def _build_mlp(config: MLPConfig, sizes: NetworkSizes) -> NodeMLP:
    """Instantiate a ``NodeMLP`` from ``config``, sized by ``sizes``."""
    return NodeMLP(
        num_layers=config.num_layers,
        in_channels=sizes.in_channels,
        hidden_channels=config.hidden_channels,
        out_channels=sizes.out_channels,
        dropout=config.dropout,
    )


def _build_gat(config: GATConfig, sizes: NetworkSizes) -> GAT:
    """Instantiate a ``GAT`` from ``config``, sized by ``sizes``.

    Raises:
        KeyError: If ``config.norm`` is neither None nor a key of ``NORMS``.
    """
    norm = _lookup_norm(config.norm)

    return GAT(
        num_pre_layers=config.num_pre_layers,
        num_gcn_layers=config.num_gcn_layers,
        num_post_layers=config.num_post_layers,
        in_channels=sizes.in_channels,
        hidden_channels=config.hidden_channels,
        out_channels=sizes.out_channels,
        edge_dim=sizes.edge_dim,
        dropout=config.dropout,
        residuals=config.residuals,
        norm=norm,
    )


def _build_res_mlp(config: ResMLPConfig, sizes: NetworkSizes) -> ResMLP:
    """Instantiate a ``ResMLP`` from ``config``, sized by ``sizes``.

    Raises:
        KeyError: If ``config.norm`` is neither None nor a key of ``NORMS``.
    """
    norm = _lookup_norm(config.norm)

    return ResMLP(
        num_pre_layers=config.num_pre_layers,
        num_res_layers=config.num_res_layers,
        num_post_layers=config.num_post_layers,
        in_channels=sizes.in_channels,
        hidden_channels=config.hidden_channels,
        out_channels=sizes.out_channels,
        dropout=config.dropout,
        residuals=config.residuals,
        norm=norm,
    )


def _build_gps(config: GPSConfig, sizes: NetworkSizes) -> GraphTransformer:
    """Instantiate a ``GraphTransformer`` (GPS) from ``config``, sized by ``sizes``."""
    return GraphTransformer(
        in_channels=sizes.in_channels,
        hidden_channels=config.hidden_channels,
        out_channels=sizes.out_channels,
        edge_dim=sizes.edge_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        dropout=config.dropout,
    )


def _encoded_scorer(
    build_network_fn: Callable[..., torch.nn.Module],
    build_scorer_fn: EncodedScorerBuilder,
) -> ScorerBuilder:
    """Return the builder for a scorer that encodes network inputs with ``FeatureEncoder`` and edges with ``EdgeEncoder``.

    The builder sizes the network based on the ``out_dim`` of both encoders and the widths of the schema, and builds the
    scorer with ``build_scorer_fn(encoder, network, edge_encoder)``. Every input feature is supported.

    Args:
        build_network_fn: Builds the network from its config and its ``NetworkSizes``.
        build_scorer_fn: Builds the scorer from the ``FeatureEncoder``, the network and the ``EdgeEncoder``.
    """

    def build(
        config: ModelConfig,
        features: InputFeatures,
        locations: Locations,
        schema: DatasetSchema,
        home_pe_cfg: HomePEConfig,
    ) -> Scorer:
        encoder = build_feature_encoder(features, locations, schema, home_pe_cfg)
        edge_encoder = build_edge_encoder(features, locations, schema)

        sizes = NetworkSizes(
            in_channels=encoder.out_dim,
            out_channels=schema.targets.width,
            edge_dim=edge_encoder.out_dim,
        )
        network = build_network_fn(config, sizes)

        return build_scorer_fn(encoder, network, edge_encoder)

    return build


def _build_home_zone_mf(
    config: ModelConfig,
    features: InputFeatures,
    locations: Locations,
    schema: DatasetSchema,
    home_pe_cfg: HomePEConfig,
) -> HomeZoneMFBaseline:
    """Instantiate a ``HomeZoneMFBaseline`` over the nodes of ``locations``.

    Raises:
        ValueError: If ``features`` differs from the defaults. The scorer reads no input feature.
    """
    if features != InputFeatures():
        raise ValueError(f"HomeZoneMF reads no input feature, so its flags must keep their defaults, got {features}")

    home_zone_mf = cast(HomeZoneMFConfig, config)

    return HomeZoneMFBaseline(locations.num_nodes, home_zone_mf.n_factors)


def _build_logit(
    config: ModelConfig,
    features: InputFeatures,
    locations: Locations,
    schema: DatasetSchema,
    home_pe_cfg: HomePEConfig,
) -> DestinationLogit:
    """Instantiate a ``DestinationLogit`` of the specification ``config.specification`` for the input ``features``.

    The ``full`` specification crosses every term with every user attribute and the household composition
    (``use_household``). Its terms are the location features, the accessibility features (``use_access``), the Tanner
    terms of the distance from home (``use_dist``), the travel times from home (``use_tt``), the relation of the node
    to each anchor (``use_anchors``) and to each anchor of the other members of the household (``use_household``), and
    the visits of the earlier members of the household (``use_household_visits``).

    The ``simple`` specification crosses the Tanner terms of the distance from home with the user attributes of
    ``config.distance_attributes`` and the household composition alone. Its other terms are the travel times from home
    (``use_tt``), the relation of the node to each anchor (``use_anchors``) and to each anchor of the other members of
    the household (``use_household``), and the visits of the earlier members of the household
    (``use_household_visits``), each with one coefficient for every user.

    In both, the user attributes (``use_demographics``) and the household composition also enter as main effects.

    Raises:
        ValueError: If ``config.specification`` is not one of ``LOGIT_SPECIFICATIONS``, if a flag the specification
            does not read differs from its default, or if the ``simple`` specification has ``use_dist`` off.
        KeyError: If a name of ``config.distance_attributes`` is not a column of the user attributes.
    """
    logit = cast(LogitConfig, config)
    if logit.specification not in LOGIT_SPECIFICATIONS:
        raise ValueError(f"The logit specification is one of {LOGIT_SPECIFICATIONS}, got {logit.specification!r}")

    unread_flags = LOGIT_UNREAD_FLAGS if logit.specification == "full" else SIMPLE_LOGIT_UNREAD_FLAGS
    unread_departures = sorted(unread_flags.intersection(features.departures))
    if unread_departures:
        raise ValueError(
            f"The {logit.specification} logit does not read {unread_departures}, so they must keep their defaults"
        )

    size = CompositeSize(len(OPPORTUNITY_COLUMNS))
    household = schema.household if features.use_household else None
    if logit.specification == "full":
        return _build_full_logit(features, schema, household, size)

    return _build_simple_logit(logit.distance_attributes, features, schema, household, size)


def _build_full_logit(
    features: InputFeatures, schema: DatasetSchema, household: TensorSchema | None, size: CompositeSize
) -> DestinationLogit:
    """Instantiate the ``full`` ``DestinationLogit``, whose user attributes are crossed with every term."""
    sources: list[FeatureSource] = [LocationFeatures(schema.locations)]
    if features.use_access:
        sources.append(AccessFeatures(schema.access))
    if features.use_dist:
        sources.append(TannerDistance())
    if features.use_tt:
        sources.append(HomeTravelTimes(schema.travel_times))
    sources += _relation_sources(features, schema)

    terms = FeatureEncoder(sources)
    attribute_schema = schema.user_attributes
    attributes = AttributeDummies(attribute_schema, attribute_schema.names) if features.use_demographics else None

    return DestinationLogit(terms, None, attributes, household, size)


def _build_simple_logit(
    distance_attributes: list[str],
    features: InputFeatures,
    schema: DatasetSchema,
    household: TensorSchema | None,
    size: CompositeSize,
) -> DestinationLogit:
    """Instantiate the ``simple`` ``DestinationLogit``, crossing the ``distance_attributes`` with the distance terms.

    Raises:
        ValueError: If ``features.use_dist`` is off.
        KeyError: If a name of ``distance_attributes`` is not a column of the user attributes.
    """
    if not features.use_dist:
        raise ValueError("The simple logit crosses the user attributes with the distance terms, so it needs use_dist")

    terms = FeatureEncoder([TannerDistance()])

    common_sources: list[FeatureSource] = []
    if features.use_tt:
        common_sources.append(HomeTravelTimes(schema.travel_times))
    common_sources += _relation_sources(features, schema)
    common_terms = FeatureEncoder(common_sources) if common_sources else None

    attributes = AttributeDummies(schema.user_attributes, distance_attributes) if features.use_demographics else None

    return DestinationLogit(terms, common_terms, attributes, household, size)


def _relation_sources(features: InputFeatures, schema: DatasetSchema) -> list[FeatureSource]:
    """Return the logit terms of the anchors, of the household anchors and of the earlier members' visits."""
    sources: list[FeatureSource] = []
    if features.use_anchors:
        sources.append(AnchorPairs(OWN_ANCHOR_KINDS, schema.travel_times))
    if features.use_household:
        sources.append(AnchorPairs(HOUSEHOLD_ANCHOR_KINDS, schema.travel_times))
    if features.use_household_visits:
        sources.append(HouseholdVisits())

    return sources


def _build_two_tower_scorer(
    config: ModelConfig,
    features: InputFeatures,
    locations: Locations,
    schema: DatasetSchema,
    home_pe_cfg: HomePEConfig,
) -> TwoTowerScorer:
    """Instantiate a ``TwoTowerScorer`` for the input ``features``.

    Features inputs are given to the model components as follows:
    - Node tower: accessibility features (``use_access``) and random-walk PE (``use_rwpe``), and messages passed over
      the contiguity edges (``use_contiguity_edges``) and the rail edges (``use_rail_edges``).
    - User tower: user attributes (``use_demographics``), the node embedding of the user's home
      (``use_home_features``), the anchor statuses and the node embedding of each anchor (``use_anchors``), and the
      household composition and the node embedding of each anchor of the other members (``use_household``).
    - Pairwise block: home-anchored PE (``use_home_pe``, over the network hops with ``use_network_hops``),
      distance from home (``use_dist``), travel times from home (``use_tt``), the relation of each node to each
      anchor (``use_anchors``) and to each anchor of the other members (``use_household``), and the visits of the
      earlier members of the household (``use_household_visits``).

    Raises:
        ValueError: If ``config.bias`` is not one of ``TWO_TOWER_BIASES``, or if both ``features.use_demographics``
            and ``features.use_home_features`` are off, which leaves the user tower no input.
    """
    two_tower = cast(TwoTowerConfig, config)
    embedding_dim = two_tower.embedding_dim
    hidden_channels = two_tower.hidden_channels
    dropout = two_tower.dropout
    num_nodes = locations.num_nodes

    if two_tower.bias not in TWO_TOWER_BIASES:
        raise ValueError(f"The two-tower bias is one of {TWO_TOWER_BIASES}, got {two_tower.bias!r}")
    if not features.use_demographics and not features.use_home_features:
        raise ValueError("The user tower needs the user attributes or the home embedding as input.")

    node_embedding_dim = embedding_dim if two_tower.node_embedding else None
    node_encoder = build_node_feature_encoder(features, locations, schema, node_embedding_dim)

    edge_encoder = build_edge_encoder(features, locations, schema)
    node_sizes = NetworkSizes(
        in_channels=node_encoder.out_dim,
        out_channels=embedding_dim,
        edge_dim=edge_encoder.out_dim,
    )
    node_network = _build_gat(two_tower, node_sizes)
    node_tower = NodeTower(node_encoder, node_network, edge_encoder)

    attributes = SchemaEncoder(schema.user_attributes) if features.use_demographics else None
    attributes_dim = 0 if attributes is None else attributes.out_dim
    home_dim = embedding_dim if features.use_home_features else 0
    anchor_status = SchemaEncoder(schema.anchor_status) if features.use_anchors else None
    anchors_dim = 0 if anchor_status is None else anchor_status.out_dim + len(OWN_ANCHOR_KINDS) * embedding_dim
    household_anchors_dim = schema.household.width + len(HOUSEHOLD_ANCHOR_KINDS) * embedding_dim
    household_dim = household_anchors_dim if features.use_household else 0
    user_in_channels = attributes_dim + home_dim + anchors_dim + household_dim
    user_network = NodeMLP(two_tower.num_user_layers, user_in_channels, hidden_channels, embedding_dim, dropout)
    user_tower = UserTower(user_network, attributes, features.use_home_features, anchor_status, features.use_household)

    pair_sources: list[FeatureSource] = []
    if two_tower.pair_location_features:
        pair_sources.append(ProjectedLocationFeatures(schema.locations, embedding_dim))
    if features.use_home_pe:
        pair_sources.append(HomeAnchoredPE(home_pe_cfg.bins, home_pe_cfg.max_hops, features.use_network_hops))
    if features.use_dist:
        pair_sources.append(HomeDistance(schema.distances))
    if features.use_tt:
        pair_sources.append(HomeTravelTimes(schema.travel_times))
    if features.use_anchors:
        pair_sources.append(AnchorPairs(OWN_ANCHOR_KINDS, schema.travel_times))
    if features.use_household:
        pair_sources.append(AnchorPairs(HOUSEHOLD_ANCHOR_KINDS, schema.travel_times))
    if features.use_household_visits:
        pair_sources.append(HouseholdVisits())

    pair_encoder = FeatureEncoder(pair_sources) if pair_sources else None
    pair_in_channels = 2 * embedding_dim + (0 if pair_encoder is None else pair_encoder.out_dim)
    pair_network = NodeMLP(two_tower.num_pair_layers, pair_in_channels, hidden_channels, 1, dropout)

    bias = _build_two_tower_bias(two_tower, schema, num_nodes)

    return TwoTowerScorer(node_tower, user_tower, pair_encoder, pair_network, bias)


def _build_two_tower_bias(
    config: TwoTowerConfig, schema: DatasetSchema, num_nodes: int
) -> LocationBias | MLPBias | NodeBias:
    """Instantiate the node bias of the two-tower model selected by ``config.bias``.

    Args:
        config: The two-tower config, whose ``bias`` names one of ``TWO_TOWER_BIASES``.
        schema: The column schema of each tensor group, read for the width of the location features.
        num_nodes: Number of nodes of the location graph.
    """
    embedding_dim = config.embedding_dim

    if config.bias == "location":
        return LocationBias(embedding_dim)
    if config.bias == "node":
        return NodeBias(num_nodes)

    network = NodeMLP(config.num_bias_layers, embedding_dim, config.hidden_channels, 1, config.dropout)
    projection = torch.nn.Linear(schema.locations.width, embedding_dim) if config.bias == "feature_mlp" else None

    return MLPBias(network, projection)


def _build_node_scorer(encoder: FeatureEncoder, network: torch.nn.Module, edge_encoder: EdgeEncoder) -> NodeScorer:
    """Return the ``NodeScorer`` of ``encoder`` and ``network``. No message passing, so ``edge_encoder`` is ignored."""
    return NodeScorer(encoder, network)


def _build_graph_scorer(encoder: FeatureEncoder, network: torch.nn.Module, edge_encoder: EdgeEncoder) -> GraphScorer:
    """Return the ``GraphScorer`` of ``encoder`` and ``network``, passing messages over the edges of ``edge_encoder``."""
    return GraphScorer(encoder, network, edge_encoder)


def _lookup_norm(norm: str | None) -> Callable[[int], torch.nn.Module] | None:
    """Return the normalisation registered in ``NORMS`` under ``norm``, or None when ``norm`` is None.

    Raises:
        KeyError: If ``norm`` is neither None nor a key of ``NORMS``.
    """
    if norm is None:
        return None
    if norm not in NORMS:
        raise KeyError(f"No normalisation registered under {norm!r}, expected one of {sorted(NORMS)}")

    return NORMS[norm]


def _lookup_architecture(config: ModelConfig) -> ScorerBuilder:
    """Return the scorer builder registered in ``BUILDERS`` under ``config.architecture``.

    Raises:
        KeyError: If no architecture is registered under ``config.architecture``.
    """
    if config.architecture not in BUILDERS:
        raise KeyError(f"No architecture registered under {config.architecture!r}, expected one of {sorted(BUILDERS)}")

    return BUILDERS[config.architecture]


BUILDERS: dict[str, ScorerBuilder] = {
    "mlp": _encoded_scorer(_build_mlp, _build_node_scorer),
    "res_mlp": _encoded_scorer(_build_res_mlp, _build_node_scorer),
    "gat": _encoded_scorer(_build_gat, _build_graph_scorer),
    "gps": _encoded_scorer(_build_gps, _build_graph_scorer),
    "home_zone_mf": _build_home_zone_mf,
    "logit": _build_logit,
    "two_tower": _build_two_tower_scorer,
}
