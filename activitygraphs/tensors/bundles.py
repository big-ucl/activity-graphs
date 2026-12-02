"""LocationTensors and UserTensors: the raw tensors of a survey, one bundle for the locations and one for the users."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

import polars as pl
import torch

from activitygraphs.schema import DatasetSchema, EdgeKind
from activitygraphs.surveys.demographics import ANCHOR_KINDS
from activitygraphs.surveys.statistics import JOBS_COLUMN, POPULATION_COLUMN

OPPORTUNITY_COLUMNS = (JOBS_COLUMN, POPULATION_COLUMN)
"""Count columns of the graph nodes which contain the opportunities of each node, in tensor column order."""


class LocationFile(StrEnum):
    """Names of the files of a ``LocationTensors`` bundle, in its cache directory."""

    X = "x.pt"
    ACCESS = "access.pt"
    OPPORTUNITIES = "opportunities.pt"
    DISTANCE_M = "distance_m.pt"
    TRAVEL_TIMES_MIN = "travel_times_min.pt"
    NODE_IDS = "node_ids.parquet"


class UserFile(StrEnum):
    """Names of the files of a ``UserTensors`` bundle, in its cache directory."""

    HOME_NODE = "home_node.pt"
    VISITED = "visited.pt"
    ATTRIBUTES = "attributes.pt"
    ATTRIBUTES_CAT = "attributes_cat.pt"
    GROUP_IDS = "group_ids.pt"
    ANCHOR_NODES = "anchor_nodes.pt"
    ANCHOR_STATUS = "anchor_status.pt"
    HOUSEHOLD = "household.pt"
    USER_IDS = "user_ids.parquet"


@dataclass(frozen=True)
class EdgeTensors:
    """The edges of one kind between the nodes, in both directions, with their features.

    Attributes:
        index: Source and target node of each edge, int64, ``[2, num_edges]``.
        attr: Features of each edge, ``[num_edges, num_edge_features]``.
    """

    index: torch.Tensor
    attr: torch.Tensor

    @property
    def num_edges(self) -> int:
        """Number of edges, counting each direction."""
        return self.index.shape[1]

    def to(self, device: torch.device) -> Self:
        """Return the edges on ``device``."""
        return type(self)(self.index.to(device), self.attr.to(device))

    @classmethod
    def read(cls, directory: Path, kind: EdgeKind) -> Self:
        """Read the edges of ``kind`` written by ``save`` to ``directory``."""
        index_file, attr_file = _edge_files(kind)
        index = torch.load(directory / index_file, weights_only=True)
        attr = torch.load(directory / attr_file, weights_only=True)

        return cls(index, attr)


@dataclass(frozen=True)
class LocationTensors:
    """The raw tensors of the shared location graph of a survey.

    Attributes:
        x: Location features, ``[num_nodes, num_location_features]``.
        access: Accessibility features of the locations, ``[num_nodes, num_access_features]``.
        opportunities: The number of jobs and of residents of each node, following ``OPPORTUNITY_COLUMNS``,
            ``[num_nodes, num_opportunity_columns]``.
        edges: Edges between the nodes with their unscaled features, for every ``EdgeKind``.
        distance_m: Distance between the centroids of every pair of nodes in metres, ``[num_nodes, num_nodes]``.
            Row ``i`` holds the distances from node ``i`` to every node.
        travel_times_min: Travel time in minutes and reachability from every node to every node by each node,
            following ``TRAVEL_TIME_SCHEMA``, ``[num_nodes, num_nodes, num_travel_time_features]``. Row ``i`` holds the
            travel times from node ``i``.
        node_ids: Survey ``loc_id`` of each node, one row per node.
    """

    x: torch.Tensor
    access: torch.Tensor
    opportunities: torch.Tensor
    edges: dict[EdgeKind, EdgeTensors]
    distance_m: torch.Tensor
    travel_times_min: torch.Tensor
    node_ids: pl.DataFrame

    @property
    def num_nodes(self) -> int:
        """Number of nodes of the graph."""
        return self.node_ids.height

    @staticmethod
    def file_names() -> list[str]:
        """Return the name of every file written by ``save``."""
        edge_files = [file for kind in EdgeKind for file in _edge_files(kind)]
        return [*LocationFile, *edge_files]

    def tensor_files(self) -> dict[str, torch.Tensor]:
        """Return every tensor of the bundle, the edges of each kind included, keyed by the name of its file."""
        tensor_files: dict[str, torch.Tensor] = {
            LocationFile.X: self.x,
            LocationFile.ACCESS: self.access,
            LocationFile.OPPORTUNITIES: self.opportunities,
            LocationFile.DISTANCE_M: self.distance_m,
            LocationFile.TRAVEL_TIMES_MIN: self.travel_times_min,
        }
        for kind, edges in self.edges.items():
            index_file, attr_file = _edge_files(kind)
            tensor_files[index_file] = edges.index
            tensor_files[attr_file] = edges.attr

        return tensor_files

    def save(self, directory: Path) -> None:
        """Write the tensors to ``directory``, one file each."""
        directory.mkdir(parents=True, exist_ok=True)
        for file, tensor in self.tensor_files().items():
            torch.save(tensor, directory / file)

        self.node_ids.write_parquet(directory / LocationFile.NODE_IDS)

    @classmethod
    def read(cls, directory: Path) -> Self:
        """Read the tensors written by ``save`` to ``directory``."""
        return cls(
            x=torch.load(directory / LocationFile.X, weights_only=True),
            access=torch.load(directory / LocationFile.ACCESS, weights_only=True),
            opportunities=torch.load(directory / LocationFile.OPPORTUNITIES, weights_only=True),
            edges={kind: EdgeTensors.read(directory, kind) for kind in EdgeKind},
            distance_m=torch.load(directory / LocationFile.DISTANCE_M, weights_only=True),
            travel_times_min=torch.load(directory / LocationFile.TRAVEL_TIMES_MIN, weights_only=True),
            node_ids=pl.read_parquet(directory / LocationFile.NODE_IDS),
        )


@dataclass(frozen=True)
class UserTensors:
    """The raw per-user tensors of a survey, one row per user.

    Attributes:
        home_node: Home node of each user (as node indices), int64, ``[num_users]``.
        visited: Visit labels of each user over every node, ``[num_users, num_nodes]``.
        attributes: Numeric user attributes, ``[num_users, n_numeric_attr]``.
        attributes_cat: Categorical user attribute codes, int64, ``[num_users, n_categorical_attr]``.
        group_ids: Household group id of each user, ``[num_users]``.
        anchor_nodes: Anchor node of each user for each kind of ``ANCHOR_KINDS``, -1 where the user has no anchor of
            that kind, int64, ``[num_users, num_anchor_kinds]``.
        anchor_status: Anchor status codes of each user, int64, ``[num_users, n_anchor_status]``.
        household: Household composition of each user, ``[num_users, n_household]``.
        user_ids: Survey ``user_id`` and ``hh_id`` of each user, one row per user.
    """

    home_node: torch.Tensor
    visited: torch.Tensor
    attributes: torch.Tensor
    attributes_cat: torch.Tensor
    group_ids: torch.Tensor
    anchor_nodes: torch.Tensor
    anchor_status: torch.Tensor
    household: torch.Tensor
    user_ids: pl.DataFrame

    @property
    def num_users(self) -> int:
        """Number of users."""
        return self.user_ids.height

    @staticmethod
    def file_names() -> list[str]:
        """Return the name of every file written by ``save``."""
        return list(UserFile)

    def tensor_files(self) -> dict[str, torch.Tensor]:
        """Return every tensor of the bundle, keyed by the name of its file."""
        return {
            UserFile.HOME_NODE: self.home_node,
            UserFile.VISITED: self.visited,
            UserFile.ATTRIBUTES: self.attributes,
            UserFile.ATTRIBUTES_CAT: self.attributes_cat,
            UserFile.GROUP_IDS: self.group_ids,
            UserFile.ANCHOR_NODES: self.anchor_nodes,
            UserFile.ANCHOR_STATUS: self.anchor_status,
            UserFile.HOUSEHOLD: self.household,
        }

    def save(self, directory: Path) -> None:
        """Write the tensors to ``directory``, one file each."""
        directory.mkdir(parents=True, exist_ok=True)
        for file, tensor in self.tensor_files().items():
            torch.save(tensor, directory / file)

        self.user_ids.write_parquet(directory / UserFile.USER_IDS)

    @classmethod
    def read(cls, directory: Path) -> Self:
        """Read the tensors written by ``save`` to ``directory``."""
        return cls(
            home_node=torch.load(directory / UserFile.HOME_NODE, weights_only=True),
            visited=torch.load(directory / UserFile.VISITED, weights_only=True),
            attributes=torch.load(directory / UserFile.ATTRIBUTES, weights_only=True),
            attributes_cat=torch.load(directory / UserFile.ATTRIBUTES_CAT, weights_only=True),
            group_ids=torch.load(directory / UserFile.GROUP_IDS, weights_only=True),
            anchor_nodes=torch.load(directory / UserFile.ANCHOR_NODES, weights_only=True),
            anchor_status=torch.load(directory / UserFile.ANCHOR_STATUS, weights_only=True),
            household=torch.load(directory / UserFile.HOUSEHOLD, weights_only=True),
            user_ids=pl.read_parquet(directory / UserFile.USER_IDS),
        )


type SurveyTensors = tuple[LocationTensors, UserTensors, DatasetSchema]


def check_tensors(locations: LocationTensors, users: UserTensors, schema: DatasetSchema) -> None:
    """Check that the bundles agree on the number of users and nodes, and that their widths match ``schema``.

    Raises:
        ValueError: The tensors and ids disagree on the number of users, nodes or edges of a kind, an edge kind holds
            a pair of nodes more than once, a group's tensors have a different number of numeric or categorical columns
            than its schema, a home node is not a node of the graph, the anchor nodes do not have one column per kind of
            ``ANCHOR_KINDS``, an anchor node is neither -1 nor a node of the graph, or a feature tensor holds a NaN or
            infinite value.
    """
    _require_equal_counts(
        "User",
        {
            "home_node": users.home_node.shape[0],
            "visited": users.visited.shape[0],
            "attributes": users.attributes.shape[0],
            "attributes_cat": users.attributes_cat.shape[0],
            "group_ids": users.group_ids.shape[0],
            "anchor_nodes": users.anchor_nodes.shape[0],
            "anchor_status": users.anchor_status.shape[0],
            "household": users.household.shape[0],
            "user_ids": users.user_ids.height,
        },
    )
    _require_equal_counts(
        "Node",
        {
            "x": locations.x.shape[0],
            "access": locations.access.shape[0],
            "opportunities": locations.opportunities.shape[0],
            "visited": users.visited.shape[1],
            "distance_m (rows)": locations.distance_m.shape[0],
            "distance_m (columns)": locations.distance_m.shape[1],
            "travel_times_min (rows)": locations.travel_times_min.shape[0],
            "travel_times_min (columns)": locations.travel_times_min.shape[1],
            "node_ids": locations.node_ids.height,
        },
    )
    for kind, edges in locations.edges.items():
        _require_equal_counts(f"{kind} edge", {"index": edges.num_edges, "attr": edges.attr.shape[0]})
        _require_distinct_pairs(kind, edges.index, locations.num_nodes)

    numeric_and_categorical_widths = {
        "locations": (locations.x.shape[-1], 0),
        "access": (locations.access.shape[-1], 0),
        **{kind.group: (edges.attr.shape[-1], 0) for kind, edges in locations.edges.items()},
        "user_attributes": (users.attributes.shape[-1], users.attributes_cat.shape[-1]),
        "anchor_status": (0, users.anchor_status.shape[-1]),
        "household": (users.household.shape[-1], 0),
        "distances": (1, 0),
        "travel_times": (locations.travel_times_min.shape[-1], 0),
        "targets": (1, 0),
    }

    for group_schema in schema.groups:
        if group_schema is schema.user_nodes:
            continue

        widths = numeric_and_categorical_widths[group_schema.group]
        schema_widths = (group_schema.numeric.width, group_schema.categorical.width)
        if widths != schema_widths:
            raise ValueError(
                f"The `{group_schema.group}` tensors have (numeric, categorical) widths {widths} but its schema has "
                f"{schema_widths}."
            )

    num_outside = int(((users.home_node < 0) | (users.home_node >= locations.num_nodes)).sum())
    if num_outside:
        raise ValueError(f"{num_outside} users have a home node outside the graph.")

    if users.anchor_nodes.shape[-1] != len(ANCHOR_KINDS):
        raise ValueError(
            f"The anchor nodes have {users.anchor_nodes.shape[-1]} kinds, not the {len(ANCHOR_KINDS)} of {ANCHOR_KINDS}."
        )
    num_bad_anchors = int(((users.anchor_nodes < -1) | (users.anchor_nodes >= locations.num_nodes)).sum())
    if num_bad_anchors:
        raise ValueError(f"{num_bad_anchors} anchor nodes are neither -1 nor a node of the graph.")

    _require_finite({
        "x": locations.x,
        "access": locations.access,
        "opportunities": locations.opportunities,
        **{f"{kind}_edge_attr": edges.attr for kind, edges in locations.edges.items()},
        "distance_m": locations.distance_m,
        "travel_times_min": locations.travel_times_min,
        "attributes": users.attributes,
        "household": users.household,
    })


def _require_equal_counts(count_name: str, counts: dict[str, int]) -> None:
    """Raise unless every count in ``counts`` is the same.

    Args:
        count_name: The display name of the count that is being checked (e.g. "User").
        counts: The count read from each tensor or id frame, keyed by the tensor/frame name.

    Raises:
        ValueError: The counts differ.
    """
    if len(set(counts.values())) > 1:
        listed = ", ".join(f"{name} {count}" for name, count in counts.items())
        raise ValueError(f"{count_name} count mismatch: {listed}.")


def _require_distinct_pairs(kind: EdgeKind, edge_index: torch.Tensor, num_nodes: int) -> None:
    """Raise if the edges of ``kind`` hold each ordered pair of nodes more than once.

    Raises:
        ValueError: The edges of ``kind`` hold a pair of nodes more than once.
    """
    pair_keys = edge_index[0] * num_nodes + edge_index[1]
    num_repeated = pair_keys.numel() - pair_keys.unique().numel()
    if num_repeated:
        raise ValueError(f"The `{kind}` edges hold {num_repeated} repeated pairs of nodes.")


def _require_finite(tensors: dict[str, torch.Tensor]) -> None:
    """Raise unless every value of every tensor in ``tensors`` is finite.

    Args:
        tensors: The float tensors to check, keyed by the tensor name.

    Raises:
        ValueError: A tensor holds a NaN or infinite value.
    """
    for name, tensor in tensors.items():
        num_not_finite = int((~torch.isfinite(tensor)).sum())
        if num_not_finite:
            raise ValueError(f"The `{name}` tensor holds {num_not_finite} NaN or infinite values.")


def _edge_files(kind: EdgeKind) -> tuple[str, str]:
    """Return the names of the files of the edge index and the edge features of ``kind``, in a cache directory."""
    return f"{kind}_edge_index.pt", f"{kind}_edge_attr.pt"
