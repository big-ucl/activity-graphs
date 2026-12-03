"""Typed batches: the rows of a batch of users, their join with the location graph, and the graph copies of a GNN."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from activitygraphs.datasets.locations import Locations
from activitygraphs.tensors import EdgeTensors


class UserRows(NamedTuple):
    """The tensors of one user, or of a collated batch of users.

    Wrapper to allow typing from the collated batch of users returned by ``torch.Dataset``

    Attributes:
        user_idx: Dataset index of the user, ``[]``, or ``[num_users]`` collated.
        home_node: Home node of the user, ``[]``, or ``[num_users]`` collated.
        visited: Visit labels of every node, ``[num_nodes]``, or ``[num_users, num_nodes]`` collated.
        attributes: Numeric user attributes, ``[num_numeric_attributes]``, or with a leading ``num_users`` collated.
        attributes_cat: Codes of the categorical user attributes, int64, ``[num_categorical_attributes]``, or with a
            leading ``num_users`` collated.
        anchor_nodes: Anchor node of each kind, -1 for none, int64, ``[num_anchor_kinds]``, or with a leading
            ``num_users`` collated.
        anchor_status: Anchor status codes, int64, ``[num_anchor_status]``, or with a leading ``num_users`` collated.
        household: Household composition, ``[num_household]``, or with a leading ``num_users`` collated.
        household_visits: For each node, the number of earlier members of the user's household who visited the node,
            ``[num_nodes]``, or ``[num_users, num_nodes]`` collated.
    """

    user_idx: Tensor
    home_node: Tensor
    visited: Tensor
    attributes: Tensor
    attributes_cat: Tensor
    anchor_nodes: Tensor
    anchor_status: Tensor
    household: Tensor
    household_visits: Tensor


@dataclass(frozen=True)
class UserBatch:
    """Batch of users, one row per user, enriched with location information (e.g visited, is_home, distances ...).

    Attributes:
        user_idx: Dataset index of each user, ``[num_users]``.
        home_node: Home node of each user, ``[num_users]``.
        visited: Visit labels of every node, ``[num_users, num_nodes]``.
        is_home: One-hot indicators of whether each node is the user's home node, bool, ``[num_users, num_nodes]``.
        home_distance: Distance from the user's home to each node, as fed to the model, ``[num_users, num_nodes]``.
        home_distance_m: Distance in metres from the user's home to each node, ``[num_users, num_nodes]``.
        home_hops: Hop distance from the user's home to each node over the contiguity edges, ``[num_users, num_nodes]``.
        home_network_hops: Hop distance from the user's home to each node over the contiguity and rail edges,
            ``[num_users, num_nodes]``.
        home_travel_times: Travel times from the user's home to each node, as fed to the model,
            ``[num_users, num_nodes, num_travel_time_features]``.
        home_travel_times_min: Travel time in minutes and reachability by each mode from the user's home to each node,
            ``[num_users, num_nodes, num_travel_time_features]``.
        attributes: Numeric user attributes, ``[num_users, num_numeric_attributes]``.
        attributes_cat: Codes of the categorical user attributes, int64, ``[num_users, num_categorical_attributes]``.
        anchor_nodes: Anchor node of each user for each kind of ``ANCHOR_KINDS``, -1 for none, int64,
            ``[num_users, num_anchor_kinds]``.
        anchor_status: Anchor status codes of each user, int64, ``[num_users, num_anchor_status]``.
        household: Household composition of each user, as fed to the model, ``[num_users, num_household]``.
        household_visits: For each user and node, the number of earlier members of the user's household who visited
            the node, ``[num_users, num_nodes]``.
        has_anchor: Whether each user has an anchor of each kind, bool, ``[num_users, num_anchor_kinds]``.
        anchor_distance: Distance from each anchor of the user to each node, as fed to the model, 0 where the user
            has no anchor of that kind, ``[num_users, num_anchor_kinds, num_nodes]``.
        anchor_distance_m: Distance in metres from each anchor of the user to each node, 0 where the user has no
            anchor of that kind, ``[num_users, num_anchor_kinds, num_nodes]``.
        anchor_travel_times: Travel times from each anchor of the user to each node, as fed to the model, 0 where the
            user has no anchor of that kind, ``[num_users, num_anchor_kinds, num_nodes, num_travel_time_features]``.
    """

    user_idx: Tensor
    home_node: Tensor
    visited: Tensor
    is_home: Tensor
    home_distance: Tensor
    home_distance_m: Tensor
    home_hops: Tensor
    home_network_hops: Tensor
    home_travel_times: Tensor
    home_travel_times_min: Tensor
    attributes: Tensor
    attributes_cat: Tensor
    anchor_nodes: Tensor
    anchor_status: Tensor
    household: Tensor
    household_visits: Tensor
    has_anchor: Tensor
    anchor_distance: Tensor
    anchor_distance_m: Tensor
    anchor_travel_times: Tensor

    @classmethod
    def join(cls, rows: UserRows, locations: Locations) -> "UserBatch":
        """Combine collated ``rows`` of a batch of ``UserDataset`` with the ``locations`` to return the corresp. batch.

        Args:
            rows: The collated user rows, with the same fields as ``UserDataset`` .
            locations: The location graph, on the same device as ``rows``.
        """
        home_node = rows.home_node
        is_home = F.one_hot(home_node, locations.num_nodes).bool()
        home_distance = locations.distance[home_node].to(locations.x.dtype)

        has_anchor = rows.anchor_nodes >= 0
        anchor_node = rows.anchor_nodes.clamp(min=0)
        anchor_mask = has_anchor.unsqueeze(-1)
        anchor_distance = locations.distance[anchor_node].to(locations.x.dtype) * anchor_mask
        anchor_distance_m = locations.distance_m[anchor_node] * anchor_mask
        anchor_travel_times = locations.travel_times[anchor_node] * anchor_mask.unsqueeze(-1)

        return cls(
            user_idx=rows.user_idx,
            home_node=home_node,
            visited=rows.visited,
            is_home=is_home,
            home_distance=home_distance,
            home_distance_m=locations.distance_m[home_node],
            home_hops=locations.hop_distance[home_node],
            home_network_hops=locations.network_hop_distance[home_node],
            home_travel_times=locations.travel_times[home_node],
            home_travel_times_min=locations.travel_times_min[home_node],
            attributes=rows.attributes,
            attributes_cat=rows.attributes_cat,
            anchor_nodes=rows.anchor_nodes,
            anchor_status=rows.anchor_status,
            household=rows.household,
            household_visits=rows.household_visits,
            has_anchor=has_anchor,
            anchor_distance=anchor_distance,
            anchor_distance_m=anchor_distance_m,
            anchor_travel_times=anchor_travel_times,
        )

    @property
    def num_users(self) -> int:
        """Number of users in the batch."""
        return self.user_idx.shape[0]

    @property
    def num_nodes(self) -> int:
        """Number of nodes of the graph."""
        return self.visited.shape[1]


@dataclass(frozen=True)
class GraphBatch:
    """The model input of a batch of users on one copy of the location graph per user, joined into one disjoint graph.

    Attributes:
        x: Model input of each node of each copy, ``[num_users * num_nodes, num_features]``.
        edge_index: Edge list, ``[2, num_users * num_edges]``.
        edge_attr: Edge features, ``[num_users * num_edges, num_edge_features]``.
        batch: Copy (user) of each node, ``[num_users * num_nodes]``.
    """

    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    batch: Tensor

    @classmethod
    def expand(cls, x: Tensor, edges: EdgeTensors) -> "GraphBatch":
        """Return the copies of the location graph over ``edges`` that carry the model input ``x``, one copy per user.

        Args:
            x: Model input of every node for every user, ``[num_users, num_nodes, num_features]``.
            edges: The edges of the location graph, on the device of ``x``.

        Returns:
            The copies of the graph. Copy ``i`` holds the nodes ``i * N`` to ``(i + 1) * N - 1``, in node order, with
            ``N`` the number of nodes.
        """
        num_users, num_nodes, num_features = x.shape

        users = torch.arange(num_users, device=x.device)
        offsets = users * num_nodes
        edge_index = (edges.index.unsqueeze(1) + offsets.view(1, -1, 1)).reshape(2, -1)

        return cls(
            x=x.reshape(-1, num_features),
            edge_index=edge_index,
            edge_attr=edges.attr.repeat(num_users, 1),
            batch=users.repeat_interleave(num_nodes),
        )
