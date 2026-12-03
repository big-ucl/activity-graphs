"""Location graphs and users built by hand for the tests, and the batches built from them."""

import polars as pl
import torch
from torch.utils.data import DataLoader

from activitygraphs.datasets import Locations, UserBatch, UserDataset, Users
from activitygraphs.datasets.locations import _compute_hop_distance
from activitygraphs.schema import EdgeKind
from activitygraphs.surveys.demographics import ANCHOR_KINDS
from activitygraphs.tensors import EdgeTensors
from activitygraphs.tensors.bundles import OPPORTUNITY_COLUMNS


def chain_edge_index(num_nodes: int) -> torch.Tensor:
    """Return the edges of the chain ``0 - 1 - ... - (num_nodes - 1)``, both directions."""
    src = torch.arange(num_nodes - 1)
    dst = torch.arange(1, num_nodes)
    return torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])


def make_locations(
    x: torch.Tensor,
    contiguity_edge_index: torch.Tensor,
    contiguity_edge_attr: torch.Tensor | None = None,
    random_walk_pe: torch.Tensor | None = None,
    distance_m: torch.Tensor | None = None,
    access: torch.Tensor | None = None,
    rail_edge_index: torch.Tensor | None = None,
    travel_times_min: torch.Tensor | None = None,
    opportunities: torch.Tensor | None = None,
) -> Locations:
    """Return the locations over ``x`` and ``contiguity_edge_index``, with the hop distances computed from the contiguity and rail edges.

    A missing ``contiguity_edge_attr``, ``random_walk_pe`` or ``access`` has no columns, and a missing ``distance_m`` puts every node at 0 m
    from every node. A missing ``rail_edge_index`` has no edges, and the rail edges have no columns. The scaled
    ``distance`` equals ``distance_m``. Missing ``travel_times_min`` have no columns. The scaled
    ``travel_times`` equal ``travel_times_min``. Missing ``opportunities`` are 0 for every node.
    """
    num_nodes = x.shape[0]
    if contiguity_edge_attr is None:
        contiguity_edge_attr = torch.zeros(contiguity_edge_index.shape[1], 0)
    if random_walk_pe is None:
        random_walk_pe = torch.zeros(num_nodes, 0)
    if distance_m is None:
        distance_m = torch.zeros(num_nodes, num_nodes)
    if access is None:
        access = torch.zeros(num_nodes, 0)
    if rail_edge_index is None:
        rail_edge_index = torch.zeros(2, 0, dtype=torch.long)
    if travel_times_min is None:
        travel_times_min = torch.zeros(num_nodes, num_nodes, 0)
    if opportunities is None:
        opportunities = torch.zeros(num_nodes, len(OPPORTUNITY_COLUMNS))

    rail_edge_attr = torch.zeros(rail_edge_index.shape[1], 0)
    edges = {
        EdgeKind.CONTIGUITY: EdgeTensors(contiguity_edge_index, contiguity_edge_attr),
        EdgeKind.RAIL: EdgeTensors(rail_edge_index, rail_edge_attr),
    }
    network_edge_index = torch.cat([contiguity_edge_index, rail_edge_index], dim=1)

    return Locations(
        x=x,
        access=access,
        opportunities=opportunities,
        edges=edges,
        random_walk_pe=random_walk_pe,
        hop_distance=_compute_hop_distance(contiguity_edge_index, num_nodes),
        network_hop_distance=_compute_hop_distance(network_edge_index, num_nodes),
        distance_m=distance_m,
        distance=distance_m,
        travel_times_min=travel_times_min,
        travel_times=travel_times_min,
        node_ids=pl.DataFrame({"loc_id": [f"z{node}" for node in range(num_nodes)]}),
    )


def edgeless_locations(num_nodes: int, distance_m: torch.Tensor | None = None) -> Locations:
    """Return ``num_nodes`` locations with no features and no edges, ``distance_m`` metres apart."""
    return make_locations(torch.zeros(num_nodes, 0), torch.zeros(2, 0, dtype=torch.long), distance_m=distance_m)


def make_users(
    visited: torch.Tensor,
    home_node: torch.Tensor,
    attributes: torch.Tensor | None = None,
    attributes_cat: torch.Tensor | None = None,
) -> Users:
    """Return users with the given visit labels and home nodes, each user in a household of their own.

    Missing ``attributes`` or ``attributes_cat`` have no columns.
    """
    num_users = visited.shape[0]
    if attributes is None:
        attributes = torch.zeros(num_users, 0)
    if attributes_cat is None:
        attributes_cat = torch.zeros(num_users, 0, dtype=torch.long)

    return Users(
        home_node=home_node,
        visited=visited,
        attributes=attributes,
        attributes_cat=attributes_cat,
        group_ids=torch.arange(num_users),
        anchor_nodes=torch.full((num_users, len(ANCHOR_KINDS)), -1, dtype=torch.long),
        anchor_status=torch.zeros(num_users, 0, dtype=torch.long),
        household=torch.zeros(num_users, 0),
        user_ids=pl.DataFrame({"user_id": [f"u{user}" for user in range(num_users)]}),
    )


def loader_of(users: Users, batch_size: int) -> DataLoader:
    """Return a loader over the rows of every user of ``users``, in order."""
    indices = list(range(users.num_users))
    return DataLoader(UserDataset(users, indices, random_member_order=False), batch_size=batch_size)


def join_users(locations: Locations, users: Users) -> UserBatch:
    """Return every user of ``users`` in one batch, joined with ``locations`` as ``RankingModule`` joins its batches."""
    rows = next(iter(loader_of(users, batch_size=users.num_users)))
    return UserBatch.join(rows, locations)
