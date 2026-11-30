"""Unit tests for the edge encoder: the edges of each kind in use, merged into one edge per pair of nodes."""

import types
from dataclasses import replace

import pytest
import torch
from encoders import continuous_schema
from graphs import make_locations

from activitygraphs.datasets import Locations
from activitygraphs.models.features import (
    MATCHED_EDGE_BAND_M,
    DistanceMatchedEdgeSource,
    EdgeEncoder,
    EdgeSource,
    InputFeatures,
    _distance_matched_edges,
    build_edge_encoder,
)
from activitygraphs.schema import EdgeKind
from activitygraphs.tensors import EdgeTensors


def make_path_and_rail_locations() -> Locations:
    """Return the path ``0 - 1 - 2`` with one feature per edge, and rail edges ``0 - 1`` and ``0 - 2`` with two each."""
    contiguity_edges = EdgeTensors(
        torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]), torch.tensor([[10.0], [11.0], [12.0], [13.0]])
    )
    rail_edges = EdgeTensors(
        torch.tensor([[0, 0, 1, 2], [1, 2, 0, 0]]), torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0], [3.0, 4.0]])
    )
    locations = make_locations(torch.zeros(3, 0), contiguity_edges.index)

    return replace(locations, edges={EdgeKind.CONTIGUITY: contiguity_edges, EdgeKind.RAIL: rail_edges})


def edge_source(kind: EdgeKind, width: int) -> EdgeSource:
    return EdgeSource(kind, continuous_schema(kind.group, width))


CONTIGUITY_SOURCE = edge_source(EdgeKind.CONTIGUITY, 1)
RAIL_SOURCE = edge_source(EdgeKind.RAIL, 2)


def attr_by_pair(edges: EdgeTensors) -> dict[tuple[int, int], list[float]]:
    pairs = [tuple(pair) for pair in edges.index.T.tolist()]
    return dict(zip(pairs, edges.attr.tolist(), strict=True))


class TestEdgeEncoder:
    @pytest.mark.parametrize("source", [CONTIGUITY_SOURCE, RAIL_SOURCE], ids=str)
    def test_a_single_source_keeps_its_own_edges(self, source):
        locations = make_path_and_rail_locations()

        assert EdgeEncoder([source])(locations) is locations.edges[source.kind]

    def test_several_sources_hold_each_ordered_pair_once_in_order(self):
        merged_edges = EdgeEncoder([CONTIGUITY_SOURCE, RAIL_SOURCE])(make_path_and_rail_locations())

        assert merged_edges.index.tolist() == [[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]]

    def test_a_pair_of_both_sources_carries_both_flags_and_the_features_of_both(self):
        merged_attr = attr_by_pair(EdgeEncoder([CONTIGUITY_SOURCE, RAIL_SOURCE])(make_path_and_rail_locations()))

        assert merged_attr[(0, 1)] == [1.0, 1.0, 10.0, 1.0, 2.0]
        assert merged_attr[(1, 0)] == [1.0, 1.0, 11.0, 1.0, 2.0]

    def test_a_pair_of_one_source_carries_zeros_for_the_other_source(self):
        merged_attr = attr_by_pair(EdgeEncoder([CONTIGUITY_SOURCE, RAIL_SOURCE])(make_path_and_rail_locations()))

        assert merged_attr[(0, 2)] == [0.0, 1.0, 0.0, 3.0, 4.0]
        assert merged_attr[(1, 2)] == [1.0, 0.0, 12.0, 0.0, 0.0]

    def test_no_source_holds_no_edge(self):
        edges = EdgeEncoder([])(make_path_and_rail_locations())

        assert edges.index.shape == (2, 0)
        assert edges.attr.shape == (0, 0)

    @pytest.mark.parametrize(
        "sources", [[], [CONTIGUITY_SOURCE], [RAIL_SOURCE], [CONTIGUITY_SOURCE, RAIL_SOURCE]], ids=str
    )
    def test_the_width_is_the_number_of_features_of_each_edge(self, sources):
        encoder = EdgeEncoder(sources)

        assert encoder(make_path_and_rail_locations()).attr.shape[1] == encoder.out_dim


@pytest.mark.parametrize("use_contiguity_edges", [False, True])
@pytest.mark.parametrize("use_rail_edges", [False, True])
def test_the_flags_pick_the_edge_kinds_in_order(use_contiguity_edges, use_rail_edges):
    features = InputFeatures(use_contiguity_edges=use_contiguity_edges, use_rail_edges=use_rail_edges)
    schema_edges = {EdgeKind.CONTIGUITY: CONTIGUITY_SOURCE.schema, EdgeKind.RAIL: RAIL_SOURCE.schema}
    schema = types.SimpleNamespace(edges=schema_edges)

    encoder = build_edge_encoder(features, make_path_and_rail_locations(), schema)  # type: ignore[arg-type]

    expected_kinds = [EdgeKind.CONTIGUITY] * use_contiguity_edges + [EdgeKind.RAIL] * use_rail_edges
    assert [source.kind for source in encoder.sources] == expected_kinds


def make_line_locations() -> Locations:
    """Return 12 nodes 1 km apart on a line, and rail edges ``0 - 3`` and ``2 - 9`` with a feature per direction."""
    position_m = torch.arange(12, dtype=torch.float32) * 1000.0
    distance_m = (position_m[:, None] - position_m[None, :]).abs()
    path_index = torch.tensor([[node, node + 1] for node in range(11)]).T
    contiguity_index = torch.cat([path_index, path_index.flip(0)], dim=1)
    locations = make_locations(torch.zeros(12, 0), contiguity_index, distance_m=distance_m)
    rail_edges = EdgeTensors(torch.tensor([[0, 3, 2, 9], [3, 0, 9, 2]]), torch.tensor([[1.0], [2.0], [3.0], [4.0]]))

    return replace(locations, edges={**locations.edges, EdgeKind.RAIL: rail_edges})


def band_of(distance_m: float) -> int:
    return int(distance_m // MATCHED_EDGE_BAND_M)


class TestDistanceMatchedEdges:
    def test_each_random_pair_lies_in_the_band_of_its_rail_pair_with_its_features(self):
        locations = make_line_locations()
        torch.manual_seed(0)

        random_edges = _distance_matched_edges(
            locations.edges[EdgeKind.RAIL], locations.distance_m, MATCHED_EDGE_BAND_M
        )

        rail_band_by_attr = {1.0: band_of(3000.0), 2.0: band_of(3000.0), 3.0: band_of(7000.0), 4.0: band_of(7000.0)}
        for (src, dst), attr in attr_by_pair(random_edges).items():
            assert band_of(locations.distance_m[src, dst].item()) == rail_band_by_attr[attr[0]]

    def test_each_random_pair_carries_the_features_of_both_directions(self):
        locations = make_line_locations()
        torch.manual_seed(0)

        random_attr = attr_by_pair(
            _distance_matched_edges(locations.edges[EdgeKind.RAIL], locations.distance_m, MATCHED_EDGE_BAND_M)
        )

        directions = {
            tuple(sorted((random_attr[(src, dst)][0], random_attr[(dst, src)][0]))) for src, dst in random_attr
        }
        assert directions == {(1.0, 2.0), (3.0, 4.0)}

    @pytest.mark.parametrize("seed", range(20))
    def test_no_random_pair_is_a_rail_pair_and_none_is_drawn_twice(self, seed):
        locations = make_line_locations()
        torch.manual_seed(seed)

        random_edges = _distance_matched_edges(
            locations.edges[EdgeKind.RAIL], locations.distance_m, MATCHED_EDGE_BAND_M
        )

        pairs = [tuple(pair) for pair in random_edges.index.T.tolist()]
        assert len(set(pairs)) == 4
        assert not set(pairs) & {(0, 3), (3, 0), (2, 9), (9, 2)}

    def test_the_draw_follows_the_torch_seed(self):
        locations = make_line_locations()
        rail_edges = locations.edges[EdgeKind.RAIL]

        draws = []
        for seed in [0, 0, 1]:
            torch.manual_seed(seed)
            draws.append(_distance_matched_edges(rail_edges, locations.distance_m, MATCHED_EDGE_BAND_M).index)

        assert torch.equal(draws[0], draws[1])
        assert not torch.equal(draws[0], draws[2])

    def test_an_edge_without_its_reverse_raises(self):
        locations = make_line_locations()
        one_way_edges = EdgeTensors(torch.tensor([[0], [3]]), torch.tensor([[1.0]]))

        with pytest.raises(ValueError, match="reverse"):
            _distance_matched_edges(one_way_edges, locations.distance_m, MATCHED_EDGE_BAND_M)

    def test_a_band_with_too_few_free_pairs_raises(self):
        locations = make_line_locations()
        end_to_end_edges = EdgeTensors(torch.tensor([[0, 11], [11, 0]]), torch.tensor([[1.0], [2.0]]))

        with pytest.raises(ValueError, match="free pairs"):
            _distance_matched_edges(end_to_end_edges, locations.distance_m, band_m=100.0)

    def test_the_state_dict_restores_the_drawn_edges(self):
        locations = make_line_locations()
        schema = RAIL_ONE_FEATURE_SCHEMA
        torch.manual_seed(0)
        source = DistanceMatchedEdgeSource(EdgeKind.RAIL, schema, locations)
        torch.manual_seed(1)
        restored_source = DistanceMatchedEdgeSource(EdgeKind.RAIL, schema, locations)

        restored_source.load_state_dict(source.state_dict())

        assert torch.equal(restored_source(locations).index, source(locations).index)


RAIL_ONE_FEATURE_SCHEMA = continuous_schema(EdgeKind.RAIL.group, 1)


@pytest.mark.parametrize("use_rail_pairs", [False, True])
def test_the_rail_pairs_flag_picks_the_rail_edges_or_the_random_pairs(use_rail_pairs):
    features = InputFeatures(use_contiguity_edges=False, use_rail_pairs=use_rail_pairs)
    schema = types.SimpleNamespace(
        edges={EdgeKind.CONTIGUITY: CONTIGUITY_SOURCE.schema, EdgeKind.RAIL: RAIL_ONE_FEATURE_SCHEMA}
    )

    encoder = build_edge_encoder(features, make_line_locations(), schema)  # type: ignore[arg-type]

    (source,) = encoder.sources
    assert isinstance(source, DistanceMatchedEdgeSource) != use_rail_pairs
