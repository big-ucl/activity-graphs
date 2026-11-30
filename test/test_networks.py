"""Unit tests for the node-wise networks."""

import torch

from activitygraphs.models.networks import GAT, ResMLP

NETWORK_KWARGS = {
    "num_pre_layers": 1,
    "num_post_layers": 3,
    "in_channels": 6,
    "hidden_channels": 8,
    "out_channels": 1,
    "dropout": 0.2,
    "residuals": True,
    "norm": torch.nn.LayerNorm,
}


def gat_weights_in_res_mlp(gat: GAT, res_mlp: ResMLP) -> None:
    """Copy the weights of ``gat`` into ``res_mlp``, each conv layer as the linear map it applies to a lone node."""
    res_mlp.pre_lin.load_state_dict(gat.pre_lin.state_dict())
    res_mlp.post_lin.load_state_dict(gat.post_lin.state_dict())
    res_mlp.layers.norms.load_state_dict(gat.convs.norms.state_dict())
    for layer, conv in zip(res_mlp.layers.convs, gat.convs.convs, strict=True):
        layer.linear.weight.copy_(conv.lin_l.weight)
        layer.linear.bias.copy_(conv.lin_l.bias + conv.bias)


class TestResMLP:
    def test_computes_the_gat_with_no_edges(self):
        torch.manual_seed(0)
        gat = GAT(num_gcn_layers=2, edge_dim=0, **NETWORK_KWARGS).eval()
        res_mlp = ResMLP(num_res_layers=2, **NETWORK_KWARGS).eval()
        no_edge_index = torch.zeros(2, 0, dtype=torch.long)
        no_edge_attr = torch.zeros(0, 0)
        x = torch.randn(10, NETWORK_KWARGS["in_channels"])

        with torch.no_grad():
            gat(x, no_edge_index, no_edge_attr)  # Materialises the lazy edge projection of each conv.
            for parameter in gat.parameters():
                parameter.normal_()
            gat_weights_in_res_mlp(gat, res_mlp)
            expected = gat(x, no_edge_index, no_edge_attr)
            actual = res_mlp(x)

        torch.testing.assert_close(actual, expected)

    def test_scores_a_batch_of_users_without_a_graph(self):
        res_mlp = ResMLP(num_res_layers=2, **NETWORK_KWARGS)
        x = torch.randn(3, 10, NETWORK_KWARGS["in_channels"])

        assert res_mlp(x).shape == (3, 10, NETWORK_KWARGS["out_channels"])
