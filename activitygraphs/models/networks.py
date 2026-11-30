"""PyTorch GNN architectures: GAT (primary), GraphTransformer, NodeMLP, ResMLP, and helpers."""

import functools
import itertools
from collections.abc import Callable

import torch
import torch.nn.functional as F
import torch_geometric as pyg
from torch import Tensor
from torch.nn import Module
from torch_geometric.nn.conv import GATConv, GATv2Conv, GPSConv

EDGE_ATTR_CONVS = [
    GATConv,
    GATv2Conv,
]


class ConvStack(torch.nn.Module):
    """Stack of message-passing layers with optional pre-norm, identity residuals and leaky-ReLU activations."""

    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        conv: Callable[..., Module],
        dropout: float = 0.2,
        residuals: bool = False,
        norm: Callable[[int], Module] | None = None,
    ):
        super().__init__()

        if residuals and in_channels != hidden_channels:
            raise ValueError("Number of in channels must match number of hidden channels")

        self.residuals = residuals
        self.dropout = dropout
        self.convs = _build_module_list(conv, num_layers, in_channels, out_channels, hidden_channels)

        widths = [in_channels] + [hidden_channels] * (num_layers - 1)
        self.norms = torch.nn.ModuleList(torch.nn.Identity() if norm is None else norm(width) for width in widths)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None, batch=None
    ) -> torch.Tensor:
        """Return one output per node, shape ``(num_nodes, out_channels)``."""
        last = len(self.convs) - 1

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms, strict=True)):
            x_res = x
            x = F.dropout(x, p=self.dropout, training=self.training) if i > 0 else x
            x = self.convolve(conv, norm(x), edge_index, edge_attr)

            if i < last:
                x = x + x_res if self.residuals else x
                x = F.leaky_relu(x)

        return x

    @staticmethod
    def convolve(conv: Module, x: Tensor, edge_index: Tensor, edge_attr: Tensor | None) -> torch.Tensor:
        """Apply ``conv``, passing ``edge_attr`` only if given and supported."""
        if edge_attr is not None and _accepts_edge_attr(conv):
            return conv(x, edge_index, edge_attr=edge_attr)
        else:
            return conv(x, edge_index)


class NodeMLP(torch.nn.Module):
    """Node-wise MLP with dropout and ReLU activations."""

    def __init__(
        self, num_layers: int, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.2
    ):
        super().__init__()

        self.dropout = dropout
        self.lins = _build_module_list(torch.nn.Linear, num_layers, in_channels, out_channels, hidden_channels)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None, batch=None
    ) -> torch.Tensor:
        """Return one output per node, shape ``(num_nodes, out_channels)``."""
        # Single layer case
        if len(self.lins) == 1:
            return self.lins[0](x)

        # Multiple layer case
        x = self.lins[0](x).relu()

        for lin in self.lins[1:-1]:
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = lin(x).relu()

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)

        return x


class GAT(torch.nn.Module):
    """Primary model: GATv2 message passing between node-wise MLPs, with the raw input concatenated to the post-MLP."""

    def __init__(
        self,
        num_pre_layers: int,
        num_gcn_layers: int,
        num_post_layers: int,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        edge_dim: int,
        dropout: float = 0.2,
        residuals: bool = False,
        norm: Callable[[int], Module] | None = None,
    ):
        super().__init__()

        self.pre_lin = NodeMLP(num_pre_layers, in_channels, hidden_channels, hidden_channels, dropout)
        self.convs = ConvStack(
            num_gcn_layers,
            hidden_channels,
            hidden_channels,
            hidden_channels,
            conv=functools.partial(GATv2Conv, edge_dim=edge_dim),
            dropout=dropout,
            residuals=residuals,
            norm=norm,
        )
        self.post_lin = NodeMLP(num_post_layers, hidden_channels + in_channels, hidden_channels, out_channels, dropout)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None, batch=None
    ) -> torch.Tensor:
        """Return one output per node, shape ``(num_nodes, out_channels)``."""
        x_skip = x

        x = self.pre_lin(x, edge_index)
        x = self.convs(x, edge_index, edge_attr)

        x = torch.cat([x, x_skip], dim=1)
        x = self.post_lin(x, edge_index)

        return x


class SelfLoopLinear(torch.nn.Module):
    """The map applied by a ``GATv2Conv`` to a node with only self-loops, i.e. a linear layer.

    Args:
        in_channels: Node input width.
        out_channels: Node output width.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = pyg.nn.Linear(in_channels, out_channels, weight_initializer="glorot", bias_initializer="zeros")

    def forward(self, x: Tensor, edge_index: Tensor | None = None) -> Tensor:
        """Return the output of each node, ``[..., out_channels]``. The edges are ignored."""
        return self.linear(x)


class ResMLP(torch.nn.Module):
    """Equivalent to a``GAT`` with no edges: node-wise MLP with residual linear layers and skip of raw input to the post-MLP."""

    def __init__(
        self,
        num_pre_layers: int,
        num_res_layers: int,
        num_post_layers: int,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.2,
        residuals: bool = False,
        norm: Callable[[int], Module] | None = None,
    ):
        super().__init__()

        self.pre_lin = NodeMLP(num_pre_layers, in_channels, hidden_channels, hidden_channels, dropout)
        self.layers = ConvStack(
            num_res_layers,
            hidden_channels,
            hidden_channels,
            hidden_channels,
            conv=SelfLoopLinear,
            dropout=dropout,
            residuals=residuals,
            norm=norm,
        )
        self.post_lin = NodeMLP(num_post_layers, hidden_channels + in_channels, hidden_channels, out_channels, dropout)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor | None = None, edge_attr: torch.Tensor | None = None, batch=None
    ) -> torch.Tensor:
        """Return one output per node, shape ``(num_nodes, out_channels)``. The edges are ignored."""
        x_skip = x

        x = self.pre_lin(x, edge_index)
        x = self.layers(x, edge_index)

        x = torch.cat([x, x_skip], dim=-1)
        x = self.post_lin(x, edge_index)

        return x


class GPSLayer(torch.nn.Module):
    """Single GPS layer: GAT local message-passing + Performer global attention."""

    def __init__(self, hidden_channels, edge_dim, num_heads=4, dropout=0.2):
        super().__init__()

        self.conv = GPSConv(
            channels=hidden_channels,
            conv=GATConv(hidden_channels, hidden_channels, heads=1, edge_dim=edge_dim, add_self_loops=False),
            heads=num_heads,
            dropout=dropout,
            attn_type="performer",
        )

        self.conv.attn.forward = torch.compiler.disable(
            self.conv.attn.forward
        )  # Disable compilation for Preformer attention

    def forward(self, x, edge_index, edge_attr, batch):
        """Return the updated node representations, shape ``(num_nodes, channels)``."""
        return self.conv(x, edge_index, batch, edge_attr=edge_attr)


class GraphTransformer(torch.nn.Module):
    """Graph Transformer (GPS architecture) with linear input/edge projections and an MLP output head."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        edge_dim,
        num_layers=4,
        num_heads=8,
        dropout=0.2,
    ):
        super().__init__()

        self.input_proj = torch.nn.Linear(in_channels, hidden_channels)
        self.edge_proj = torch.nn.Linear(edge_dim, hidden_channels)

        self.layers = torch.nn.ModuleList([
            GPSLayer(hidden_channels, hidden_channels, num_heads, dropout) for _ in range(num_layers)
        ])

        self.output = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        """Return one output per node, shape ``(num_nodes, out_channels)``."""
        x = self.input_proj(x)
        edge_attr = self.edge_proj(edge_attr)

        for layer in self.layers:
            x = layer(x, edge_index, edge_attr, batch)

        return self.output(x)


def _accepts_edge_attr(conv: Module) -> bool:
    """Return whether ``conv`` takes edge attributes."""
    return any(isinstance(conv, valid_conv) for valid_conv in EDGE_ATTR_CONVS)


def _build_module_list(
    module_f: Callable[..., Module],
    num_layers: int,
    in_channels: int,
    out_channels: int,
    hidden_channels: int | None = None,
    **module_kwargs,
) -> torch.nn.ModuleList:
    """Construct a ``ModuleList`` of ``num_layers`` stacked ``module_f`` instances.

    Args:
        module_f: Callable ``(in, out, **kwargs) -> nn.Module`` used to create each layer.
        num_layers: Total number of layers; must be >= 1.
        in_channels: Input size of the first layer.
        out_channels: Output size of the last layer.
        hidden_channels: Hidden size for intermediate layers; required when ``num_layers > 1``.
        **module_kwargs: Extra keyword arguments forwarded to ``module_f``.

    Returns:
        ``ModuleList`` of length ``num_layers``.
    """
    if num_layers > 1 and hidden_channels is None:
        raise ValueError(f"Hidden channels not provided for {num_layers=} and {hidden_channels=}")

    if num_layers < 1:
        raise ValueError(f"Invalid number of layers: {num_layers=}")

    layers = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
    modules = torch.nn.ModuleList()

    for num_in, num_out in itertools.pairwise(layers):
        modules.append(module_f(num_in, num_out, **module_kwargs))

    return modules
