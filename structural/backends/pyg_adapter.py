"""Fused PyG incidence propagation."""

from typing import Optional

import torch
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import spmm

from .operators import FixedMultiply


class SignedSum(MessagePassing):
    """The signed incidence values are fixed. Density is a feature of each member."""

    def __init__(self):
        super().__init__(aggr="sum", node_dim=0)

    def forward(
        self, adjacency: Tensor, x: Tensor, reverse: Optional[Tensor] = None
    ) -> Tensor:
        return self.propagate(adjacency, x=x, reverse=reverse)

    def message_and_aggregate(
        self, adj_t: Tensor, x: Tensor, reverse: Optional[Tensor]
    ) -> Tensor:
        if torch.is_grad_enabled() and x.requires_grad and reverse is not None:
            # The same fixed-relation VJP as the sparse-incidence comparator.
            return FixedMultiply.apply(adj_t, reverse, x)
        return spmm(adj_t, x, reduce="sum")
