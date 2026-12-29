"""Specialisation of Algorithm 1 for oriented vertex-member incidence."""

import torch

from .operators import Edges, FixedMultiply


def incidence_pair(edges, nodes, dtype):
    tail, head = edges.T
    member = torch.arange(len(edges), device=edges.device).repeat(2)
    values = torch.ones(len(edges), device=edges.device, dtype=dtype)
    coo = torch.sparse_coo_tensor(
        torch.stack((member, torch.cat((tail, head)))),
        torch.cat((-values, values)),
        (len(edges), nodes),
    ).coalesce()
    return coo.to_sparse_csr(), coo.t().coalesce().to_sparse_csr()


class Incidence:
    """Signed transfers on the fixed (vertex, member, vertex) relation.

    Inputs have shape [entities, designs, channels]. Each member is stored
    once, with -1 at its tail and +1 at its head.
    """

    def transpose(self, messages):
        """Copy each message to its endpoints with opposite signs and sum."""
        if self.backend in ("DGL", "scatter"):
            return self.edges.transpose(messages.flatten(1)).reshape(
                -1, *messages.shape[1:]
            )
        return self.multiply(self.ct, self.c, messages)

    def __init__(self, edges, n, backend):
        self.backend = backend
        if backend in ("DGL", "scatter"):
            self.edges = Edges(
                edges,
                torch.empty(n, 1, device=edges.device),
                "mp" if backend == "DGL" else "scatter",
            )
        elif backend in ("incidence-CSR", "pyg_fused"):
            self.c, self.ct = incidence_pair(edges, n, torch.get_default_dtype())
            if backend == "pyg_fused":
                from .pyg_adapter import SignedSum

                self.transfer = SignedSum()
        else:
            raise ValueError(f"Unknown incidence backend {backend}")

    def multiply(self, matrix, transpose, x):
        flat = x.flatten(1)
        if self.backend == "pyg_fused":
            out = self.transfer(matrix, flat, transpose)
        else:
            out = FixedMultiply.apply(matrix, transpose, flat)
        return out.reshape(-1, *x.shape[1:])

    def diff(self, x):
        if self.backend in ("DGL", "scatter"):
            return self.edges.diff(x.flatten(1)).reshape(-1, *x.shape[1:])
        return self.multiply(self.c, self.ct, x)
