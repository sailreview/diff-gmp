"""Torch input adapters for CSR, scatter, PyG, and DGL."""

import torch


class FixedMultiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix, transpose, x):
        ctx.save_for_backward(transpose)
        return matrix @ x

    @staticmethod
    def backward(ctx, grad):
        (transpose,) = ctx.saved_tensors
        return None, None, transpose @ grad.contiguous()


class Transfer:
    """Copy source features along a typed graph relation and sum at destinations."""

    def __init__(self, src, dst, nsrc, ndst, ref, backend):
        self.src, self.dst, self.ndst, self.backend = src, dst, ndst, backend
        if backend == "mp":
            import dgl.ops

            self.ops = dgl.ops
            self.graph = dgl.heterograph(
                {("src", "to", "dst"): (src, dst)},
                num_nodes_dict={"src": nsrc, "dst": ndst},
                device=src.device,
            )
        elif backend == "pyg_fused":
            from .pyg_adapter import SignedSum

            matrix = torch.sparse_coo_tensor(
                torch.stack((dst, src)), ref.new_ones(len(src)), (ndst, nsrc)
            ).coalesce()
            self.matrix = matrix.to_sparse_csr()
            self.reverse = matrix.t().coalesce().to_sparse_csr()
            self.transfer = SignedSum()
        elif backend in ("sparse", "csr"):
            self.matrix = torch.sparse_coo_tensor(
                torch.stack((dst, src)), ref.new_ones(len(src)), (ndst, nsrc)
            ).coalesce()
            if backend == "csr":
                self.reverse = self.matrix.t().coalesce().to_sparse_csr()
                self.matrix = self.matrix.to_sparse_csr()
        elif backend == "pyg":
            from torch_geometric.utils import scatter

            self.scatter = scatter
        elif backend != "scatter":
            raise ValueError(backend)

    def __call__(self, feat):
        if self.backend == "mp":
            return self.ops.copy_u_sum(self.graph, feat.contiguous())
        if self.backend == "scatter":
            return feat.new_zeros((self.ndst, *feat.shape[1:])).index_add_(
                0, self.dst, feat[self.src]
            )
        if self.backend == "pyg":
            return self.scatter(
                feat[self.src], self.dst, dim=0, dim_size=self.ndst, reduce="sum"
            )
        if self.backend == "pyg_fused":
            return self.transfer(self.matrix, feat, self.reverse)
        if self.backend == "csr":
            return FixedMultiply.apply(self.matrix, self.reverse, feat)
        return torch.sparse.mm(self.matrix, feat)


def edge_sum(src, dst, num_nodes, backend):
    """Build an edge-message sum, with graph/index setup outside iterations."""
    if backend == "scatter":
        return lambda messages: messages.new_zeros(
            (num_nodes, *messages.shape[1:])
        ).index_add_(0, dst, messages)
    if backend == "pyg":
        from torch_geometric.utils import scatter

        return lambda messages: scatter(
            messages, dst, dim=0, dim_size=num_nodes, reduce="sum"
        )
    if backend == "mp":
        import dgl.ops

        graph = dgl.graph((src, dst), num_nodes=num_nodes, device=src.device)
        return lambda messages: dgl.ops.copy_e_sum(graph, messages)
    raise ValueError("Expected mp or pyg")


class Edges:
    """Oriented member differences and signed return messages for DGL and Scatter."""

    def __init__(self, edges, xyz, backend):
        self.tail, self.head = edges.T
        self.backend = backend
        if backend == "mp":
            # DGL computes source minus destination, hence head -> tail.
            import dgl.ops

            self.ops = dgl.ops
            self.physical_graph = dgl.graph(
                (self.head, self.tail), num_nodes=len(xyz), device=xyz.device
            )
        self.aggregate = edge_sum(
            torch.cat((self.tail, self.head)),
            torch.cat((self.head, self.tail)),
            len(xyz),
            backend,
        )

    def diff(self, values):
        if self.backend == "mp":
            return self.ops.u_sub_v(
                self.physical_graph, values.contiguous(), values.contiguous()
            )
        return values[self.head] - values[self.tail]

    def transpose(self, messages):
        return self.aggregate(torch.cat((messages, -messages)))
