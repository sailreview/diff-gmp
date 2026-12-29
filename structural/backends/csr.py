"""Assemble one reduced C_free.T W C_free block per design."""

import torch

from ..numerics.cg import SupportedSystem


class CSRProduct(torch.autograd.Function):
    """Local CSR SpMM VJP restricted to stored entries. Matrix is symmetric."""

    @staticmethod
    def forward(ctx, values, matrix, row, col, rhs):
        ctx.save_for_backward(matrix, row, col, rhs)
        return matrix @ rhs

    @staticmethod
    def backward(ctx, grad):
        matrix, row, col, rhs = ctx.saved_tensors
        dv = (grad[row] * rhs[col]).sum(1) if ctx.needs_input_grad[0] else None
        dx = matrix @ grad.contiguous() if ctx.needs_input_grad[4] else None
        return dv, None, None, None, dx


class AssembledCSR(SupportedSystem):
    def __init__(self, s, q, seed):
        self.backend = "CSR-CG"
        self.seed = seed
        self.free = ~s.fixed
        u, v = s.edges.T
        n = int(self.free.sum())
        ids = self.free.long().cumsum(0) - 1
        row, col = torch.cat((u, v, u, v)), torch.cat((u, v, v, u))
        keep = self.free[row] & self.free[col]
        # Coalesce the repeated diagonal entries before building the batch.
        keys, slots = torch.unique(
            ids[row[keep]] * n + ids[col[keep]], return_inverse=True
        )
        w = -q[:, :, 0]
        b = w.shape[1]
        val = w.new_zeros(len(keys), b).index_add(
            0, slots, torch.cat((w, w, -w, -w))[keep]
        )
        self.values = val.T.contiguous().reshape(-1)
        ptr = torch.nn.functional.pad(
            torch.bincount(keys // n, minlength=n).cumsum(0), (1, 0)
        )
        offset = torch.arange(b, device=w.device)[:, None]
        ptr = torch.cat(((ptr[:-1] + offset * len(keys)).flatten(), ptr[-1:] * b))
        self.col = (keys.remainder(n) + offset * n).flatten()
        self.row = (keys.div(n, rounding_mode="floor") + offset * n).flatten()
        self.matrix = torch.sparse_csr_tensor(
            ptr, self.col, self.values.detach(), size=(n * b, n * b)
        )
        # Move the prescribed coordinates to the right-hand side.
        known = torch.where(s.fixed[:, None, None], seed, 0.0)
        flux = -q * (known[v] - known[u])
        self.offset = (
            torch.zeros_like(seed)
            .index_add_(0, u, -flux)
            .index_add_(0, v, flux)[self.free]
        )

    def product(self, v):
        n, b, c = v.shape
        rhs = v.transpose(0, 1).contiguous().reshape(n * b, c)
        if torch.is_grad_enabled() and (rhs.requires_grad or self.values.requires_grad):
            out = CSRProduct.apply(self.values, self.matrix, self.row, self.col, rhs)
        else:
            out = self.matrix @ rhs
        return out.reshape(b, n, c).transpose(0, 1)
