"""Batched conjugate gradients on free degrees of freedom."""

from abc import ABC, abstractmethod

import torch

EPS = 1e-7
BALANCE = 1e-6
LIMIT = 5000


def norm(x):
    """Reduce over vertices and coordinates, keeping one norm per design."""
    return x.square().sum((0, 2), keepdim=True).sqrt()


class SupportedSystem(ABC):
    """Subclasses supply the free-vertex operator and the fixed-boundary offset."""

    @abstractmethod
    def product(self, values):
        """Apply the reduced operator to a batch of trial vectors."""

    tol = EPS
    limit = LIMIT

    def solve(self, rhs, scale):
        b = rhs[self.free] - self.offset
        x = self.seed.clone()
        v = x[self.free]
        r = b - self.product(v)
        d = r
        rr = r.square().sum((0, 2), keepdim=True)
        for step in range(self.limit + 1):
            on = rr > (self.tol * scale) ** 2
            if not on.any():
                x[self.free] = v
                return x, step
            if step == self.limit:
                break
            ad = self.product(d)
            dad = (d * ad).sum((0, 2), keepdim=True)
            if (dad[on] <= 0).any():
                raise ValueError("CG curvature")
            alpha = torch.where(on, rr / torch.where(on, dad, 1.0), 0.0)
            v = v + alpha * d
            r = r - alpha * ad
            new = r.square().sum((0, 2), keepdim=True)
            d = r + torch.where(on, new / torch.where(on, rr, 1.0), 0.0) * d
            rr = new
        raise RuntimeError("CG iteration limit")
