"""Four triangular panels meeting at a free apex, Eqs. (A.46)–(A.47)."""

from math import sqrt

import torch

from cw.mesh import CWMesh
from .formfinding.fdm import factorise, residual
from .formfinding.loads import tributary_area
from .formfinding.self_weight import self_weight, stabilise_area


def apex(H=2.0, c=1.10, lower=2.0, start=0.0):
    # The signed spoke densities give h_next = b + c * sqrt(1 + H² + h²).
    b = lower - c * sqrt(1 + H**2 + lower**2)
    upper = -2 * b / (c**2 - 1) - lower
    if not (upper > lower > b and c > 1 and H > 0):
        raise ValueError("Expected two distinct roots of the unsquared equation")
    X = torch.tensor(
        [
            [-1.0, -1.0, H],
            [1.0, -1.0, -H],
            [1.0, 1.0, H],
            [-1.0, 1.0, -H],
            [0.0, 0.0, start],
        ]
    )
    i = torch.arange(4)
    edges = torch.stack([i, torch.full_like(i, 4)], 1)
    faces = torch.stack([i, (i + 1) % 4, edges[:, 1]], 1)
    G = CWMesh(X, edges, faces, torch.arange(5) < 4)
    pair = -(1 + X.new_tensor([1, -1]) * b / H) / (3 * c)
    return G, pair, (lower, upper)


def plan_area(G):
    """Project the supports as well as the apex onto the horizontal plane."""
    X = G.x.clone()
    X[:, 2] = 0
    return tributary_area(G, X).sum()


def height_history(G, pair, alpha, steps=200, tol=1e-7):
    """Follow the single free height, recording the full-load defect before each solve."""
    q = pair.repeat(2)[:, None]
    solve = factorise(G, q)
    X = G.x
    A0 = plan_area(G)
    span = (X.amax(0) - X.amin(0)).max()
    for _ in range(steps):
        A = tributary_area(G, X)
        P = self_weight(A, 1.0)
        limited = self_weight(stabilise_area(G, A, A0, alpha), 1.0)
        Y = solve(limited)
        R = residual(G, X, q, P)
        error = R[-1].norm() / P[-1].norm()
        yield X[-1, 2].item(), error.item()
        # A stationary capped shape can still carry only part of its weight.
        if tol is None:
            X = Y
            continue
        effective = (R[-1] + limited[-1] - P[-1]).norm() / limited[-1].norm()
        if effective <= tol and (Y - X).abs().max() <= tol * span:
            return
        X = Y
