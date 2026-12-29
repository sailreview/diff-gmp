"""CPU fixture construction and independent SciPy reference solves."""

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import splu

from cw.mesh import CWMesh

from .formfinding import loads
from .numerics import cg


def incidence(edges, n):
    u, v = edges.numpy().T
    return sp.coo_matrix(
        (
            np.tile([-1.0, 1.0], len(u)),
            (np.repeat(np.arange(len(u)), 2), np.stack((u, v), 1).ravel()),
        ),
        shape=(len(u), n),
    ).tocsr()


def direct(seed, edges, fixed, q, p):
    c = incidence(edges, len(seed))
    lap = c.T @ sp.diags(q.flatten().numpy()) @ c
    f = ~fixed.numpy()
    x = seed.numpy().copy()
    x[f] = splu(lap[f][:, f].tocsc()).solve(p.numpy()[f] - lap[f][:, ~f] @ x[~f])
    return torch.from_numpy(x)


def fixture(n):
    rows, cols = n + 1, 10
    nodes = torch.arange(rows * cols).reshape(rows, cols)
    y = torch.linspace(-5, 5, rows)
    seed = torch.zeros(rows, cols, 3)
    seed[:, :, 0] = (3.5 + 0.45 * (1 - (y / 5).square()))[:, None] * torch.linspace(
        -1, 1, cols
    )
    seed[:, :, 1] = y[:, None]
    seed = seed.reshape(-1, 3)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[:, [0, -1]] = True
    fixed = fixed.flatten()
    across = torch.stack((nodes[:, :-1], nodes[:, 1:]), -1).reshape(-1, 2)
    along = torch.stack((nodes[:-1, 1:-1], nodes[1:, 1:-1]), -1).reshape(-1, 2)
    edges = torch.cat((across, along))
    faces = torch.stack(
        (nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, 1:], nodes[1:, :-1]), -1
    ).reshape(-1, 4)
    q = torch.full((len(edges),), -4.0 * 8 / n)
    q[len(across) :] = -0.6 * n / 8
    p = torch.zeros_like(seed)
    p[~fixed, 2] = -0.7 * 8 / n
    x = direct(seed, edges, fixed, q, p)
    plan = x.clone()
    plan[:, 2] = 0
    return CWMesh(x, edges, faces, fixed, n=n, plan=plan, q=q, p=p)


def family(s, batch=1, *, kmax=100, tol=1e-12):
    """Vary pressure by design index as in Appendix A.11."""
    q = s.q[:, None, None].repeat(1, batch, 1)
    pressure = 1 + 0.12 * torch.sin(1.3 * torch.arange(batch, dtype=s.x.dtype))
    seed = s.plan[:, None].repeat(1, batch, 1)
    g = loads.Gravity(s.faces, len(s.x), "sparse")
    intensity = s.p[:, 2].sum() / g(s.x[:, None], 1.0)[:, :, 2].sum() * pressure
    x = seed
    for _ in range(kmax):
        p = g(x, intensity)
        y = torch.stack(
            [direct(s.plan, s.edges, s.fixed, q[:, j], p[:, j]) for j in range(batch)],
            1,
        )
        if (x - y).abs().max() < tol:
            break
        x = y
    else:
        raise RuntimeError(f"Reference loads did not converge in {kmax} updates")
    x = y
    # All formalisms use the same equilibrated horizontal plan and zero free heights.
    seed[:, :, :2] = x[:, :, :2]
    p = g(x, intensity)
    u, v = s.edges.T
    chord = (x[v] - x[u]).norm(dim=2)
    force = q * chord[:, :, None]
    return dict(
        seed=seed,
        x=x,
        q=q,
        p=p,
        force=force,
        intensity=intensity,
        area_scale=cg.norm(g(seed, intensity)[~s.fixed]),
    )
