"""Batched equilibrium solves for the CPU benchmark."""

import torch

from ..backends.csr import AssembledCSR
from ..formfinding import loads
from ..formfinding.fdm import stiffness, structural_workspace
from . import cg
from .implicit_equilibrium import ImplicitEquilibrium
from .timing import now


class LocalStiffness(cg.SupportedSystem):
    def __init__(self, shell, q, seed, backend):
        self.seed = seed
        self.free = ~shell.fixed
        self.mesh = structural_workspace(shell, backend)
        self.weights = -q  # Compression is negative. Reverse both sides for CG.
        prescribed = seed.masked_fill(self.free[:, None, None], 0)
        self.offset = self.apply(prescribed)

    def apply(self, X):
        """Algorithm 1 specialised to signed incidence, C_free.T W C X."""
        return stiffness(self.mesh, X, self.weights)[self.free]

    def product(self, values):
        """Free trial vectors have zero increments at the supports."""
        X = values.new_zeros(self.seed.shape)
        X[self.free] = values
        return self.apply(X)


def solve(
    shell,
    data,
    backend,
    stats,
    *,
    update_loads=False,
    vertical=False,
    tol=cg.EPS,
    max_iter=cg.LIMIT,
    kmax=100,
    adjoint_kmax=100,
):
    """FDM solves all coordinates. TNA reuses the same system for elevations."""
    seed = data["seed"]
    initial = seed[:, :, 2:] if vertical else seed
    q = data["q"]
    start = now(seed.device)
    if not all(isinstance(n, int) and n > 0 for n in (max_iter, kmax, adjoint_kmax)):
        raise ValueError("Iteration limits must be positive integers")
    if not 0 < tol < 1:
        raise ValueError("Invalid CG controls")
    if not (torch.isfinite(q) & (q < 0)).all():
        raise ValueError("CG requires strictly compressive densities")
    if not hasattr(shell, "_anchored"):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        u, v = shell.edges.cpu().numpy().T
        n = len(shell.fixed)
        graph = coo_matrix(([1] * len(u), (u, v)), shape=(n, n))
        count, labels = connected_components(graph, directed=False)
        shell._anchored = len(set(labels[shell.fixed.cpu().numpy()])) == count
    if not shell._anchored:
        raise ValueError("Each connected component needs a support")
    system = (
        AssembledCSR(shell, q, initial)
        if backend == "sparse"
        else LocalStiffness(shell, q, initial, backend)
    )
    system.tol, system.limit = tol, max_iter
    system.adjoint_kmax = adjoint_kmax
    gravity = loads.area_gravity(shell, data, backend) if update_loads else None
    stats.update(
        operator=system, gravity=gravity, setup_ms=1000 * (now(seed.device) - start)
    )

    # TNA differentiates through CG. FDM and both iterative methods use adjoints.
    implicit = torch.is_grad_enabled() and (update_loads or not vertical)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not implicit):
        X, load = equilibrium(shell, data, system, gravity, vertical, stats, kmax=kmax)
    if implicit:
        X = ImplicitEquilibrium.apply(
            q, X, system, gravity, data["intensity"], shell.edges, vertical
        )
    tail, head = shell.edges.T
    forces = q * (X[head] - X[tail]).norm(dim=2, keepdim=True)
    return X, forces, load


def equilibrium(shell, data, system, gravity, vertical, stats, *, kmax=100):
    """Repeat the equilibrium solve only when the load depends on geometry."""
    seed = data["seed"]
    intensity = data["intensity"]
    load = gravity(seed, intensity) if gravity else data["p"]
    scale = cg.norm(load[~shell.fixed])
    count = 0
    change = 0.0
    for outer in range(1, kmax + 1):
        rhs = -load[:, :, 2:] if vertical else -load
        position, steps = system.solve(rhs, scale)
        count += steps
        X = torch.cat((seed[:, :, :2], position), 2) if vertical else position
        if gravity is None:
            break
        updated = gravity(X, intensity)
        change = (
            ((updated - load).abs().amax((0, 2), keepdim=True) / scale).max().item()
        )
        load = updated
        if change <= system.tol and balanced(
            shell, data["q"], X, load, scale, system.tol
        ):
            break
    else:
        raise RuntimeError(f"Area loads did not converge within {kmax} solves")
    stats.update(iterations=count, outer=outer, load_change=change)
    return X, load


def balanced(shell, q, X, load, scale, tol=cg.EPS):
    tail, head = shell.edges.T
    flux = q * (X[head] - X[tail])
    residual = load.index_add(0, tail, flux).index_add(0, head, -flux)[~shell.fixed]
    resultant = residual.sum(0).norm(dim=1)
    return (cg.norm(residual) <= tol * scale).all() and (
        resultant <= cg.BALANCE * scale.flatten()
    ).all()
