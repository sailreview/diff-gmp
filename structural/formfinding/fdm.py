"""Force-density equilibrium for one mesh. Compression is negative."""

import torch

from cw import afn, cfn, lfn

from ..backends.incidence import Incidence
from .loads import tributary_area
from .self_weight import consistency_losses, self_weight, stabilise_area


def residual(G, X, q, P):
    """Eq. (3.7). Each neighbour u sends q_uv (X_u - X_v) to v."""
    mesh = G.workspace()
    mesh.v["X"], mesh.v["P"], mesh.e["q"] = X, P, q
    relation = ("v", "e", "v")
    mesh.apply_links(
        [
            lfn.u_sub_v("X", out="dX"),
            lfn.l_mul_l("q", "dX", out="F"),
        ],
        ltype=relation,
        directed=True,
    )
    mesh.apply_aggregate(lfn.copy("F"), afn.sum("F_int"), ltype=relation)
    return mesh.apply_cells(cfn.c_add_c("P", "F_int", out="R"), ctype="v")


def reduced_system(G, q):
    """Dense free-node stiffness and support contribution for one shell."""
    if q.shape != (len(G.edges), 1):
        raise ValueError("Expected one column of member densities")
    X = G.x
    u, v = G.edges.T
    C = X.new_zeros(len(q), len(X))
    i = torch.arange(len(q))
    C[i, u], C[i, v] = -1.0, 1.0
    free = ~G.fixed
    K = C.T @ (q * C)
    offset = K[free][:, G.fixed] @ X[G.fixed]

    return K[free][:, free], offset


def fdm(G, q, P):
    """Recover a single shell from predicted densities and prescribed loads."""
    K, offset = reduced_system(G, q)
    free = ~G.fixed
    X = G.x.clone()
    X[free] = torch.linalg.solve(K, P[free] - offset)
    return X


def factorise(G, q):
    """Reuse a reduced LU factorisation for differentiable load trajectories."""
    K, offset = reduced_system(G, q)
    lu, piv = torch.linalg.lu_factor(K)
    X, free = G.x, ~G.fixed

    def equilibrium(P):
        Y = X.clone()
        Y[free] = torch.linalg.lu_solve(lu, piv, P[free] - offset)
        return Y

    return equilibrium


def tna(G, q, P):
    """Solve for heights on a horizontally equilibrated plan."""
    K, offset = reduced_system(G, q)
    X = G.x.clone()
    X[~G.fixed, 2:] = torch.linalg.solve(K, P[~G.fixed, 2:] - offset[:, 2:])
    return X


def ifdm(G, q, w, *, kmax=100, tol=1e-7, alpha=10, A0=None):
    """Update self-weight until full-load equilibrium, or take kmax steps if tol is None."""
    if not isinstance(kmax, int) or kmax < 1 or (tol is not None and tol <= 0):
        raise ValueError("Use a positive kmax and a positive tolerance or None")
    X = G.x
    A = tributary_area(G, X)
    if A0 is None:
        A0 = A.sum()
    # Geometry changes the load, while the prescribed densities keep the stiffness fixed.
    solve_load = factorise(G, q)
    free = ~G.fixed
    scale = self_weight(A, w)[free].norm().clamp_min(1e-15)

    for _ in range(kmax):
        A_cap = stabilise_area(G, A, A0, alpha)
        P = self_weight(A_cap, w)
        X = solve_load(P)
        A = tributary_area(G, X)
        if tol is None:
            continue

        # A stationary shape under a reduced load may still be out of balance.
        P_full = self_weight(A, w)
        R = residual(G, X, q, P_full)
        if (P_full - P).abs().max() <= tol * scale and R[free].norm() <= tol * scale:
            return X

    if tol is not None:
        raise RuntimeError(f"Full-load equilibrium not reached in {kmax} updates")
    return X


def consistency(G, q, w, *, kmax=10, alpha=10, A0=None):
    """Unroll a finite trajectory and evaluate its full-load defect."""

    if A0 is None:
        A0 = tributary_area(G, G.x).sum()
    X = ifdm(G, q, w, kmax=kmax, tol=None, alpha=alpha, A0=A0)
    A = tributary_area(G, X)
    A_cap = stabilise_area(G, A, A0, alpha)
    Y = fdm(G, q, self_weight(A, w))
    A_next = tributary_area(G, Y)
    return X, consistency_losses(w * A, w * A_cap, w * A_next)


# The matrix-free solver stores each member once and returns opposite endpoint forces.
def structural_workspace(shell, backend):
    """Reuse the mesh's physical incidence with separate solver fields."""
    G = shell.workspace(members_only=True)
    G.incidence = Incidence(shell.edges, len(shell.x), backend)
    return G


def member_vectors(G, X):
    G.v["X"] = X
    return G.apply_links(lfn.u_sub_v("X", out="U"), ltype=("v", "e", "v"))


def nodal_forces(G, q):
    """Multiply member vectors by density and return opposite endpoint forces."""
    G.e["q"] = q
    G.apply_cells(cfn.c_mul_c("q", "U", "F"), ctype="e")
    return G.apply_aggregate(
        lfn.signed_copy("F"), afn.sum("P_int"), ltype=("e", "to", "v")
    )


def stiffness(G, X, q):
    """Apply C.T diag(q) C through oriented vertex–member incidence."""
    member_vectors(G, X)
    return nodal_forces(G, q)
