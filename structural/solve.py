"""Shared compression-shell solvers. Tensor axes are entity, design, channel."""

from .formfinding import elastic_dr
from .numerics import batched

CODES = {"CSR": "sparse", "Scatter": "scatter", "DGL": "DGL", "PyG": "pyg_fused"}


def solve(
    G,
    X,
    q,
    P,
    method="FDM",
    backend="Scatter",
    *,
    w=None,
    reference=None,
    tol=1e-7,
    max_iter=5000,
    kmax=None,
    adjoint_kmax=100,
):
    """Solve a batch and return (X, axial forces, loads) and iteration statistics.

    kmax limits geometry updates or DR steps. max_iter limits each CG solve.
    The implicit backward pass has a separate adjoint_kmax budget.
    """
    d = dict(seed=X, q=q, p=P, intensity=w)
    code = CODES[backend]
    stats = {}
    if method == "DR":
        if reference is None:
            raise ValueError("DR needs a reference geometry for the rest lengths")
        # Rest stiffness is prescribed. Only prestress is the design variable.
        d.update(x=reference, q=q.detach(), dr_prestress=q)
        fields = elastic_dr.relax(
            G,
            d,
            P,
            "incidence-CSR" if backend == "CSR" else code,
            stats,
            tol=tol,
            kmax=20000 if kmax is None else kmax,
        )
    elif method in ("FDM", "iFDM", "TNA", "iTNA"):
        if method.startswith("i") and w is None:
            raise ValueError("Area intensity required")
        fields = batched.solve(
            G,
            d,
            code,
            stats,
            update_loads=method.startswith("i"),
            vertical=method.endswith("TNA"),
            tol=tol,
            max_iter=max_iter,
            kmax=100 if kmax is None else kmax,
            adjoint_kmax=adjoint_kmax,
        )
    else:
        raise ValueError(method)
    return fields, stats
