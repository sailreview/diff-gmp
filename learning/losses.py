"""Equilibrium, shape and self-weight consistency losses for one design."""

from structural.formfinding.fdm import fdm, residual


def objectives(G, q, target, scale, *, recovered=None):
    """Evaluate load balance at the requested geometry before solving for shape."""
    X, P = G.x, G.v["P"]
    free = ~G.fixed
    R = residual(G, X, q, P)
    Y = fdm(G, q, G.v["P"]) if recovered is None else recovered
    diag2 = (X.amax(0) - X.amin(0)).square().sum()
    data = ((-q / scale).sqrt() - (-target / scale).sqrt()).square().mean()
    balance = R[free].square().sum() / P[free].square().sum().clamp_min(1e-16)
    shape = (Y - G.x)[free].square().sum(-1).mean() / diag2
    return dict(
        T0=data, T1=balance, T2=shape, T3=balance + 0.1 * data, T4=shape + 0.1 * data
    )
