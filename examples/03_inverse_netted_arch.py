"""Fit five heights on a tension net suspended between compression arches."""

import torch

from cw.energies import energies, regularise
from structural.arch import netted_arch
from structural.formfinding.fdm import consistency
from structural.formfinding.loads import tributary_area


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    G, q0, ids = netted_arch(n=6)
    w = 0.24
    A0 = tributary_area(G, G.x).sum()

    # Prescribe one target on each arch and three across the middle of the net.
    vertices = ids[[0, 6, 3, 3, 3], [3, 3, 1, 3, 5]]
    heights = torch.tensor([1.8, 1.8, 0.25, 0.65, 0.25])
    weights = dict(v=0.01, e=0.001, f=0.01)
    lambda_R, lambda_FP = 1.0, 1.0
    theta = torch.zeros_like(q0, requires_grad=True)

    def objective():
        # A positive multiplier preserves the sign of each initial density.
        q = q0 * torch.exp(0.6 * theta.tanh())
        X, gaps = consistency(G, q, w, A0=A0, kmax=10, alpha=10)
        fit = (X[vertices, 2] - heights).square().mean()
        energy = regularise(energies(G, X, q), weights)
        sw = lambda_R * gaps["reduction"] + lambda_FP * gaps["fixed_point"]
        return fit + sw + energy, fit, gaps

    opt = torch.optim.LBFGS([theta], max_iter=25, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss, _, _ = objective()
        loss.backward()
        return loss

    with torch.no_grad():
        initial, before, _ = objective()
    opt.step(closure)
    with torch.no_grad():
        final, after, gaps = objective()
    print(f"Objective          {initial:.6f} to {final:.6f}")
    print(f"Height MSE (m²)    {before:.6f} to {after:.6f}")
    print("Self-weight gaps", {k: v.item() for k, v in gaps.items()})
    if not (final < initial and after < before):
        raise ValueError("The objective and height error should both decrease.")


if __name__ == "__main__":
    main()
