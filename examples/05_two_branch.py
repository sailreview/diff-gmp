"""Why a stationary capped iterate can still fail full-load equilibrium."""

import torch

from cw.energies import energies, regularise
from structural.formfinding.fdm import consistency, fdm
from structural.formfinding.loads import AreaLoad, tributary_area
from structural.two_branch import apex, height_history, plan_area


def solve_pair(G, pair, gravity, reference, cap, weights):
    # The four spokes alternate between q_A and q_B around the apex.
    q = pair.repeat(2)[:, None]
    X, gaps = consistency(G, q, 1.0, A0=reference, kmax=20, alpha=cap)
    # Take one further step with the full weight of the returned geometry.
    defect = (fdm(G, q, gravity(X)) - X)[-1, 2].abs()
    loss = sum(gaps.values()) + regularise(energies(G, X, q), weights)
    A = tributary_area(G, X).sum()
    removed = 0.0 if cap is None else (1 - cap * reference / A).clamp_min(0)
    return loss, X[-1, 2], defect, removed


def fit_pair(G, initial, gravity, reference, weights):
    pair = initial.clone().requires_grad_()
    opt = torch.optim.LBFGS([pair], max_iter=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss, _, _, _ = solve_pair(G, pair, gravity, reference, 10, weights)
        loss.backward()
        return loss

    opt.step(closure)
    return pair.detach()


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    G, pair, roots = apex(start=12.0)
    gravity = AreaLoad(G, 1.0, "scatter")
    zero_apex = G.x.clone()
    zero_apex[-1, 2] = 0
    reference = plan_area(G)

    # Both roots must solve the original, unsquared equilibrium equation.
    q = pair.repeat(2)[:, None]
    for h in roots:
        X = zero_apex.clone()
        X[-1, 2] = h
        torch.testing.assert_close(fdm(G, q, gravity(X)), X)
    print(f"Equilibrium heights (m)   {roots[0]:.3f} and {roots[1]:.3f}")
    print(f"Fixed-load height (m)     {fdm(G, q, gravity(zero_apex))[-1, 2]:.3f}")

    for cap in (10, 100):
        trace = list(height_history(G, pair, cap))
        h, error = trace[-1]
        print(
            f"Cap {cap}: {len(trace)} evaluations, h = {h:.4f} m, full-load residual = {error:.2e}"
        )

    # The inverse problem uses a fixed budget so gradients follow the same number of solves.
    print("\nAfter 20 updates       Height (m)   Defect (m)   Weight removed")
    for cap in (None, 10):
        _, h, defect, removed = solve_pair(G, pair, gravity, reference, cap, {})
        label = "Uncapped" if cap is None else f"Cap {cap}"
        print(f"{label:<22} {h:10.3f}   {defect:10.3f}   {removed:14.3%}")

    cases = {
        "Consistency": {},
        "With edge energy": {"e": 0.001},
        "With all energies": {"v": 0.001, "e": 0.001, "f": 0.001},
    }
    print("\nAfter fitting             q_A      q_B   Height (m)   Defect (m)")
    for label, weights in cases.items():
        fitted = fit_pair(G, pair, gravity, reference, weights)
        _, h, defect, _ = solve_pair(G, fitted, gravity, reference, 10, weights)
        print(
            f"{label:<21} {fitted[0]:7.3f}  {fitted[1]:7.3f}   {h:10.3f}   {defect:10.3e}"
        )


if __name__ == "__main__":
    main()
