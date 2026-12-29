"""Compare five equilibrium calculations on the same barrel vault."""

import torch

from structural.formfinding.fdm import fdm, ifdm, tna
from structural.numerics.validation import validate
from structural.solve import solve
from structural.vault import family, fixture


def compare_solvers(G, case):
    print(f"{'Method':<9} {'Outer':>6} {'CG / DR':>8} {'Relative residual':>20}")
    for method in ("FDM", "iFDM", "TNA", "iTNA", "DR"):
        fields, stats = solve(
            G,
            case["seed"],
            case["q"],
            case["p"],
            method,
            w=case["intensity"],
            reference=case["x"],
        )
        X, forces, loads = fields
        torch.testing.assert_close(X[G.fixed], case["seed"][G.fixed])
        check = validate(G, case, X, forces, loads, method)
        if not check["converged"]:
            raise ValueError(f"{method} failed the equilibrium check: {check}")
        print(
            f"{method:<9} {stats['outer']:6d} {stats['iterations']:8d} {check['eq']:20.3e}"
        )


def check_fdm(G, case):
    # The direct solver takes one design. CG keeps the batch axis in position 1.
    q = case["q"][:, 0].clone().requires_grad_()
    P = case["p"]
    direct = fdm(G, q, P[:, 0])
    (cg, _, _), _ = solve(G, case["seed"], q[:, None], P, tol=1e-11)
    torch.testing.assert_close(cg[:, 0], direct, atol=1e-9, rtol=1e-9)

    # Differentiate the same scalar objective through each solution.
    grad = torch.autograd.grad(direct.square().sum(), q)[0]
    adjoint = torch.autograd.grad(cg.square().sum(), q)[0]
    torch.testing.assert_close(grad, adjoint, atol=1e-7, rtol=1e-7)
    print(f"Maximum coordinate difference  {(direct - cg[:, 0]).abs().max():.3e}")
    print(f"Maximum gradient difference    {(grad - adjoint).abs().max():.3e}")


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    G = fixture(8)
    case = family(G)
    compare_solvers(G, case)
    check_fdm(G, case)
    # Both formulations use the same horizontal equilibrium plan on this vault.
    q, P = case["q"][:, 0], case["p"][:, 0]
    X = tna(G, q, P)
    torch.testing.assert_close(X, fdm(G, q, P))
    Y = ifdm(G, q, case["intensity"], kmax=100, tol=1e-7, alpha=10)
    torch.testing.assert_close(Y, case["x"][:, 0], rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    main()
