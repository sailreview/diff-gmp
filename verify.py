"""Check physical equilibrium, loss derivatives and examples."""

import argparse
from importlib import import_module

import torch

from cw import afn, cfn, lfn
from cw.energies import compute_cell_feats_dirichlet, energies, regularise
from cw.mesh import batch
from learning.data import shells
from learning.losses import objectives
from learning.network import cw1, cw2, cw3
from structural.formfinding.fdm import (
    consistency,
    factorise,
    fdm,
    ifdm,
    residual,
    stiffness,
    structural_workspace,
)
from structural.formfinding.loads import tributary_area
from structural.formfinding.self_weight import (
    consistency_losses,
    self_weight,
    stabilise_area,
)
from structural.solve import solve
from structural.two_branch import apex, height_history, plan_area
from structural.vault import family, fixture


def check_operator(G, target, backends):
    """Compare signed CW transfers to the assembled equation at a trial state."""
    X = G.x[:, None] * 1.07
    q = target[:, None].clone().requires_grad_()
    u, v = G.edges.T
    C = X.new_zeros(len(q), len(X))
    i = torch.arange(len(q))
    C[i, u], C[i, v] = -1.0, 1.0
    expected = C.T @ (q[:, 0] * (C @ X[:, 0]))
    grad = torch.autograd.grad(expected.square().sum(), q)[0]
    workspaces = [G.workspace(members_only=True), structural_workspace(G, "scatter")]
    if backends:
        workspaces.extend(
            structural_workspace(G, name) for name in ("DGL", "pyg_fused")
        )
    for workspace in workspaces:
        P = stiffness(workspace, X, q)
        torch.testing.assert_close(P[:, 0], expected)
        torch.testing.assert_close(torch.autograd.grad(P.square().sum(), q)[0], grad)
    print("CW forces and gradients agree with the assembled equation")


def check_mesh_forces():
    """The README calculation must agree with physical incidence on every shell."""

    count = extra = 0
    for G, target, _ in shells():
        q = target.clone().requires_grad_()
        full = G.x.new_ones(len(G.ends), 1)
        G.e["q"] = full
        assert G.cells["e"]["q"] is full
        G.e["q"] = q
        torch.testing.assert_close(G.e["q"][: len(q)], q)
        G.apply_links(lfn.u_sub_v("X", out="U"))
        G.apply_cells(cfn.c_mul_c("q", "U", out="F"), ctype="e")
        P = G.apply_aggregate(lfn.signed_copy("F"), afn.sum("P_int"), ("e", "to", "v"))

        u, v = G.edges.T
        C = G.x.new_zeros(len(q), len(G.x))
        i = torch.arange(len(q))
        C[i, u], C[i, v] = -1, 1
        expected = C.T @ (q * (C @ G.x))
        torch.testing.assert_close(P, expected)
        loads = G.v["P"]
        torch.testing.assert_close(residual(G, G.x, q, loads), loads - expected)
        torch.testing.assert_close(
            torch.autograd.grad(P.square().sum(), q)[0],
            torch.autograd.grad(expected.square().sum(), q)[0],
        )
        count += 1
        if len(G.ends) > len(q):
            extra += 1
            assert G.e["F"][len(q) :].count_nonzero() == 0

    assert 0 < extra < count
    print(
        f"Checked forces and gradients on {count} shells, including {extra} with panel-only sides"
    )


def check_dirichlet(G):
    """Independent dense incidence calculation for a small mesh."""

    for path in ("vev", "eve", "efe", "fef"):
        a, via, _ = path
        n, m = G.count[a], G.count[via]
        B = G.x.new_zeros(n, m)
        B[G.links[a + via]] = 1.0
        active = G.cells[a]["mask"] = torch.linspace(0.0, 1.0, n)
        weights = G.cells[via]["mask"] = torch.linspace(0.0, 1.0, m)
        X = G.cells[a]["test"] = torch.randn(n, 2, requires_grad=True)
        A = (B * weights) @ B.T
        A.fill_diagonal_(0.0)
        A = A * active[:, None] * active[None, :]
        degree = A.sum(1)
        differences = (X[:, None] - X[None, :]).square().sum(-1)
        expected = (A * differences).sum(1) / torch.where(degree > 0, degree, 1.0)
        actual = compute_cell_feats_dirichlet(G, "test", "mask", tuple(path))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), X)[0],
            torch.autograd.grad(expected.sum(), X)[0],
        )
    print("Masked Dirichlet values and gradients passed on four adjacencies")


def check_batch(G):
    pair = batch([G, G])
    pair.v["id"] = pair.links["vg"][1].to(G.x)[:, None]
    pooled = pair.apply_aggregate(lfn.send("id"), afn.mean("mean"), ("v", "to", "g"))
    torch.testing.assert_close(pooled, G.x.new_tensor([[0.0], [1.0]]))
    assert not (pair.links["gg"][0].numel())
    u, v, _ = pair.adjacency(("e", "v", "e"))
    assert (pair.links["eg"][1][u] == pair.links["eg"][1][v]).all()
    A = tributary_area(G, G.x)
    areas = torch.cat([20 * A, A])
    capped = stabilise_area(pair, areas, A.sum().repeat(2), 10)
    torch.testing.assert_close(capped, torch.cat([10 * A, A]))


def check_self_weight():
    # Eq. (3.19) detects redistribution even when total weight is unchanged.
    W = torch.tensor([1.0, 3.0])
    terms = consistency_losses(W, 0.5 * W, W.flip(0))
    torch.testing.assert_close(terms["reduction"], torch.tensor(1.25))
    torch.testing.assert_close(terms["fixed_point"], torch.tensor(0.8))

    G, ab, _ = apex(start=30.0)
    q = ab.repeat(2)[:, None]
    A0 = plan_area(G)
    torch.testing.assert_close(A0, torch.tensor(4.0))
    start, pair, _ = apex(start=12.0)
    trace = list(height_history(start, pair, 10))
    assert len(trace) == 88 and abs(trace[1][0] - 9.7) < 1e-12
    assert abs(trace[-1][0] - 2) < 1e-6 and trace[-1][1] <= 1e-7
    h, error = list(height_history(start, pair, 100))[-1]
    assert abs(h - 108.7) < 1e-10 and error > 1e-7
    A = tributary_area(G, G.x)
    assert A.sum() > 10 * A0
    capped = stabilise_area(G, A, A0, 10)
    torch.testing.assert_close(capped.sum(), 10 * A0)
    X = ifdm(G, q, 1.0, A0=A0, kmax=1, tol=None)
    torch.testing.assert_close(X, fdm(G, q, self_weight(capped, 1.0)))
    try:
        ifdm(G, q, 1.0, A0=A0, alpha=100, kmax=200)
    except RuntimeError as exc:
        assert "Full-load" in str(exc)
    else:
        raise AssertionError("A capped fixed point was accepted at full load")

    Y, terms = consistency(G, 2 * q, 1.0, A0=A0, kmax=40)
    assert terms["reduction"] == 0 and terms["fixed_point"] < 1e-12
    torch.testing.assert_close(Y[G.fixed], G.x[G.fixed])

    # Central difference through an active cap, away from the switch.
    def value(a):
        _, losses = consistency(G, 0.5 * a * q, 1.0, A0=A0, alpha=10, kmax=3)
        return sum(losses.values())

    a = torch.tensor(1.0, requires_grad=True)
    derivative = torch.autograd.grad(value(a), a)[0]
    h = 1e-5
    torch.testing.assert_close(
        derivative, (value(1 + h) - value(1 - h)) / (2 * h), rtol=1e-5, atol=1e-7
    )
    print("Area cap, full-load checks and loss gradients passed")


def check_iterations():
    G = fixture(8)
    case = family(G)
    args = (G, case["seed"], case["q"], case["p"])
    for method, controls in [
        ("FDM", dict(max_iter=1)),
        ("iFDM", dict(kmax=1, w=case["intensity"])),
        ("iTNA", dict(kmax=1, w=case["intensity"])),
        ("DR", dict(kmax=1, reference=case["x"])),
    ]:
        try:
            solve(*args, method, **controls)
        except RuntimeError as exc:
            assert "limit" in str(exc) or "within 1" in str(exc)
        else:
            raise AssertionError(f"{method} exceeded its iteration limit")

    try:
        solve(G, case["seed"], -case["q"], case["p"])
    except ValueError as exc:
        assert "compressive" in str(exc)
    else:
        raise AssertionError("CG accepted tension")

    _, stats = solve(*args, "iFDM", w=case["intensity"])
    fields, repeat = solve(*args, "iFDM", w=case["intensity"], kmax=stats["outer"])
    assert stats["iterations"] == repeat["iterations"]
    torch.testing.assert_close(fields[0], case["x"], rtol=1e-6, atol=1e-7)


def check_nonlinear_gradient():
    """Compare the implicit iFDM adjoint with centred differences through direct solves."""
    G = fixture(4)
    case = family(G)
    q = case["q"].clone().requires_grad_()
    w = case["intensity"].clone().requires_grad_()
    (X, _, _), _ = solve(G, case["seed"], q, case["p"], "iFDM", w=w, tol=1e-10)
    dq, dw = torch.autograd.grad(X[~G.fixed, :, 2].square().mean(), (q, w))

    def height_loss(q, w):
        Y = ifdm(G, q[:, 0], w, kmax=100, tol=1e-12, alpha=None)
        return Y[~G.fixed, 2].square().mean()

    h = 1e-5
    with torch.no_grad():
        direction = torch.linspace(-1.0, 1.0, len(q)).reshape_as(q)
        q_fd = (
            height_loss(q + h * direction, w) - height_loss(q - h * direction, w)
        ) / (2 * h)
        w_fd = (height_loss(q, w + h) - height_loss(q, w - h)) / (2 * h)
        torch.testing.assert_close((dq * direction).sum(), q_fd, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(dw.squeeze(), w_fd, rtol=1e-5, atol=1e-7)
    print("Nonlinear density and pressure gradients agree with finite differences")


def check_learning(G, target, scale):
    P = G.v["P"]
    torch.testing.assert_close(factorise(G, target)(P), G.x)
    q = (target * 0.9).requires_grad_()
    direct = fdm(G, q, P)
    reused = factorise(G, q)(P)
    torch.testing.assert_close(direct, reused)
    torch.testing.assert_close(
        torch.autograd.grad(direct.square().sum(), q)[0],
        torch.autograd.grad(reused.square().sum(), q)[0],
    )
    correct = objectives(G, target, target, scale)
    if max(correct.values()) > 1e-12:
        raise ValueError(correct)
    A0 = tributary_area(G, G.x).sum()
    intensity = P[:, 2].abs().sum() / A0
    for make in [cw1, cw2, cw3]:
        model = make().double()
        q = model(G, scale)
        if make is cw3:
            assert G.g["h"].shape == (1, 3 * model.width)
            for k in "vef":
                torch.testing.assert_close(
                    G.g[k], G.cells[k]["projected"].mean(0, keepdim=True)
                )
                expected = model.shell.feedback[k](G.g["h"])
                torch.testing.assert_close(
                    G.cells[k]["feedback"], expected.expand_as(G.cells[k]["h"])
                )
            with torch.no_grad():
                torch.testing.assert_close(model(G, scale), q)
        hidden = {k: G.cells[k]["h"].detach().clone() for k in model.kinds}
        losses = objectives(G, q, target, scale)
        _, gaps = consistency(G, q, intensity, A0=A0, kmax=3, alpha=0.01)
        for k, h in hidden.items():
            torch.testing.assert_close(G.cells[k]["h"], h)
        if not gaps["reduction"] > 0:
            raise ValueError("Expected an active cap")
        Y = fdm(G, q, P)
        energy = regularise(
            energies(G, Y, q), dict(v=1, e=1, f=1), energies(G, G.x, target)
        )
        (losses["T3"] + losses["T2"] + sum(gaps.values()) + energy).backward()
        if not all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        ):
            raise ValueError("Invalid network gradient")

    print("Equilibrium readout and gradients passed for all three CWNet models")


def check(backends=False):
    G, target, scale = next(shells())
    check_batch(G)
    check_mesh_forces()
    check_operator(G, target, backends)
    check_dirichlet(G)
    check_iterations()
    check_nonlinear_gradient()
    check_self_weight()
    check_learning(G, target, scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        action="store_true",
        help="Include DGL and PyG in the force and gradient checks.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(7)
    check(args.backends)
    for name in (
        "01_create_mesh",
        "02_formfinding",
        "03_inverse_netted_arch",
        "04_learning",
        "05_two_branch",
    ):
        print(f"\n{name}")
        import_module("examples." + name).main()
    print("\nAll checks passed.")
