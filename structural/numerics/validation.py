"""Check loads, forces, geometry and equilibrium independently of the backend."""

from . import cg


def validate(s, d, x, f, p, method):
    # Reconstruct the nodal balance directly from signed axial forces.
    u, v = s.edges.T
    delta = x[v] - x[u]
    flux = f * delta / delta.norm(dim=2, keepdim=True)
    r = p.index_add(0, u, flux).index_add(0, v, -flux)[~s.fixed]
    scale = d["area_scale"] if method in ("iTNA", "iFDM") else cg.norm(d["p"][~s.fixed])
    eq = (cg.norm(r) / scale).max().item()
    net = (r.sum(0).norm(dim=1) / scale.flatten()).max().item()
    errors = [
        (cg.norm(a - b) / cg.norm(b)).max().item()
        for a, b in [(x, d["x"]), (f, d["force"]), (p, d["p"])]
    ]
    return dict(
        eq=eq,
        net=net,
        xyz_error=errors[0],
        force_error=errors[1],
        load_error=errors[2],
        converged=eq <= cg.EPS
        and max(net, *errors) <= cg.BALANCE
        and f.max().item() < 0,
    )
