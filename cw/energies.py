"""Masked per-cell Dirichlet energy on a mesh adjacency."""

from . import afn, lfn


def compute_cell_feats_dirichlet(G, feat, mask, ltype, p=2):
    """Use a vector feature and one scalar mask per cell and shared entity."""
    _, _, dst = ltype
    G.apply_links(
        [
            lfn.prod(in_u=mask, in_v=mask, in_l=mask, out="_mask"),
            lfn.u_sub_v(in_u=feat, in_v=feat, out="_dv"),
            lfn.norm("_dv", out="_dv_nrm"),
            lfn.pow("_dv_nrm", out="_dv_nrmp", p=p),
        ],
        ltype=ltype,
        directed=True,
    )
    G.apply_aggregation(
        lfn.copy(["_dv_nrmp", "_mask"]),
        afn.weighted_mean("_dv_nrmp", w="_mask", out="_D"),
        ltype=ltype,
    )
    G.link_fields.pop(ltype)
    return G.cells[dst].pop("_D")


def energies(mesh, X, q, masks=None):
    """Dirichlet energies of height, axial force magnitude and panel area."""
    import torch

    G = mesh.workspace()
    u, v = mesh.edges.T
    force = q.abs() * (X[v] - X[u]).norm(dim=1, keepdim=True)
    corners = X[mesh.faces]
    radial = corners - corners.mean(1, keepdim=True)
    areas = torch.linalg.cross(radial, radial.roll(-1, 1)).norm(dim=-1).sum(1) / 2
    G.v["z"] = X[:, 2:]
    G.e["force"] = force
    G.f["area"] = areas[:, None]
    for k in "vef":
        G.cells[k]["w"] = (masks or {}).get(k, X.new_ones(G.count[k]))
    # A support-only panel side can connect faces but has no axial force.
    values = {}
    for relation, field in (("vev", "z"), ("fef", "area"), ("eve", "force")):
        if relation == "eve":
            G.e["w"] = G.e["w"] * (torch.arange(G.count["e"]) < len(q))
        D = compute_cell_feats_dirichlet(G, field, "w", tuple(relation))
        values[relation[0]] = D[: len(q)].mean() if field == "force" else D.mean()
    return values


def regularise(values, weights, reference=None):
    """Weight each energy directly or penalise departure from a reference."""

    def term(k):
        if reference is None:
            return values[k]
        return (values[k] - reference[k]).square()

    return sum(weights.get(k, 0) * term(k) for k in "vef")
