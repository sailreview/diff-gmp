"""Tributary loads on polygon meshes and a quadrilateral CSR shortcut."""

import torch

from cw import afn, lfn

from ..backends.operators import Transfer


def triangle_load(C, X0, U, w):
    """Send the weight of each centroid–side triangle to its bounding edge."""

    def message(face, edge, f, e):
        V = face[C][f] - edge[X0][e]
        A = 0.5 * torch.linalg.cross(edge[U][e], V).norm(dim=-1, keepdim=True)
        return face[w][f] * A

    return lfn.Message(message)


def distribute(G):
    """A face sends each triangle share to its side, then half to each endpoint."""
    G.apply_aggregate(lfn.send("X"), afn.mean("C"), ltype=("v", "to", "f"))
    G.apply_links(
        [lfn.copy_u("X", "X0"), lfn.u_sub_v("X", out="U")], ltype=("v", "e", "v")
    )
    G.apply_aggregate(
        triangle_load("C", "X0", "U", "w"),
        afn.sum("W"),
        ltype=("f", "to", "e"),
    )
    return G.apply_aggregate(lfn.scale("W", 0.5), afn.sum("W"), ltype=("e", "to", "v"))


def tributary_area(G, X):
    """Nodal tributary areas are the shares for unit surface weight."""
    mesh = G.workspace()
    mesh.v["X"] = X
    mesh.f["w"] = X.new_ones(len(G.faces), 1)
    return distribute(mesh)


class AreaLoad:
    """Reuse the mesh and its reductions over successive area updates."""

    def __init__(self, shell, intensity, backend):
        self.intensity = intensity
        G = self.mesh = shell.workspace()
        for route in ("vf", "fe", "ev"):
            _, dst = G.links[route]
            links = torch.arange(len(dst), device=dst.device)
            G.transfers[route] = Transfer(
                links, dst, len(dst), G.count[route[1]], G.x, backend
            )

    def __call__(self, x, intensity=None):
        G = self.mesh
        single = x.ndim == 2
        X = x[:, None] if single else x
        w = self.intensity if intensity is None else intensity
        G.v["X"] = X
        G.f["w"] = torch.as_tensor(w, dtype=X.dtype, device=X.device).expand(
            G.count["f"], X.size(1)
        )[..., None]

        W = distribute(G)

        P = torch.zeros_like(X)
        P[..., 2:] = -W
        return P[:, 0] if single else P


class Gravity:
    """Quad centroid CWG gravity; each face corner receives its two half-side loads."""

    def __init__(self, faces, n, backend):
        self.faces = faces
        ids = faces.flatten()
        transfer = {"DGL": "mp", "scatter": "scatter", "pyg_fused": "pyg_fused"}.get(
            backend, "csr"
        )
        self.transfer = Transfer(
            torch.arange(len(ids), device=ids.device),
            ids,
            len(ids),
            n,
            torch.empty(0, device=ids.device),
            transfer,
        )

    def __call__(self, x, intensity):
        corners = x[self.faces]
        radial = corners - corners.mean(1, keepdim=True)
        half = 0.25 * torch.cross(radial, radial.roll(-1, 1), dim=-1).norm(dim=-1)
        weight = self.transfer((half + half.roll(1, 1)).flatten(0, 1)) * intensity
        p = torch.zeros_like(x)
        p[:, :, 2] = -weight
        return p


def area_gravity(s, d, backend):
    """Prepare the load operator once per solve."""
    if backend == "sparse":
        # Retain the original indexed quadrilateral baseline.
        return Gravity(s.faces, len(d["seed"]), backend)
    code = "mp" if backend == "DGL" else backend
    return AreaLoad(s, None, code)
