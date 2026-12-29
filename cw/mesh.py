"""Fixed mesh topology. Physical members precede any support-only panel sides."""

from collections import UserDict

import torch

from .network import CWNetwork


class EdgeFields(UserDict):
    """One row per mesh edge. Physical members occupy the first rows."""

    def __init__(self, members, edges):
        super().__init__()
        self.members = members
        self.edges = edges

    def __setitem__(self, name, values):
        if values.ndim == 0 or len(values) not in (self.members, self.edges):
            raise ValueError(
                f"{name} needs {self.edges} edge rows or {self.members} member rows"
            )
        if len(values) < self.edges:
            sides = values.new_zeros(self.edges - self.members, *values.shape[1:])
            values = torch.cat((values, sides), dim=0)
        self.data[name] = values


class CWMesh(CWNetwork):
    """A mesh with physical members and any additional sides needed by faces.

    edges contains the member endpoints. ends lists the endpoints of every
    mesh edge, starting with the members in their original order.
    """

    def __init__(self, X, edges, faces, fixed, **fields):
        self._pairs = {}
        self.link_fields = {}
        self.transfers = {}
        self.incidence = None
        self.x, self.edges, self.faces, self.fixed = X, edges, faces, fixed
        self.__dict__.update(fields)
        pairs = edges.tolist()
        lookup = {tuple(sorted(pair)): i for i, pair in enumerate(pairs)}
        vf, ef = [], []
        for i, ring in enumerate(faces.tolist()):
            for a, b in zip(ring, ring[1:] + ring[:1]):
                key = tuple(sorted((a, b)))
                if key not in lookup:
                    if not (fixed[a] and fixed[b]):
                        raise ValueError("Missing free member")
                    lookup[key] = len(pairs)
                    pairs.append([a, b])
                vf.append((a, i))
                ef.append((lookup[key], i))
        self.ends = torch.tensor(pairs, dtype=torch.long)
        self.count = {"v": len(X), "e": len(pairs), "f": len(faces), "g": 1}
        self._reset_fields()
        self.v.update(X=X, fixed=fixed)
        self.links = {}

        def connect(a, b, uv):
            u, v = torch.tensor(uv, dtype=torch.long).reshape(-1, 2).T
            self.links[a + b] = (u, v)
            self.links[b + a] = (v, u)

        connect("v", "e", [(a, i) for i, pair in enumerate(pairs) for a in pair])
        connect("v", "f", vf)
        connect("e", "f", ef)
        for a in "vef":
            connect(a, "g", [(i, 0) for i in range(self.count[a])])

    def _reset_fields(self):
        self.v, self.f, self.g = {}, {}, {}
        self.e = EdgeFields(len(self.edges), len(self.ends))
        self.cells = {"v": self.v, "e": self.e, "f": self.f, "g": self.g}


def batch(meshes, relations=()):
    """Disjoint mesh union with optional directed shell-to-shell links."""
    X, edges, faces, fixed, owners = [], [], [], [], []
    offset = 0
    for i, mesh in enumerate(meshes):
        X.append(mesh.x)
        edges.append(mesh.edges + offset)
        faces.append(mesh.faces + offset)
        fixed.append(mesh.fixed)
        owners.extend([i] * len(mesh.x))
        offset += len(mesh.x)
    G = CWMesh(*map(torch.cat, (X, edges, faces, fixed)))
    G.count["g"] = len(meshes)
    owner = torch.tensor(owners)
    for k, ids in zip("vef", (owner, owner[G.ends[:, 0]], owner[G.faces[:, 0]])):
        cells = torch.arange(len(ids))
        G.links[k + "g"] = cells, ids
        G.links["g" + k] = ids, cells
    G.links["gg"] = tuple(torch.tensor(relations, dtype=torch.long).reshape(-1, 2).T)
    return G
