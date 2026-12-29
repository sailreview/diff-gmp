"""Compression-only CW networks on a single shell."""

import torch
from torch import nn
from torch.nn import functional as F

from cw import afn, cfn, lfn


def features(G, dimension):
    """Table 22. The training shells carry pressure on all panels."""
    X = G.v["X"]
    centres = G.apply_links(lfn.u_add_v("X", out="Xsum")) / 2
    U = G.apply_links(lfn.u_sub_v("X", out="U"))
    perimeter = G.links["ef"][0].bincount(minlength=G.count["e"]) == 1
    boundary = X.new_zeros(len(X), 1)
    boundary[G.ends[perimeter]] = 1
    inputs = {
        "v": torch.cat([X, boundary, G.fixed[:, None].to(X), G.v["P"][:, 2:3]], 1),
        "e": torch.cat(
            [
                centres,
                U[:, :2].norm(dim=1, keepdim=True),
                G.apply_cells(cfn.norm("U", out="length"), "e"),
            ],
            1,
        ),
    }
    if dimension >= 2:
        inputs["f"] = X.new_ones(G.count["f"], 1)
    return inputs


class CellGMPLayer(nn.Module):
    """One destination type. Each relation has its own message and gate."""

    def __init__(self, width, relations):
        super().__init__()
        self.relations = relations
        self.messages = nn.ModuleList()
        for _, via, _ in relations:
            n = 2 if via == "to" else 3
            self.messages.append(
                nn.Sequential(
                    nn.Linear(n * width, width), nn.SiLU(), nn.Linear(width, width + 1)
                )
            )
        self.local = nn.Linear(width, width)

    def forward(self, G, kind, feedback=None):
        # Eq. (A.55). Keep a separate message map for each incoming relation.
        local = G.apply_cells(cfn.MLP(self.local, "h", out="local"), kind)
        incoming = []
        for relation, net in zip(self.relations, self.messages):
            if relation[1] == "to":
                message = lfn.MLP(net)
            else:
                G.apply_links(lfn.via_MLP(net), relation, directed=True)
                message = lfn.copy("m")
            incoming.append(G.apply_aggregate(message, afn.sum("m"), relation))
        z = F.silu(local + F.silu(sum(incoming)))
        if feedback is not None:
            z = z + feedback
        return z


class ShellLayer(nn.Module):
    """Pool each dimension separately and broadcast the updated shell state."""

    def __init__(self, width):
        super().__init__()
        self.project = nn.ModuleDict({k: nn.Linear(width, width) for k in "vef"})
        self.gru = nn.GRUCell(3 * width, 3 * width)
        self.feedback = nn.ModuleDict({k: nn.Linear(3 * width, width) for k in "vef"})

    def forward(self, G):
        summaries = []
        for k in "vef":
            G.apply_cells(cfn.MLP(self.project[k], "h", out="projected"), k)
            mean = G.apply_aggregate(lfn.send("projected"), afn.mean(k), (k, "to", "g"))
            summaries.append(mean)

        G.g["summary"] = torch.cat(summaries, dim=1)
        G.apply_cells(cfn.GRU(self.gru, "summary"), "g")
        feedback = {}
        for k in "vef":
            G.apply_cells(cfn.MLP(self.feedback[k], "h", out="out"), "g")
            feedback[k] = G.apply_aggregate(
                lfn.send("out"), afn.sum("feedback"), ("g", "to", k)
            )
        return feedback


def cell_relations(dimension):
    """Local relations in Table 8. The third level adds a separate shell update."""
    relations = {
        "v": [("e", "to", "v"), ("v", "e", "v")],
        "e": [("v", "to", "e"), ("e", "v", "e")],
    }
    if dimension >= 2:
        relations["e"] += [("f", "to", "e"), ("e", "f", "e")]
        relations["f"] = [("e", "to", "f"), ("f", "e", "f")]
    return relations


class CWNet(nn.Module):
    """Predict one force density per member from the target shell.

    Vertices and edges exchange messages in all three models. CWNet2 adds
    faces and CWNet3 also feeds a shell summary back to each cell type."""

    def __init__(self, dimension=2, width=13, steps=4):
        super().__init__()
        if dimension not in (1, 2, 3) or width < 6 or steps < 1:
            raise ValueError("Expected dimension 1, 2 or 3, width >= 6 and steps >= 1")
        self.dimension = dimension
        self.width = width
        self.steps = steps
        relations = cell_relations(dimension)
        self.kinds = tuple(relations)
        self.layers = nn.ModuleList()
        for i in range(steps):
            # Only the final edge state enters the Q readout.
            kinds = self.kinds if i < steps - 1 else ("e",)
            self.layers.append(
                nn.ModuleDict({k: CellGMPLayer(width, relations[k]) for k in kinds})
            )
        self.grus = nn.ModuleDict(
            {k: nn.GRUCell(width, width) for k in self.kinds if steps > 1 or k == "e"}
        )
        self.shell = ShellLayer(width) if dimension == 3 else None
        self.head = nn.Linear(width, 1)

    def forward(self, G, scale):
        for k, x in features(G, self.dimension).items():
            G.cells[k]["h"] = F.pad(x, (0, self.width - x.size(1)))

        if self.shell is not None:
            G.g["h"] = G.x.new_zeros(G.count["g"], 3 * self.width)

        for layer in self.layers:
            # All cells read the same layer before committing their new states.
            feedback = self.shell(G) if self.shell is not None else {}
            for k, op in layer.items():
                G.cells[k]["update"] = op(G, k, feedback.get(k))
            # Eq. (A.56). Advance the GRUs only after all messages are available.
            for k in layer:
                G.apply_cells(cfn.GRU(self.grus[k], "update"), k)

        z = self.head(G.e["h"][: len(G.edges)])
        return -scale * F.softplus(z).square()


def cw1(width=17, **kwargs):
    return CWNet(1, width=width, **kwargs)


def cw2(width=13, **kwargs):
    return CWNet(2, width=width, **kwargs)


def cw3(width=11, **kwargs):
    return CWNet(3, width=width, **kwargs)
