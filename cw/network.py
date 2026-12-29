"""Named cell features and directed transfers on fixed connectivity."""

from copy import copy
from itertools import permutations

import torch


class CWNetwork:
    """A relation (source, via, destination) defines one message pass.

    Use "to" for direct incidence and a cell type for a shared neighbour.
    For example, ("f", "e", "f") connects faces across a common edge.
    """

    def adjacency(self, ltype):
        """Ordered pairs per shared entity, excluding self-links."""
        a, via, b = ltype
        if a != b or a + via not in self.links:
            raise ValueError(ltype)
        if ltype not in self._pairs:
            groups = [[] for _ in range(self.count[via])]
            cells, links = self.links[a + via]
            for cell, link in zip(cells.tolist(), links.tolist()):
                groups[link].append(cell)
            pairs = [
                (u, v, i)
                for i, group in enumerate(groups)
                for u, v in permutations(group, 2)
            ]
            self._pairs[ltype] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 3).T
        return self._pairs[ltype]

    def workspace(self, *, members_only=False):
        """Share topology, but keep solver iterates separate from learned features."""
        G = copy(self)
        G._pairs = {}
        G.link_fields = {}
        G.transfers = {}
        G.incidence = None
        if members_only:
            G.ends = self.edges
            G.count = dict(self.count, e=len(self.edges))
            G.links = {k: v for k, v in self.links.items() if k in ("ev", "ve")}
            for k in G.links:
                G.links[k] = tuple(t[: 2 * len(self.edges)] for t in G.links[k])
        G._reset_fields()
        return G

    def apply_links(self, fn, ltype=("v", "e", "v"), *, directed=False):
        """Use one stored orientation for mechanics or both directions for neighbourhoods."""
        if directed or ltype != ("v", "e", "v"):
            a, via, _ = ltype
            u, v, link = self.adjacency(ltype)
            fields = self.link_fields.setdefault(ltype, {})
            for op in fn if isinstance(fn, list) else [fn]:
                name, value = op(self.cells[a], self.cells[via], u, v, link, fields)
                fields[name] = value
            return value
        u, v = self.ends.T
        for op in fn if isinstance(fn, list) else [fn]:
            name, value = op(self.v, self.e, u, v, None, self.e, self.incidence)
            self.e[name] = value
        return value

    def apply_cells(self, fn, ctype):
        name, value = fn(self.cells[ctype])
        self.cells[ctype][name] = value
        return value

    def apply_aggregate(self, message, reduce, ltype):
        a, via, b = ltype
        if via != "to":
            _, dst, _ = self.adjacency(ltype)
            m = message(self.link_fields[ltype])
            name, value = reduce(m, dst, self.count[b])
            self.cells[b][name] = value
            return value
        relation = a + b
        u, v = self.links[relation]
        count = self.count[b]
        if getattr(message, "signed", False):
            if relation != "ev":
                raise ValueError("Signed return requires member endpoints")
            if self.incidence is not None:
                # The backend uses head minus tail. u_sub_v uses tail minus head.
                messages = -self.incidence.transpose(self.e[message.field])
                count = None  # The incidence backend has already reduced the messages.
            else:
                m = self.e[message.field][u]
                sign = m.new_tensor([1.0, -1.0]).repeat(len(self.ends))
                messages = m * sign.view(-1, *([1] * (m.ndim - 1)))
        else:
            messages = message(self.cells[a], self.cells[b], u, v)
            if relation in self.transfers:
                messages = self.transfers[relation](messages.flatten(1)).reshape(
                    count, *messages.shape[1:]
                )
                count = None
        name, value = reduce(messages, v, count)
        self.cells[b][name] = value
        return value

    apply_aggregation = apply_aggregate


def accumulate(m, v, n):
    return m.new_zeros(n, *m.shape[1:]).index_add_(0, v, m)
