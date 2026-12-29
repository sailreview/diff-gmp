"""Tension net spanning two compression arches with four pinned ends."""

import torch

from cw.mesh import CWMesh


def netted_arch(n=6):
    ids = torch.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    x = torch.linspace(-3, 3, n + 1)
    y, x = torch.meshgrid(x, x, indexing="ij")
    X = torch.stack([x, y, 1.5 * (1 - (x / 3) ** 2)], -1).reshape(-1, 3)
    fixed = (X[:, :2].abs() == 3).all(1)
    rows = torch.stack([ids[:, :-1], ids[:, 1:]], -1).reshape(-1, 2)
    cols = torch.stack([ids[:-1], ids[1:]], -1).reshape(-1, 2)
    faces = torch.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], -1)
    G = CWMesh(X, torch.cat([rows, cols]), faces.reshape(-1, 4), fixed)
    q = X.new_ones(len(G.edges), 1)
    q[: len(rows)] = 0.35
    q[:n] = q[len(rows) - n : len(rows)] = -8
    return G, q, ids
