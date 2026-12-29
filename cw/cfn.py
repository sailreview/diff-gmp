"""Cell updates. Trainable modules belong to the calling network."""

import torch


def c_add_c(a, b, out):
    return lambda cell: (out, cell[a] + cell[b])


def c_mul_c(a, b, out):
    return lambda cell: (out, cell[a] * cell[b])


def norm(field, out, p=2):
    return lambda cell: (
        out,
        torch.linalg.vector_norm(cell[field], ord=p, dim=-1, keepdim=True),
    )


def MLP(net, field, out):
    """Apply a shared neural map independently to each cell."""
    return lambda cell: (out, net(cell[field]))


def GRU(net, field, state="h", out="h"):
    return lambda cell: (out, net(cell[field], cell[state]))
