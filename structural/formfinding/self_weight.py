"""Area stabilisation and the two consistency losses in Eqs. (3.17)–(3.20)."""

import torch

from cw import afn, lfn


def stabilise_area(G, A, A0, alpha):
    """Limit total area per shell while preserving each vertex's share."""
    if alpha is None:
        return A
    if alpha <= 0:
        raise ValueError("alpha must be positive or None")
    mesh = G.workspace()
    mesh.v["A"] = A
    total = mesh.apply_aggregate(lfn.send("A"), afn.sum("A"), ("v", "to", "g"))
    reference = torch.as_tensor(A0, dtype=A.dtype, device=A.device).reshape(-1, 1)
    if reference.shape != total.shape or (reference <= 0).any():
        raise ValueError("Supply a positive reference area per shell")
    mesh.g["scale"] = (alpha * reference / total.clamp_min(1e-15)).clamp(max=1)
    scale = mesh.apply_aggregate(lfn.send("scale"), afn.sum("scale"), ("g", "to", "v"))
    return A * scale


def self_weight(A, w):
    """Downward load under uniform weight w per unit surface area."""
    return torch.cat((A.new_zeros(len(A), 2), -w * A), dim=1)


def consistency_losses(W, W_cap, W_next):
    """Nodal weight magnitudes at the returned shape and after one full-load step."""
    reduction = (W - W_cap).square().mean()
    fixed_point = (W_next - W).square().sum() / W.square().sum().clamp_min(1e-30)
    return {"reduction": reduction, "fixed_point": fixed_point}
