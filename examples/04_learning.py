"""Evaluate the Q models on the supplied shells at initialisation."""

import torch

from cw.energies import energies, regularise
from learning.data import shells
from learning.losses import objectives
from learning.network import cw1, cw2, cw3
from structural.formfinding.fdm import consistency, fdm
from structural.formfinding.loads import tributary_area


def shell_losses(model, G, target, scale, weights):
    q = model(G, scale)
    Y = fdm(G, q, G.v["P"])
    losses = objectives(G, q, target, scale, recovered=Y)

    # Compare the recovered shell with the target at each cell dimension.
    reference = energies(G, G.x, target)
    losses["alignment"] = regularise(energies(G, Y, q), weights, reference)
    losses["regularised"] = losses["T4"] + losses["alignment"]

    # Choose a uniform pressure that recovers the recorded total weight.
    weight = G.v["P"][:, 2].abs().sum()
    A0 = tributary_area(G, G.x).sum()
    w = weight / A0
    _, gaps = consistency(G, q, w, A0=A0, kmax=10, alpha=10)
    return {**losses, **gaps}


@torch.no_grad()
def evaluate(model, weights):
    rows = [shell_losses(model, G, q, scale, weights) for G, q, scale in shells()]
    if len(rows) != 256:
        raise ValueError(f"Expected 256 shells, found {len(rows)}")
    print(f"\n{model.dimension}-CWNet, mean losses over {len(rows)} shells")
    for name in rows[0]:
        values = torch.stack([row[name] for row in rows])
        if not values.isfinite().all():
            raise ValueError(f"Non-finite values in {name}")
        print(f"  {name:<14} {values.mean():.6g}")


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    weights = dict(v=0.01, e=0.001, f=0.01)
    for build in (cw1, cw2, cw3):
        torch.manual_seed(7)
        evaluate(build().double().eval(), weights)


if __name__ == "__main__":
    main()
