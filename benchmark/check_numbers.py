"""Compare the vault tolerances (Table 19) and active model sizes (Table 21)."""

import torch

from benchmark.run import prepare
from learning.data import shells
from learning.network import cw1, cw2, cw3
from structural.numerics.validation import validate
from structural.solve import CODES, solve


def accuracy():
    G, d = prepare(16, 16)
    for tol, expected, residual in [
        (1e-5, 22, 2.93e-6),
        (1e-7, 26, 3.01e-8),
        (1e-9, 29, 4.20e-10),
    ]:
        for backend in CODES:
            fields, stats = solve(
                G, d["seed"], d["q"], d["p"], backend=backend, tol=tol
            )
            error = validate(G, d, *fields, "FDM")["eq"]
            print(
                backend,
                tol,
                stats["iterations"],
                f"{error:.4g}",
                "Table 19",
                expected,
                residual,
            )
            if error > tol:
                raise ValueError("Residual exceeds requested tolerance")


def parameters():
    G, _, scale = next(shells())
    for build, reported in [(cw1, 26566), (cw2, 29346), (cw3, 27447)]:
        model = build().double()
        model(G, scale).sum().backward()
        active = sum(p.numel() for p in model.parameters() if p.grad is not None)
        print(build.__name__, active, "Table 21", reported)


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    accuracy()
    parameters()
