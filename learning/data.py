"""Load the fixed training split without regenerating geometry."""

import json
from pathlib import Path

import torch

from cw.mesh import CWMesh


def shells():
    rows = json.loads(
        (Path(__file__).resolve().parents[1] / "data/train.json").read_text()
    )
    # All designs share the RMS density of the training split.
    scale = (
        torch.tensor([q for r in rows for q in r["q"]], dtype=torch.float64)
        .square()
        .mean()
        .sqrt()
    )
    for row in rows:
        X = torch.tensor(row["X"], dtype=torch.float64)
        G = CWMesh(
            X,
            torch.tensor(row["edges"]),
            torch.tensor(row["faces"]),
            torch.tensor(row["fixed"]),
        )
        G.v["P"] = X.new_tensor(row["P"])
        G.name = row["id"]
        yield G, X.new_tensor(row["q"])[:, None], scale
