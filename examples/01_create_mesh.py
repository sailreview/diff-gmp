"""Compute panel centroids, then exchange information between two shells."""

import torch

from cw import afn, lfn
from cw.mesh import batch
from learning.data import shells


def main():
    samples = shells()
    G, _, _ = next(samples)
    H, _, _ = next(samples)

    # Each physical member has one orientation. Each face reads all its corners.
    G.apply_links(lfn.u_sub_v("X", out="U"))
    G.apply_aggregate(lfn.send("X"), afn.mean("C"), ("v", "to", "f"))
    print(G.name, G.count)
    print("First face centroid", G.f["C"][0].tolist())

    # The shells have separate meshes. Only the two explicit graph links cross.
    pair = batch([G, H], [(0, 1), (1, 0)])
    source, _, _ = pair.adjacency(("e", "v", "e"))
    print("Directed member neighbours", len(source))
    centres = pair.apply_aggregate(lfn.send("X"), afn.mean("C"), ("v", "to", "g"))
    other = pair.apply_aggregate(lfn.send("C"), afn.sum("other"), ("g", "to", "g"))
    torch.testing.assert_close(other, centres.flip(0))
    print("Neighbouring shell centres", other.tolist())


if __name__ == "__main__":
    main()
