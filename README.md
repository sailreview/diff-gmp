# diff-gmp

Differentiable geometric message passing for structural form-finding, optimisation and learning.

The five examples accompany *A Unified Differentiable Geometric Message Passing Framework for Multiscale Structural Form-Finding, Optimisation and Learning*. They use a common mesh representation and three operations to calculate member forces, fit a netted arch and predict force densities from a target shell.

This reference implementation accompanies the manuscript under review. The examples run on a CPU and share the same mesh and message-passing operations. The learning example evaluates the models at initialisation on 256 training shells. The [benchmark](benchmark/README.md) compares four implementations on a barrel vault.

The code and data are available under a [verification licence](LICENSE).

## Getting started

Run these commands from the repository root in a Python 3.9 environment. The examples use PyTorch, NumPy and SciPy.

```sh
python -m pip install -r requirements.txt
python -m examples.02_formfinding
```

The second command solves the same barrel vault five ways. Each row gives the number of updates and the relative force residual. All five residuals should fall below `1e-7`. The example also compares the coordinates and gradients from a dense linear solve with those from matrix-free conjugate gradients.

Run `python verify.py` to check equilibrium, gradients and the self-weight cap, then run all five examples. The script prints `All checks passed.` on success. The optional four-backend comparison requires the additional packages listed in the [benchmark guide](benchmark/README.md).

## Examples

| Run | What to look for | Paper |
|---|---|---|
| [`python -m examples.01_create_mesh`](examples/01_create_mesh.py) | Calculate face centroids and exchange information between two shells. | Algorithm 1 |
| [`python -m examples.02_formfinding`](examples/02_formfinding.py) | Compare FDM, iFDM, TNA, iTNA and dynamic relaxation. | §A.11 |
| [`python -m examples.03_inverse_netted_arch`](examples/03_inverse_netted_arch.py) | Adjust the forces in a tension net and its compression arches to fit five target heights. | Figs. 10 and 16 |
| [`python -m examples.04_learning`](examples/04_learning.py) | Predict member force densities with 1-, 2- and 3-CWNet, then recover equilibrium on 256 shells. | Eqs. (A.54)–(A.56) |
| [`python -m examples.05_two_branch`](examples/05_two_branch.py) | Check two analytical solutions and investigate when a self-weight cap leaves the structure out of equilibrium. | Figs. 14 and 21, Eqs. (A.46)–(A.47) |

## Following a force through the mesh

In Eq. (3.7), each neighbour `u` sends the force `q_uv (X_u − X_v)` to vertex `v`. Summing the incoming forces and adding the applied load gives the residual. The free vertices should be in balance. At the supports the residual gives the unbalanced force that the support must resist.

```python
from cw import afn, cfn, lfn
from learning.data import shells

G, q, _ = next(shells())
G.e["q"] = q
relation = ("v", "e", "v")

G.apply_links([
    lfn.u_sub_v("X", out="dX"),
    lfn.l_mul_l("q", "dX", out="F"),
], ltype=relation, directed=True)
G.apply_aggregate(lfn.copy("F"), afn.sum("F_int"), ltype=relation)
R = G.apply_cells(cfn.c_add_c("P", "F_int", out="R"), ctype="v")
print(R[~G.fixed].norm())
```

The [force-density module](structural/formfinding/fdm.py) uses this calculation in `residual`. Some panel sides connect two supports without a structural member. These sides contribute to panel area and receive zero density when assigning the member field.

## Updating self-weight

The linear solve uses prescribed loads. With self-weight, each change in shape alters the tributary areas and the loads on the next solve. This example uses the same vault and surface weight for both calculations.

```python
import torch
from structural.vault import fixture, family
from structural.formfinding.fdm import fdm, ifdm

torch.set_default_dtype(torch.float64)
G = fixture(8)
case = family(G)
q = case["q"][:, 0]
P = case["p"][:, 0]
w = case["intensity"][0]

X = fdm(G, q, P)
Y = ifdm(G, q, w, kmax=100, tol=1e-7, alpha=10)
torch.testing.assert_close(X, Y, rtol=1e-6, atol=1e-7)
```

Here `P` comes from the independently equilibrated vault, so the solutions should agree. With a tolerance, `ifdm` raises an error if it reaches `kmax` without full-load equilibrium. For a differentiable trajectory of exactly ten updates, use `kmax=10, tol=None`. Set `alpha=None` to disable the area cap.

The [learning model](learning/network.py) uses the same [link](cw/lfn.py), [aggregation](cw/afn.py) and [cell](cw/cfn.py) functions. A learned message takes the place of a prescribed member calculation, and a GRU updates each cell’s state.

[Implementation notes](NOTES.md) explain the cell relations, force signs, solver choices and loss terms. The [benchmark guide](benchmark/README.md) covers the optional CSR, Scatter, DGL and PyG comparison.

## When does a stationary shape satisfy equilibrium?

Example 5 starts the apex at 12 m, above both full-load equilibria. With a cap of 10 times the horizontal plan area, the first update brings the apex to 9.70 m, below the upper equilibrium. The cap then releases and the apex settles at 2 m under its full weight.

With a cap of 100, the apex instead settles at 108.70 m. The height has stopped changing, yet the residual under full self-weight is still 8%. This is why the example reports the force residual alongside the height.

![The full-load update vanishes at 2.00 and 10.38 metres. From 12 metres the two caps lead to different stationary heights.](examples/two_branch.png)

To redraw the figure, install `matplotlib==3.9.2` and run `python -m examples.plot`.

## Licence

Anyone may download and run the examples to evaluate the methods and verify
the calculations in the accompanying paper. The [licence](LICENSE) covers
the code, documentation and supplied data. Please contact the corresponding
author for permission to use these materials in other work.
