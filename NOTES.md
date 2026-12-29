# Implementation notes

## Mesh and adjacency

[CWMesh](cw/mesh.py) stores coordinates and connectivity once. Its four dictionaries hold fields on vertices (`v`), edges (`e`), faces (`f`) and the shell (`g`). A solver workspace shares that connectivity while keeping its iterates separate from any learned states.

`G.edges` lists the endpoints of the physical members. `G.ends` also includes any extra sides needed to close panels. For example, a four-spoke mesh with a square boundary has four members and eight mesh edges. Edge fields accept one row per mesh edge or one per physical member. Full fields are stored unchanged. Member fields receive zero rows for the remaining sides, so assigning four spoke densities gives eight edge entries. Internally, the equilibrium solver restricts the vertex–edge incidence to the four spokes. The area calculation uses all eight edges.

The middle entry in a relation describes how two cells are connected. For example, `("v", "to", "f")` sends a vertex feature to each incident face. In `("e", "v", "e")`, two members communicate through their common vertex. Changing the middle entry to `"f"` makes them communicate through a shared face instead.

For the [Dirichlet energy](cw/energies.py) in Algorithm 3, each shared entity contributes one link in each direction. The two endpoint masks and the mask on the shared entity multiply to give the link weight. A destination with no active neighbours contributes zero.

## Equilibrium

Compression has negative force density. The [single-design equations](structural/formfinding/fdm.py) use coordinates and forces of shape `(vertices, 3)` and densities of shape `(members, 1)`. The direct solve eliminates the supported coordinates and uses `torch.linalg.solve` for Eq. (3.6). With fixed densities the nonlinear loop can reuse an LU factorisation while updating the right-hand side. The reference examples use a solve in place of explicit inversion.

Equation (3.7) evaluates both directions of each member. For repeated products the [batched CG solver](structural/numerics/batched.py) stores each member once. It evaluates the same difference and returns opposite endpoint contributions. The resulting stiffness action is subtracted from the applied load to obtain the residual. Changing the sign of both sides gives a positive definite reduced system for strictly compressive members with at least one support per connected component. The mixed-force arch uses LU throughout.

The [batch interface](structural/solve.py) uses axes **entity, design, component**. FDM solves all three coordinates. TNA preserves the equilibrated plan and solves for heights. iFDM and iTNA update area loads between solves. DR advances positions and velocities by damped midpoint steps.

| Argument | Meaning | Default |
|---|---|---|
| `tol` | Relative convergence tolerance | 1e-7 |
| `kmax` | Maximum geometry updates for iFDM and iTNA, or midpoint steps for DR | 100 or 20,000 |
| `max_iter` | CG limit for each linear solve | 5,000 |
| `adjoint_kmax` | Limit on load-dependent adjoint iterations | 100 |

The batch benchmark uses uncapped loads. The reference vault is computed independently with SciPy sparse LU. Example 2 reports both the number of outer solves and the total CG iterations.

## Self-weight and inverse design

The [area calculation](structural/formfinding/loads.py) divides a panel into triangles about its centroid. Each triangle sends its area to its base edge, which shares it equally between its endpoints. The [stabilisation step](structural/formfinding/self_weight.py) sums the tributary areas at the shell and broadcasts one scale factor to all its vertices, preserving their relative shares (Eq. 3.17). The cap is `alpha * A0`. By default `A0` is the area of the starting mesh. Example 5 projects all five vertices onto the horizontal plane to obtain a fixed reference of 4 m². Setting only the apex height to zero would leave the supports at ±2 m and more than double the reference area.

The [height history](structural/two_branch.py) records the apex before each update. It stops when both the relative displacement and the residual under the applied load fall below 1e-7. The reported residual always uses full self-weight. The subsequent density fit uses 20 updates per objective evaluation, so its intermediate heights need not be equilibria.

For inverse design, `consistency` takes a fixed number of differentiable updates and evaluates two losses at the returned shape. With full nodal weights W, capped weights W_cap and weights W_next after one further uncapped solve, they are

- `reduction` (Eq. 3.18), the mean squared difference between W and W_cap.
- `fixed_point` (Eq. 3.19), the sum of squared differences between W_next and W divided by the sum of squared entries of W.

Both compare nodal fields. Redistribution can produce a nonzero fixed-point loss even when the total weight stays constant. Example 3 sets both weights in Eq. (3.20) to one. The percentage removed in Example 5 is a separate diagnostic.

Examples 3–5 use the same energy function on vertex heights, axial force magnitudes and panel areas. The coefficients `v`, `e` and `f` can be set independently. Omitting a coefficient sets it to zero. The arch and apex examples minimise the energies directly. The learning example penalises squared differences from the target energies.

The arch example uses a 6 × 6 net and one initial design. Its mean squared height error fell from 1.407 to 0.041 m² in the reference run. The two-branch example also uses one start. When the two spoke densities change, the equilibrium heights change with them. The original analytical roots apply only to the initial densities.

## Learning

Each entry of [train.json](data/train.json) contains an identifier, target coordinates `X`, nodal loads `P`, a support mask `fixed`, vertex pairs `edges`, ordered face loops `faces` and one reference density `q` per physical member. The mesh adds any missing support-to-support sides needed to close the panels. These sides have no force-density target.

[CWNet](learning/network.py) starts with zero-padded geometric and structural features. Each of the four steps has its own message networks. A sigmoid gate weights each incoming message. The GRU for each cell type is shared across steps. All local messages are evaluated before local states change.

| Model | Additional interactions | Local width |
|---|---|---:|
| 1-CWNet | Vertices and members, including members meeting at a vertex | 17 |
| 2-CWNet | Faces, members sharing a face and faces sharing an edge | 13 |
| 3-CWNet | A persistent shell state with feedback to all three cell types | 11 |

In 3-CWNet, the shell receives three separately projected and averaged summaries. Its 33-component state starts at zero for each design. The final step updates only the member embeddings needed for the compression-only Q readout. The decoder takes the negative squared softplus of each scalar prediction and scales it by the root mean square density of the training split. The local widths follow Table 21. The active parameter counts differ because the message networks and parameter sharing differ.

The [objectives](learning/losses.py) compare densities (`T0`), force balance at the target shape (`T1`) and geometry after equilibrium recovery (`T2`). The combined losses `T3` and `T4` add 0.1 times `T0` to `T1` and `T2`, respectively. Example 4 adds energy alignment to `T4` and reports the self-weight terms separately. The printed losses describe initial weights with seed 7. No checkpoint is loaded.

## Verification

[verify.py](verify.py) compares the signed forces and their derivatives with an independently assembled matrix. It also checks masked energies on four adjacencies, support coordinates, cap activation and release, and differentiation through the self-weight updates against a central difference. The iFDM adjoint is checked against central differences of independently converged dense solutions for both density and pressure perturbations. The three CWNet models undergo a backward pass on one shell and a forward pass on the full split.
