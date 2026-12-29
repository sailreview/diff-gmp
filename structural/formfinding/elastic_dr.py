"""Elastic dynamic relaxation operators."""

import torch
from torch.utils.checkpoint import checkpoint

from cw import afn, lfn

from ..backends.operators import Transfer
from ..numerics import cg
from ..numerics.timing import now
from .fdm import member_vectors, nodal_forces, stiffness, structural_workspace


class ElasticDR:
    def __init__(self, s, d, backend):
        self.fixed = s.fixed
        self.seed = d["seed"]
        self.mesh = structural_workspace(s, backend)
        self.q = d.get("dr_prestress", d["q"])
        self.rest = (
            d["rest_lengths"]
            if "rest_lengths" in d
            else member_vectors(self.mesh, d["x"]).norm(dim=2, keepdim=True)
        )
        self.ea = 0.5 * d["q"].abs() * self.rest
        # Reverse both the signed residual and fictitious mass for compression.
        mass_backend = {
            "incidence-CSR": "csr",
            "DGL": "mp",
            "pyg_fused": "pyg_fused",
            "scatter": "scatter",
        }[backend]
        _, dst = self.mesh.links["ev"]
        links = torch.arange(len(dst), device=dst.device)
        self.mesh.transfers["ev"] = Transfer(
            links, dst, len(dst), len(self.seed), self.q, mass_backend
        )

    def nodal_mass(self, prestress):
        G = self.mesh
        G.e["k"] = prestress.abs() + self.ea / self.rest
        return G.apply_aggregate(
            lfn.scale("k", 0.5), afn.sum("M"), ltype=("e", "to", "v")
        )


def relax(s, d, p, backend, stats, *, kmax=20000, tol=cg.EPS):
    """Elastic RK2 DR, fixed-incidence baseline. Checkpoint chunks of 64 updates."""
    if not isinstance(kmax, int) or kmax < 1 or not 0 < tol < 1:
        raise ValueError("Invalid DR tolerance or update limit")
    start = now(d["seed"].device)
    eng = ElasticDR(s, d, "incidence-CSR" if backend == "sparse" else backend)
    stats.update(operator=eng, setup_ms=(now(p.device) - start) * 1000)
    fixed = s.fixed[:, None, None]
    scale = cg.norm(p[~s.fixed]).detach()
    ca = (1 - 0.15) / (1 + 0.15)
    cb = (1 + ca) * 0.5

    def advance(x, velocity, load, prestress, block):
        for i in range(block + 1):
            dx = member_vectors(eng.mesh, x)
            length = dx.norm(dim=2, keepdim=True)
            q = prestress + eng.ea * (length - eng.rest) / (eng.rest * length)
            r = nodal_forces(eng.mesh, q) - load
            free = r[~s.fixed]
            if (cg.norm(free) <= tol * scale).all() and (
                free.sum(0).norm(dim=1) <= cg.BALANCE * scale.flatten()
            ).all():
                return x, velocity, q * length, i
            if i == block:
                return x, velocity, None, block
            mass = eng.nodal_mass(prestress)
            v0 = ca * velocity
            mid = torch.where(fixed, x, x + 0.5 * (v0 + 0.5 * cb * r / mass))
            velocity = torch.where(
                fixed,
                0.0,
                v0 + cb * (stiffness(eng.mesh, mid, q) - load) / mass,
            )
            x = x + velocity

    x = eng.seed
    velocity = torch.zeros_like(x)
    count = 0
    while count < kmax:
        block = min(64, kmax - count)
        if torch.is_grad_enabled() and (p.requires_grad or eng.q.requires_grad):
            x, velocity, f, k = checkpoint(
                advance,
                x,
                velocity,
                p,
                eng.q,
                block,
                use_reentrant=True,
                preserve_rng_state=False,
            )
        else:
            x, velocity, f, k = advance(x, velocity, p, eng.q, block)
        count += k
        if f is not None:
            stats.update(iterations=count, outer=1)
            return x, f, p
    raise RuntimeError(f"DR did not converge within {kmax} updates")
