"""Implicit equilibrium adjoints."""

from copy import copy

import torch

from . import cg


class ImplicitEquilibrium(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, x, operator, gravity, intensity, edges, vertical):
        ctx.save_for_backward(x, edges, intensity)
        ctx.operator = operator
        ctx.gravity = gravity
        ctx.vertical = vertical
        return x

    @staticmethod
    def backward(ctx, gradient):
        x, edges, intensity = ctx.saved_tensors
        operator = copy(ctx.operator)
        free = operator.free
        state = x[:, :, 2:] if ctx.vertical else x
        if ctx.vertical:
            gradient = gradient[:, :, 2:]
        operator.seed = torch.zeros_like(state)
        operator.offset = torch.zeros_like(state[free])
        tol = 1e-9
        scale = cg.norm(gradient[free]).clamp_min(1e-15)

        def solve(rhs):
            # The linear solver accepts a physical scale and multiplies it by its relative tolerance.
            return operator.solve(rhs, scale * (tol / operator.tol) / 10)[0]

        gradient_intensity = None
        if ctx.gravity is None:
            adjoint = solve(gradient)
        else:
            with torch.enable_grad():
                active = state.detach().requires_grad_()
                coords = (
                    torch.cat((x[:, :, :2].detach(), active), dim=2)
                    if ctx.vertical
                    else active
                )
                loads = ctx.gravity(coords, intensity)
                if ctx.vertical:
                    loads = loads[:, :, 2:]

            def load_transpose(vector):
                return torch.autograd.grad(loads, active, vector, retain_graph=True)[0]

            # For R = A x + p(x), iterate A lambda = g - p'(x)^T lambda.
            adjoint = solve(gradient)
            for _ in range(operator.adjoint_kmax):
                correction = load_transpose(adjoint)
                residual = (
                    operator.product(adjoint[free]) + correction[free] - gradient[free]
                )
                if (cg.norm(residual) <= tol * scale).all():
                    break
                adjoint = solve(gradient - correction)
            else:
                raise RuntimeError("Implicit area-load adjoint failed to converge")

            if ctx.needs_input_grad[4]:
                if (intensity == 0).any():
                    raise ValueError(
                        "Expected nonzero intensity for the area-load adjoint"
                    )
                # These fixtures use a scalar load multiplier per design.
                gradient_intensity = (
                    -(loads.detach() * adjoint).sum(dim=(0, 2)) / intensity
                )

        gradient_q = None
        if ctx.needs_input_grad[0]:
            u, v = edges.T
            gradient_q = ((state[v] - state[u]) * (adjoint[v] - adjoint[u])).sum(
                dim=-1, keepdim=True
            )
        return gradient_q, None, None, None, gradient_intensity, None, None
