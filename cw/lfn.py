"""Link operations and messages for incidence and neighbourhood relations."""

from dataclasses import dataclass

import torch


def prod(in_u, in_v, in_l, out):
    def product(src, via, u, v, link, fields, incidence=None):
        return out, src[in_u][u] * src[in_v][v] * via[in_l][link]

    return product


def u_sub_v(in_u, in_v=None, *, out):
    def difference(src, via, u, v, link, fields, incidence=None):
        b = in_v or in_u
        if incidence is not None and in_u == b:
            return out, -incidence.diff(src[in_u])
        return out, src[in_u][u] - src[b][v]

    return difference


def u_add_v(in_u, in_v=None, *, out):
    def addition(src, via, u, v, link, fields, incidence=None):
        return out, src[in_u][u] + src[in_v or in_u][v]

    return addition


def copy_u(field, out):
    def source(src, via, u, v, link, fields, incidence=None):
        return out, src[field][u]

    return source


def norm(field, out, p=2):
    def length(src, via, u, v, link, fields, incidence=None):
        return out, torch.linalg.vector_norm(fields[field], ord=p, dim=-1)

    return length


def pow(field, out, p):
    def power(src, via, u, v, link, fields, incidence=None):
        return out, fields[field].pow(p)

    return power


def copy(names):
    """Read one link field or a named collection for weighted aggregation."""
    if isinstance(names, str):
        return lambda fields: fields[names]
    return lambda fields: {name: fields[name] for name in names}


@dataclass
class Message:
    function: object
    signed: bool = False
    field: str = ""

    def __call__(self, src, dst, u, v):
        return self.function(src, dst, u, v)


def signed_copy(a):
    return Message(None, True, a)


def send(a):
    return Message(lambda src, dst, u, v: src[a][u])


def scale(a, factor):
    return Message(lambda src, dst, u, v: factor * src[a][u])


def gated(net, *features):
    y = net(torch.cat(features, dim=1))
    return y[:, :-1] * y[:, -1:].sigmoid()


def MLP(net):
    """Message across a direct incidence relation."""

    def message(src, dst, u, v):
        return gated(net, src["h"][u], dst["h"][v])

    return message


def via_MLP(net):
    """Include the state of the shared cell in a neighbourhood message."""

    def message(cells, via, u, v, link, fields, incidence=None):
        return "m", gated(net, cells["h"][u], cells["h"][v], via["h"][link])

    return message


def l_mul_l(weight, field, out):
    """Multiply a directed message by the feature of its shared cell."""

    def multiply(src, via, u, v, link, fields, incidence=None):
        return out, via[weight][link] * fields[field]

    return multiply
