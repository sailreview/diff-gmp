"""Reductions over incoming messages."""

import torch

from .network import accumulate


def weighted_mean(field, w, out):
    def reduce(messages, dst, count):
        weights = messages[w].to(messages[field])
        total = accumulate(weights, dst, count)
        numerator = accumulate(messages[field] * weights, dst, count)
        # An isolated cell or a fully masked neighbourhood contributes zero.
        return out, numerator / torch.where(total > 0, total, 1.0)

    return reduce


def sum(out):
    """Incidence backends may have already summed messages at destinations."""

    def reduce(messages, dst, count=None):
        if count is not None:
            messages = accumulate(messages, dst, count)
        return out, messages

    return reduce


def mean(out):
    add = sum(out)

    def reduce(messages, dst, count=None):
        _, total = add(messages, dst, count)
        degree = dst.bincount(minlength=len(total)).clamp_min(1)
        return out, total / degree.reshape(-1, *([1] * (total.ndim - 1)))

    return reduce
