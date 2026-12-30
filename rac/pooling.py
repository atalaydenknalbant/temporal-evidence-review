"""Confidence anchored temporal balancing on 3 contextual views of 8 slots."""
from itertools import permutations

import torch
from torch.nn.functional import normalize

ASSIGNMENTS = tuple(sorted(set(permutations((0, 0, 1, 1, 2, 2)))))


def anchors(similarity):
    """The held view can choose the strongest position, but not the nominated label."""
    labels = similarity.mean(2)
    peer = 0.5 * (labels[:, [1, 2, 0]] + labels[:, [2, 0, 1]])
    nominee = peer.argmax(-1)
    selected = nominee[:, :, None, None].expand(-1, -1, 8, 1)
    support = similarity.gather(-1, selected).squeeze(-1)
    competing = similarity.scatter(-1, selected, -torch.inf).amax(-1)
    gap = support - competing
    protected = torch.zeros_like(gap, dtype=torch.bool)
    protected.scatter_(2, gap.argmax(-1, keepdim=True), True)
    return protected, nominee, gap


def omissions(confidence, times, protected):
    """Choose 1 removal in every chronological quartet and 2 per view."""
    if confidence.shape != times.shape or times.shape[1:] != (3, 8):
        raise ValueError("Expected scores and times of shape (N,3,8)")
    if protected.shape != times.shape or not (protected.sum(2) == 1).all():
        raise ValueError("Each view must have exactly 1 anchor")

    quality = confidence.double()
    minimum = quality.amin((1, 2), keepdim=True)
    span = quality.amax((1, 2), keepdim=True) - minimum
    costs = ((quality - minimum) / span.clamp_min(1e-12)).masked_fill(protected, torch.inf)
    order = times.flatten(1).argsort(dim=1, stable=True)
    slots = order.reshape(-1, 6, 4)
    ordered = costs.flatten(1).gather(1, order).reshape_as(slots)

    device = times.device
    compatible = (slots // 8)[:, :, None, :] == torch.arange(3, device=device)[None, None, :, None]
    cost, where = ordered[:, :, None, :].masked_fill(~compatible, torch.inf).min(3)
    choices = torch.as_tensor(ASSIGNMENTS, device=device)
    objective = cost[:, torch.arange(6, device=device), choices].sum(2)
    winners = choices[objective.argmin(1)]
    index = where.gather(2, winners.unsqueeze(-1))
    rejected = slots.gather(2, index).squeeze(2)
    mask = torch.zeros_like(order, dtype=torch.bool)
    mask.scatter_(1, rejected, True)
    return mask.reshape_as(confidence)


def pool(features, times, titles, settings, *, return_anchors=False):
    temperature, strength, bonus = settings
    similarity = normalize(features, dim=-1) @ titles.T
    protected, labels, gap = anchors(similarity)
    logits = temperature * similarity
    confidence = (logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
    dropped = omissions(confidence, times, protected)
    std, mean = torch.std_mean(confidence, -1, unbiased=False, keepdim=True)
    z = (confidence - mean) / std.clamp_min(1e-6)
    scores = z * strength + bonus * protected.to(z.dtype)
    weights = scores.masked_fill(dropped, -torch.inf).softmax(-1)
    vectors = normalize((features * weights[..., None]).sum(2), dim=-1)
    pooled = vectors.mean(1)
    if return_anchors:
        return pooled, similarity, labels, gap
    return pooled
